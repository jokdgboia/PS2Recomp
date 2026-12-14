// Game-specific adjustments for Manhunt (NTSC-U, SLUS-208.27).
//
// GS memory layout. Manhunt asks RenderWare for 512x448, 32-bit, interlaced
// (video mode 76). For interlaced modes RenderWare reserves the first
// 512x448x32 buffer (GS pages 0-111) and places the two draw buffers at
// pages 112 and 224, the 16-bit Z buffer at 336 and the texture cache at
// 392-511 (960 KB). Every frame the game then locks its full-screen effects
// render target (512x448x32, 896 KB) into that texture cache, followed by
// the 256x256x32 ped shadow target. With the effects target locked only
// 64 KB of cache remain, so the shadow lock fails (the shadow pass is drawn
// untextured: a white sheet over the ground) and ordinary 256x256 textures
// can never be uploaded (surfaces drawn without their textures).
//
// Pages 0-111 are not drawn to or displayed during play, so the effects
// target is placed there instead: the lock/unlock helpers are intercepted for
// that one raster and record it as resident at GS address 0, the way
// RenderWare's own lock records a locked raster, without taking space from
// the texture cache. Everything else goes through the game's code as before.
// PS2X_MANHUNT_VRAM=0 turns this off.

#include "game_overrides.h"
#include "ps2_runtime.h"
#include "runtime/gs/gs_hires.h"
#include "runtime/gs/gs_texture_pack.h"
#include "runtime/ps2_private_arena.h"
#include "runtime/ps2_idle_loops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <array>
#include <algorithm>
#include <vector>

void ps2xSetPerfCounterSaturates(bool on); // EeScheduler.cpp

double ps2xHostSeconds(); // ps2_pad.cpp
void ps2xSetWidescreen(bool on); // ps2_runtime.cpp: the window shows 16:9, the GPU redraw fixes the HUD

namespace
{
    // RenderWare (as linked into Manhunt) addresses.
    constexpr uint32_t kLockRasterHelper = 0x117ad0u;   // j RpSkyTexCacheRasterLock(a0, TRUE)
    constexpr uint32_t kUnlockRasterHelper = 0x117ae0u; // j RpSkyTexCacheRasterLock(a0, FALSE)
    constexpr uint32_t kRasterPluginOffsetAddr = 0x54dc70u - 0x4230u; // gp-0x4230
    constexpr uint32_t kTexCacheCurrentRaster = 0x526c24u;

    // RwRaster fields.
    constexpr uint32_t kRasterPixels = 0x04u;
    constexpr uint32_t kRasterWidth = 0x0Cu;
    constexpr uint32_t kRasterHeight = 0x10u;
    constexpr uint32_t kRasterDepth = 0x14u;
    constexpr uint32_t kRasterType = 0x20u;
    // PS2 raster extension fields.
    constexpr uint32_t kExtTex0Lo = 0x08u;
    constexpr uint32_t kExtTex0Hi = 0x0Cu;
    constexpr uint32_t kExtClutOffset = 0x10u;
    constexpr uint32_t kExtLocked = 0x17u;
    constexpr uint32_t kExtSize = 0x30u;
    constexpr uint32_t kExtCacheEntry = 0x58u;

    // PS2X_MANHUNT_LOCKLOG=seconds: after that time log the first 60 lock and
    // unlock calls (any raster), to see which render targets are in use.
    bool lockLogActive()
    {
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_MANHUNT_LOCKLOG");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        static uint32_t s_count = 0u;
        if (s_after < 0.0 || s_count >= 60u || ps2xHostSeconds() < s_after)
            return false;
        ++s_count;
        return true;
    }

    PS2Runtime::RecompiledFunction g_originalLock = nullptr;
    PS2Runtime::RecompiledFunction g_originalUnlock = nullptr;
    uint32_t g_entry = 0u; // guest address of our 12-byte cache entry {raster, start, size}

    uint32_t read32(const uint8_t *rdram, uint32_t address)
    {
        uint32_t value = 0u;
        std::memcpy(&value, rdram + (address & 0x1FFFFFCu), sizeof(value));
        return value;
    }

    void write32(uint8_t *rdram, uint32_t address, uint32_t value)
    {
        std::memcpy(rdram + (address & 0x1FFFFFCu), &value, sizeof(value));
    }

    uint32_t argument(const R5900Context *ctx, int reg)
    {
        return static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[reg]));
    }

    void setResult(R5900Context *ctx, uint32_t value)
    {
        ctx->r[2] = _mm_set_epi64x(0, static_cast<int64_t>(static_cast<int32_t>(value)));
    }

    // Leave like the guest code's `jr ra`. A call reached through
    // dispatchGuestBranch takes "pc unchanged" as a return, but when a
    // scheduler checkpoint falls on the call, the dispatcher calls the
    // override itself and simply runs pc again: an override that left pc at
    // its own address was called forever (Manhunt froze, 1 run in 2-6 once
    // the DMA worker's events made checkpoints frequent).
    void returnToCaller(R5900Context *ctx)
    {
        ctx->pc = argument(ctx, 31);
    }

    bool isEffectsTarget(const uint8_t *rdram, uint32_t raster)
    {
        if (raster == 0u)
            return false;
        return read32(rdram, raster + kRasterWidth) == 512u &&
               read32(rdram, raster + kRasterHeight) == 448u &&
               read32(rdram, raster + kRasterDepth) == 32u &&
               (rdram[(raster + kRasterType) & 0x1FFFFFFu] & 0x7u) == 5u && // camera texture
               read32(rdram, raster + kRasterPixels) == 0u;                  // lives in GS memory only
    }

    void lockRaster(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t raster = argument(ctx, 4);
        if (lockLogActive())
            std::fprintf(stderr, "[manhunt:lock] raster=0x%x %ux%ux%u ra=0x%x%s\n", raster, read32(rdram, raster + kRasterWidth),
                         read32(rdram, raster + kRasterHeight), read32(rdram, raster + kRasterDepth), argument(ctx, 31),
                         isEffectsTarget(rdram, raster) ? " (effects target)" : "");
        if (g_entry == 0u || !isEffectsTarget(rdram, raster))
        {
            g_originalLock(rdram, ctx, runtime);
            return;
        }
        const uint32_t ext = raster + read32(rdram, kRasterPluginOffsetAddr);
        static bool s_announced = false;
        if (!s_announced)
        {
            s_announced = true;
            std::fprintf(stderr, "[manhunt] effects render target 0x%x (512x448x32) kept at GS page 0, outside the texture cache\n", raster);
        }
        // What RpSkyTexCacheRasterLock records for a locked raster, with the
        // start address 0 instead of the top of the texture cache.
        write32(rdram, g_entry + 0u, raster);
        write32(rdram, g_entry + 4u, 0u);
        write32(rdram, g_entry + 8u, read32(rdram, ext + kExtSize));
        write32(rdram, ext + kExtCacheEntry, g_entry);
        rdram[(ext + kExtLocked) & 0x1FFFFFFu] = 1u;
        const uint32_t tbp = 0u;
        write32(rdram, ext + kExtTex0Lo, (read32(rdram, ext + kExtTex0Lo) & 0xFFFFC000u) | (tbp & 0x3FFFu));
        const uint32_t cbp = (tbp + read32(rdram, ext + kExtClutOffset)) & 0x3FFFu;
        write32(rdram, ext + kExtTex0Hi, (read32(rdram, ext + kExtTex0Hi) & 0xFFF8001Fu) | (cbp << 5));
        setResult(ctx, 1u);
        returnToCaller(ctx);
    }

    void unlockRaster(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t raster = argument(ctx, 4);
        if (lockLogActive())
            std::fprintf(stderr, "[manhunt:unlock] raster=0x%x %ux%ux%u ra=0x%x\n", raster, read32(rdram, raster + kRasterWidth),
                         read32(rdram, raster + kRasterHeight), read32(rdram, raster + kRasterDepth), argument(ctx, 31));
        if (g_entry != 0u && raster != 0u)
        {
            const uint32_t ext = raster + read32(rdram, kRasterPluginOffsetAddr);
            if (read32(rdram, ext + kExtCacheEntry) == g_entry)
            {
                rdram[(ext + kExtLocked) & 0x1FFFFFFu] = 0u;
                write32(rdram, g_entry + 0u, 0u);
                write32(rdram, ext + kExtCacheEntry, 0u);
                if (read32(rdram, kTexCacheCurrentRaster) == raster)
                    write32(rdram, kTexCacheCurrentRaster, 0u);
                setResult(ctx, 1u);
                returnToCaller(ctx);
                return;
            }
        }
        g_originalUnlock(rdram, ctx, runtime);
    }

    // Textures too big for the texture cache. The 20 Bonus Features pictures
    // (GLOBAL/PICS/BONUS/BPICn_E.TXD) and the maps of five levels (PICMAP.TXD:
    // asylum, attic, both derelict levels, mansion) are 512x512x32: 1 MB of GS
    // memory, more than the whole texture cache (pages 392-511, 960 KB). They
    // could never be uploaded and were drawn untextured: the picture viewer's
    // full-screen quad came out as its flat grey tint. When the game looks such
    // a texture up by name, before its first draw, it is turned into 16-bit
    // colour in place (PSMCT16: the same 512x512, 512 KB), and the texture pack
    // keeps giving it the pictures of the file's 32-bit texture.
    // PS2X_MANHUNT_BIGTEX=0 turns this off.
    constexpr uint32_t kFindNamedTexture = 0x42b778u;  // RwTexDictionaryFindNamedTexture(dict, name)
    constexpr uint32_t kTexCacheSizeWords = 0x526c1cu; // the texture cache's size in GS words
    constexpr uint32_t kTextureName = 0x10u;           // RwTexture: name[32]
    constexpr uint32_t kRasterStride = 0x18u;
    constexpr uint32_t kRasterFormat = 0x23u;          // byte: rwRASTERFORMAT >> 8 (5 = 8888, 1 = 1555)
    constexpr uint32_t kRasterOriginalStride = 0x30u;
    constexpr uint32_t kExtSysMemSize = 0x28u;         // bytes of pixels in main memory
    PS2Runtime::RecompiledFunction g_originalFindNamedTexture = nullptr;

    void fitInTextureCache(uint8_t *rdram, uint32_t texture)
    {
        const uint32_t raster = read32(rdram, texture);
        if (raster == 0u)
            return;
        const uint32_t ext = raster + read32(rdram, kRasterPluginOffsetAddr);
        const uint32_t gsWords = read32(rdram, ext + kExtSize);
        const uint32_t cacheWords = read32(rdram, kTexCacheSizeWords);
        if (gsWords <= cacheWords || gsWords / 2u > cacheWords)
            return; // fits, or would not even at 16 bits
        // Only plain 32-bit textures with their pixels in main memory.
        const uint32_t width = read32(rdram, raster + kRasterWidth);
        const uint32_t height = read32(rdram, raster + kRasterHeight);
        const uint32_t pixels = read32(rdram, raster + kRasterPixels);
        const uint32_t tex0 = read32(rdram, ext + kExtTex0Lo);
        const size_t count = static_cast<size_t>(width) * height;
        if (read32(rdram, raster + kRasterDepth) != 32u || (rdram[(raster + kRasterType) & 0x1FFFFFFu] & 0x7u) != 4u ||
            rdram[(raster + kRasterFormat) & 0x1FFFFFFu] != 0x05u || ((tex0 >> 20) & 0x3Fu) != 0u || pixels == 0u ||
            count == 0u || count > (1u << 20) || read32(rdram, raster + kRasterStride) != width * 4u ||
            read32(rdram, ext + kExtSysMemSize) != count * 4u || (pixels & 0x1FFFFFFu) + count * 4u > 0x2000000u)
            return;
        uint8_t *bytes = rdram + (pixels & 0x1FFFFFFu);
        std::vector<uint32_t> original(count), drawn(count);
        std::memcpy(original.data(), bytes, count * 4u);
        for (size_t i = 0; i < count; ++i)
        {
            const uint32_t c = original[i];
            const uint32_t r = std::min(31u, ((c & 0xFFu) + 4u) >> 3);
            const uint32_t g = std::min(31u, (((c >> 8) & 0xFFu) + 4u) >> 3);
            const uint32_t b = std::min(31u, (((c >> 16) & 0xFFu) + 4u) >> 3);
            const uint32_t a = (c >> 24) >= 0x40u ? 1u : 0u; // the GS's 0x80 = opaque
            const uint16_t v = static_cast<uint16_t>(r | (g << 5) | (b << 10) | (a << 15));
            std::memcpy(bytes + i * 2u, &v, 2u);
            // As the GS reads it back (TEXA: TA0 0, TA1 0x80): the texture pack's view.
            drawn[i] = (r << 3) | (g << 11) | (b << 19) | (a ? 0x80000000u : 0u);
        }
        write32(rdram, raster + kRasterDepth, 16u);
        write32(rdram, raster + kRasterStride, width * 2u);
        write32(rdram, raster + kRasterOriginalStride, width * 2u);
        rdram[(raster + kRasterFormat) & 0x1FFFFFFu] = 0x01u;
        write32(rdram, ext + kExtTex0Lo, tex0 | (0x02u << 20)); // PSMCT16
        write32(rdram, ext + kExtSysMemSize, static_cast<uint32_t>(count * 2u));
        write32(rdram, ext + kExtSize, gsWords / 2u);
        gs_texture_pack::addAlias(gs_hires::contentHash(width, height, drawn.data(), count),
                                  gs_hires::contentHash(width, height, original.data(), count));
        static uint32_t s_lines = 0u;
        if (s_lines++ < 40u)
        {
            char name[33] = {};
            std::memcpy(name, rdram + ((texture + kTextureName) & 0x1FFFFFFu), 32u);
            std::fprintf(stderr, "[manhunt] texture %s (%ux%u, %u KB) is bigger than the texture cache (%u KB): drawn in 16-bit colour\n",
                         name, width, height, gsWords / 256u, cacheWords / 256u);
        }
    }

    void findNamedTexture(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_originalFindNamedTexture(rdram, ctx, runtime);
        const uint32_t texture = argument(ctx, 2);
        if (texture != 0u)
            fitInTextureCache(rdram, texture);
    }

    // RenderWare's DMA flush (0x4328d0) waits at 0x4329a8 for the frame's
    // packet queue to drain (read pointer -0x4250(gp) reaching the write pointer
    // -0x424C(gp)) and for the busy byte -0x4258(gp) to clear, both set by its
    // interrupt handlers, calling the optional wait callback -0x5314(gp) each
    // pass. With no callback the loop only polls, so the scheduler may run the
    // EE clock ahead to the next event instead of spinning (ps2_idle_loops.h).
    constexpr uint32_t kRwFlushWaitLoop = 0x4329a8u;

    uint32_t rdramWord(const uint8_t *rdram, uint32_t address)
    {
        uint32_t value;
        std::memcpy(&value, rdram + (address & 0x1FFFFFCu), sizeof(value));
        return value;
    }

    bool rwFlushStillWaiting(const R5900Context &context, const uint8_t *rdram)
    {
        const uint32_t gp = getRegU32(&context, 28);
        if (rdramWord(rdram, gp - 0x5314u) != 0u)
            return false;
        const bool queued = rdramWord(rdram, gp - 0x4250u) != rdramWord(rdram, gp - 0x424Cu);
        const bool busy = rdram[(gp - 0x4258u) & 0x1FFFFFFu] != 0u;
        return queued || busy;
    }

    // Execution sounds. While the player can execute, the game keeps the
    // current weapon's execution sounds loaded (paused) in MultiStream streams
    // 12 and 13: voice slots 0 and 1 of its sound manager (0x5bcef0: stream id
    // +0x8D8/+0x8DC, 0xA0 = none; active +0x2474/+0x2478; loaded and not
    // started +0x2480/+0x2484). 0x378b60 loads both slots for the weapon and
    // 0x378f80 slot 0 again at the kill (both skip a slot that already holds
    // the right sound). The kill (0x1bea70) calls 0x379250 with its level: it
    // waits a vblank at a time, up to 101 (1.7 s, nothing drawn), until the
    // slot's stream reports "ready" (SOUND_GetStreamInfo info byte 0x12, bit
    // 31 of the IOP's status word), sets the SPU channel volume (0x3b1050) and
    // starts it (command 0x2e, 0x3b00e0); on timeout it stops every stream
    // (0x379430).
    //
    // When a kill ends, the game stops both streams (command 5) and loads the
    // sounds again for the next kill. The stream whose sound just played was
    // stopped right as it ended, and here MultiStream kept that stop pending
    // (status word 0 low bits 0xc, the old play position): the new load on that
    // stream died two vblanks later, not playing and never ready, while the
    // bookkeeping said "loaded". The next kill with the same weapon then waited
    // 1.7 s for it (the delay first fixed by reporting such a stream ready,
    // which started it silent: the player's "often no sound on executions").
    // Found with the player's save state just before a silent execution. Now,
    // before either loader runs, a slot whose sound is loaded but whose stream
    // is dead is marked empty, so the game loads it again (ready in 2 vblanks,
    // well before the kill starts it). PS2X_MANHUNT_EXECSOUND=0 turns this off.
    //
    // As a fallback the old fix stays: a stream not playing and not ready is
    // reported ready to 0x379250 (no 1.7 s freeze; silent if it is dead).
    // PS2X_MANHUNT_STREAMWAIT=0 turns that off. Each kill logs its stream
    // ("[manhunt] execution sound"), a reload and a timeout too.
    constexpr uint32_t kSoundGetStreamInfo = 0x3b02a0u;
    constexpr uint32_t kStreamStopperCallReturn = 0x3792d0u; // after its jal SOUND_GetStreamInfo
    constexpr uint32_t kStreamStates = 0x5e5d40u;            // MultiStream EE side: byte per stream, 0 = not playing
    constexpr uint32_t kStreamReady = 0x5e5dd0u;             // byte per stream, 1 = ready
    constexpr uint32_t kInfoReadyByte = 0x12u;
    constexpr uint32_t kStopAllStreams = 0x379430u;          // 0x379250's timeout path
    constexpr uint32_t kLoadBothExecutionSounds = 0x378b60u; // (manager, weapon)
    constexpr uint32_t kLoadKillSound = 0x378f80u;           // (manager, weapon): slot 0 only
    constexpr uint32_t kSoundManager = 0x5bcef0u;
    constexpr uint32_t kSlotStreamId[2] = {0x8D8u, 0x8DCu};
    constexpr uint32_t kSlotLoaded[2] = {0x2480u, 0x2484u};
    constexpr uint32_t kNoStream = 0xA0u;
    constexpr uint32_t kFirstVoiceStream = 12u;

    PS2Runtime::RecompiledFunction g_originalGetStreamInfo = nullptr;
    PS2Runtime::RecompiledFunction g_originalStopAllStreams = nullptr;
    PS2Runtime::RecompiledFunction g_originalLoadBothExecutionSounds = nullptr;
    PS2Runtime::RecompiledFunction g_originalLoadKillSound = nullptr;
    bool g_streamWaitFix = true;

    // Marks slots [0, slots) empty when their sound is loaded but their stream
    // died, so the loader about to run loads them again (at most once a second
    // a slot, in case a stream keeps failing).
    void forgetDeadExecutionSounds(uint8_t *rdram, int slots)
    {
        static double s_lastForget[2] = {-10.0, -10.0};
        static uint32_t s_lines = 0u;
        const double now = ps2xHostSeconds();
        for (int slot = 0; slot < slots; ++slot)
        {
            const uint32_t id = read32(rdram, kSoundManager + kSlotStreamId[slot]);
            const uint32_t stream = kFirstVoiceStream + static_cast<uint32_t>(slot);
            if (id == kNoStream || read32(rdram, kSoundManager + kSlotLoaded[slot]) == 0u ||
                rdram[kStreamStates + stream] != 0u || rdram[kStreamReady + stream] != 0u || now - s_lastForget[slot] < 1.0)
                continue;
            s_lastForget[slot] = now;
            write32(rdram, kSoundManager + kSlotStreamId[slot], kNoStream);
            if (s_lines++ < 200u)
                std::fprintf(stderr, "[manhunt] execution sound: stream %u died after loading sound 0x%x; loading it again\n",
                             stream, id);
        }
    }

    void loadBothExecutionSounds(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (argument(ctx, 4) == kSoundManager)
            forgetDeadExecutionSounds(rdram, 2);
        g_originalLoadBothExecutionSounds(rdram, ctx, runtime);
    }

    void loadKillSound(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (argument(ctx, 4) == kSoundManager)
            forgetDeadExecutionSounds(rdram, 1);
        g_originalLoadKillSound(rdram, ctx, runtime);
    }

    void getStreamInfo(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t ra = argument(ctx, 31);
        const uint32_t stream = argument(ctx, 4);
        const uint32_t info = argument(ctx, 5);
        g_originalGetStreamInfo(rdram, ctx, runtime);
        if (ra != kStreamStopperCallReturn || stream >= 64u || info == 0u)
            return;
        const uint32_t state = rdram[(kStreamStates + stream) & 0x1FFFFFFu];
        const uint32_t ready = rdram[(info + kInfoReadyByte) & 0x1FFFFFFu];
        // One line per execution start (the first ask), one when a wait ends.
        static double s_lastAsk = -10.0;
        static double s_waitStart = 0.0;
        static uint32_t s_lines = 0u;
        const double now = ps2xHostSeconds();
        const bool first = now - s_lastAsk > 0.5;
        s_lastAsk = now;
        if (first)
            s_waitStart = now;
        const bool force = g_streamWaitFix && state == 0u && ready == 0u;
        if (force)
            rdram[(info + kInfoReadyByte) & 0x1FFFFFFu] = 1u;
        if (s_lines < 200u && (first || ready != 0u || force))
        {
            ++s_lines;
            if (first)
                std::fprintf(stderr, "[manhunt] execution sound: stream %u %s, %s%s\n", stream, state ? "playing" : "not playing",
                             ready ? "ready" : "not ready", force ? ": started at once" : ready ? "" : ": waiting");
            else
                std::fprintf(stderr, "[manhunt] execution sound: stream %u %s after %.2f s\n", stream,
                             force ? "stopped playing, started" : "ready", now - s_waitStart);
        }
    }

    void stopAllStreams(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        constexpr uint32_t kTimeoutCallReturn = 0x379300u; // 0x379250's own call (others: 0x1bf2ec, 0x377af0)
        if (argument(ctx, 31) == kTimeoutCallReturn)
            std::fprintf(stderr, "[manhunt] execution sound: not ready after 1.7 s; the game stops every stream\n");
        g_originalStopAllStreams(rdram, ctx, runtime);
    }

    // The scrapyard cranes (SCRAP2: CJ_CRANEBODY and CJ_CRANEBODY01). Their
    // script UseCrane starts with CutSceneStart (0x2c3cd0), which turns the
    // game's input off (-0x71FC(gp) = 0; while it is 0 the input events of
    // 0x1eb460 are dropped, so neither the sticks nor HasPadButtonBeenPressed
    // see anything) and hides the HUD (0x10b770(0)). It then sets up the crane
    // camera, locks the player's movement (LockPlayerMovement(TRUE), 0x1aa8a0)
    // and hands the pad to the crane (SetPadControlEntityRotation). Input and
    // HUD come back only from the player's own update (0x330390 and 0x330400:
    // input on, 0x10b770(1)), on its normal path, which it leaves once the
    // player is using the crane and is locked. So the crane works only if one
    // more normal pass falls between CutSceneStart and the lock, which depends
    // on the frames the three scripts that start the crane (its OnUseByPlayer,
    // the fuel tank's ACTIVATE, UseCrane) land in relative to the player's use
    // animation. On the PS2 it does; here it mostly did not: input stayed off,
    // the crane could neither turn nor be left (triangle) and the HUD was gone.
    // A locked player with input off can do nothing at all, and the cranes are
    // the game's only users of LockPlayerMovement, so locking now does what
    // that pass would have: input on, HUD on. PS2X_MANHUNT_CRANE=0 turns this off.
    constexpr uint32_t kLockPlayerMovement = 0x1aa8a0u; // (player, lock)
    constexpr uint32_t kInputOn = 0x54dc70u - 0x71FCu;  // -0x71FC(gp): input events accepted
    // What 0x10b770(on) sets: the HUD parts shown (all 1 in normal play).
    constexpr uint32_t kHudShown[] = {0x54dc70u - 0x4958u, 0x54dc70u - 0x6838u, 0x54b534u, 0x54b538u, 0x54b53cu};

    PS2Runtime::RecompiledFunction g_originalLockPlayerMovement = nullptr;

    void lockPlayerMovement(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t lock = argument(ctx, 5);
        g_originalLockPlayerMovement(rdram, ctx, runtime);
        if (lock == 0u || read32(rdram, kInputOn) != 0u)
            return;
        write32(rdram, kInputOn, 1u);
        for (const uint32_t address : kHudShown)
            write32(rdram, address, 1u);
        static uint32_t s_reported = 0u;
        if (s_reported++ < 3u)
            std::fprintf(stderr, "[manhunt] crane: input and HUD were off as the player got in; turned on\n");
    }

    // Widescreen. Manhunt has its own Ratio option (Settings > Video: 4:3 or
    // WIDESCREEN; word 0x5e0664, 1 = widescreen, kept in each save). 0x372d90
    // applies the video settings; for widescreen 0x1c9850 sets two offsets the
    // camera adds to its view window every frame (0x1c88f0: +0.04 across, -0.06
    // down; gp-0x7388, gp-0x7384) and the PS2 sends the same 512x448 picture
    // for a 16:9 TV to stretch. Those offsets do not make 16:9: the view gets
    // 19% wider and less tall for a 33% wider screen, so everything looked 12%
    // too wide and less was seen above and below; the HUD is not adjusted at
    // all. Here the option is on by default: whenever the game applies its
    // video settings (start, options reset, a save loaded) or a level camera
    // runs (a save state from before), the ratio is set to widescreen, unless
    // the player chose in the menu this session (the menu applies on every
    // frame its cursor is on the Ratio row or below). While it is on, the
    // camera's view gets exactly a third wider and keeps its height (more of
    // the scene at the sides, true proportions), the window shows the picture
    // at 16:9 (4:3 while a movie plays) and the GPU redraw gives the HUD its
    // shape back (gs_hires_gl.cpp). PS2X_MANHUNT_WIDESCREEN=0 leaves the option
    // and the camera to the game.
    constexpr uint32_t kOptionRatio = 0x5e0664u;           // 0 = 4:3, 1 = widescreen
    constexpr uint32_t kApplyVideoSettings = 0x372d90u;
    constexpr uint32_t kVideoMenuApplyReturn = 0x36b840u;  // the video settings menu's own call
    constexpr uint32_t kCameraApplyViewWindow = 0x1c88f0u; // (camera): offsets and zoom on its view window
    constexpr uint32_t kCameraViewWindowX = 0x68u;         // RwCamera view window (restored after each frame)
    constexpr uint32_t kWideOffsetX = 0x54dc70u - 0x7388u;
    constexpr uint32_t kWideOffsetY = 0x54dc70u - 0x7384u;

    PS2Runtime::RecompiledFunction g_originalApplyVideoSettings = nullptr;
    PS2Runtime::RecompiledFunction g_originalCameraApplyViewWindow = nullptr;
    int g_playerRatio = -1; // chosen in the video settings menu this session (-1: not yet)

    float readFloat(const uint8_t *rdram, uint32_t address)
    {
        float value = 0.0f;
        std::memcpy(&value, rdram + (address & 0x1FFFFFCu), sizeof(value));
        return value;
    }

    void writeFloat(uint8_t *rdram, uint32_t address, float value)
    {
        std::memcpy(rdram + (address & 0x1FFFFFCu), &value, sizeof(value));
    }

    void applyVideoSettings(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (argument(ctx, 31) == kVideoMenuApplyReturn)
            g_playerRatio = read32(rdram, kOptionRatio) == 1u ? 1 : 0; // the player's own choice
        else
            write32(rdram, kOptionRatio, g_playerRatio == 0 ? 0u : 1u);
        g_originalApplyVideoSettings(rdram, ctx, runtime);
        ps2xSetWidescreen(read32(rdram, kOptionRatio) == 1u);
    }

    void cameraApplyViewWindow(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        // A save state from before keeps its own ratio; until the player picks one in
        // the menu, widescreen (only the apply function and the menu read the word).
        if (g_playerRatio < 0 && read32(rdram, kOptionRatio) != 1u)
            write32(rdram, kOptionRatio, 1u);
        const bool wide = read32(rdram, kOptionRatio) == 1u;
        float across = 0.0f;
        if (wide)
        {
            // A third of the base width (the function resets a base over 1.9 to 0.7).
            float base = readFloat(rdram, argument(ctx, 4) + kCameraViewWindowX);
            if (!(base > 0.0f && base <= 1.9f))
                base = 0.7f;
            across = base / 3.0f;
        }
        writeFloat(rdram, kWideOffsetX, across);
        writeFloat(rdram, kWideOffsetY, 0.0f);
        ps2xSetWidescreen(wide);
        g_originalCameraApplyViewWindow(rdram, ctx, runtime);
    }

    // PS2X_MANHUNT_SCRIPTLOG=seconds: from then on log the first 400 time
    // slices of the level scripts (owner, instructions run, the state it ended
    // in: 1 out of time, 3 sleeping, 4 hogging the processor, 6 finished; the
    // performance counter used of the budget; where it stopped). Each script
    // gets 0.1 ms a frame (29491 cycles of performance counter 0, -0x4D4C(gp),
    // read with MFPC by the yield check 0x1d7160); the counter follows the
    // emulated EE clock, which straight-line code does not advance, so here
    // scripts rarely run out of time where the PS2's would.
    constexpr uint32_t kScriptSlice = 0x1d70c0u;   // runs the script in a0 for one slice (budget a1)
    constexpr uint32_t kScriptOwner = 0x08u;       // its entity (name pointer at +0x54), or 0
    constexpr uint32_t kScriptIp = 0x1Cu;          // byte offset of the next instruction
    constexpr uint32_t kScriptRun = 0x46Cu;        // instructions run in this slice
    constexpr uint32_t kScriptSliceStart = 0x474u; // performance counter at the slice start
    constexpr uint32_t kScriptState = 0x478u;

    PS2Runtime::RecompiledFunction g_originalScriptSlice = nullptr;

    bool scriptLogActive()
    {
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_MANHUNT_SCRIPTLOG");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        static uint32_t s_count = 0u;
        if (s_after < 0.0 || s_count >= 400u || ps2xHostSeconds() < s_after)
            return false;
        ++s_count;
        return true;
    }

    void scriptSlice(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t script = argument(ctx, 4);
        const uint32_t budget = argument(ctx, 5);
        g_originalScriptSlice(rdram, ctx, runtime);
        if (!scriptLogActive())
            return;
        const uint32_t owner = read32(rdram, script + kScriptOwner);
        const uint32_t namePtr = owner ? read32(rdram, owner + 0x54u) : 0u;
        char name[32] = "(level)";
        if (namePtr != 0u && namePtr < PS2_RAM_SIZE - sizeof(name))
        {
            std::memcpy(name, rdram + namePtr, sizeof(name) - 1u);
            name[sizeof(name) - 1u] = '\0';
        }
        const uint32_t used = ctx->cop0_perf - read32(rdram, script + kScriptSliceStart);
        std::fprintf(stderr, "[script] t=%.3f %s 0x%x: %u instructions, state %u, %u cycles of %d, at 0x%x\n",
                     ps2xHostSeconds(), name, script, read32(rdram, script + kScriptRun), read32(rdram, script + kScriptState),
                     used, static_cast<int32_t>(budget), read32(rdram, script + kScriptIp));
    }

    // PS2X_MANHUNT_INTROLOG=seconds: from then on log the character records the
    // camcorder intro's sequencer works on (0x19cb70: manager a0, slot a1; record
    // a0 + 0x9B28 + slot * 0x2C: +0x00 the entity, +0x0C its event codes (16-bit;
    // 0x18 calls the camera step 0x19bf70), +0x24 how many), each time a record
    // changes, with the entity's name (+0x54). For the black world after a late
    // movie skip: compare a good and a bad run.
    constexpr uint32_t kIntroSequencer = 0x19cb70u;
    PS2Runtime::RecompiledFunction g_originalIntroSequencer = nullptr;

    void introSequencer(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_MANHUNT_INTROLOG");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        const uint32_t base = argument(ctx, 4);
        const uint32_t slot = argument(ctx, 5);
        static bool s_first = true;
        if (s_first)
        {
            s_first = false;
            std::fprintf(stderr, "[intro] first call t=%.3f base=0x%x slot=%u (logging from %.1f s)\n",
                         ps2xHostSeconds(), base, slot, s_after);
        }
        if (s_after >= 0.0 && ps2xHostSeconds() >= s_after && slot < 256u)
        {
            static std::unordered_map<uint64_t, std::array<uint32_t, 11>> s_last;
            static uint32_t s_lines = 0u;
            const uint32_t record = base + 0x9B28u + slot * 0x2Cu;
            std::array<uint32_t, 11> words{};
            for (uint32_t i = 0; i < words.size(); ++i)
                words[i] = read32(rdram, record + 4u * i);
            std::array<uint32_t, 11> &last = s_last[(static_cast<uint64_t>(base) << 32) | slot];
            if (words != last && s_lines < 2000u)
            {
                last = words;
                ++s_lines;
                char name[24] = "?";
                const uint32_t entity = words[0];
                const uint32_t namePtr = entity && entity < PS2_RAM_SIZE - 0x60u ? read32(rdram, entity + 0x54u) : 0u;
                if (namePtr != 0u && namePtr < PS2_RAM_SIZE - sizeof(name))
                {
                    std::memcpy(name, rdram + namePtr, sizeof(name) - 1u);
                    name[sizeof(name) - 1u] = '\0';
                }
                std::fprintf(stderr, "[intro] t=%.3f base=0x%x slot=%u %s:", ps2xHostSeconds(), base, slot, name);
                for (uint32_t w : words)
                    std::fprintf(stderr, " %08x", w);
                std::fprintf(stderr, "\n");
            }
        }
        g_originalIntroSequencer(rdram, ctx, runtime);
    }

    // With PS2X_MANHUNT_INTROLOG also: every call that queues an event for a
    // character (0x1a2bf0: manager a0, slot a1, event code a2, value f12; it
    // queues nothing while the manager's word +0x6E24 is 0, for an inactive
    // record (+0x9B2C) or a code from 0x61 up), with the caller.
    constexpr uint32_t kIntroQueueEvent = 0x1a2bf0u;
    // 0x1a7030(code a1, value f12): queue an event for the slot in 0x57431C
    // (the manager 0x5672C0); nothing when that slot is negative.
    constexpr uint32_t kIntroRequest = 0x1a7030u;
    PS2Runtime::RecompiledFunction g_originalIntroRequest = nullptr;

    void introRequest(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_MANHUNT_INTROLOG");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        static uint32_t s_lines = 0u;
        if (s_after >= 0.0 && ps2xHostSeconds() >= s_after && s_lines < 3000u)
        {
            ++s_lines;
            std::fprintf(stderr, "[introreq] t=%.3f code=0x%x value=%g slot=%d from=0x%x\n", ps2xHostSeconds(),
                         argument(ctx, 5) & 0xFFFFu, ctx->f[12], static_cast<int32_t>(read32(rdram, 0x57431Cu)),
                         argument(ctx, 31));
        }
        g_originalIntroRequest(rdram, ctx, runtime);
    }
    PS2Runtime::RecompiledFunction g_originalIntroQueueEvent = nullptr;

    void introQueueEvent(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_MANHUNT_INTROLOG");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        static uint32_t s_lines = 0u;
        if (s_after >= 0.0 && ps2xHostSeconds() >= s_after && s_lines < 3000u)
        {
            ++s_lines;
            const uint32_t base = argument(ctx, 4);
            const uint32_t slot = argument(ctx, 5);
            const uint32_t active = slot < 200u ? read32(rdram, base + 0x9B2Cu + slot * 0x2Cu) : 0u;
            std::fprintf(stderr, "[introq] t=%.3f slot=%u code=0x%x value=%g on=%u active=%u from=0x%x\n",
                         ps2xHostSeconds(), slot, argument(ctx, 6) & 0xFFFFu, ctx->f[12], read32(rdram, base + 0x6E24u),
                         active, argument(ctx, 31));
        }
        g_originalIntroQueueEvent(rdram, ctx, runtime);
    }

    // With PS2X_MANHUNT_INTROLOG also: the game's millisecond timer (0x2517b0:
    // performance counter 0 / 294912 + the base at gp-0x4B40) when the level start
    // reads it, and every restart of the counter (0x346cf0).
    constexpr uint32_t kTimerRead = 0x2517b0u;
    constexpr uint32_t kCounterStart = 0x346cf0u;
    PS2Runtime::RecompiledFunction g_originalTimerRead = nullptr;
    PS2Runtime::RecompiledFunction g_originalCounterStart = nullptr;

    void timerRead(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t from = argument(ctx, 31);
        g_originalTimerRead(rdram, ctx, runtime);
        if (from == 0x23de14u || from == 0x23dedcu)
            std::fprintf(stderr, "[introtimer] t=%.3f from=0x%x counter=0x%08x base=%d ms -> %d ms\n", ps2xHostSeconds(), from,
                         ctx->cop0_perf, static_cast<int32_t>(read32(rdram, 0x54dc70u - 0x4B40u)),
                         static_cast<int32_t>(argument(ctx, 2)));
    }

    void counterStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        static uint32_t s_lines = 0u;
        if (s_lines++ < 400u)
            std::fprintf(stderr, "[introtimer] t=%.3f counter restart from=0x%x (counter was 0x%08x)\n", ps2xHostSeconds(),
                         argument(ctx, 31), ctx->cop0_perf);
        g_originalCounterStart(rdram, ctx, runtime);
    }

    void applyManhunt(PS2Runtime &runtime)
    {
        {
            // The game's millisecond timer divides performance counter 0 as a
            // signed number and restarts it every frame, but not during a movie
            // and the level load behind it. Past 2^31 cycles (7.3 s) the clock
            // went negative and the intro's timed camera events never came: the
            // black world after a movie skip 4-6 s in, and the Mall's start after
            // the zoo. The counter now holds at 0x7FFFFFFF (PS2X_MANHUNT_PERFSAT=0: off).
            const char *sat = std::getenv("PS2X_MANHUNT_PERFSAT");
            if (!(sat && sat[0] == '0'))
            {
                ps2xSetPerfCounterSaturates(true);
                std::fprintf(stderr, "[manhunt] the timer's performance counter holds at 2^31 cycles instead of turning negative\n");
            }
        }
        {
            const char *wide = std::getenv("PS2X_MANHUNT_WIDESCREEN");
            if (!(wide && wide[0] == '0'))
            {
                g_originalApplyVideoSettings = runtime.lookupFunction(kApplyVideoSettings);
                g_originalCameraApplyViewWindow = runtime.lookupFunction(kCameraApplyViewWindow);
                if (g_originalApplyVideoSettings && g_originalCameraApplyViewWindow)
                {
                    runtime.registerFunction(kApplyVideoSettings, &applyVideoSettings);
                    runtime.registerFunction(kCameraApplyViewWindow, &cameraApplyViewWindow);
                    ps2xSetWidescreen(true); // the window opens 16:9 (the logo movie shows 4:3 inside it)
                    std::fprintf(stderr, "[manhunt] widescreen by default (the game's Ratio option): a 16:9 view, the HUD in shape\n");
                }
            }
        }
        {
            const char *crane = std::getenv("PS2X_MANHUNT_CRANE");
            if (!(crane && crane[0] == '0'))
            {
                g_originalLockPlayerMovement = runtime.lookupFunction(kLockPlayerMovement);
                if (g_originalLockPlayerMovement)
                {
                    runtime.registerFunction(kLockPlayerMovement, &lockPlayerMovement);
                    std::fprintf(stderr, "[manhunt] cranes get the controller even when their script locks the player first\n");
                }
            }
            if (std::getenv("PS2X_MANHUNT_SCRIPTLOG"))
            {
                g_originalScriptSlice = runtime.lookupFunction(kScriptSlice);
                if (g_originalScriptSlice)
                    runtime.registerFunction(kScriptSlice, &scriptSlice);
            }
            if (std::getenv("PS2X_MANHUNT_INTROLOG"))
            {
                g_originalIntroSequencer = runtime.lookupFunction(kIntroSequencer);
                if (g_originalIntroSequencer)
                    runtime.registerFunction(kIntroSequencer, &introSequencer);
                std::fprintf(stderr, "[manhunt] intro sequencer log %s\n", g_originalIntroSequencer ? "on" : "unavailable");
                g_originalIntroQueueEvent = runtime.lookupFunction(kIntroQueueEvent);
                if (g_originalIntroQueueEvent)
                    runtime.registerFunction(kIntroQueueEvent, &introQueueEvent);
                g_originalIntroRequest = runtime.lookupFunction(kIntroRequest);
                if (g_originalIntroRequest)
                    runtime.registerFunction(kIntroRequest, &introRequest);
                g_originalTimerRead = runtime.lookupFunction(kTimerRead);
                if (g_originalTimerRead)
                    runtime.registerFunction(kTimerRead, &timerRead);
                g_originalCounterStart = runtime.lookupFunction(kCounterStart);
                if (g_originalCounterStart)
                    runtime.registerFunction(kCounterStart, &counterStart);
            }
        }
        {
            const char *execSound = std::getenv("PS2X_MANHUNT_EXECSOUND");
            if (!(execSound && execSound[0] == '0'))
            {
                g_originalLoadBothExecutionSounds = runtime.lookupFunction(kLoadBothExecutionSounds);
                g_originalLoadKillSound = runtime.lookupFunction(kLoadKillSound);
                if (g_originalLoadBothExecutionSounds && g_originalLoadKillSound)
                {
                    runtime.registerFunction(kLoadBothExecutionSounds, &loadBothExecutionSounds);
                    runtime.registerFunction(kLoadKillSound, &loadKillSound);
                    std::fprintf(stderr, "[manhunt] execution sounds whose stream died are loaded again before the kill\n");
                }
            }
            const char *wait = std::getenv("PS2X_MANHUNT_STREAMWAIT");
            g_streamWaitFix = !(wait && wait[0] == '0');
            g_originalGetStreamInfo = runtime.lookupFunction(kSoundGetStreamInfo);
            g_originalStopAllStreams = runtime.lookupFunction(kStopAllStreams);
            if (g_originalGetStreamInfo && g_originalStopAllStreams)
            {
                runtime.registerFunction(kSoundGetStreamInfo, &getStreamInfo);
                runtime.registerFunction(kStopAllStreams, &stopAllStreams);
                std::fprintf(stderr, "[manhunt] execution sound: %s\n",
                             g_streamWaitFix ? "a stream not playing and not ready starts without the 1.7 s wait"
                                             : "the game waits for its stream (PS2X_MANHUNT_STREAMWAIT=0)");
            }
        }
        {
            const char *idle = std::getenv("PS2X_MANHUNT_IDLE");
            if (!(idle && idle[0] == '0'))
            {
                ps2xRegisterIdleLoop(kRwFlushWaitLoop, &rwFlushStillWaiting);
                std::fprintf(stderr, "[manhunt] RenderWare flush wait at 0x%x skips to the next event\n", kRwFlushWaitLoop);
            }
        }
        {
            const char *bigTextures = std::getenv("PS2X_MANHUNT_BIGTEX");
            if (!(bigTextures && bigTextures[0] == '0'))
            {
                g_originalFindNamedTexture = runtime.lookupFunction(kFindNamedTexture);
                if (g_originalFindNamedTexture)
                {
                    runtime.registerFunction(kFindNamedTexture, &findNamedTexture);
                    std::fprintf(stderr, "[manhunt] textures too big for the texture cache are drawn in 16-bit colour (bonus pictures, five level maps)\n");
                }
            }
        }
        const char *vram = std::getenv("PS2X_MANHUNT_VRAM");
        if (vram && vram[0] == '0')
            return;
        g_originalLock = runtime.lookupFunction(kLockRasterHelper);
        g_originalUnlock = runtime.lookupFunction(kUnlockRasterHelper);
        if (!g_originalLock || !g_originalUnlock)
        {
            std::fprintf(stderr, "[manhunt] texture cache lock helpers not found; GS memory fix not applied\n");
            return;
        }
        g_entry = ps2PrivateMalloc(16u, 16u);
        if (g_entry == 0u)
            return;
        std::memset(runtime.memory().getRDRAM() + g_entry, 0, 16u);
        runtime.registerFunction(kLockRasterHelper, &lockRaster);
        runtime.registerFunction(kUnlockRasterHelper, &unlockRaster);
        std::fprintf(stderr, "[manhunt] GS memory fix applied (effects target outside the texture cache)\n");
    }
}

PS2_REGISTER_GAME_OVERRIDE("Manhunt (NTSC-U)", "SLUS_208.27", 0u, 0u, &applyManhunt)

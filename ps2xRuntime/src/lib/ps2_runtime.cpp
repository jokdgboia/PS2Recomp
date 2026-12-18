#include "runtime/ps2_private_arena.h"
#include <cstdlib>
#include <map>
#include <cstdio>
#include "ps2_runtime.h"
#include "ps2_log.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_framelog.h"
#include "runtime/gs/gs_hires.h"
#include "ps2_debug_panel.h"
#include "runtime/gs/gs_texture_pack.h"
#include "ThreadNaming.h"
#include "Kernel/Stubs/Audio.h"
#include "Kernel/Stubs/GS.h"
#include "Kernel/Stubs/MPEG.h"
#include "ps2_host_backend.h"
#include "rlgl.h" // after raylib.h (shares its Matrix type)
#include "ps2_iop_host.h"
#include "ps2x/iop/iop_subsystem.h"

#include <iostream>
#include <iomanip>
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif
#include <stdexcept>
#include <fstream>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <chrono>
#include <atomic>
#include <thread>
#include <condition_variable>
#include <deque>
#include <unordered_map>
#include <sstream>

#if defined(PS2X_PGO_GENERATE)
extern "C" int __llvm_profile_write_file(void);
#endif

namespace ps2_stubs
{
    void resetSifState();
}

#define ELF_MAGIC 0x464C457F // "\x7FELF" in little endian
#define ET_EXEC 2            // Executable file
#define EM_MIPS 8            // MIPS architecture
#define PT_LOAD 1            // Loadable segment

static constexpr int FB_WIDTH = 640;
static constexpr int FB_HEIGHT = 512;
static constexpr int DEFAULT_DISPLAY_HEIGHT = 448;
static constexpr uint32_t DEFAULT_FB_SIZE = FB_WIDTH * FB_HEIGHT * 4;
static constexpr uint32_t DEFAULT_FB_ADDR = (PS2_RAM_SIZE - DEFAULT_FB_SIZE - 0x10000u);
#if defined(PLATFORM_VITA)
static constexpr int HOST_WINDOW_WIDTH = 960;
static constexpr int HOST_WINDOW_HEIGHT = 544;
#else
// A TV shows the PS2's picture at 4:3 whatever the framebuffer width (512 or
// 640 pixels), so the desktop window starts at 4:3 too (1.5x of 640x480).
static constexpr int HOST_WINDOW_WIDTH = 960;
static constexpr int HOST_WINDOW_HEIGHT = 720;
#endif
struct ElfHeader
{
    uint32_t magic;
    uint8_t elf_class;
    uint8_t endianness;
    uint8_t version;
    uint8_t os_abi;
    uint8_t abi_version;
    uint8_t padding[7];
    uint16_t type;
    uint16_t machine;
    uint32_t version2;
    uint32_t entry;
    uint32_t phoff;
    uint32_t shoff;
    uint32_t flags;
    uint16_t ehsize;
    uint16_t phentsize;
    uint16_t phnum;
    uint16_t shentsize;
    uint16_t shnum;
    uint16_t shstrndx;
};

struct ProgramHeader
{
    uint32_t type;
    uint32_t offset;
    uint32_t vaddr;
    uint32_t paddr;
    uint32_t filesz;
    uint32_t memsz;
    uint32_t flags;
    uint32_t align;
};

namespace
{
    constexpr uint32_t kGuestHeapDefaultBase = 0x00100000u;
    constexpr uint32_t kGuestHeapDefaultAlignment = 16u;
    constexpr uint32_t kGuestHeapSafetyPad = 0x1000u;
    // The game's heap may run up to its main stack at the top of RAM (Manhunt
    // asks for nearly all of it in one block). The runtime's own guest-side
    // data lives below the game's program instead, in 0x80000-0x100000, which
    // games leave alone (their ELFs load at 0x100000): RPC/TLS pools
    // (Syscalls/Helpers/State.h), a small private arena, and callback stacks.
    constexpr uint32_t kGuestHeapHardLimit = PS2_RAM_SIZE;
    constexpr uint32_t kRuntimePrivateArenaBase = 0x000B1000u;
    constexpr uint32_t kRuntimePrivateArenaEnd = 0x000C0000u;
    constexpr uint32_t kAsyncCallbackStackFloor = 0x000C0000u;
    constexpr uint32_t kAsyncCallbackStackTop = 0x00100000u;

    constexpr uint32_t COP0_CAUSE_EXCCODE_MASK = 0x0000007Cu;
    constexpr uint32_t COP0_CAUSE_BD = 0x80000000u;
    constexpr uint32_t COP0_STATUS_EXL = 0x00000002u;
    constexpr uint32_t COP0_STATUS_BEV = 0x00400000u;
    constexpr uint32_t EXCEPTION_VECTOR_GENERAL = 0x80000080u;
    constexpr uint32_t EXCEPTION_VECTOR_TLB_REFILL = 0x80000000u;
    constexpr uint32_t EXCEPTION_VECTOR_BOOT = 0xBFC00200u;

    struct DispatchHistory
    {
        std::array<uint32_t, 64> pcs{};
        uint32_t next = 0u;
        bool wrapped = false;
    };

    thread_local DispatchHistory g_dispatchHistory;

    bool computeFileCrc32(const std::string &path, uint32_t &crcOut)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
        {
            return false;
        }

        static const std::array<uint32_t, 256> table = []
        {
            std::array<uint32_t, 256> values{};
            for (uint32_t i = 0; i < values.size(); ++i)
            {
                uint32_t value = i;
                for (uint32_t bit = 0; bit < 8; ++bit)
                {
                    value = (value & 1u) ? (0xEDB88320u ^ (value >> 1u)) : (value >> 1u);
                }
                values[i] = value;
            }
            return values;
        }();

        uint32_t crc = 0xFFFFFFFFu;
        std::array<uint8_t, 16 * 1024> buffer{};
        while (file.good())
        {
            file.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize count = file.gcount();
            for (std::streamsize i = 0; i < count; ++i)
            {
                crc = table[(crc ^ buffer[static_cast<size_t>(i)]) & 0xFFu] ^ (crc >> 8u);
            }
        }
        if (file.bad())
        {
            return false;
        }
        crcOut = ~crc;
        return true;
    }

    void pushDispatchPc(uint32_t pc)
    {
        DispatchHistory &h = g_dispatchHistory;
        h.pcs[h.next] = pc;
        h.next = (h.next + 1u) % static_cast<uint32_t>(h.pcs.size());
        if (h.next == 0u)
        {
            h.wrapped = true;
        }
    }

    std::string formatDispatchHistory()
    {
        const DispatchHistory &h = g_dispatchHistory;
        const uint32_t count = h.wrapped ? static_cast<uint32_t>(h.pcs.size()) : h.next;
        if (count == 0u)
        {
            return "(empty)";
        }

        std::ostringstream oss;
        bool first = true;
        for (uint32_t i = 0u; i < count; ++i)
        {
            const uint32_t idx = (h.next + h.pcs.size() - count + i) % static_cast<uint32_t>(h.pcs.size());
            if (!first)
            {
                oss << " -> ";
            }
            first = false;
            oss << "0x" << std::hex << h.pcs[idx];
        }
        return oss.str();
    }

    uint32_t selectExceptionVector(const R5900Context *ctx, bool tlbRefill)
    {
        if (ctx->cop0_status & COP0_STATUS_BEV)
        {
            return EXCEPTION_VECTOR_BOOT;
        }
        return tlbRefill ? EXCEPTION_VECTOR_TLB_REFILL : EXCEPTION_VECTOR_GENERAL;
    }

    void seedVu0IdleSuccess(R5900Context *ctx)
    {
        if (!ctx)
        {
            return;
        }

        ctx->vu0_clip_flags = 0;
        ctx->vu0_clip_flags2 = 0;
        ctx->vu0_mac_flags = 0;
        ctx->vu0_status = 0;
        ctx->vu0_q = 1.0f;
        ctx->vu0_r = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));
        ctx->vu0_vpu_stat = 0;
        ctx->vu0_vpu_stat2 = 0;
    }

    void copyVu0ContextToState(const R5900Context *ctx, VU1State &state)
    {
        std::memset(&state, 0, sizeof(state));

        for (uint32_t i = 0; i < 32u; ++i)
        {
            _mm_storeu_ps(state.vf[i], ctx->vu0_vf[i]);
        }
        for (uint32_t i = 0; i < 16u; ++i)
        {
            state.vi[i] = static_cast<int16_t>(ctx->vi[i]);
        }

        _mm_storeu_ps(state.acc, ctx->vu0_acc);
        state.q = ctx->vu0_q;
        state.p = ctx->vu0_p;
        state.i = ctx->vu0_i;
        alignas(16) uint32_t rWords[4]{};
        _mm_storeu_si128(reinterpret_cast<__m128i *>(rWords), _mm_castps_si128(ctx->vu0_r));
        state.r = 0x3F800000u | (rWords[0] & 0x007FFFFFu);
        state.pc = ctx->vu0_pc;
        state.mac = ctx->vu0_mac_flags;
        state.clip = ctx->vu0_clip_flags;
        state.status = ctx->vu0_status;
        state.itop = ctx->vu0_itop;
        state.dBitEnabled = (ctx->vu0_fbrst & (1u << 2)) != 0u;
        state.tBitEnabled = (ctx->vu0_fbrst & (1u << 3)) != 0u;

        state.vf[0][0] = 0.0f;
        state.vf[0][1] = 0.0f;
        state.vf[0][2] = 0.0f;
        state.vf[0][3] = 1.0f;
        state.vi[0] = 0;
    }

    void copyVu0StateToContext(const VU1State &state, R5900Context *ctx)
    {
        for (uint32_t i = 0; i < 32u; ++i)
        {
            ctx->vu0_vf[i] = _mm_loadu_ps(state.vf[i]);
        }
        for (uint32_t i = 0; i < 16u; ++i)
        {
            ctx->vi[i] = static_cast<uint16_t>(state.vi[i]);
        }

        ctx->vu0_acc = _mm_loadu_ps(state.acc);
        ctx->vu0_q = state.q;
        ctx->vu0_p = state.p;
        ctx->vu0_i = state.i;
        ctx->vu0_r = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(state.r)));
        ctx->vu0_mac_flags = state.mac;
        ctx->vu0_clip_flags = state.clip;
        ctx->vu0_clip_flags2 = state.clip;
        ctx->vu0_status = static_cast<uint16_t>(state.status);
        ctx->vu0_itop = state.itop;
        ctx->vu0_pc = state.pc;
        ctx->vu0_tpc = state.pc;
        ctx->vu0_vpu_stat = (ctx->vu0_vpu_stat & 0xFF00u) | (state.stoppedByD ? (1u << 1) : 0u) | (state.stoppedByT ? (1u << 2) : 0u);
        ctx->vu0_vpu_stat2 = 0;

        ctx->vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
        ctx->vi[0] = 0;
    }

    void raiseCop0Exception(R5900Context *ctx, uint32_t exceptionCode, bool tlbRefill = false)
    {
        if (ctx->in_delay_slot)
        {
            ctx->cop0_epc = ctx->branch_pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~COP0_CAUSE_EXCCODE_MASK) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK) |
                              COP0_CAUSE_BD;
        }
        else
        {
            ctx->cop0_epc = ctx->pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~(COP0_CAUSE_EXCCODE_MASK | COP0_CAUSE_BD)) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK);
        }

        ctx->cop0_status |= COP0_STATUS_EXL;
        ctx->pc = selectExceptionVector(ctx, tlbRefill);
        ctx->in_delay_slot = false;
    }

    std::filesystem::path normalizeAbsolutePath(const std::filesystem::path &path)
    {
        if (path.empty())
        {
            return {};
        }

#if defined(PLATFORM_VITA)
        const std::string generic = path.generic_string();
        const std::size_t colon = generic.find(':');
        if (colon != std::string::npos && colon != 0u)
        {
            const std::size_t slash = generic.find_first_of("/\\");
            if (slash == std::string::npos || colon < slash)
            {
                return path.lexically_normal();
            }
        }
#endif

        std::error_code ec;
        const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
        if (ec)
        {
            return path.lexically_normal();
        }
        return absolute.lexically_normal();
    }

    PS2Runtime::IoPaths &runtimeIoPaths()
    {
        static PS2Runtime::IoPaths paths = []()
        {
            PS2Runtime::IoPaths defaults;
            std::error_code ec;
            const std::filesystem::path cwd = std::filesystem::current_path(ec);
            defaults.elfDirectory = ec ? std::filesystem::path(".") : cwd.lexically_normal();
            defaults.hostRoot = defaults.elfDirectory;
            defaults.cdRoot = defaults.elfDirectory;
            defaults.mcRoot = defaults.elfDirectory / "mc0";
            return defaults;
        }();

        return paths;
    }

    std::string readGuestPrintableString(const uint8_t *rdram, uint32_t addr, size_t maxLen)
    {
        std::string out;
        if (!rdram || maxLen == 0)
        {
            return out;
        }

        out.reserve(std::min<size_t>(maxLen, 64));
        for (size_t i = 0; i < maxLen; ++i)
        {
            const char ch = static_cast<char>(rdram[(addr + static_cast<uint32_t>(i)) & PS2_RAM_MASK]);
            if (ch == '\0')
            {
                break;
            }
            if (ch >= 0x20 && ch < 0x7F)
            {
                out.push_back(ch);
            }
            else
            {
                out.push_back('.');
            }
        }
        return out;
    }
}


// Host output for the emulated SPU2 (48 kHz stereo).
//
// The audio device's own thread pulls the sound (raylib stream callback), so
// a slow window frame can no longer starve it. Between the SPU2 and the
// device sits an elastic buffer: it aims to keep kTarget frames (50 ms)
// queued and plays slightly slower (down to 95%) or faster when the queue
// drifts, so the game running a little behind real time stretches the sound
// instead of leaving holes in it. Before, every missing sample became
// silence inside each 21 ms block, which crackled through every slowdown.
// When the queue does run dry, the sound fades out, waits until kTarget is
// queued again and fades back in: one clean gap instead of many tiny ones.
namespace
{
    struct HostAudio
    {
        static constexpr size_t kRingFrames = 16384u;  // 0.34 s
        static constexpr double kTarget = 2400.0;      // 50 ms queued
        static constexpr double kMaxQueued = 9600.0;   // drop the oldest past 200 ms
        static constexpr double kMaxStretch = 0.05;    // play 95%..105% of normal speed
        static constexpr float kFadeStep = 1.0f / 240.0f; // 5 ms fades

        std::atomic<ps2x::iop::IopSubsystem *> iop{nullptr};
        std::vector<float> ring = std::vector<float>(kRingFrames * 2u, 0.0f);
        size_t head = 0u;      // index of the oldest queued frame
        size_t count = 0u;     // frames queued
        double frac = 0.0;     // position between ring[head] and the next frame
        double ratio = 1.0;    // input frames used per output frame
        bool buffering = true;
        float gain = 0.0f;
        float lastLeft = 0.0f, lastRight = 0.0f;

        // Counted on the audio thread, read and reset by the [perf] line.
        std::atomic<uint64_t> outFrames{0}, silentFrames{0}, underruns{0}, dropped{0};
        std::atomic<uint64_t> queueSum{0}, queueCalls{0};
        std::atomic<uint32_t> queueMin{UINT32_MAX};
        std::atomic<int32_t> ratioMinPpm{INT32_MAX}, ratioMaxPpm{INT32_MIN};
        // What the player hears: the loudest output sample, and the longest
        // stretch below -50 dB (the game's own sound gone quiet, as opposed to
        // the queue running dry, which `silent` counts).
        static constexpr uint32_t kQuietBelow = 104u; // -50 dB of full scale
        std::atomic<uint32_t> peak{0u}, longestQuiet{0u};
        uint32_t quietRun = 0u; // frames, audio thread only

        float frameAt(size_t offset, int channel) const
        {
            return ring[((head + offset) % kRingFrames) * 2u + static_cast<size_t>(channel)];
        }

        void pull()
        {
            ps2x::iop::IopSubsystem *source = iop.load(std::memory_order_acquire);
            if (!source)
                return;
            static thread_local std::vector<int16_t> s_take(4096u * 2u);
            for (;;)
            {
                const size_t room = kRingFrames - count;
                if (room == 0u)
                    break;
                const size_t want = std::min<size_t>(room, 4096u);
                const size_t got = source->takeAudioSamples(s_take.data(), want);
                for (size_t i = 0; i < got; ++i)
                {
                    const size_t slot = ((head + count + i) % kRingFrames) * 2u;
                    ring[slot] = static_cast<float>(s_take[i * 2u]) * (1.0f / 32768.0f);
                    ring[slot + 1u] = static_cast<float>(s_take[i * 2u + 1u]) * (1.0f / 32768.0f);
                }
                count += got;
                if (got < want)
                    break;
            }
            if (static_cast<double>(count) > kMaxQueued)
            {
                const size_t drop = count - static_cast<size_t>(kTarget);
                head = (head + drop) % kRingFrames;
                count -= drop;
                dropped.fetch_add(drop, std::memory_order_relaxed);
            }
        }

        void render(int16_t *out, unsigned int frames)
        {
            pull();
            const double queued = static_cast<double>(count) - frac;
            queueSum.fetch_add(static_cast<uint64_t>(std::max(0.0, queued)), std::memory_order_relaxed);
            queueCalls.fetch_add(1u, std::memory_order_relaxed);
            const uint32_t queuedFrames = static_cast<uint32_t>(std::max(0.0, queued));
            uint32_t seenMin = queueMin.load(std::memory_order_relaxed);
            while (queuedFrames < seenMin && !queueMin.compare_exchange_weak(seenMin, queuedFrames, std::memory_order_relaxed)) {}

            if (buffering && queued >= kTarget)
            {
                buffering = false; // fade back in from silence
                gain = 0.0f;
            }
            // Steer the speed towards kTarget queued: 10% of the error, at most 5%,
            // smoothed over about 100 ms so it never wobbles audibly.
            const double wanted = 1.0 + std::clamp((queued - kTarget) / kTarget * 0.1, -kMaxStretch, kMaxStretch);
            ratio += (wanted - ratio) * std::min(1.0, static_cast<double>(frames) / 4800.0);
            const int32_t ppm = static_cast<int32_t>(std::lround((ratio - 1.0) * 1e6));
            int32_t seen = ratioMinPpm.load(std::memory_order_relaxed);
            while (ppm < seen && !ratioMinPpm.compare_exchange_weak(seen, ppm, std::memory_order_relaxed)) {}
            seen = ratioMaxPpm.load(std::memory_order_relaxed);
            while (ppm > seen && !ratioMaxPpm.compare_exchange_weak(seen, ppm, std::memory_order_relaxed)) {}

            uint64_t silent = 0u;
            uint32_t loudest = 0u, longestRun = 0u;
            for (unsigned int i = 0; i < frames; ++i)
            {
                float left = 0.0f, right = 0.0f;
                if (!buffering)
                {
                    if (count >= 2u)
                    {
                        const float f = static_cast<float>(frac);
                        left = frameAt(0, 0) + (frameAt(1, 0) - frameAt(0, 0)) * f;
                        right = frameAt(0, 1) + (frameAt(1, 1) - frameAt(0, 1)) * f;
                        lastLeft = left;
                        lastRight = right;
                        frac += ratio;
                        const size_t whole = static_cast<size_t>(frac);
                        frac -= static_cast<double>(whole);
                        const size_t used = std::min(whole, count);
                        head = (head + used) % kRingFrames;
                        count -= used;
                        gain = std::min(1.0f, gain + kFadeStep);
                    }
                    else
                    {
                        // Ran dry: fade the last sample out, then wait for kTarget again.
                        buffering = true;
                        underruns.fetch_add(1u, std::memory_order_relaxed);
                        left = lastLeft;
                        right = lastRight;
                    }
                }
                if (buffering)
                {
                    gain = std::max(0.0f, gain - kFadeStep);
                    left = lastLeft;
                    right = lastRight;
                    if (gain == 0.0f)
                        ++silent;
                }
                out[i * 2u] = static_cast<int16_t>(std::clamp(left * gain, -1.0f, 1.0f) * 32767.0f);
                out[i * 2u + 1u] = static_cast<int16_t>(std::clamp(right * gain, -1.0f, 1.0f) * 32767.0f);
                const uint32_t amp = static_cast<uint32_t>(std::max(std::abs(static_cast<int32_t>(out[i * 2u])),
                                                                    std::abs(static_cast<int32_t>(out[i * 2u + 1u]))));
                loudest = std::max(loudest, amp);
                quietRun = amp < kQuietBelow ? quietRun + 1u : 0u;
                longestRun = std::max(longestRun, quietRun);
            }
            outFrames.fetch_add(frames, std::memory_order_relaxed);
            silentFrames.fetch_add(silent, std::memory_order_relaxed);
            uint32_t seenPeak = peak.load(std::memory_order_relaxed);
            while (loudest > seenPeak && !peak.compare_exchange_weak(seenPeak, loudest, std::memory_order_relaxed)) {}
            uint32_t seenQuiet = longestQuiet.load(std::memory_order_relaxed);
            while (longestRun > seenQuiet && !longestQuiet.compare_exchange_weak(seenQuiet, longestRun, std::memory_order_relaxed)) {}
        }
    };

    HostAudio &hostAudio()
    {
        static HostAudio s_audio;
        return s_audio;
    }

    void hostAudioCallback(void *bufferData, unsigned int frames)
    {
        hostAudio().render(static_cast<int16_t *>(bufferData), frames);
    }
}

static AudioStream s_spu2Stream{};
static bool s_spu2StreamReady = false;

static void openSpu2Stream()
{
#if !defined(PLATFORM_VITA)
    if (!IsAudioDeviceReady() || s_spu2StreamReady)
        return;
    s_spu2Stream = LoadAudioStream(48000, 16, 2);
    s_spu2StreamReady = IsAudioStreamValid(s_spu2Stream);
    if (s_spu2StreamReady)
    {
        SetAudioStreamCallback(s_spu2Stream, hostAudioCallback);
        PlayAudioStream(s_spu2Stream);
    }
#endif
}

static void closeSpu2Stream()
{
#if !defined(PLATFORM_VITA)
    if (!s_spu2StreamReady)
        return;
    StopAudioStream(s_spu2Stream);
    UnloadAudioStream(s_spu2Stream);
    hostAudio().iop.store(nullptr, std::memory_order_release);
    s_spu2StreamReady = false;
#endif
}

// The IOP whose sound processor plays sceSdBlockTrans PCM (movie sound),
// for the EE's sceSdRemote stand-in (Kernel/Stubs/Audio.cpp).
static std::atomic<ps2x::iop::IopSubsystem *> s_soundIop{nullptr};

// The I/O processor, for save states (ps2_savestate.cpp).
ps2x::iop::IopSubsystem *ps2xIopSubsystem()
{
    return s_soundIop.load(std::memory_order_acquire);
}

bool ps2xSoundPcmStart(uint32_t core, uint32_t iopAddress, uint32_t size, uint32_t startOffset, bool loop)
{
    ps2x::iop::IopSubsystem *iop = s_soundIop.load(std::memory_order_acquire);
    if (!iop)
        return false;
    iop->startPcmInput(static_cast<int>(core), iopAddress, size, startOffset, loop);
    return true;
}

bool ps2xSoundPcmStatus(uint32_t core, uint32_t &status)
{
    ps2x::iop::IopSubsystem *iop = s_soundIop.load(std::memory_order_acquire);
    if (!iop)
        return false;
    status = iop->pcmInputStatus(static_cast<int>(core));
    return true;
}

bool ps2xSoundPcmStop(uint32_t core, uint32_t &status)
{
    ps2x::iop::IopSubsystem *iop = s_soundIop.load(std::memory_order_acquire);
    if (!iop)
        return false;
    status = iop->stopPcmInput(static_cast<int>(core));
    return true;
}

// Called every window frame; the audio thread does the rest.
static void pumpSpu2Stream(ps2x::iop::IopSubsystem &iop)
{
    hostAudio().iop.store(&iop, std::memory_order_release);
}

double ps2xHostSeconds(); // ps2_pad.cpp: seconds since the runner started
extern std::atomic<uint64_t> g_gsPresentFlushes, g_gsPresentClean; // gs_cpu_backend.cpp
extern std::atomic<uint64_t> g_gsAa1Primitives;                   // gs_cpu_backend.cpp
extern std::atomic<uint64_t> g_eeVblankWaitNs, g_eeIdleWaitNs;     // EeScheduler.cpp
extern std::atomic<uint64_t> g_gameFlipsTotal;                     // EeScheduler.cpp
extern std::atomic<bool> g_freezeReportRequested;                  // EeScheduler.cpp
extern std::atomic<uint64_t> g_eeLoopCheckpoints;                  // EeScheduler.cpp
extern std::atomic<uint64_t> g_eeCallCheckpoints;                  // EeScheduler.cpp
bool ps2xMpegPlaying();                                             // Kernel/Stubs/MPEG.cpp
bool ps2xHotkeyPressed(const char *name);                           // ps2_pad.cpp (controls.txt)

// Widescreen: a game override says the game now draws a 16:9 view into its
// (4:3-sized) frame buffer; the window shows it at 16:9 and the GPU redraw
// gives flat HUD draws back their shape (gs_hires_gl.cpp).
static std::atomic<bool> g_ps2xWidescreen{false};
void ps2xSetWidescreen(bool on)
{
    g_ps2xWidescreen.store(on, std::memory_order_relaxed);
}
bool ps2xWidescreen()
{
    return g_ps2xWidescreen.load(std::memory_order_relaxed);
}
// The picture is shown at 16:9 now (not while a movie plays: movies and what
// the game draws over them, subtitles included, are 4:3).
bool ps2xWidescreenShown()
{
    return ps2xWidescreen() && !ps2xMpegPlaying();
}
// Lines of the frame buffer the window shows (448 for Manhunt; the GPU redraw
// tells a full-height layer drawn in strips from the HUD with it).
static std::atomic<uint32_t> g_ps2xShownHeight{448u};
uint32_t ps2xShownHeight()
{
    return g_ps2xShownHeight.load(std::memory_order_relaxed);
}
extern "C" int glfwJoystickPresent(int jid);                         // GLFW, inside raylib
extern "C" int glfwJoystickIsGamepad(int jid);
extern "C" const char *glfwGetJoystickName(int jid);
extern "C" const char *glfwGetJoystickGUID(int jid);
bool ps2xFullscreenAtStart();                                       // ps2_pad.cpp
bool ps2xHideMouseSetting();                                        // ps2_pad.cpp: controls.txt "hide_mouse"
void ps2xRumbleUpdate(bool active);                                 // ps2_rumble_mac.mm: controller vibration
void ps2xRumbleShutdown();
extern std::atomic<uint64_t> g_padLastReadVsync;                    // Stubs/Pad.cpp
std::atomic<bool> g_callProfileRequest{false};
extern std::atomic<bool> g_loopProfileOn; // EeScheduler.cpp: sample loop heads while the call profile runs
void ps2xPrintLoopProfile();

// Frame timeline (runtime/ps2_framelog.h).
extern const bool g_frameLogOn = std::getenv("PS2X_FRAMELOG") != nullptr;
namespace
{
    struct FrameLogEvent
    {
        int64_t us;
        int64_t a, b, c;
        char kind;
    };
    struct FrameLogWindow
    {
        double start = 0.0, end = 0.0;
        std::vector<FrameLogEvent> events;
        std::atomic<size_t> count{0u};
        std::atomic<bool> written{false};
        FrameLogWindow()
        {
            if (const char *text = std::getenv("PS2X_FRAMELOG"))
            {
                start = std::strtod(text, nullptr);
                const char *colon = std::strchr(text, ':');
                end = start + (colon ? std::strtod(colon + 1, nullptr) : 5.0);
                events.resize(1u << 20);
            }
        }
    };
    FrameLogWindow &frameLogWindow()
    {
        static FrameLogWindow s_window;
        return s_window;
    }
}

void ps2xFrameLog(char kind, int64_t a, int64_t b, int64_t c)
{
    if (!g_frameLogOn)
        return;
    FrameLogWindow &window = frameLogWindow();
    const double now = ps2xHostSeconds();
    if (now < window.start || now >= window.end)
        return;
    const size_t index = window.count.fetch_add(1u, std::memory_order_relaxed);
    if (index < window.events.size())
        window.events[index] = FrameLogEvent{static_cast<int64_t>(now * 1e6), a, b, c, kind};
}

void ps2xFrameLogFlushIfDone()
{
    if (!g_frameLogOn)
        return;
    FrameLogWindow &window = frameLogWindow();
    if (ps2xHostSeconds() < window.end + 0.5 || window.written.exchange(true))
        return;
    const size_t count = std::min(window.count.load(), window.events.size());
    std::vector<FrameLogEvent> events(window.events.begin(), window.events.begin() + static_cast<std::ptrdiff_t>(count));
    std::stable_sort(events.begin(), events.end(), [](const FrameLogEvent &x, const FrameLogEvent &y)
                     { return x.us < y.us; });
    if (FILE *file = std::fopen("framelog.txt", "w"))
    {
        for (const FrameLogEvent &event : events)
            std::fprintf(file, "%lld %c %lld %lld %lld\n", static_cast<long long>(event.us), event.kind,
                         static_cast<long long>(event.a), static_cast<long long>(event.b), static_cast<long long>(event.c));
        std::fclose(file);
    }
    std::cerr << "[framelog] " << count << " events written to framelog.txt" << std::endl;
}

// Diagnostic: the last 400 guest transfers (calls, jumps, scheduler
// dispatches) of every thread, kept while PS2X_XFER_TRIGGER=pc is set and
// printed the first time a transfer arrives at that pc with ra == pc (a
// function about to return into its own start), or when a watchdog asks
// (g_transferTraceRequest).
std::atomic<bool> g_transferTraceRequest{false};
std::atomic<bool> g_transferTraceActive{false};
extern const bool g_transferTraceOn = std::getenv("PS2X_XFER_TRIGGER") != nullptr;
void ps2xTransferTrace(const char *kind, uint32_t source, uint32_t target, const R5900Context *ctx)
{
    static const uint32_t s_trigger = []() -> uint32_t
    {
        const char *text = std::getenv("PS2X_XFER_TRIGGER");
        return text ? static_cast<uint32_t>(std::strtoul(text, nullptr, 16)) : 0u;
    }();
    if (s_trigger == 0u)
        return;
    struct Entry
    {
        const char *kind;
        uint32_t source, target, sp, ra, a0, v0;
    };
    static std::array<Entry, 400> s_ring{};
    static size_t s_next = 0u;
    static uint32_t s_dumps = 0u;
    const uint32_t ra = ctx ? getRegU32(ctx, 31) : 0u;
    s_ring[s_next % s_ring.size()] = {kind, source, target, ctx ? getRegU32(ctx, 29) : 0u, ra,
                                      ctx ? getRegU32(ctx, 4) : 0u, ctx ? getRegU32(ctx, 2) : 0u};
    ++s_next;
    const bool hit = target == s_trigger && ra == s_trigger;
    const bool asked = g_transferTraceRequest.load(std::memory_order_relaxed) && g_transferTraceRequest.exchange(false);
    if ((hit || asked) && s_dumps < 2u)
    {
        ++s_dumps;
        std::fprintf(stderr, "[xfer] %s: the last %zu transfers, oldest first\n", hit ? "trigger" : "asked",
                     std::min(s_next, s_ring.size()));
        for (size_t i = s_next > s_ring.size() ? s_next - s_ring.size() : 0u; i < s_next; ++i)
        {
            const Entry &e = s_ring[i % s_ring.size()];
            std::fprintf(stderr, "[xfer] %s 0x%x -> 0x%x sp=0x%x ra=0x%x a0=0x%x v0=0x%x\n", e.kind, e.source, e.target,
                         e.sp, e.ra, e.a0, e.v0);
        }
    }
}
extern std::atomic<int> g_padLastReadThread;                        // Stubs/Pad.cpp
extern std::atomic<int> g_saveStateRequest;                        // ps2_savestate.cpp: 1 save, 2 load
extern std::atomic<uint32_t> g_saveStateLoads;                     // ps2_savestate.cpp: states loaded so far
bool ps2xSaveStateNotice(std::string &text);                       // ps2_savestate.cpp
void ps2xNextSaveStateSlot();                                     // ps2_savestate.cpp (F6)
extern std::atomic<uint64_t> g_vif1Ns;                             // ps2_vif1_interpreter.cpp
extern std::atomic<uint64_t> g_dmaWorkerWaitNs;                    // ps2_memory.cpp
namespace ps2x::iop::detail
{
    extern std::atomic<uint64_t> g_spu2DroppedFrames; // ps2xIOP iop_spu2.cpp: sound made ahead of the host, dropped
}
// Game-thread time waiting for the GS worker to take its packets.
std::atomic<uint64_t> g_gsSyncWaitNs{0};

// PS2X_SHOT_WINDOW=1: with PS2X_SHOT_VSYNC, also save the window as shown
// (after smoothing and scaling) as window_<vsync>.png.
static std::string g_windowShotPending;
static std::atomic<uint32_t> g_windowShotsEncoding{0}; // window shots whose PNG is still being written

// Smoothing when the 512x448 (or so) frame is scaled up to the window. A PS2 on
// a TV looks soft (Manhunt never uses the GS's own edge antialiasing, AA1);
// scaled to a large monitor the raw frame shows every stair-step.
// Modes: 0 sharp (bilinear scaling only), 1 soft (a small blur while scaling,
// like a TV: the default), 2 smooth (FXAA at the game's own resolution, then
// the soft blur: smoothest edges). FXAA alone broke up subtitle letters over the
// camcorder scanlines, so it always comes with the blur. G cycles the modes and
// shows the name for two seconds; PS2X_SMOOTH=0/1/2 picks the first.
namespace
{
    const char *const kFxaaFragment = R"(#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform vec2 texelSize;
out vec4 finalColor;
// FXAA (Lottes' original console/PC algorithm, compact form).
void main()
{
    const vec3 lumaWeights = vec3(0.299, 0.587, 0.114);
    vec2 uv = fragTexCoord;
    vec3 rgbNW = texture(texture0, uv + vec2(-1.0, -1.0) * texelSize).rgb;
    vec3 rgbNE = texture(texture0, uv + vec2(1.0, -1.0) * texelSize).rgb;
    vec3 rgbSW = texture(texture0, uv + vec2(-1.0, 1.0) * texelSize).rgb;
    vec3 rgbSE = texture(texture0, uv + vec2(1.0, 1.0) * texelSize).rgb;
    vec3 rgbM = texture(texture0, uv).rgb;
    float lumaNW = dot(rgbNW, lumaWeights);
    float lumaNE = dot(rgbNE, lumaWeights);
    float lumaSW = dot(rgbSW, lumaWeights);
    float lumaSE = dot(rgbSE, lumaWeights);
    float lumaM = dot(rgbM, lumaWeights);
    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    // Leave low-contrast detail alone (FXAA 3.11 edge thresholds).
    if (lumaMax - lumaMin < max(1.0 / 32.0, lumaMax * 0.125))
    {
        finalColor = vec4(rgbM, 1.0) * fragColor;
        return;
    }
    vec2 dir = vec2(-((lumaNW + lumaNE) - (lumaSW + lumaSE)), (lumaNW + lumaSW) - (lumaNE + lumaSE));
    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 / 8.0), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * texelSize;
    vec3 rgbA = 0.5 * (texture(texture0, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                       texture(texture0, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(texture0, uv + dir * -0.5).rgb +
                                     texture(texture0, uv + dir * 0.5).rgb);
    float lumaB = dot(rgbB, lumaWeights);
    finalColor = vec4((lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB, 1.0) * fragColor;
}
)";

    const char *const kSoftFragment = R"(#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform vec2 texelSize;
out vec4 finalColor;
// Four bilinear taps half a source pixel apart: a small tent blur, like a TV.
void main()
{
    vec2 d = texelSize * 0.5;
    vec3 c = texture(texture0, fragTexCoord + vec2(-d.x, -d.y)).rgb +
             texture(texture0, fragTexCoord + vec2(d.x, -d.y)).rgb +
             texture(texture0, fragTexCoord + vec2(-d.x, d.y)).rgb +
             texture(texture0, fragTexCoord + vec2(d.x, d.y)).rgb;
    finalColor = vec4(c * 0.25, 1.0) * fragColor;
}
)";

    struct Smoothing
    {
        int mode = 1;
        bool tried = false, ready = false;
        Shader fxaa{}, soft{};
        int fxaaTexel = -1, softTexel = -1;
        RenderTexture2D target{};
    };

    Smoothing &smoothing()
    {
        static Smoothing s_smoothing = []()
        {
            Smoothing sm;
            if (const char *text = std::getenv("PS2X_SMOOTH"))
                sm.mode = std::clamp(std::atoi(text), 0, 2);
            return sm;
        }();
        return s_smoothing;
    }

    const char *smoothingName(int mode)
    {
        return mode == 0 ? "sharp" : (mode == 1 ? "soft" : "smooth (FXAA + soft)");
    }
}
extern std::atomic<uint64_t> g_gameFlips;                          // EeScheduler.cpp: game frames

// Window-side measurements for the [perf] line: how evenly new game frames
// reached the screen.
namespace
{
    struct PresentStats
    {
        uint64_t latches = 0u;      // new emulated vsyncs picked up by the window
        uint64_t vsyncsSkipped = 0u; // vsyncs that were never on screen
        double maxLatchGapMs = 0.0;
        double lastLatchTime = 0.0;
        uint64_t loops = 0u;         // window loop iterations
        double maxLoopGapMs = 0.0;
        double lastLoopTime = 0.0;
        double latchTotalMs = 0.0;   // time spent getting each new frame
        double latchMaxMs = 0.0;
        uint64_t framesShown = 0u;   // new game frames that reached the window
    };
    PresentStats g_presentStats;
    std::mutex g_presentStatsMutex;  // the presenter thread and the window both update it

    // New frames are picked up on their own thread ("Presenter"): getting one
    // means taking the renderer's lock, which the renderer holds for as long as
    // it draws a batch (often 5-20 ms in heavy scenes). The window loop used to
    // wait for it and fell to 40-90 Hz, missing game frames; now it only uploads
    // the newest frame the presenter finished, at the display's refresh rate.
    std::atomic<uint64_t> g_presentedSerial{0};
    std::atomic<bool> g_presenterRunning{false};

    // Pick up the frame of the current vsync (on the presenter thread, or on
    // the window thread with PS2X_PRESENTER=0) and count it.
    void latchPresentationFrame(PS2Runtime *rt, uint64_t tick, uint64_t lastTick)
    {
        const double start = ps2xHostSeconds();
        rt->gs().latchHostPresentationFrame();
        const double end = ps2xHostSeconds();
        std::lock_guard<std::mutex> lock(g_presentStatsMutex);
        PresentStats &stats = g_presentStats;
        if (lastTick != std::numeric_limits<uint64_t>::max() && tick > lastTick)
        {
            ++stats.latches;
            stats.vsyncsSkipped += tick - lastTick - 1u;
            if (stats.lastLatchTime > 0.0)
                stats.maxLatchGapMs = std::max(stats.maxLatchGapMs, (start - stats.lastLatchTime) * 1000.0);
            stats.lastLatchTime = start;
        }
        stats.latchTotalMs += (end - start) * 1000.0;
        stats.latchMaxMs = std::max(stats.latchMaxMs, (end - start) * 1000.0);
    }

    // Frames the presenter picked up, oldest first, for the window to show in
    // turn. Showing only the newest one lost game frames even at full speed:
    // after a slow pick-up the next followed at once, so a frame was the newest
    // for a few ms and a 60 Hz window missed it (38-47 of 60 shown in a player
    // session). A frame picked up again (the same buffer still on screen)
    // replaces its queued copy; at most three wait, so lag stays bounded.
    struct QueuedFrame
    {
        std::vector<uint8_t> pixels;
        uint32_t width = 0u, height = 0u, displayFbp = 0u, sourceFbp = 0u;
        bool usedPreferred = false;
    };
    std::mutex g_frameQueueMutex;
    std::deque<QueuedFrame> g_frameQueue;
    std::vector<QueuedFrame> g_framePool; // recycled pixel buffers

    void queuePresentedFrame(PS2Runtime *rt)
    {
        QueuedFrame frame;
        {
            std::lock_guard<std::mutex> lock(g_frameQueueMutex);
            if (!g_framePool.empty())
            {
                frame = std::move(g_framePool.back());
                g_framePool.pop_back();
            }
        }
        if (!rt->gs().copyLatchedHostPresentationFrame(frame.pixels, frame.width, frame.height,
                                                       &frame.displayFbp, &frame.sourceFbp, &frame.usedPreferred))
            return;
        std::lock_guard<std::mutex> lock(g_frameQueueMutex);
        if (!g_frameQueue.empty() && g_frameQueue.back().displayFbp == frame.displayFbp)
            std::swap(g_frameQueue.back(), frame);
        else
            g_frameQueue.push_back(std::move(frame));
        if (!frame.pixels.empty())
            g_framePool.push_back(std::move(frame));
        while (g_frameQueue.size() > 3u)
        {
            g_framePool.push_back(std::move(g_frameQueue.front()));
            g_frameQueue.pop_front();
        }
    }

    // The next frame to show, if any; `out`'s previous buffer is recycled.
    bool popPresentedFrame(QueuedFrame &out)
    {
        std::lock_guard<std::mutex> lock(g_frameQueueMutex);
        if (g_frameQueue.empty())
            return false;
        if (!out.pixels.empty())
            g_framePool.push_back(std::move(out));
        out = std::move(g_frameQueue.front());
        g_frameQueue.pop_front();
        return true;
    }
}

// UploadFrame changed the PS2-sized picture (the window loop presents then).
static bool g_frameTexChanged = false;

// The debug panel (F1, ps2_debug_panel.cpp) is open: the window repaints every
// pass. Here rather than in the panel, which only some builds include.
static std::atomic<bool> g_debugPanelVisible{false};

bool ps2xDebugPanelVisible()
{
    return g_debugPanelVisible.load(std::memory_order_relaxed);
}

void ps2xSetDebugPanelVisible(bool visible)
{
    g_debugPanelVisible.store(visible, std::memory_order_relaxed);
}

static void UploadFrame(Texture2D &tex, PS2Runtime *rt, uint32_t &outWidth, uint32_t &outHeight)
{
    static uint64_t s_lastPresentationTick = std::numeric_limits<uint64_t>::max();
    static bool s_hasLatchedInitialFrame = false;
    static uint32_t s_lastDisplayFbp = std::numeric_limits<uint32_t>::max();
    static uint32_t s_lastSourceFbp = std::numeric_limits<uint32_t>::max();
    static bool s_lastPreferred = false;
    static uint32_t s_lastWidth = 0u;
    static uint32_t s_lastHeight = 0u;
    static bool s_hasUploadedFrame = false;
    static std::vector<uint8_t> s_scratch;
    static std::vector<uint8_t> s_uploadBuffer(DEFAULT_FB_SIZE, 0u);

    const uint64_t currentTick = rt->eeScheduler().currentVSyncTick();
    // Diagnostic, only with PS2X_SHOTS set: save what is on screen as PNGs
    // in the working directory, every PS2X_SHOT_EVERY host frames (default
    // 1800 = 30 s at 60 Hz), for at most 10 minutes.
    {
        static const uint32_t s_shotEvery = []() -> uint32_t
        {
            if (!std::getenv("PS2X_SHOTS"))
                return 0u;
            const char *every = std::getenv("PS2X_SHOT_EVERY");
            const long value = every ? std::strtol(every, nullptr, 10) : 1800L;
            return value > 0L ? static_cast<uint32_t>(value) : 1800u;
        }();
        static uint32_t s_hostFrames = 0u;
        const uint32_t hostFrame = ++s_hostFrames;
        // PS2X_SHOT_VSYNC=3600,4200: also save a shot when the emulated vsync
        // count first reaches each of those values (the same game time in
        // every run, whatever the speed), named vsync_<n>.png.
        static std::vector<uint64_t> s_vsyncShots = []()
        {
            std::vector<uint64_t> list;
            if (const char *text = std::getenv("PS2X_SHOT_VSYNC"))
            {
                const char *cursor = text;
                while (*cursor)
                {
                    char *end = nullptr;
                    const unsigned long long value = std::strtoull(cursor, &end, 10);
                    if (end == cursor)
                        break;
                    list.push_back(value);
                    cursor = (*end == ',') ? end + 1 : end;
                }
            }
            return list;
        }();
        // After a save state is loaded the vsync count goes back: take the
        // shots again, named vsync_<n>_load<k>.png.
        static const std::vector<uint64_t> s_allVsyncShots = s_vsyncShots;
        static uint32_t s_seenLoads = 0u;
        if (const uint32_t loads = g_saveStateLoads.load(std::memory_order_acquire); loads != s_seenLoads)
        {
            s_seenLoads = loads;
            s_vsyncShots.clear();
            for (const uint64_t value : s_allVsyncShots)
                if (value > currentTick)
                    s_vsyncShots.push_back(value);
        }
        bool vsyncShot = false;
        uint64_t vsyncShotValue = 0u;
        if (!s_vsyncShots.empty() && s_hasUploadedFrame && currentTick >= s_vsyncShots.front())
        {
            vsyncShot = true;
            vsyncShotValue = s_vsyncShots.front();
            s_vsyncShots.erase(s_vsyncShots.begin());
        }
        if ((s_shotEvery != 0u && s_hasUploadedFrame && hostFrame % s_shotEvery == s_shotEvery / 2u && hostFrame <= 36000u) || vsyncShot)
        {
            // Only the displayed width (often 512 of the 640-wide buffer): the window
            // stretches that part to 4:3, the rest of the buffer is unused black.
            const uint32_t shotWidth = (s_lastWidth != 0u) ? std::min<uint32_t>(s_lastWidth, FB_WIDTH) : FB_WIDTH;
            const uint32_t shotHeight = (s_lastHeight != 0u) ? std::min<uint32_t>(s_lastHeight, FB_HEIGHT) : FB_HEIGHT;
            std::vector<uint8_t> opaque(static_cast<size_t>(shotWidth) * shotHeight * 4u);
            for (uint32_t y = 0; y < shotHeight; ++y)
                std::memcpy(opaque.data() + static_cast<size_t>(y) * shotWidth * 4u,
                            s_uploadBuffer.data() + static_cast<size_t>(y) * FB_WIDTH * 4u, static_cast<size_t>(shotWidth) * 4u);
            for (size_t i = 3; i < opaque.size(); i += 4)
                opaque[i] = 0xFFu;   // PS2 alpha (0x80 = opaque) would make the PNG see-through
            Image shot{opaque.data(), static_cast<int>(shotWidth), static_cast<int>(shotHeight), 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
            const std::string loadSuffix = s_seenLoads ? "_load" + std::to_string(s_seenLoads) : std::string();
            const std::string name = vsyncShot ? "vsync_" + std::to_string(vsyncShotValue) + loadSuffix + ".png"
                                               : "frame_" + std::to_string(hostFrame) + ".png";
            ExportImage(shot, name.c_str());
            static const bool s_windowShots = std::getenv("PS2X_SHOT_WINDOW") != nullptr;
            if (s_windowShots && vsyncShot)
                g_windowShotPending = "window_" + std::to_string(vsyncShotValue) + ".png";
            // Is anything in GS memory? Framebuffer 0 (640x240x4) and the movie texture (tbp 6912).
            if (const uint8_t *vram = rt->memory().getGSVRAM())
            {
                auto nonzero = [vram](uint32_t start, uint32_t size)
                {
                    uint32_t count = 0u;
                    for (uint32_t i = 0; i < size; ++i)
                        count += vram[start + i] != 0u;
                    return count;
                };
                std::cerr << "[shot] " << name << " vram nonzero: fb0=" << nonzero(0u, 0x96000u)
                          << " tex6912=" << nonzero(6912u * 256u, 0x168000u)
                          << " all4MB=" << nonzero(0u, 0x400000u) << std::endl;
            }
        }
    }
    bool needsLatch = false;
    static QueuedFrame s_queued;
    const bool fromPresenter = g_presenterRunning.load(std::memory_order_acquire);
    if (fromPresenter)
    {
        // The presenter thread picked frames up; show the next one in turn.
        needsLatch = popPresentedFrame(s_queued);
    }
    else
    {
        needsLatch = !s_hasLatchedInitialFrame || currentTick != s_lastPresentationTick;
        if (needsLatch)
        {
            latchPresentationFrame(rt, currentTick, s_hasLatchedInitialFrame ? s_lastPresentationTick
                                                                              : std::numeric_limits<uint64_t>::max());
            s_lastPresentationTick = currentTick;
            s_hasLatchedInitialFrame = true;
        }
    }
    if (!needsLatch && s_hasUploadedFrame)
    {
        outWidth = (s_lastWidth != 0u) ? s_lastWidth : FB_WIDTH;
        outHeight = (s_lastHeight != 0u) ? s_lastHeight : DEFAULT_DISPLAY_HEIGHT;
        return;
    }

    s_scratch.clear();
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    bool usedPreferredDisplaySource = false;
    const std::vector<uint8_t> *framePixels = &s_scratch;
    bool haveFrame = false;
    if (fromPresenter)
    {
        haveFrame = needsLatch && !s_queued.pixels.empty();
        framePixels = &s_queued.pixels;
        width = s_queued.width;
        height = s_queued.height;
        displayFbp = s_queued.displayFbp;
        sourceFbp = s_queued.sourceFbp;
        usedPreferredDisplaySource = s_queued.usedPreferred;
    }
    else
    {
        haveFrame = rt->gs().copyLatchedHostPresentationFrame(s_scratch,
                                                              width,
                                                              height,
                                                              &displayFbp,
                                                              &sourceFbp,
                                                              &usedPreferredDisplaySource);
    }
    if (!haveFrame)
    {
        Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, MAGENTA);
        UpdateTexture(tex, blank.data);
        g_frameTexChanged = true;
        UnloadImage(blank);
        outWidth = FB_WIDTH;
        outHeight = DEFAULT_DISPLAY_HEIGHT;
        s_lastWidth = outWidth;
        s_lastHeight = outHeight;
        s_hasUploadedFrame = true;
        return;
    }

    PS2_IF_AGRESSIVE_LOGS({
        static uint32_t s_uploadDebugCount = 0u;
        // Not on every flip between the two display buffers (that is every frame).
        if (s_uploadDebugCount < 128u ||
            usedPreferredDisplaySource != s_lastPreferred ||
            width != s_lastWidth ||
            height != s_lastHeight)
        {
            std::cout << "[frame:upload] idx=" << s_uploadDebugCount
                      << " tick=" << currentTick
                      << " displayFbp=" << displayFbp
                      << " sourceFbp=" << sourceFbp
                      << " size=" << width << "x" << height
                      << " preferred=" << static_cast<uint32_t>(usedPreferredDisplaySource ? 1u : 0u)
                      << std::endl;
        }
        ++s_uploadDebugCount;
    });
    if (displayFbp != s_lastDisplayFbp)
    {
        std::lock_guard<std::mutex> lock(g_presentStatsMutex);
        ++g_presentStats.framesShown;
    }
    s_lastDisplayFbp = displayFbp;
    s_lastSourceFbp = sourceFbp;
    s_lastPreferred = usedPreferredDisplaySource;
    s_lastWidth = width;
    s_lastHeight = height;

    // While the GPU's scaled picture is shown the software GS draws next to
    // nothing (gs_hires::gpuOnly) and the window does not show this texture.
    // Updating it anyway made the window thread wait for the GPU to finish the
    // queued redraw (15-50 ms in heavy scenes at 5x), and the GPU then sat idle
    // while the next redraw was built: at 80% busy the game fell to 18 fps.
    // (Test shots of the PS2-sized picture run with PS2X_GPU_ONLY=0.)
    if (gs_hires::gpuOnly())
    {
        outWidth = width;
        outHeight = height;
        s_hasUploadedFrame = true;
        return;
    }

    std::fill(s_uploadBuffer.begin(), s_uploadBuffer.end(), 0u);
    if (!framePixels->empty() && width != 0u && height != 0u)
    {
        const uint32_t copyWidth = std::min<uint32_t>(width, FB_WIDTH);
        const uint32_t copyHeight = std::min<uint32_t>(height, FB_HEIGHT);
        const size_t srcRowBytes = static_cast<size_t>(width) * 4u;
        const size_t dstRowBytes = static_cast<size_t>(FB_WIDTH) * 4u;
        const size_t copyRowBytes = static_cast<size_t>(copyWidth) * 4u;
        for (uint32_t y = 0; y < copyHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * srcRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * dstRowBytes;
            if (srcOffset + copyRowBytes > framePixels->size() ||
                dstOffset + copyRowBytes > s_uploadBuffer.size())
            {
                break;
            }
            std::memcpy(s_uploadBuffer.data() + dstOffset, framePixels->data() + srcOffset, copyRowBytes);
        }
    }

    UpdateTexture(tex, s_uploadBuffer.data());
    g_frameTexChanged = true;

    outWidth = width;
    outHeight = height;
    s_hasUploadedFrame = true;
}

double ps2xHostSeconds();

uint32_t g_ps2WriteWatchAddr = []() -> uint32_t
{
    const char *text = std::getenv("PS2X_WRITEWATCH");
    return text ? static_cast<uint32_t>(std::strtoul(text, nullptr, 16)) & 0x1FFFFFFFu : 0u;
}();

void ps2ReportWatchedWrite(uint32_t guestAddr, uint32_t size, uint64_t valueLo, uint64_t valueHi,
                           const char *op, const R5900Context *ctx)
{
    static const double s_after = []()
    {
        const char *text = std::getenv("PS2X_WRITEWATCH");
        const char *comma = text ? std::strchr(text, ',') : nullptr;
        return comma ? std::strtod(comma + 1, nullptr) : 0.0;
    }();
    static uint32_t s_reported = 0u;
    if (s_reported >= 80u || ps2xHostSeconds() < s_after)
        return;
    ++s_reported;
    const uint32_t offset = (g_ps2WriteWatchAddr - (guestAddr & 0x1FFFFFFFu)) * 8u;
    const uint64_t value = offset < 64u ? (valueLo >> offset) : (valueHi >> (offset - 64u));
    float asFloat = 0.0f;
    const uint32_t word = static_cast<uint32_t>(value);
    std::memcpy(&asFloat, &word, sizeof(asFloat));
    std::fprintf(stderr, "[writewatch] t=%.3f %s addr=0x%x size=%u word=0x%08x (%g) pc=0x%x ra=0x%x\n",
                 ps2xHostSeconds(), op, guestAddr, size, word, static_cast<double>(asFloat),
                 ctx ? ctx->pc : 0u, ctx ? static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31])) : 0u);
}

namespace
{
    std::array<PS2Runtime::RecompiledFunction, 4> &lockProbeOriginals()
    {
        static std::array<PS2Runtime::RecompiledFunction, 4> s_value{};
        return s_value;
    }
    std::array<uint32_t, 4> &lockProbeAddresses()
    {
        static std::array<uint32_t, 4> s_value{};
        return s_value;
    }
    void lockProbeCall(size_t slot, uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt)
    {
        static uint32_t s_logged = 0u;
        auto word = [rdram](uint32_t addr) -> uint32_t
        {
            uint32_t value = 0u;
            std::memcpy(&value, rdram + (addr & 0x1FFFFFCu), sizeof(value));
            return value;
        };
        const uint32_t raster = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[4]));
        const uint32_t ra = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31]));
        lockProbeOriginals()[slot](rdram, ctx, rt);
        if (s_logged < 80u)
        {
            ++s_logged;
            std::fprintf(stderr, "[lockprobe] t=%.3f fn=0x%x raster=0x%x (%ux%ux%u) ra=0x%x -> v0=%u end_slot=0x%x\n",
                         ps2xHostSeconds(), lockProbeAddresses()[slot], raster, word(raster + 0xC), word(raster + 0x10),
                         word(raster + 0x14), ra, static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[2])), word(0x526c10u));
        }
    }
}

// ---------------------------------------------------------------------------
// Asynchronous GS. GIF packets (from VU1 XGKICK, VIF1 DIRECT and GIF DMA) are
// copied into a queue and drawn on a worker thread, in submission order, so
// rasterisation overlaps the EE and VU1 work instead of following it. Every
// point where the game can observe the GS waits for the packets submitted
// before it (g_ps2GsSyncHook): reads and writes of the privileged registers
// (CSR events, display flips, resets), GS library calls that write registers
// directly, and GS-to-host image transfers. PS2X_GS_ASYNC=0 draws inline.
// ---------------------------------------------------------------------------
void (*g_ps2GsSyncHook)() = nullptr;
void (*g_ps2GsDisplayWriteHook)(uint32_t regOffset, uint64_t value, uint64_t vsyncTick) = nullptr;

namespace
{
    class GsAsyncWorker
    {
    public:
        ~GsAsyncWorker() { stop(); }

        void start(GS *gs)
        {
            if (m_running)
                return;
            m_gs = gs;
            m_stop = false;
            m_running = true;
            m_thread = std::thread([this]() { loop(); });
        }

        void stop()
        {
            if (!m_running)
                return;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_stop = true;
            }
            m_work.notify_all();
            if (m_thread.joinable())
                m_thread.join();
            m_running = false;
        }

        [[nodiscard]] bool running() const { return m_running; }

        void submit(const uint8_t *data, uint32_t size)
        {
            Item item;
            item.packet.assign(data, data + size);
            std::unique_lock<std::mutex> lock(m_mutex);
            // Back-pressure: keep at most ~32 MB of drawing in flight.
            m_done.wait(lock, [&]() { return m_queuedBytes < (32u << 20) || m_stop; });
            m_queuedBytes += size;
            m_queue.push_back(std::move(item));
            ++m_submitted;
            lock.unlock();
            m_work.notify_one();
        }

        // A display register write by the game (PMODE..BGCOLOR), applied when the
        // drawing queued before it has been taken, so the presentation never shows
        // a buffer the game flipped to before its drawing was processed. The game
        // itself does not wait, unless the drawing falls more than two vblanks
        // behind (bounded lag): a flip written more than two vblanks ago is still
        // waiting for its drawing. (Measuring from the last flip *applied* made
        // every flip after a 3-vblank frame wait until the GS had drawn the whole
        // previous frame, already from its second register write. The caller is
        // the DMA worker, so VU1 work stopped while the GS drew: Manhunt fell
        // from 30 to 20-26 frames/s with neither worker busy.)
        void submitDisplayWrite(uint32_t regOffset, uint64_t value, uint64_t vsyncTick)
        {
            Item item;
            item.display = true;
            item.regOffset = regOffset;
            item.value = value;
            item.vsyncTick = vsyncTick;
            std::unique_lock<std::mutex> lock(m_mutex);
            m_done.wait(lock, [&]()
                        { return m_stop || m_pendingDisplayTicks.empty() || vsyncTick <= m_pendingDisplayTicks.front() + 2u; });
            m_pendingDisplayTicks.push_back(vsyncTick);
            m_queue.push_back(std::move(item));
            ++m_submitted;
            lock.unlock();
            m_work.notify_one();
        }

        // Waits until every packet submitted before this call has been drawn.
        void sync()
        {
            if (!m_running || std::this_thread::get_id() == m_thread.get_id())
                return;
            std::unique_lock<std::mutex> lock(m_mutex);
            const uint64_t target = m_submitted;
            m_done.wait(lock, [&]() { return m_completed >= target || m_stop; });
        }

    private:
        void loop()
        {
            ThreadNaming::SetCurrentThreadName("GSWorker");
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            std::deque<Item> batch;
            for (;;)
            {
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_work.wait(lock, [&]() { return m_stop || !m_queue.empty(); });
                    if (m_queue.empty() && m_stop)
                        return;
                    batch.swap(m_queue);
                }
                uint64_t bytes = 0;
                uint32_t displayItems = 0u;
                for (const Item &item : batch)
                {
                    if (item.display)
                    {
                        // A new frame's display change waits while the window's
                        // GPU redraw has not taken the previous frame (bounded).
                        if (gs_hires::scale() != 0 && (item.regOffset == 0x00u || item.regOffset == 0x70u || item.regOffset == 0x90u))
                            gs_hires::recorder().waitForWindow();
                        m_gs->applyDisplayWrite(item.regOffset, item.value);
                        ++displayItems;
                        continue;
                    }
                    m_gs->processGIFPacket(item.packet.data(), static_cast<uint32_t>(item.packet.size()));
                    bytes += item.packet.size();
                }
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_completed += batch.size();
                    m_queuedBytes -= bytes;
                    for (uint32_t i = 0; i < displayItems && !m_pendingDisplayTicks.empty(); ++i)
                        m_pendingDisplayTicks.pop_front(); // applied in submission order
                }
                batch.clear();
                m_done.notify_all();
            }
        }

        struct Item
        {
            std::vector<uint8_t> packet;
            bool display = false;
            uint32_t regOffset = 0u;
            uint64_t value = 0u;
            uint64_t vsyncTick = 0u;
        };

        GS *m_gs = nullptr;
        std::thread m_thread;
        std::mutex m_mutex;
        std::condition_variable m_work;
        std::condition_variable m_done;
        std::deque<Item> m_queue;
        uint64_t m_submitted = 0;
        uint64_t m_completed = 0;
        uint64_t m_queuedBytes = 0;
        std::deque<uint64_t> m_pendingDisplayTicks; // vsync of each display write not yet applied
        bool m_stop = false;
        bool m_running = false;
    };

    GsAsyncWorker g_gsAsync;

    // The memory whose DMA worker orders display writes and syncs (set at init).
    PS2Memory *g_dmaOrderMemory = nullptr;

    void gsAsyncDisplayWrite(uint32_t regOffset, uint64_t value, uint64_t vsyncTick)
    {
        // Behind the VIF1/GIF transfers started before it, then behind the drawing.
        if (g_dmaOrderMemory && g_dmaOrderMemory->dmaWorkerActive())
            g_dmaOrderMemory->queueOrderedDisplayWrite(regOffset, value, vsyncTick);
        else
            g_gsAsync.submitDisplayWrite(regOffset, value, vsyncTick);
    }

    void gsAsyncSync()
    {
        if (g_dmaOrderMemory)
            g_dmaOrderMemory->waitDmaWorkerIdle(); // its transfers reach the GS first
        const auto start = std::chrono::steady_clock::now();
        g_gsAsync.sync();
        g_gsSyncWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - start).count()),
                                 std::memory_order_relaxed);
    }
}

PS2Runtime::PS2Runtime()
{
    m_iopHost = std::make_unique<PS2IopHostAdapter>(*this);
    m_iopSubsystem = std::make_unique<ps2x::iop::IopSubsystem>(*m_iopHost);
    s_soundIop.store(m_iopSubsystem.get(), std::memory_order_release);

    m_eeScheduler = std::make_unique<EeScheduler>(*this);

    // Assign rather than memset: R5900Context's constructor zeroes itself and
    // then applies the COP0 reset values, which a memset here would discard.
    m_cpuContext = R5900Context{};

    // R0 is always zero in MIPS
    m_cpuContext.r[0] = _mm_set1_epi32(0);
    m_cpuContext.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
    m_cpuContext.vu0_q = 1.0f;
    m_cpuContext.vu0_r = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));

    // Stack pointer (SP) and global pointer (GP) will be set by the loaded ELF

    m_loadedModules.clear();
    m_guestHeapBlocks.clear();
    m_guestHeapBase = kGuestHeapDefaultBase;
    m_guestHeapEnd = kGuestHeapDefaultBase;
    m_guestHeapLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    m_guestHeapSuggestedBase = kGuestHeapDefaultBase;
    m_guestHeapConfigured = false;
    m_asyncCallbackStackFloor = kAsyncCallbackStackFloor;
    m_asyncCallbackStackTop = kAsyncCallbackStackTop;
}

void PS2Runtime::setDebugUiCallbacks(DebugUiCallback initCallback,
                                     DebugUiCallback drawCallback,
                                     DebugUiCallback shutdownCallback,
                                     void *userData)
{
    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }

    m_debugUiInitCallback = initCallback;
    m_debugUiDrawCallback = drawCallback;
    m_debugUiShutdownCallback = shutdownCallback;
    m_debugUiUserData = userData;
}

PS2Runtime::~PS2Runtime()
{
    try
    {
        requestStop();
        s_soundIop.store(nullptr, std::memory_order_release);
        m_iopSubsystem.reset();
        m_iopHost.reset();
#if defined(PLATFORM_VITA)
        m_audioBackend.stopAll();
        m_audioBackend.setAudioReady(false);
#else
        if (IsAudioDeviceReady())
        {
            closeSpu2Stream();
            CloseAudioDevice();
            m_audioBackend.setAudioReady(false);
        }
#endif
        if (m_debugUiInitialized && m_debugUiShutdownCallback)
        {
            m_debugUiShutdownCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = false;
        }

        if (IsWindowReady())
        {
            CloseWindow();
        }

        m_loadedModules.clear();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: unknown" << std::endl;
    }
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModule(std::string_view path, const void *arguments, uint32_t argumentSize)
{
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModule(path, arguments, argumentSize);
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
{
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModuleBuffer(guestAddress, arguments, argumentSize);
}

bool PS2Runtime::stopIopModule(int32_t moduleId, int32_t *result)
{
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->stopModule(moduleId, result);
}

ps2x::iop::RpcAbi PS2Runtime::selectIopRpcAbi(const ps2x::iop::RpcAbiRequest &request) const
{
    return m_iopSubsystem->selectRpcAbi(request);
}

bool PS2Runtime::canBindIopRpc(uint32_t sid) const noexcept
{
    return m_iopSubsystem->canBindRpc(sid);
}

ps2x::iop::RpcResult PS2Runtime::handleIopRpc(uint8_t *rdram, R5900Context *ctx, ps2x::iop::RpcRequest request)
{
    auto scope = m_iopHost->enterCall(ctx, rdram);
    request.callToken = scope.token();
    ps2x::iop::RpcResult result = m_iopSubsystem->handleRpc(request);
    // The real IOP is a separate CPU: threads the RPC server woke (a reader
    // picking up a new request) run right away, before the EE's next call.
    // Here the IOP only advances as EE cycles are charged, so a status poll
    // straight after a request could see the previous request's "done"
    // (Manhunt then copied TVP.INI one chunk early and its .ini parser ran off
    // the end). Give the IOP a short burst (~0.5 ms) before returning. It runs
    // ahead of the EE clock (not charged as EE time), and later EE steps wait
    // for it, so the IOP and its sound processor keep real time on average.
    constexpr uint64_t kIopRpcCatchUpIopCycles = 18432u;
    m_iopSubsystem->runIopAhead(kIopRpcCatchUpIopCycles);
    return result;
}

void PS2Runtime::notifyIopSifTransfer(uint8_t *rdram, const ps2x::iop::SifTransfer &transfer)
{
    auto scope = m_iopHost->enterCall(nullptr, rdram);
    m_iopSubsystem->onSifTransfer(transfer);
}

void PS2Runtime::advanceIopEeCycles(uint64_t eeCycles) noexcept
{
    m_iopSubsystem->runEeCycles(eeCycles);
}

void PS2Runtime::resetIop()
{
    m_iopSubsystem->reset();
}

ps2x::iop::DebugSnapshot PS2Runtime::iopDebugSnapshot() const
{
    return m_iopSubsystem->debugSnapshot();
}

uint32_t PS2Runtime::allocateIopMemory(uint32_t size, uint32_t alignment)
{
    return m_iopSubsystem ? m_iopSubsystem->allocateMemory(size, alignment) : 0u;
}

bool PS2Runtime::freeIopMemory(uint32_t address)
{
    return m_iopSubsystem && m_iopSubsystem->freeMemory(address);
}

bool PS2Runtime::readIopMemory(uint32_t address, void *destination, size_t size) const
{
    return m_iopSubsystem && m_iopSubsystem->readMemory(address, destination, size);
}

bool PS2Runtime::writeIopMemory(uint32_t address, const void *source, size_t size)
{
    return m_iopSubsystem && m_iopSubsystem->writeMemory(address, source, size);
}

bool PS2Runtime::zeroIopMemory(uint32_t address, size_t size)
{
    return m_iopSubsystem && m_iopSubsystem->zeroMemory(address, size);
}

bool PS2Runtime::isIopMemoryRange(uint32_t address, size_t size) const
{
    return m_iopSubsystem && m_iopSubsystem->isMemoryRange(address, size);
}

bool PS2Runtime::syncCoreSubsystems()
{
    uint8_t *const rdram = m_memory.getRDRAM();
    uint8_t *const gsVram = m_memory.getGSVRAM();
    if (!rdram || !gsVram)
    {
        return false;
    }

    if (m_boundRdram == rdram && m_boundGSVram == gsVram)
    {
        return true;
    }

    m_gs.init(gsVram, static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &m_memory.gs());
    {
        const char *asyncGs = std::getenv("PS2X_GS_ASYNC");
        if (!(asyncGs && asyncGs[0] == '0'))
        {
            g_gsAsync.start(&m_gs);
            g_ps2GsSyncHook = &gsAsyncSync;
            g_ps2GsDisplayWriteHook = &gsAsyncDisplayWrite;
            // VIF1/GIF DMA on its own thread (PS2Memory's DMA worker), started at the first transfer.
            g_dmaOrderMemory = &m_memory;
            m_memory.setDmaWorkerHooks(
                [this]()
                {
                    if (m_eeScheduler)
                        m_eeScheduler->postEvent(EeEvent{EeEventType::Dmac, 0u, 0u});
                },
                [](uint32_t regOffset, uint64_t value, uint64_t vsyncTick)
                { g_gsAsync.submitDisplayWrite(regOffset, value, vsyncTick); },
                [this]() -> uint32_t
                {
                    R5900Context *context = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                    return (context ? context : &m_cpuContext)->vu0_fbrst;
                });
        }
    }
    m_gifArbiter.setProcessPacketFn([this](const uint8_t *data, uint32_t size)
                                    {
                                        if (g_gsAsync.running())
                                            g_gsAsync.submit(data, size);
                                        else
                                            m_gs.processGIFPacket(data, size);
                                    });
    m_memory.setGifArbiter(&m_gifArbiter);
    // On the DMA worker the game's CPU context is not ours to touch: the D/T bit
    // enables come from the transfer's start, and VPU-STAT is left alone.
    m_memory.setVu1MscalCallback([this](uint32_t startPC, uint32_t top, uint32_t itop)
                                 {
                                     const bool onWorker = m_memory.onDmaWorkerThread();
                                     R5900Context *cpuContext = onWorker ? nullptr : (m_eeScheduler ? m_eeScheduler->currentContext() : nullptr);
                                     if (!cpuContext && !onWorker)
                                     {
                                         cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onWorker ? m_memory.dmaWorkerFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                   m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                   m_gs, &m_memory, startPC, top, itop, 65536);
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                             (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                             (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                             (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    m_memory.setVu1MscntCallback([this](uint32_t top, uint32_t itop)
                                 {
                                     const bool onWorker = m_memory.onDmaWorkerThread();
                                     R5900Context *cpuContext = onWorker ? nullptr : (m_eeScheduler ? m_eeScheduler->currentContext() : nullptr);
                                     if (!cpuContext && !onWorker)
                                     {
                                         cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onWorker ? m_memory.dmaWorkerFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                  m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                  m_gs, &m_memory, top, itop, 65536);
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                             (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                             (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                             (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    resetIop();
    m_vu0.reset();
    m_vu1.reset();

    m_boundRdram = rdram;
    m_boundGSVram = gsVram;
    return true;
}

bool PS2Runtime::initialize(const char *title)
{
    try
    {
        if (!m_memory.initialize())
        {
            std::cerr << "Failed to initialize PS2 memory" << std::endl;
            return false;
        }

        if (!syncCoreSubsystems())
        {
            std::cerr << "Failed to bind runtime core subsystems" << std::endl;
            return false;
        }
        // Present in step with the display: the loop then runs at the display's
        // refresh rate and shows each new game frame at the next refresh. A free
        // 60 Hz timer drifted against both the game's vsyncs and a 120/144 Hz
        // display, showing some frames twice and skipping others.
        // PS2X_VSYNC=0 restores the old free-running 60 Hz loop.
        static const bool s_hostVsync = []()
        {
            const char *text = std::getenv("PS2X_VSYNC");
            return !(text && text[0] == '0');
        }();
#if defined(PLATFORM_VITA)
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title); // raylib vita does not support audio
#else
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | (s_hostVsync ? FLAG_VSYNC_HINT : 0u));
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title);
        // Controllers: GLFW's id for a controller carries its firmware version,
        // and the built-in database knows the Xbox Series controller (045e:0b13)
        // only as firmware 5.01/5.05; with newer firmware (5.23 here) it was seen
        // but every button read as up. Give all 5.x versions the same layout.
        {
            static const char *const kXboxSeriesMac =
                "a:b0,b:b1,back:b10,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b12,leftshoulder:b6,"
                "leftstick:b13,lefttrigger:a5,leftx:a0,lefty:a1,rightshoulder:b7,rightstick:b14,righttrigger:a4,"
                "rightx:a2,righty:a3,start:b11,x:b3,y:b4,platform:Mac OS X,";
            std::string mappings;
            char line[512];
            for (unsigned version = 0x0500u; version <= 0x05FFu; ++version)
            {
                std::snprintf(line, sizeof(line), "030000005e040000130b0000%02x%02x0000,Xbox Series Controller,%s\n",
                              version & 0xFFu, version >> 8, kXboxSeriesMac);
                mappings += line;
            }
            SetGamepadMappings(mappings.c_str());
        }
        // controls.txt "fullscreen_at_start = yes" or PS2X_FULLSCREEN=1.
        if (const char *full = std::getenv("PS2X_FULLSCREEN"); ps2xFullscreenAtStart() || (full && full[0] == '1'))
        {
            ToggleBorderlessWindowed();
            HideCursor();
        }
        // controls.txt "hide_mouse" (yes by default): no pointer over the game
        // picture in a window either; it shows again once it leaves the window.
        if (ps2xHideMouseSetting())
            HideCursor();
        InitAudioDevice();
        // PS2X_MUTE=1: silent (test runs), the sound path still runs and is measured.
        if (const char *mute = std::getenv("PS2X_MUTE"); mute && mute[0] == '1')
            SetMasterVolume(0.0f);
        m_audioBackend.setAudioReady(IsAudioDeviceReady());
        openSpu2Stream();
#endif
        // With vsync the swap paces the loop; the cap only matters when the
        // window is hidden and swaps stop waiting.
        SetTargetFPS(s_hostVsync ? 240 : 60);
        // raylib quits on Esc by default, but Esc is the pad's Circle (back)
        // button here; only closing the window should quit.
        SetExitKey(KEY_NULL);
        if (m_debugUiInitCallback)
        {
            m_debugUiInitCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = true;
        }

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed to initialize PS2 runtime: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "Failed to initialize PS2 runtime: unknown exception" << std::endl;
    }

    return false;
}

bool PS2Runtime::loadELF(const std::string &elfPath)
{
    configureIoPathsFromElf(elfPath);

    std::ifstream file(elfPath, std::ios::binary);
    if (!file)
    {
        std::cerr << "Failed to open ELF file: " << elfPath << std::endl;
        return false;
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < static_cast<std::streamoff>(sizeof(ElfHeader)))
    {
        std::cerr << "ELF file is too small: " << elfPath << std::endl;
        return false;
    }
    file.seekg(0, std::ios::beg);

    ElfHeader header{};
    if (!file.read(reinterpret_cast<char *>(&header), sizeof(header)))
    {
        std::cerr << "Failed to read ELF header from: " << elfPath << std::endl;
        return false;
    }

    if (header.magic != ELF_MAGIC)
    {
        std::cerr << "Invalid ELF magic number" << std::endl;
        return false;
    }

    if (header.elf_class != 1u || header.endianness != 1u)
    {
        std::cerr << "Unsupported ELF format (expected 32-bit little-endian)." << std::endl;
        return false;
    }

    if (header.machine != EM_MIPS || header.type != ET_EXEC)
    {
        std::cerr << "Not a MIPS executable ELF file" << std::endl;
        return false;
    }

    if (header.phnum != 0u && header.phentsize < sizeof(ProgramHeader))
    {
        std::cerr << "Unsupported ELF program-header entry size: " << header.phentsize << std::endl;
        return false;
    }

    const uint64_t programHeaderTableEnd =
        static_cast<uint64_t>(header.phoff) +
        static_cast<uint64_t>(header.phnum) * static_cast<uint64_t>(header.phentsize);
    if (programHeaderTableEnd > static_cast<uint64_t>(fileSize))
    {
        std::cerr << "ELF program-header table is out of range." << std::endl;
        return false;
    }

    m_cpuContext.pc = header.entry;
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);

    uint32_t maxLoadedRdramEnd = kGuestHeapDefaultBase;
    uint32_t moduleBase = std::numeric_limits<uint32_t>::max();
    uint32_t moduleEnd = 0u;
    bool loadedAnySegment = false;

    for (uint16_t i = 0; i < header.phnum; i++)
    {
        const uint64_t phOffset =
            static_cast<uint64_t>(header.phoff) +
            static_cast<uint64_t>(i) * static_cast<uint64_t>(header.phentsize);
        if (phOffset + sizeof(ProgramHeader) > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF program header " << i << " is out of range." << std::endl;
            return false;
        }

        ProgramHeader ph{};
        file.seekg(static_cast<std::streamoff>(phOffset), std::ios::beg);
        if (!file.read(reinterpret_cast<char *>(&ph), sizeof(ph)))
        {
            std::cerr << "Failed to read ELF program header " << i << std::endl;
            return false;
        }

        if (ph.type != PT_LOAD || ph.memsz == 0u)
        {
            continue;
        }

        if (ph.filesz > ph.memsz)
        {
            std::cerr << "ELF segment " << i << " has filesz > memsz." << std::endl;
            return false;
        }

        const uint64_t segmentFileEnd = static_cast<uint64_t>(ph.offset) + static_cast<uint64_t>(ph.filesz);
        if (segmentFileEnd > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF segment " << i << " exceeds file bounds." << std::endl;
            return false;
        }

        const bool scratch =
            ph.vaddr >= PS2_SCRATCHPAD_BASE &&
            ph.vaddr < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE);

        uint32_t physAddr = 0u;
        try
        {
            physAddr = m_memory.translateAddress(ph.vaddr);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Failed to translate ELF segment " << i
                      << " virtual address 0x" << std::hex << ph.vaddr
                      << std::dec << ": " << e.what() << std::endl;
            return false;
        }
        const uint64_t regionSize = scratch ? static_cast<uint64_t>(PS2_SCRATCHPAD_SIZE)
                                            : static_cast<uint64_t>(PS2_RAM_SIZE);
        const uint64_t segmentMemEnd = static_cast<uint64_t>(physAddr) + static_cast<uint64_t>(ph.memsz);
        if (segmentMemEnd > regionSize)
        {
            std::cerr << "ELF segment " << i << " exceeds "
                      << (scratch ? "scratchpad" : "RDRAM")
                      << " bounds (vaddr=0x" << std::hex << ph.vaddr
                      << " memsz=0x" << ph.memsz << std::dec << ")." << std::endl;
            return false;
        }

        uint8_t *destBase = scratch ? m_memory.getScratchpad() : m_memory.getRDRAM();
        if (!destBase)
        {
            std::cerr << "ELF segment " << i << " has no destination memory backing." << std::endl;
            return false;
        }

        uint8_t *dest = destBase + physAddr;
        if (ph.filesz > 0u)
        {
            file.seekg(static_cast<std::streamoff>(ph.offset), std::ios::beg);
            if (!file.read(reinterpret_cast<char *>(dest), ph.filesz))
            {
                std::cerr << "Failed to read ELF segment " << i << " payload." << std::endl;
                return false;
            }
        }

        if (ph.memsz > ph.filesz)
        {
            std::memset(dest + ph.filesz, 0, ph.memsz - ph.filesz);
        }

        RUNTIME_LOG("Loading segment: 0x" << std::hex << ph.vaddr
                                          << " - 0x" << (static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz))
                                          << " (filesz: 0x" << ph.filesz
                                          << ", memsz: 0x" << ph.memsz << ")"
                                          << std::dec << std::endl);

        if (!scratch)
        {
            maxLoadedRdramEnd = std::max(maxLoadedRdramEnd, static_cast<uint32_t>(segmentMemEnd));
        }

        if (ph.flags & 0x1u) // PF_X
        {
            const uint64_t execEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.filesz);
            if (execEnd <= std::numeric_limits<uint32_t>::max())
            {
                m_memory.registerCodeRegion(ph.vaddr, static_cast<uint32_t>(execEnd));
            }
        }

        loadedAnySegment = true;
        moduleBase = std::min(moduleBase, ph.vaddr);
        const uint64_t segmentVirtualEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz);
        const uint32_t clampedVirtualEnd =
            (segmentVirtualEnd > std::numeric_limits<uint32_t>::max())
                ? std::numeric_limits<uint32_t>::max()
                : static_cast<uint32_t>(segmentVirtualEnd);
        moduleEnd = std::max(moduleEnd, clampedVirtualEnd);
    }

    if (!loadedAnySegment)
    {
        std::cerr << "ELF contains no loadable PT_LOAD segments." << std::endl;
        return false;
    }

    if (maxLoadedRdramEnd > PS2_RAM_SIZE)
    {
        maxLoadedRdramEnd = PS2_RAM_SIZE;
    }

    const uint32_t paddedEnd = (maxLoadedRdramEnd > (PS2_RAM_SIZE - kGuestHeapSafetyPad))
                                   ? PS2_RAM_SIZE
                                   : (maxLoadedRdramEnd + kGuestHeapSafetyPad);
    const uint32_t suggestedHeapBase = alignGuestHeapValue(paddedEnd, kGuestHeapDefaultAlignment);
    {
        std::lock_guard<std::mutex> lock(m_guestHeapMutex);
        if (!m_guestHeapConfigured)
        {
            const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
            m_guestHeapSuggestedBase = std::min(suggestedHeapBase, hardLimit);
            m_guestHeapBase = m_guestHeapSuggestedBase;
            m_guestHeapEnd = m_guestHeapSuggestedBase;
            m_guestHeapLimit = hardLimit;
        }
    }
    {
        std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
        m_asyncCallbackStackFloor = kAsyncCallbackStackFloor;
        m_asyncCallbackStackTop = kAsyncCallbackStackTop;
    }

    LoadedModule module;
    module.name = elfPath.substr(elfPath.find_last_of("/\\") + 1);
    module.baseAddress = (moduleBase == std::numeric_limits<uint32_t>::max()) ? 0x00100000u : moduleBase;
    module.size = (moduleEnd > module.baseAddress) ? static_cast<size_t>(moduleEnd - module.baseAddress) : 0u;
    module.active = true;

    m_loadedModules.push_back(module);

    uint32_t elfCrc32 = 0u;
    const bool elfCrc32Valid = computeFileCrc32(elfPath, elfCrc32);
    if (!elfCrc32Valid)
    {
        std::cerr << "[ps2xIOP] failed to compute ELF CRC32 for '" << elfPath << "'" << std::endl;
    }
    ps2x::iop::GameIdentity identity;
    identity.elfName = module.name;
    identity.entryPoint = m_cpuContext.pc;
    identity.crc32 = elfCrc32;
    std::string romError;
    if (!m_romDevice.configure(identity, &romError))
    {
        std::cerr << "[ROM0] failed to configure profile: " << romError << std::endl;
        return false;
    }

    m_iopSubsystem->reset();

    ps2_game_overrides::applyMatching(*this,
                                      elfPath,
                                      m_cpuContext.pc,
                                      elfCrc32,
                                      elfCrc32Valid);

    RUNTIME_LOG("ELF file loaded successfully. Entry point: 0x" << std::hex << m_cpuContext.pc << std::dec);
    return true;
}

const PS2Runtime::IoPaths &PS2Runtime::getIoPaths()
{
    return runtimeIoPaths();
}

void PS2Runtime::setIoPaths(const IoPaths &paths)
{
    IoPaths normalized = paths;
    normalized.elfPath = normalizeAbsolutePath(normalized.elfPath);
    normalized.elfDirectory = normalizeAbsolutePath(normalized.elfDirectory);
    normalized.hostRoot = normalizeAbsolutePath(normalized.hostRoot);
    normalized.cdRoot = normalizeAbsolutePath(normalized.cdRoot);
    normalized.mcRoot = normalizeAbsolutePath(normalized.mcRoot);
    normalized.cdImage = normalizeAbsolutePath(normalized.cdImage);

    if (normalized.elfDirectory.empty() && !normalized.elfPath.empty())
    {
        normalized.elfDirectory = normalized.elfPath.parent_path();
    }

    if (normalized.hostRoot.empty())
    {
        normalized.hostRoot = normalized.elfDirectory;
    }
    if (normalized.cdRoot.empty())
    {
        normalized.cdRoot = normalized.elfDirectory;
    }
    if (normalized.mcRoot.empty())
    {
        normalized.mcRoot = normalized.elfDirectory / "mc0";
    }

    runtimeIoPaths() = normalized;
}

void PS2Runtime::configureIoPathsFromElf(const std::string &elfPath)
{
    IoPaths paths = runtimeIoPaths();
    paths.elfPath = normalizeAbsolutePath(std::filesystem::path(elfPath));
    if (!paths.elfPath.empty())
    {
        paths.elfDirectory = paths.elfPath.parent_path();
    }

    if (!paths.elfDirectory.empty())
    {
        paths.hostRoot = paths.elfDirectory;
        paths.cdRoot = paths.elfDirectory;
        paths.mcRoot = paths.elfDirectory / "mc0";
    }
    // PS2X_MC_ROOT=dir/mc0: memory card slot 1 folder (slot 2 is the sibling mc1).
    // Test runs use their own card so they never overwrite the player's saves.
    if (const char *mcRoot = std::getenv("PS2X_MC_ROOT"); mcRoot && mcRoot[0] != '\0')
        paths.mcRoot = normalizeAbsolutePath(std::filesystem::path(mcRoot));

    setIoPaths(paths);
}

namespace
{
    bool generatedFunctionTableSlot(uint32_t address, uint32_t &slot)
    {
        if ((address & 3u) != 0u || g_ps2RecompiledFunctionTableSlotCount == 0u)
        {
            return false;
        }

        if (address < g_ps2RecompiledFunctionTableBase || address >= g_ps2RecompiledFunctionTableEnd)
        {
            return false;
        }

        const uint32_t offset = address - g_ps2RecompiledFunctionTableBase;
        slot = offset >> 2;
        return slot < g_ps2RecompiledFunctionTableSlotCount;
    }
}

bool PS2Runtime::replaceFunction(uint32_t address, RecompiledFunction func)
{
    uint32_t slot = 0u;
    if (!generatedFunctionTableSlot(address, slot))
    {
        std::cerr << "[function-table] cannot replace guest PC 0x" << std::hex << address
                  << ": outside generated dense table [0x" << g_ps2RecompiledFunctionTableBase
                  << ", 0x" << g_ps2RecompiledFunctionTableEnd << ")"
                  << std::dec << std::endl;
        return false;
    }

    g_ps2RecompiledFunctionTable[slot] = func;
    return true;
}

bool PS2Runtime::registerFunction(uint32_t address, RecompiledFunction func)
{
    return replaceFunction(address, func);
}

bool PS2Runtime::hasFunction(uint32_t address) const
{
    uint32_t slot = 0u;
    return generatedFunctionTableSlot(address, slot) && g_ps2RecompiledFunctionTable[slot] != nullptr;
}

const char *describeGuestBranchKind(PS2Runtime::GuestBranchKind kind)
{
    switch (kind)
    {
    case PS2Runtime::GuestBranchKind::DirectJump:
        return "DirectJump";
    case PS2Runtime::GuestBranchKind::DirectCall:
        return "DirectCall";
    case PS2Runtime::GuestBranchKind::IndirectJump:
        return "IndirectJump";
    case PS2Runtime::GuestBranchKind::IndirectCall:
        return "IndirectCall";
    case PS2Runtime::GuestBranchKind::Return:
        return "Return";
    default:
        return "Unknown";
    }
}

PS2Runtime::RecompiledFunction PS2Runtime::lookupFunction(uint32_t address)
{
    pushDispatchPc(address);

    uint32_t slot = 0u;
    if (generatedFunctionTableSlot(address, slot))
    {
        RecompiledFunction fn = g_ps2RecompiledFunctionTable[slot];
        if (fn != nullptr)
        {
            return fn;
        }
    }

    std::cerr << "Error: No exact recompiled function for guest PC 0x" << std::hex << address
              << " tableBase=0x" << g_ps2RecompiledFunctionTableBase
              << " tableEnd=0x" << g_ps2RecompiledFunctionTableEnd
              << " codeRegion=" << (m_memory.isCodeAddress(address) ? "yes" : "no")
              << " trace=" << formatDispatchHistory()
              << std::dec << std::endl;

    static RecompiledFunction missingFunction = [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t badPc = ctx->pc;
        runtime->reportMissingFunction(rdram,
                                       ctx,
                                       badPc,
                                       0u,
                                       PS2Runtime::GuestBranchKind::IndirectJump,
                                       "dispatch");
    };

    return missingFunction;
}

void PS2Runtime::setMissingFunctionPolicy(MissingFunctionPolicy policy)
{
    m_missingFunctionPolicy.store(static_cast<uint32_t>(policy), std::memory_order_release);
}

PS2Runtime::MissingFunctionPolicy PS2Runtime::missingFunctionPolicy() const
{
    return static_cast<MissingFunctionPolicy>(m_missingFunctionPolicy.load(std::memory_order_acquire));
}

void PS2Runtime::resetMissingFunctionReportOnce()
{
    m_missingFunctionReported.store(false, std::memory_order_release);
}

void PS2Runtime::reportMissingFunction(uint8_t *rdram,
                                       R5900Context *ctx,
                                       uint32_t targetPc,
                                       uint32_t sourcePc,
                                       GuestBranchKind kind,
                                       const char *debugName)
{
    const MissingFunctionPolicy policy = missingFunctionPolicy();
    const bool firstReport = !m_missingFunctionReported.exchange(true, std::memory_order_acq_rel);

    const uint32_t pc = ctx->pc;
    const uint32_t ra = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0));
    const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0));
    const uint32_t gp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[28], 0));
    const uint32_t a0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0));
    const uint32_t a1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0));
    const uint32_t a2 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0));
    const uint32_t a3 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0));
    const uint32_t s0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[16], 0));
    const uint32_t s1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[17], 0));
    const uint32_t v0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0));
    const uint32_t v1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0));

    auto readGuestU32At = [rdram](uint32_t addr, uint32_t &out) -> bool
    {
        // TODO this !rdram exist only because of test fix those test later
        if (!rdram || addr > PS2_RAM_SIZE - sizeof(uint32_t))
        {
            out = 0u;
            return false;
        }

        std::memcpy(&out, rdram + addr, sizeof(uint32_t));
        return true;
    };

    auto readGuestU32Offset = [&readGuestU32At](uint32_t base, uint32_t offset, uint32_t &out) -> bool
    {
        if (base > PS2_RAM_SIZE - sizeof(uint32_t) || offset > PS2_RAM_SIZE - sizeof(uint32_t) - base)
        {
            out = 0u;
            return false;
        }

        return readGuestU32At(base + offset, out);
    };

    uint32_t a0Word0 = 0u;
    uint32_t a0Word4 = 0u;
    uint32_t a0Word8 = 0u;
    uint32_t a0WordC = 0u;
    const bool a0Readable =
        readGuestU32Offset(a0, 0x00u, a0Word0) &&
        readGuestU32Offset(a0, 0x04u, a0Word4) &&
        readGuestU32Offset(a0, 0x08u, a0Word8) &&
        readGuestU32Offset(a0, 0x0cu, a0WordC);

    uint32_t s0Word0 = 0u;
    uint32_t s0Word4 = 0u;
    uint32_t s0Word8 = 0u;
    uint32_t s0WordC = 0u;
    const bool s0Readable =
        readGuestU32Offset(s0, 0x00u, s0Word0) &&
        readGuestU32Offset(s0, 0x04u, s0Word4) &&
        readGuestU32Offset(s0, 0x08u, s0Word8) &&
        readGuestU32Offset(s0, 0x0cu, s0WordC);

    uint32_t recordWord0 = 0u;
    uint32_t recordWord4 = 0u;
    uint32_t recordWord8 = 0u;
    uint32_t recordWordC = 0u;
    const bool recordReadable =
        s0Readable && s0Word4 != 0u &&
        readGuestU32Offset(s0Word4, 0x00u, recordWord0) &&
        readGuestU32Offset(s0Word4, 0x04u, recordWord4) &&
        readGuestU32Offset(s0Word4, 0x08u, recordWord8) &&
        readGuestU32Offset(s0Word4, 0x0cu, recordWordC);

    uint32_t vtableSlot0 = 0u;
    uint32_t vtableSlot4 = 0u;
    uint32_t vtableSlot8 = 0u;
    uint32_t vtableSlotC = 0u;
    const bool vtableReadable =
        a0Readable && a0Word0 != 0u &&
        readGuestU32Offset(a0Word0, 0x00u, vtableSlot0) &&
        readGuestU32Offset(a0Word0, 0x04u, vtableSlot4) &&
        readGuestU32Offset(a0Word0, 0x08u, vtableSlot8) &&
        readGuestU32Offset(a0Word0, 0x0cu, vtableSlotC);

    if (firstReport)
    {
        std::ostringstream oss;
        oss << "[guest-branch:missing-target] kind=" << describeGuestBranchKind(kind)
            << " op=" << (debugName ? debugName : "<unknown>")
            << " source=0x" << std::hex << sourcePc
            << " target=0x" << targetPc
            << " pc=0x" << pc
            << " ra=0x" << ra
            << " sp=0x" << sp
            << " gp=0x" << gp
            << " a0=0x" << a0
            << " a1=0x" << a1
            << " a2=0x" << a2
            << " a3=0x" << a3
            << " s0=0x" << s0
            << " s1=0x" << s1
            << " v0=0x" << v0
            << " v1=0x" << v1
            << " a0Readable=" << (a0Readable ? "yes" : "no")
            << " a0[0]=0x" << a0Word0
            << " a0[4]=0x" << a0Word4
            << " a0[8]=0x" << a0Word8
            << " a0[c]=0x" << a0WordC
            << " s0Readable=" << (s0Readable ? "yes" : "no")
            << " s0[0]=0x" << s0Word0
            << " s0[4]=0x" << s0Word4
            << " s0[8]=0x" << s0Word8
            << " s0[c]=0x" << s0WordC
            << " recordReadable=" << (recordReadable ? "yes" : "no")
            << " record[0]=0x" << recordWord0
            << " record[4]=0x" << recordWord4
            << " record[8]=0x" << recordWord8
            << " record[c]=0x" << recordWordC
            << " vtableReadable=" << (vtableReadable ? "yes" : "no")
            << " vtbl[0]=0x" << vtableSlot0
            << " vtbl[4]=0x" << vtableSlot4
            << " vtbl[8]=0x" << vtableSlot8
            << " vtbl[c]=0x" << vtableSlotC
            << " codeRegion=" << (m_memory.isCodeAddress(targetPc) ? "yes" : "no")
            << " policy=" << static_cast<uint32_t>(policy)
            << " trace=" << formatDispatchHistory()
            << std::dec;

        // Diagnostic: code addresses saved on the guest stack (a rough call
        // stack), and RenderWare's engine state (Manhunt: 0x5ea3b8; +0x140
        // memory hook, +0x14c initialised flag).
        {
            const uint32_t sp = getRegU32(ctx, 29);
            oss << " stack:";
            int found = 0;
            for (uint32_t off = 0; off < 0x800u && found < 24; off += 4u)
            {
                uint32_t word = 0u;
                if (readGuestU32Offset(sp, off, word) && word >= 0x00100000u && word < 0x0045a588u && (word & 3u) == 0u)
                {
                    oss << " " << std::hex << word << "@+" << off << std::dec;
                    ++found;
                }
            }
            uint32_t hook = 0u, initFlag = 0u;
            readGuestU32Offset(0x005ea3b8u, 0x140u, hook);
            readGuestU32Offset(0x005ea3b8u, 0x14cu, initFlag);
            oss << " rwHook140=0x" << std::hex << hook << " rwInit14c=0x" << initFlag << std::dec;
        }

        static std::mutex s_missingFunctionLogMutex;
        {
            std::lock_guard<std::mutex> lock(s_missingFunctionLogMutex);
            std::cerr << oss.str() << std::endl;
        }
    }

    if (firstReport && policy == MissingFunctionPolicy::BreakOnce)
    {
#if defined(_MSC_VER)
        __debugbreak();
#endif // TODO others breakpoints
    }

    if (ctx)
    {
        ctx->pc = targetPc;
    }

    if (policy == MissingFunctionPolicy::Stop)
    {
        requestStop();
    }
}

double ps2xHostSeconds(); // ps2_pad.cpp: seconds since the runner started

// Counts every time generated code starts unwinding to the scheduler: a
// checkpoint that fires (EeScheduler::checkpointDue), a jump out of the
// current function, a missing target. dispatchGuestBranch compares it across
// a call: if it moved, the callee did not return, it is being suspended.
uint64_t g_eeGuestUnwinds = 0u;

bool PS2Runtime::dispatchGuestBranch(uint8_t *rdram,
                                     R5900Context *ctx,
                                     uint32_t targetPc,
                                     uint32_t sourcePc,
                                     uint32_t fallthroughPc,
                                     GuestBranchKind kind,
                                     const char *debugName)
{
    ctx->pc = targetPc;
    const bool isCall = (kind == GuestBranchKind::DirectCall || kind == GuestBranchKind::IndirectCall);

    // PS2X_CALLPROFILE=START:SECONDS counts guest calls (target, and the most
    // frequent caller of each) during that window of host time after boot,
    // then prints the 120 most called functions. Diagnostic only.
    {
        struct CallProfile
        {
            bool enabled = false;
            double start = 0.0;
            double length = 0.0;
            bool done = false;
            std::unordered_map<uint32_t, uint64_t> counts;
            std::unordered_map<uint64_t, uint64_t> pairs;
        };
        static CallProfile s_profile = []()
        {
            CallProfile profile;
            if (const char *text = std::getenv("PS2X_CALLPROFILE"))
            {
                profile.enabled = std::sscanf(text, "%lf:%lf", &profile.start, &profile.length) == 2;
            }
            return profile;
        }();
        if (g_transferTraceOn)
        {
            static const char *const s_kinds[] = {"call", "icall", "jump", "ijump", "return"};
            const int k = kind == GuestBranchKind::DirectCall ? 0 : kind == GuestBranchKind::IndirectCall ? 1
                                                            : kind == GuestBranchKind::DirectJump  ? 2
                                                            : kind == GuestBranchKind::IndirectJump ? 3 : 4;
            ps2xTransferTrace(s_kinds[k], sourcePc, targetPc, ctx);
        }
        // A watchdog (PS2X_PAD_TRACE) can ask for a 3 s profile from now.
        if (g_callProfileRequest.load(std::memory_order_relaxed) && g_callProfileRequest.exchange(false))
        {
            g_loopProfileOn.store(true, std::memory_order_relaxed);
            s_profile.enabled = true;
            s_profile.done = false;
            s_profile.start = ps2xHostSeconds();
            s_profile.length = 3.0;
            s_profile.counts.clear();
            s_profile.pairs.clear();
        }
        if (s_profile.enabled && !s_profile.done && isCall)
        {
            const double now = ps2xHostSeconds();
            if (now >= s_profile.start && now < s_profile.start + s_profile.length)
            {
                if (!g_loopProfileOn.load(std::memory_order_relaxed))
                    g_loopProfileOn.store(true, std::memory_order_relaxed); // PS2X_CALLPROFILE windows
                ++s_profile.counts[targetPc];
                ++s_profile.pairs[(static_cast<uint64_t>(targetPc) << 32) | sourcePc];
            }
            else if (now >= s_profile.start + s_profile.length)
            {
                s_profile.done = true;
                std::vector<std::pair<uint32_t, uint64_t>> ranked(s_profile.counts.begin(), s_profile.counts.end());
                std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b)
                          { return a.second > b.second; });
                std::unordered_map<uint32_t, std::pair<uint32_t, uint64_t>> topCaller;
                for (const auto &[key, count] : s_profile.pairs)
                {
                    const uint32_t target = static_cast<uint32_t>(key >> 32);
                    auto &best = topCaller[target];
                    if (count > best.second)
                        best = {static_cast<uint32_t>(key), count};
                }
                g_loopProfileOn.store(false, std::memory_order_relaxed);
                ps2xPrintLoopProfile();
                std::cerr << "[callprofile] " << ranked.size() << " functions called in "
                          << s_profile.length << " s:" << std::endl;
                for (size_t i = 0; i < ranked.size() && i < 120u; ++i)
                {
                    std::cerr << "[callprofile] 0x" << std::hex << ranked[i].first << std::dec
                              << " calls=" << ranked[i].second
                              << " from=0x" << std::hex << topCaller[ranked[i].first].first << std::dec << std::endl;
                }
                // Every distinct function called, sorted by address, for comparisons.
                std::vector<uint32_t> all;
                for (const auto &[target, count] : s_profile.counts)
                    all.push_back(target);
                std::sort(all.begin(), all.end());
                std::ostringstream list;
                list << "[callprofile:all]" << std::hex;
                for (const uint32_t target : all)
                    list << " " << target;
                std::cerr << list.str() << std::endl;
                // Every caller -> callee pair with its count (callee:caller:count).
                std::vector<std::pair<uint64_t, uint64_t>> pairs(s_profile.pairs.begin(), s_profile.pairs.end());
                std::sort(pairs.begin(), pairs.end());
                std::ostringstream pairList;
                pairList << "[callprofile:pairs]" << std::hex;
                for (const auto &[key, count] : pairs)
                    pairList << " " << static_cast<uint32_t>(key >> 32) << ":" << static_cast<uint32_t>(key) << ":" << std::dec << count << std::hex;
                std::cerr << pairList.str() << std::endl;
            }
        }
    }

    // Every inter-function transfer is also a deterministic EE safe point.
    // Backward edges inside generated functions use eeCheckpointDue(), while
    // this charge bounds straight-line call chains that have no local loop.
    if (m_eeScheduler && m_eeScheduler->checkpointDue(EeScheduler::kGuestDispatchCycles))
    {
        return false;
    }

    if (!isCall)
    {
        if (!hasFunction(targetPc))
        {
            reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);
        }

        ctx->pc = targetPc;
        ++g_eeGuestUnwinds;
        return false;
    }

    if (!hasFunction(targetPc))
    {
        reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);

        const MissingFunctionPolicy policy = missingFunctionPolicy();

        if (policy == MissingFunctionPolicy::SkipCallDebug && isCall)
        {
            ctx->pc = fallthroughPc;
            return true;
        }

        if (policy == MissingFunctionPolicy::ContinueToTarget)
        {
            ctx->pc = targetPc;
            ++g_eeGuestUnwinds;
            // if you need the app to keep open to open debug pannel change this to false
            return false;
        }

        ++g_eeGuestUnwinds;
        return false;
    }

    RecompiledFunction targetFn = lookupFunction(targetPc);
    const uint32_t entryPc = ctx->pc;
    const uint64_t unwindsBefore = g_eeGuestUnwinds;
    targetFn(rdram, ctx, this);

    if (isStopRequested() || ctx->pc == 0u)
    {
        return false;
    }

    // The callee is being suspended (a checkpoint fired or it jumped away
    // somewhere below): pass the unwind on, whatever pc says. pc can equal
    // this call's own target or return address by coincidence: Manhunt's
    // packet builders 0x432ae8 and 0x4324e8 call each other, and a deferred
    // inner call to 0x432ae8 left pc == 0x432ae8, which the outer call to
    // 0x432ae8 took for "returned", running on with the inner frame's stack
    // (the game then kept presenting the same frame, input dead).
    if (g_eeGuestUnwinds != unwindsBefore)
    {
        return false;
    }

    // A host override that returned without setting pc: continue after the call.
    if (ctx->pc == entryPc)
    {
        ctx->pc = fallthroughPc;
    }

    return ctx->pc == fallthroughPc;
}

void PS2Runtime::SignalException(R5900Context *ctx, PS2Exception exception)
{
    if (exception == EXCEPTION_INTEGER_OVERFLOW)
    {
        HandleIntegerOverflow(ctx);
        return;
    }

    raiseCop0Exception(ctx, static_cast<uint32_t>(exception),
                       exception == EXCEPTION_TLB_REFILL);
}

void PS2Runtime::executeVU0Microprogram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    (void)rdram;

    uint8_t *const vu0Code = m_memory.getVU0Code();
    uint8_t *const vu0Data = m_memory.getVU0Data();
    const uint32_t startPC = address & ~0x7u;

    if (!vu0Code || !vu0Data || startPC + 8u > PS2_VU0_CODE_SIZE)
    {
        seedVu0IdleSuccess(ctx);
        return;
    }

    m_vu0.reset();
    copyVu0ContextToState(ctx, m_vu0.state());
    m_vu0.execute(vu0Code, PS2_VU0_CODE_SIZE,
                  vu0Data, PS2_VU0_DATA_SIZE,
                  m_gs, &m_memory,
                  startPC, 0u, ctx->vu0_itop, 4096);
    copyVu0StateToContext(m_vu0.state(), ctx);
}

void PS2Runtime::vu0StartMicroProgram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    // VCALLMS and VCALLMSR both route here.
    executeVU0Microprogram(rdram, ctx, address);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx)
{
    handleSyscall(rdram, ctx, 0);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx, uint32_t encodedSyscallId)
{
    if (ctx->in_delay_slot)
    {
        throw std::runtime_error("Attempted to execute a syscall inside a branch delay slot! "
                                 "This breaks the atomic basic block model and is structurally unsupported by the emulator.");
    }

    const uint32_t syscallId = (encodedSyscallId != 0u)
                                   ? encodedSyscallId
                                   : getRegU32(ctx, 3); // $v1 / $3 is the EE kernel syscall number

    if (ps2_syscalls::dispatchNumericSyscall(syscallId, rdram, ctx, this))
    {
        return;
    }

    // God help you
    ps2_syscalls::TODO(rdram, ctx, this, encodedSyscallId);
}

void PS2Runtime::handleBreak(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_BREAKPOINT);
}

void PS2Runtime::drainCompletedDmacHandlers(uint8_t *rdram)
{
    for (uint32_t cause : m_memory.consumeCompletedDmacCauses())
    {
        ps2_syscalls::dispatchDmacHandlersForCause(rdram, this, cause);
    }
}

void PS2Runtime::handleTrap(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_TRAP);
}

void PS2Runtime::handleTLBR(uint8_t *rdram, R5900Context *ctx)
{
    uint32_t vpn = 0;
    uint32_t pfn = 0;
    uint32_t mask = 0;
    bool valid = false;

    const uint32_t index = ctx->cop0_index & 0x3Fu;
    if (!m_memory.tlbRead(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Preserve low ASID bits in EntryHi.
    ctx->cop0_entryhi = (ctx->cop0_entryhi & 0x00000FFFu) | (vpn & 0xFFFFF000u);
    ctx->cop0_entrylo0 = (ctx->cop0_entrylo0 & ~0x03FFFFC2u) |
                         ((pfn & 0x000FFFFFu) << 6) |
                         (valid ? 0x2u : 0u);
    ctx->cop0_pagemask = mask & 0x01FFE000u;
}

void PS2Runtime::handleTLBWI(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t index = ctx->cop0_index & 0x3Fu;
    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
    }
}

void PS2Runtime::handleTLBWR(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t entryCount = static_cast<uint32_t>(m_memory.tlbEntryCount());
    if (entryCount == 0)
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    const uint32_t wired = std::min(ctx->cop0_wired, entryCount - 1);
    uint32_t random = ctx->cop0_random % entryCount;
    if (random < wired)
    {
        random = wired;
    }

    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(random, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Keep COP0 bookkeeping in sync with the selected slot.
    ctx->cop0_index = (ctx->cop0_index & ~0x3Fu) | (random & 0x3Fu);
    ctx->cop0_random = (random <= wired) ? (entryCount - 1) : (random - 1);
}

void PS2Runtime::handleTLBP(uint8_t *rdram, R5900Context *ctx)
{
    const int32_t index = m_memory.tlbProbe(ctx->cop0_entryhi & 0xFFFFF000u);
    if (index >= 0)
    {
        ctx->cop0_index = (ctx->cop0_index & ~0x8000003Fu) |
                          (static_cast<uint32_t>(index) & 0x3Fu);
    }
    else
    {
        // MIPS sets probe failure bit (P) in Index[31].
        ctx->cop0_index |= 0x80000000u;
    }
}

void PS2Runtime::clearLLBit(R5900Context *ctx)
{
    // LL/SC reservation is tracked separately from COP0 Status.
    ctx->llbit = 0;
    ctx->lladdr = 0;
}

uint32_t PS2Runtime::alignGuestHeapValue(uint32_t value, uint32_t alignment)
{
    if (alignment == 0)
    {
        return value;
    }

    const uint32_t mask = alignment - 1u;
    if (value > (std::numeric_limits<uint32_t>::max() - mask))
    {
        return std::numeric_limits<uint32_t>::max();
    }
    return (value + mask) & ~mask;
}

bool PS2Runtime::isGuestHeapAlignmentValid(uint32_t alignment)
{
    return alignment != 0u && (alignment & (alignment - 1u)) == 0u;
}

uint32_t PS2Runtime::normalizeGuestHeapAlignment(uint32_t alignment)
{
    if (!isGuestHeapAlignmentValid(alignment))
    {
        return kGuestHeapDefaultAlignment;
    }
    return std::max(alignment, kGuestHeapDefaultAlignment);
}

uint32_t PS2Runtime::clampGuestHeapBase(uint32_t guestBase) const
{
    uint32_t normalized = guestBase;
    if (normalized >= PS2_RAM_SIZE)
    {
        normalized &= PS2_RAM_MASK;
    }
    const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    return std::min(normalized, hardLimit);
}

uint32_t PS2Runtime::clampGuestHeapLimit(uint32_t guestLimit) const
{
    const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    if (guestLimit == 0u || guestLimit > hardLimit)
    {
        return hardLimit;
    }
    return guestLimit;
}

void PS2Runtime::resetGuestHeapLocked(uint32_t guestBase, uint32_t guestLimit)
{
    uint32_t base = alignGuestHeapValue(clampGuestHeapBase(guestBase), kGuestHeapDefaultAlignment);
    uint32_t limit = clampGuestHeapLimit(guestLimit);
    if (base == 0u)
    {
        const uint32_t fallbackBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
        base = alignGuestHeapValue(clampGuestHeapBase(fallbackBase), kGuestHeapDefaultAlignment);
    }

    if (limit <= base)
    {
        base = alignGuestHeapValue(clampGuestHeapBase(m_guestHeapSuggestedBase), kGuestHeapDefaultAlignment);
        limit = clampGuestHeapLimit(0u);
    }

    if (limit <= base)
    {
        base = 0u;
        limit = 0u;
    }

    m_guestHeapBlocks.clear();
    if (limit > base)
    {
        m_guestHeapBlocks.push_back({base, limit - base, true});
    }

    m_guestHeapBase = base;
    m_guestHeapEnd = base;
    m_guestHeapLimit = limit;
    m_guestHeapConfigured = true;
}

void PS2Runtime::ensureGuestHeapInitializedLocked()
{
    if (m_guestHeapConfigured)
    {
        return;
    }

    const uint32_t suggested = (m_guestHeapSuggestedBase == 0u) ? kGuestHeapDefaultBase : m_guestHeapSuggestedBase;
    resetGuestHeapLocked(suggested, clampGuestHeapLimit(0u));
}

int32_t PS2Runtime::findGuestHeapBlockIndexLocked(uint32_t guestAddr) const
{
    const uint32_t normalizedAddr = guestAddr & PS2_RAM_MASK;
    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock &block = m_guestHeapBlocks[i];
        if (!block.free && block.addr == normalizedAddr)
        {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

uint32_t PS2Runtime::allocateGuestBlockLocked(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    if (size > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock block = m_guestHeapBlocks[i];
        if (!block.free)
        {
            continue;
        }

        const uint64_t blockStart = block.addr;
        const uint64_t blockEnd = blockStart + static_cast<uint64_t>(block.size);
        const uint32_t alignedAddr = alignGuestHeapValue(block.addr, normalizedAlignment);
        if (alignedAddr < block.addr)
        {
            continue;
        }

        const uint64_t alignedStart = alignedAddr;
        if (alignedStart > blockEnd)
        {
            continue;
        }

        const uint64_t allocEnd = alignedStart + static_cast<uint64_t>(allocSize);
        if (allocEnd > blockEnd)
        {
            continue;
        }

        const uint32_t prefixSize = static_cast<uint32_t>(alignedStart - blockStart);
        const uint32_t suffixSize = static_cast<uint32_t>(blockEnd - allocEnd);

        std::vector<GuestHeapBlock> replacement;
        replacement.reserve(3);
        if (prefixSize > 0u)
        {
            replacement.push_back({block.addr, prefixSize, true});
        }
        replacement.push_back({alignedAddr, allocSize, false});
        if (suffixSize > 0u)
        {
            replacement.push_back({static_cast<uint32_t>(allocEnd), suffixSize, true});
        }

        m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
        m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i),
                                 replacement.begin(),
                                 replacement.end());

        m_guestHeapEnd = std::max(m_guestHeapEnd, static_cast<uint32_t>(allocEnd));
        return alignedAddr;
    }

    return 0u;
}

void PS2Runtime::coalesceGuestHeapLocked()
{
    if (m_guestHeapBlocks.empty())
    {
        return;
    }

    size_t i = 1;
    while (i < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &prev = m_guestHeapBlocks[i - 1];
        GuestHeapBlock &curr = m_guestHeapBlocks[i];
        const uint64_t prevEnd = static_cast<uint64_t>(prev.addr) + static_cast<uint64_t>(prev.size);
        if (prev.free && curr.free && prevEnd == curr.addr)
        {
            prev.size += curr.size;
            m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
}

void PS2Runtime::freeGuestBlockLocked(uint32_t guestAddr)
{
    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return;
    }

    m_guestHeapBlocks[static_cast<size_t>(index)].free = true;
    coalesceGuestHeapLocked();
}

void PS2Runtime::configureGuestHeap(uint32_t guestBase, uint32_t guestLimit)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    uint32_t normalizedBase = alignGuestHeapValue(clampGuestHeapBase(guestBase), kGuestHeapDefaultAlignment);
    if (normalizedBase == 0u)
    {
        normalizedBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
    }
    m_guestHeapSuggestedBase = normalizedBase;
    resetGuestHeapLocked(normalizedBase, guestLimit);
}

uint32_t PS2Runtime::guestMalloc(uint32_t size, uint32_t alignment)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    return allocateGuestBlockLocked(size, alignment);
}

uint32_t PS2Runtime::guestCalloc(uint32_t count, uint32_t size, uint32_t alignment)
{
    if (count == 0u || size == 0u)
    {
        return 0u;
    }
    if (count > (std::numeric_limits<uint32_t>::max() / size))
    {
        return 0u;
    }

    const uint32_t totalSize = count * size;
    const uint32_t guestAddr = guestMalloc(totalSize, alignment);
    if (guestAddr != 0u)
    {
        uint8_t *rdram = m_memory.getRDRAM();
        if (rdram)
        {
            uint32_t physAddr = guestAddr & PS2_RAM_MASK;
            if (physAddr + totalSize <= PS2_RAM_SIZE)
                std::memset(rdram + physAddr, 0, totalSize);
        }
    }

    return guestAddr;
}

uint32_t PS2Runtime::guestRealloc(uint32_t guestAddr, uint32_t newSize, uint32_t alignment)
{
    if (guestAddr == 0u)
    {
        return guestMalloc(newSize, alignment);
    }
    if (newSize == 0u)
    {
        guestFree(guestAddr);
        return 0u;
    }

    if (newSize > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t requestedSize = alignGuestHeapValue(newSize, kGuestHeapDefaultAlignment);

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();

    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return 0u;
    }

    const size_t blockIndex = static_cast<size_t>(index);
    const uint32_t oldAddr = m_guestHeapBlocks[blockIndex].addr;
    const uint32_t oldSize = m_guestHeapBlocks[blockIndex].size;

    if (requestedSize <= oldSize)
    {
        if (requestedSize < oldSize)
        {
            const uint32_t tailAddr = oldAddr + requestedSize;
            const uint32_t tailSize = oldSize - requestedSize;
            m_guestHeapBlocks[blockIndex].size = requestedSize;
            m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u),
                                     GuestHeapBlock{tailAddr, tailSize, true});
            coalesceGuestHeapLocked();
        }
        return oldAddr;
    }

    if (blockIndex + 1u < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &next = m_guestHeapBlocks[blockIndex + 1u];
        const uint64_t blockEnd = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].addr) +
                                  static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size);
        if (next.free && blockEnd == next.addr)
        {
            const uint64_t combined = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size) +
                                      static_cast<uint64_t>(next.size);
            if (combined >= requestedSize)
            {
                const uint32_t extraNeeded = requestedSize - m_guestHeapBlocks[blockIndex].size;
                m_guestHeapBlocks[blockIndex].size = requestedSize;
                if (next.size == extraNeeded)
                {
                    m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u));
                }
                else
                {
                    next.addr += extraNeeded;
                    next.size -= extraNeeded;
                }
                m_guestHeapEnd = std::max(m_guestHeapEnd, oldAddr + requestedSize);
                return oldAddr;
            }
        }
    }

    const uint32_t newAddr = allocateGuestBlockLocked(newSize, normalizedAlignment);
    if (newAddr == 0u)
    {
        return 0u;
    }

    uint8_t *rdram = m_memory.getRDRAM();
    if (rdram)
    {
        const uint32_t copyBytes = std::min(oldSize, newSize);
        uint32_t dstPhys = newAddr & PS2_RAM_MASK;
        uint32_t srcPhys = oldAddr & PS2_RAM_MASK;
        if (dstPhys + copyBytes <= PS2_RAM_SIZE && srcPhys + copyBytes <= PS2_RAM_SIZE)
            std::memmove(rdram + dstPhys, rdram + srcPhys, copyBytes);
    }

    freeGuestBlockLocked(oldAddr);
    return newAddr;
}

namespace
{
    // First-fit allocator over the runtime's private guest arena, for buffers
    // the runtime itself needs in guest memory (SIF packets, IOP host buffers,
    // MPEG callback data), so they never compete with the game's heap.
    std::mutex g_privateArenaMutex;
    std::map<uint32_t, uint32_t> g_privateArenaFree{{kRuntimePrivateArenaBase, kRuntimePrivateArenaEnd - kRuntimePrivateArenaBase}};
    std::map<uint32_t, uint32_t> g_privateArenaUsed;
}

uint32_t ps2PrivateMalloc(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
        return 0u;
    const uint32_t align = (alignment < 16u || (alignment & (alignment - 1u)) != 0u) ? 16u : alignment;
    const uint32_t need = (size + 15u) & ~15u;
    std::lock_guard<std::mutex> lock(g_privateArenaMutex);
    for (auto it = g_privateArenaFree.begin(); it != g_privateArenaFree.end(); ++it)
    {
        const uint32_t start = it->first, length = it->second;
        const uint32_t aligned = (start + align - 1u) & ~(align - 1u);
        if (aligned < start || aligned - start + static_cast<uint64_t>(need) > length)
            continue;
        const uint32_t end = start + length;
        g_privateArenaFree.erase(it);
        if (aligned > start)
            g_privateArenaFree[start] = aligned - start;
        if (aligned + need < end)
            g_privateArenaFree[aligned + need] = end - (aligned + need);
        g_privateArenaUsed[aligned] = need;
        return aligned;
    }
    return 0u;
}

bool ps2PrivateFree(uint32_t guestAddr)
{
    const uint32_t addr = guestAddr & PS2_RAM_MASK;
    if (addr < kRuntimePrivateArenaBase || addr >= kRuntimePrivateArenaEnd)
        return false;
    std::lock_guard<std::mutex> lock(g_privateArenaMutex);
    auto used = g_privateArenaUsed.find(addr);
    if (used == g_privateArenaUsed.end())
        return true;   // ours, but not live: ignore a double free
    uint32_t start = addr, length = used->second;
    g_privateArenaUsed.erase(used);
    auto next = g_privateArenaFree.lower_bound(start);
    if (next != g_privateArenaFree.end() && next->first == start + length)
    {
        length += next->second;
        next = g_privateArenaFree.erase(next);
    }
    if (next != g_privateArenaFree.begin())
    {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start)
        {
            start = prev->first;
            length += prev->second;
            g_privateArenaFree.erase(prev);
        }
    }
    g_privateArenaFree[start] = length;
    return true;
}

void PS2Runtime::guestFree(uint32_t guestAddr)
{
    if (guestAddr == 0u)
    {
        return;
    }
    if (ps2PrivateFree(guestAddr))
    {
        return;
    }

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    freeGuestBlockLocked(guestAddr);
}

uint32_t PS2Runtime::guestHeapBase() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_guestHeapConfigured ? m_guestHeapBase : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::guestHeapEnd() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_guestHeapConfigured ? m_guestHeapEnd : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::guestHeapLimit() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_guestHeapConfigured ? m_guestHeapLimit : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::reserveAsyncCallbackStack(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
    uint32_t top = m_asyncCallbackStackTop;
    if (top > PS2_RAM_SIZE)
    {
        top = PS2_RAM_SIZE;
    }
    top &= ~(kGuestHeapDefaultAlignment - 1u);

    if (top <= allocSize)
    {
        return 0u;
    }

    uint32_t base = top - allocSize;
    base &= ~(normalizedAlignment - 1u);
    if (base < m_asyncCallbackStackFloor || base >= top)
    {
        return 0u;
    }

    m_asyncCallbackStackTop = base;
    return top - 0x10u;
}

uint8_t PS2Runtime::Load8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read8(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint16_t PS2Runtime::Load16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read16(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint32_t PS2Runtime::Load32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read32(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint64_t PS2Runtime::Load64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read64(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

__m128i PS2Runtime::Load128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read128(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return _mm_setzero_si128();
    }
}

void PS2Runtime::Store8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint8_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 1u, value, 0u, "WRITE8", ctx);
    try
    {
        m_memory.write8(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint16_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 2u, value, 0u, "WRITE16", ctx);
    try
    {
        m_memory.write16(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

// PS2X_VU1PROGLOG=start:seconds also logs who starts VIF1/GIF DMA (pc, ra).
bool ps2xDmaKickLogActive()
{
    {
        static const std::pair<double, double> window = []()
        {
            double a = -1.0, b = 0.0;
            if (const char *text = std::getenv("PS2X_VU1PROGLOG"))
                std::sscanf(text, "%lf:%lf", &a, &b);
            return std::make_pair(a, b);
        }();
        if (window.first < 0.0)
            return false;
        const double now = ps2xHostSeconds();
        return now >= window.first && now < window.first + window.second;
    }
}

void PS2Runtime::Store32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint32_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 4u, value, 0u, "WRITE32", ctx);
    if ((vaddr == 0x10009000u || vaddr == 0x1000A000u) && (value & 0x100u) != 0u && ps2xDmaKickLogActive())
        std::fprintf(stderr, "[vu1prog] KICK %s chcr=%x tadr=%x madr=%x pc=%x ra=%x\n", vaddr == 0x10009000u ? "VIF1" : "GIF",
                     value, m_memory.readIORegister(vaddr + 0x30u), m_memory.readIORegister(vaddr + 0x10u), ctx ? ctx->pc : 0u,
                     ctx ? getRegU32(ctx, 31) : 0u);
    try
    {
        m_memory.write32(vaddr, value);
        drainCompletedDmacHandlers(rdram);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint64_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 8u, value, 0u, "WRITE64", ctx);
    try
    {
        m_memory.write64(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, __m128i value)
{
    alignas(16) uint64_t _parts[2];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(_parts), value);
    ps2TraceGuestWrite(rdram, vaddr, 16u, _parts[0], _parts[1], "WRITE128", ctx);
    try
    {
        m_memory.write128(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::kickGifDmaChainFromMMIO(uint8_t *rdram,
                                         R5900Context *ctx,
                                         uint32_t dPcrValue,
                                         uint32_t dStatValue,
                                         uint32_t tadr,
                                         uint32_t chcr)
{
    constexpr uint32_t D_PCR = 0x1000E020u;
    constexpr uint32_t D_STAT = 0x1000E010u;
    constexpr uint32_t GIF_TADR = 0x1000A030u;
    constexpr uint32_t GIF_CHCR = 0x1000A000u;

    ps2TraceGuestWrite(rdram, D_PCR, 4u, dPcrValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_PCR, dPcrValue);
    ps2TraceGuestWrite(rdram, D_STAT, 4u, dStatValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_STAT, dStatValue);
    ps2TraceGuestWrite(rdram, GIF_TADR, 4u, tadr, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(GIF_TADR, tadr);
    ps2TraceGuestWrite(rdram, GIF_CHCR, 4u, chcr, 0u, "WRITE32", ctx);
    if (m_memory.tryProcessNativeGifImageUploadChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    if (m_memory.tryProcessNativeGifPackedChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    m_memory.writeIORegister(GIF_CHCR, chcr);
    m_memory.processPendingTransfers();
    drainCompletedDmacHandlers(rdram);
}

void PS2Runtime::requestStop()
{
    m_stopRequested.store(true, std::memory_order_relaxed);
    if (m_eeScheduler)
    {
        m_eeScheduler->requestStop();
    }
}

bool PS2Runtime::isStopRequested() const
{
    return m_stopRequested.load(std::memory_order_relaxed);
}

EeScheduler &PS2Runtime::eeScheduler()
{
    return *m_eeScheduler;
}

const EeScheduler &PS2Runtime::eeScheduler() const
{
    return *m_eeScheduler;
}

void PS2Runtime::postEeEvent(EeEvent event)
{
    m_eeScheduler->postEvent(event);
}

bool PS2Runtime::eeCheckpointDue(uint32_t cycles) noexcept
{
    return m_eeScheduler->checkpointDue(cycles);
}

[[noreturn]] void PS2Runtime::eeWaitVSyncTicks(uint32_t ticks, uint32_t resumePc)
{
    const uint64_t currentTick = m_eeScheduler->currentVSyncTick();
    const uint64_t waitTicks = std::max<uint64_t>(1u, ticks);
    m_eeScheduler->waitVSyncThenResume(currentTick + waitTicks - 1u, resumePc);
}

void PS2Runtime::addEeExitHandler(int threadId, uint32_t function, uint32_t argument)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    m_eeExitHandlers[threadId].push_back({function, argument});
}

std::vector<PS2Runtime::EeExitHandlerRegistration> PS2Runtime::takeEeExitHandlers(int threadId)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    auto it = m_eeExitHandlers.find(threadId);
    if (it == m_eeExitHandlers.end())
    {
        return {};
    }
    auto handlers = std::move(it->second);
    m_eeExitHandlers.erase(it);
    return handlers;
}

void PS2Runtime::removeEeExitHandlers(int threadId)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    m_eeExitHandlers.erase(threadId);
}

bool PS2Runtime::findEeSyscallOverride(uint32_t syscallNumber, uint32_t &handler) const
{
    std::lock_guard lock(m_eeKernelStateMutex);
    const auto it = m_eeSyscallOverrides.find(syscallNumber);
    if (it == m_eeSyscallOverrides.end())
    {
        return false;
    }
    handler = it->second;
    return true;
}

void PS2Runtime::setEeSyscallOverride(uint8_t *rdram, uint32_t syscallNumber, uint32_t handler)
{
    constexpr uint32_t kTableBase = 0x80011F80u & 0x1FFFFFFFu;
    constexpr uint32_t kMirrorLimit = 0x00080000u;
    const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(syscallNumber)) * 4;
    const int64_t address = static_cast<int64_t>(kTableBase) + offset;

    std::lock_guard lock(m_eeKernelStateMutex);
    if (handler == 0u)
    {
        m_eeSyscallOverrides.erase(syscallNumber);
    }
    else
    {
        m_eeSyscallOverrides[syscallNumber] = handler;
    }
    if (!rdram || address < 0 || address + 4 > kMirrorLimit)
    {
        return;
    }
    const uint32_t guestAddress = static_cast<uint32_t>(address);
    std::memcpy(rdram + guestAddress, &handler, sizeof(handler));
    if (handler == 0u)
    {
        m_eeSyscallMirrorAddresses.erase(guestAddress);
    }
    else
    {
        m_eeSyscallMirrorAddresses.insert(guestAddress);
    }
}

void PS2Runtime::initializeEeKernelState(uint8_t *rdram)
{
    if (!rdram)
    {
        return;
    }
    constexpr uint32_t kTableGuestBase = 0x80011F80u;
    constexpr uint32_t kTableBase = kTableGuestBase & 0x1FFFFFFFu;
    constexpr uint32_t kMirrorLimit = 0x00080000u;
    constexpr uint32_t kProbeBase = 0x000002F0u;

    std::lock_guard lock(m_eeKernelStateMutex);
    for (const uint32_t address : m_eeSyscallMirrorAddresses)
    {
        const uint32_t zero = 0u;
        std::memcpy(rdram + address, &zero, sizeof(zero));
    }
    m_eeSyscallMirrorAddresses.clear();
    const uint32_t high = kTableGuestBase >> 16;
    const uint32_t low = kTableGuestBase & 0xFFFFu;
    std::memcpy(rdram + kProbeBase, &high, sizeof(high));
    std::memcpy(rdram + kProbeBase + 8u, &low, sizeof(low));
    m_eeSyscallMirrorAddresses.insert(kProbeBase);
    m_eeSyscallMirrorAddresses.insert(kProbeBase + 8u);

    for (const auto &[syscallNumber, handler] : m_eeSyscallOverrides)
    {
        const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(syscallNumber)) * 4;
        const int64_t address = static_cast<int64_t>(kTableBase) + offset;
        if (address < 0 || address + 4 > kMirrorLimit)
        {
            continue;
        }
        const uint32_t guestAddress = static_cast<uint32_t>(address);
        std::memcpy(rdram + guestAddress, &handler, sizeof(handler));
        m_eeSyscallMirrorAddresses.insert(guestAddress);
    }
}

void PS2Runtime::HandleIntegerOverflow(R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_INTEGER_OVERFLOW);
}

namespace ps2_stubs
{
    void gameDebugPrint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime); // LibC.cpp
}

void PS2Runtime::run()
{
    m_stopRequested.store(false, std::memory_order_relaxed);
    // PS2X_DEBUGPRINT=<hex address>: route the game's compiled-out debug print
    // function to the log (see ps2_stubs::gameDebugPrint).
    if (const char *debugPrint = std::getenv("PS2X_DEBUGPRINT"))
    {
        const uint32_t address = static_cast<uint32_t>(std::strtoul(debugPrint, nullptr, 16));
        if (address != 0u && registerFunction(address, &ps2_stubs::gameDebugPrint))
            std::cerr << "[debugprint] game debug output at 0x" << std::hex << address << std::dec << std::endl;
    }
    // PS2X_TEXPROBE=<hex address>: wrap a material-setup function whose first
    // argument has the RwTexture pointer at +0x40 (Manhunt: 0x3fa808) and log
    // each distinct argument whose texture or raster is NULL, with the caller.
    if (const char *texProbe = std::getenv("PS2X_TEXPROBE"))
    {
        static RecompiledFunction s_original = nullptr;
        const uint32_t address = static_cast<uint32_t>(std::strtoul(texProbe, nullptr, 16));
        s_original = lookupFunction(address);
        if (s_original)
        {
            registerFunction(address, [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt)
            {
                static std::unordered_set<uint32_t> s_seen;
                const uint32_t arg = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[4]));
                auto word = [rdram](uint32_t addr) -> uint32_t
                {
                    uint32_t value = 0u;
                    std::memcpy(&value, rdram + (addr & 0x1FFFFFCu), sizeof(value));
                    return value;
                };
                const uint32_t texture = arg ? word(arg + 0x40u) : 0u;
                const uint32_t raster = texture ? word(texture) : 0u;
                if (raster == 0u && s_seen.size() < 24u && s_seen.insert(arg).second)
                {
                    char name[33] = {};
                    if (texture)
                        std::memcpy(name, rdram + ((texture + 0x10u) & 0x1FFFFFFu), 32u);
                    for (char &c : name)
                        if (c != 0 && (c < 32 || c > 126))
                            c = '?';
                    std::fprintf(stderr, "[texprobe] arg=0x%x texture=0x%x raster=0x%x name=\"%s\" ra=0x%x\n",
                                 arg, texture, raster, name, static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31])));
                    std::fprintf(stderr, "[texprobe]   arg words:");
                    for (uint32_t i = 0; i < 24u; ++i)
                        std::fprintf(stderr, " %08x", word(arg + i * 4u));
                    std::fprintf(stderr, "\n");
                }
                s_original(rdram, ctx, rt);
            });
            std::cerr << "[texprobe] wrapping 0x" << std::hex << address << std::dec << std::endl;
        }
    }
    // PS2X_RASTERPROBE=<hex address>: wrap RenderWare's PS2 "make raster
    // resident" call (Manhunt: 0x44be68, raster in a0) and log each distinct
    // raster for which it returns 0, i.e. is drawn without its texture.
    if (const char *rasterProbe = std::getenv("PS2X_RASTERPROBE"))
    {
        static RecompiledFunction s_original = nullptr;
        const uint32_t address = static_cast<uint32_t>(std::strtoul(rasterProbe, nullptr, 16));
        s_original = lookupFunction(address);
        if (s_original)
        {
            registerFunction(address, [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt)
            {
                static std::unordered_map<uint32_t, uint32_t> s_failures;
                const uint32_t raster = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[4]));
                const uint32_t flag = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[5]));
                const uint32_t ra = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31]));
                auto peekWord = [rdram](uint32_t addr) -> uint32_t
                {
                    uint32_t value = 0u;
                    std::memcpy(&value, rdram + (addr & 0x1FFFFFCu), sizeof(value));
                    return value;
                };
                // Texture cache state before the call (Manhunt: cache at 0x526c00).
                const uint32_t preCurrent = peekWord(0x526c24u);
                const uint32_t preHead = peekWord(0x526c04u);
                const uint32_t preTail = peekWord(0x526c08u);
                const uint32_t preEntry = raster ? peekWord(raster + peekWord(0x54dc70u - 0x4230u) + 0x58u) : 0u;
                s_original(rdram, ctx, rt);
                const uint32_t result = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[2]));
                if (result != 0u || raster == 0u)
                    return;
                uint32_t &count = s_failures[raster];
                ++count;
                if ((count == 1u && s_failures.size() <= 24u) || count == 600u)
                {
                    auto word = [rdram](uint32_t addr) -> uint32_t
                    {
                        uint32_t value = 0u;
                        std::memcpy(&value, rdram + (addr & 0x1FFFFFCu), sizeof(value));
                        return value;
                    };
                    const uint8_t *r = rdram + (raster & 0x1FFFFFFu);
                    std::fprintf(stderr, "[rasterprobe] FAIL #%u raster=0x%x flag=%u ra=0x%x w=%u h=%u depth=%u type=0x%02x flags=0x%02x priv=0x%02x format=0x%02x parent=0x%x pixels=0x%x\n",
                                 count, raster, flag, ra, word(raster + 0xC), word(raster + 0x10), word(raster + 0x14),
                                 r[0x20], r[0x21], r[0x22], r[0x23], word(raster), word(raster + 4));
                    std::fprintf(stderr, "[rasterprobe]   before: current=0x%x%s head=0x%x tail=0x%x entry=0x%x\n",
                                 preCurrent, preCurrent == raster ? " (this raster)" : "", preHead, preTail, preEntry);
                    // Manhunt's RenderWare keeps the raster plugin offset at gp-0x4230.
                    const uint32_t ext = raster + word(0x54dc70u - 0x4230u);
                    const uint8_t *e = rdram + (ext & 0x1FFFFFFu);
                    std::fprintf(stderr, "[rasterprobe]   ext=0x%x locked(0x17)=%u entry(0x58)=0x%x size(0x30)=0x%x flags(0x36)=0x%02x words:",
                                 ext, e[0x17], word(ext + 0x58), word(ext + 0x30), e[0x36]);
                    for (uint32_t i = 0; i < 24u; ++i)
                        std::fprintf(stderr, " %08x", word(ext + i * 4u));
                    std::fprintf(stderr, "\n");
                }
            });
            std::cerr << "[rasterprobe] wrapping 0x" << std::hex << address << std::dec << std::endl;
        }
    }
    // PS2X_ALLOCPROBE=<hex address>: wrap Manhunt's RenderWare texture cache
    // allocator (0x44b718: a0 = raster, a1 = flag) and log the first calls
    // that leave the raster without a cache entry, with the ring state.
    if (const char *allocProbe = std::getenv("PS2X_ALLOCPROBE"))
    {
        static RecompiledFunction s_original = nullptr;
        const uint32_t address = static_cast<uint32_t>(std::strtoul(allocProbe, nullptr, 16));
        s_original = lookupFunction(address);
        if (s_original)
        {
            registerFunction(address, [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt)
            {
                static uint32_t s_logged = 0u;
                static uint32_t s_calls = 0u;
                ++s_calls;
                auto word = [rdram](uint32_t addr) -> uint32_t
                {
                    uint32_t value = 0u;
                    std::memcpy(&value, rdram + (addr & 0x1FFFFFCu), sizeof(value));
                    return value;
                };
                const uint32_t raster = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[4]));
                const uint32_t flag = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[5]));
                const uint32_t ext = raster + word(0x54dc70u - 0x4230u);
                uint32_t before[16];
                for (uint32_t i = 0; i < 16u; ++i)
                    before[i] = word(0x526c00u + i * 4u);
                const uint32_t needed = word(ext + 0x30u);
                const uint8_t ext36 = rdram[(ext + 0x36u) & 0x1FFFFFFu];
                const uint8_t ext17 = rdram[(ext + 0x17u) & 0x1FFFFFFu];
                s_original(rdram, ctx, rt);
                const uint32_t entry = word(ext + 0x58u);
                if (entry == 0u && s_logged < 12u)
                {
                    ++s_logged;
                    std::fprintf(stderr, "[allocprobe] call %u raster=0x%x flag=%u needed=0x%x ext36=0x%02x ext17=%u -> no entry\n",
                                 s_calls, raster, flag, needed, ext36, ext17);
                    std::fprintf(stderr, "[allocprobe]   cache before:");
                    for (uint32_t i = 0; i < 16u; ++i)
                        std::fprintf(stderr, " %08x", before[i]);
                    std::fprintf(stderr, "\n[allocprobe]   cache after: ");
                    for (uint32_t i = 0; i < 16u; ++i)
                        std::fprintf(stderr, " %08x", word(0x526c00u + i * 4u));
                    std::fprintf(stderr, "\n");
                    const uint32_t table = word(0x526c14u);
                    const uint32_t count = word(0x526c10u);
                    const uint32_t tail = word(0x526c08u);
                    const uint32_t head = word(0x526c04u);
                    if (table && count && count < 4096u && head < count && tail < count)
                    {
                        std::fprintf(stderr, "[allocprobe]   ring (raster,start,size) tail..head:");
                        for (uint32_t i = tail, n = 0; n < 16u; ++n)
                        {
                            std::fprintf(stderr, " [%x: %x %x %x]", i, word(table + i * 12u), word(table + i * 12u + 4u), word(table + i * 12u + 8u));
                            if (i == head)
                                break;
                            i = (i + 1u) % count;
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            });
            std::cerr << "[allocprobe] wrapping 0x" << std::hex << address << std::dec << std::endl;
        }
    }
    // PS2X_LOCKPROBE=117ad0,117ae0: wrap Manhunt's "lock raster in texture
    // cache" helpers (a0 = raster) and log the first 80 calls in order, with
    // the cache's end slot afterwards (0xc4 = nothing locked).
    if (const char *lockProbe = std::getenv("PS2X_LOCKPROBE"))
    {
        static std::array<RecompiledFunction, 4> s_originals{};
        static std::array<uint32_t, 4> s_addresses{};
        const char *cursor = lockProbe;
        for (size_t slot = 0; slot < s_originals.size() && cursor && *cursor; ++slot)
        {
            char *endPtr = nullptr;
            const uint32_t address = static_cast<uint32_t>(std::strtoul(cursor, &endPtr, 16));
            if (endPtr == cursor)
                break;
            cursor = (*endPtr == ',') ? endPtr + 1 : nullptr;
            s_addresses[slot] = address;
            s_originals[slot] = lookupFunction(address);
            if (!s_originals[slot])
                continue;
            static std::array<RecompiledFunction, 4> s_wrappers = {
                [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt) { lockProbeCall(0, rdram, ctx, rt); },
                [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt) { lockProbeCall(1, rdram, ctx, rt); },
                [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt) { lockProbeCall(2, rdram, ctx, rt); },
                [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt) { lockProbeCall(3, rdram, ctx, rt); },
            };
            registerFunction(address, s_wrappers[slot]);
            std::cerr << "[lockprobe] wrapping 0x" << std::hex << address << std::dec << std::endl;
        }
        lockProbeOriginals() = s_originals;
        lockProbeAddresses() = s_addresses;
    }
    // PS2X_DEVPROBE=<hex address>: wrap RenderWare's PS2 device control
    // (Manhunt: 0x43d668, a0 = message, a1..a3 = arguments) and log calls
    // with the return addresses found on the stack.
    if (const char *devProbe = std::getenv("PS2X_DEVPROBE"))
    {
        static RecompiledFunction s_original = nullptr;
        const uint32_t address = static_cast<uint32_t>(std::strtoul(devProbe, nullptr, 16));
        s_original = lookupFunction(address);
        if (s_original)
        {
            registerFunction(address, [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *rt)
            {
                static uint32_t s_logged = 0u;
                const uint32_t a0 = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[4]));
                const uint32_t a1 = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[5]));
                const uint32_t a2 = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[6]));
                const uint32_t a3 = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[7]));
                const uint32_t ra = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31]));
                const uint32_t sp = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[29]));
                if (s_logged < 60u && a0 != 0x0u)
                {
                    ++s_logged;
                    std::fprintf(stderr, "[devprobe] msg=%u a1=0x%x a2=0x%x a3=0x%x ra=0x%x stack-code:", a0, a1, a2, a3, ra);
                    for (uint32_t off = 0; off < 0x200u; off += 4u)
                    {
                        uint32_t value = 0u;
                        std::memcpy(&value, rdram + ((sp + off) & 0x1FFFFFCu), sizeof(value));
                        if (value >= 0x100000u && value < 0x450000u && (value & 3u) == 0u)
                            std::fprintf(stderr, " %x", value);
                    }
                    std::fprintf(stderr, "\n");
                }
                s_original(rdram, ctx, rt);
            });
            std::cerr << "[devprobe] wrapping 0x" << std::hex << address << std::dec << std::endl;
        }
    }
    ps2_stubs::resetSifState();
    resetIop();
    ps2_stubs::resetAudioStubState();
    ps2_stubs::resetMpegStubState();
    initializeEeKernelState(m_memory.getRDRAM());
    m_cpuContext.r[4] = _mm_setzero_si128();
    m_cpuContext.r[5] = _mm_setzero_si128();
    m_cpuContext.r[29] = _mm_set_epi64x(0, static_cast<int64_t>(PS2_RAM_SIZE - 0x10u));
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);
    m_debugRa.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)), std::memory_order_relaxed);
    m_debugSp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[29], 0)), std::memory_order_relaxed);
    m_debugGp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[28], 0)), std::memory_order_relaxed);

    RUNTIME_LOG("Starting execution at address 0x" << std::hex << m_cpuContext.pc << std::dec);

    // A blank image to use as a framebuffer
    Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, BLANK);
    Texture2D frameTex = LoadTextureFromImage(blank);
    SetTextureFilter(frameTex, TEXTURE_FILTER_BILINEAR);
    UnloadImage(blank);

    std::atomic<bool> gameThreadFinished{false};

    std::thread gameThread([&]()
                           {
        ThreadNaming::SetCurrentThreadName("GameThread");
#if defined(__APPLE__)
        // The emulated CPU is the one thread everything waits on: run it at the
        // highest QoS so the renderer's band helpers never preempt it.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        try
        {
            m_eeScheduler->reset(m_memory.getRDRAM(), m_cpuContext);
            m_eeScheduler->run();
            uint32_t pc = m_debugPc.load(std::memory_order_relaxed);
            RUNTIME_LOG("Game thread returned. PC=0x" << std::hex << pc
                      << " RA=0x" << static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)) << std::dec << std::endl);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Error during program execution: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::cerr << "Error during program execution: unknown exception" << std::endl;
        }
        gameThreadFinished.store(true, std::memory_order_release); });

    // PS2X_PRESENTER=0 picks frames up on the window thread as before.
    std::atomic<bool> presenterStop{false};
    std::thread presenterThread;
    if (const char *presenterEnv = std::getenv("PS2X_PRESENTER"); !(presenterEnv && presenterEnv[0] == '0'))
    {
        g_presenterRunning.store(true, std::memory_order_release);
        presenterThread = std::thread([this, &presenterStop]()
                                      {
            ThreadNaming::SetCurrentThreadName("Presenter");
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            uint64_t lastTick = std::numeric_limits<uint64_t>::max();
            while (!presenterStop.load(std::memory_order_acquire))
            {
                const uint64_t tick = m_eeScheduler->currentVSyncTick();
                if (tick == lastTick)
                {
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                    continue;
                }
                latchPresentationFrame(this, tick, lastTick);
                queuePresentedFrame(this);
                lastTick = tick;
                g_presentedSerial.fetch_add(1u, std::memory_order_release);
            } });
    }

    uint64_t tick = 0;
    while (!isStopRequested() && !gameThreadFinished.load(std::memory_order_acquire))
    {
        {
            // PS2X_RAMDUMP="29.5,31:548000-552000": at those host times (seconds
            // since start) save that EE RAM range as ramdump_<seconds>.bin in the
            // working directory. Diagnostic for before/after comparisons.
            struct RamDump
            {
                std::vector<double> times;
                uint32_t start = 0u;
                uint32_t end = 0u;
                size_t next = 0u;
            };
            static RamDump s_dump = []()
            {
                RamDump dump;
                if (const char *text = std::getenv("PS2X_RAMDUMP"))
                {
                    std::string spec(text);
                    const size_t colon = spec.find(':');
                    if (colon != std::string::npos)
                    {
                        std::string times = spec.substr(0, colon);
                        size_t pos = 0;
                        while (pos < times.size())
                        {
                            size_t comma = times.find(',', pos);
                            if (comma == std::string::npos)
                                comma = times.size();
                            dump.times.push_back(std::strtod(times.substr(pos, comma - pos).c_str(), nullptr));
                            pos = comma + 1;
                        }
                        std::sscanf(spec.c_str() + colon + 1, "%x-%x", &dump.start, &dump.end);
                    }
                }
                return dump;
            }();
            if (s_dump.next < s_dump.times.size() && ps2xHostSeconds() >= s_dump.times[s_dump.next] &&
                s_dump.end > s_dump.start && s_dump.end <= PS2_RAM_SIZE)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "ramdump_%.1f.bin", s_dump.times[s_dump.next]);
                if (std::FILE *file = std::fopen(name, "wb"))
                {
                    std::fwrite(m_memory.getRDRAM() + s_dump.start, 1, s_dump.end - s_dump.start, file);
                    std::fclose(file);
                    std::cerr << "[ramdump] " << name << std::endl;
                }
                ++s_dump.next;
            }
            // PS2X_PAGEHASH="2150,2200": at those emulated vsyncs print a hash of
            // every 4 KB page of EE RAM and of the scratchpad on one line, for
            // finding the memory that differs between two runs.
            // PS2X_PEEKV="2150:5e8700,70000100": at that vsync print 64 words at
            // each address (0x70000000+ is the scratchpad).
            {
                static auto parseVsyncs = [](const char *text)
                {
                    std::vector<uint64_t> list;
                    while (text && *text)
                    {
                        char *end = nullptr;
                        const unsigned long long value = std::strtoull(text, &end, 10);
                        if (end == text)
                            break;
                        list.push_back(value);
                        text = (*end == ',') ? end + 1 : end;
                    }
                    return list;
                };
                static std::vector<uint64_t> s_hashAt = parseVsyncs(std::getenv("PS2X_PAGEHASH"));
                const uint64_t vsyncNow = m_eeScheduler->currentVSyncTick();
                // PS2X_FILL_AT="1700:f91640-fe1640:0": experiment, at that vsync
                // fill that EE range with the byte value (default 0).
                {
                    static const char *s_fill = std::getenv("PS2X_FILL_AT");
                    static bool s_fillDone = s_fill == nullptr;
                    if (!s_fillDone && vsyncNow >= std::strtoull(s_fill, nullptr, 10))
                    {
                        s_fillDone = true;
                        unsigned start = 0u, end = 0u, value = 0u;
                        if (const char *range = std::strchr(s_fill, ':'))
                            if (std::sscanf(range + 1, "%x-%x:%x", &start, &end, &value) >= 2 && end > start && end <= PS2_RAM_SIZE)
                            {
                                std::memset(m_memory.getRDRAM() + start, static_cast<int>(value & 0xFFu), end - start);
                                std::fprintf(stderr, "[fill] vsync=%llu 0x%x-0x%x = 0x%02x\n",
                                             static_cast<unsigned long long>(vsyncNow), start, end, value & 0xFFu);
                            }
                    }
                }
                // PS2X_POKEV="63600:5468e8=3e6eeeef,5e0664=1;64000:5468e8=0":
                // experiments: at each vsync write those 32-bit words (hex) into
                // EE memory (groups separated by ';', in vsync order).
                {
                    static const char *s_poke = std::getenv("PS2X_POKEV");
                    static const char *s_pokeNext = s_poke;
                    while (s_pokeNext && *s_pokeNext && vsyncNow >= std::strtoull(s_pokeNext, nullptr, 10))
                    {
                        const char *colon = std::strchr(s_pokeNext, ':');
                        const char *end = std::strchr(s_pokeNext, ';');
                        const char *cursor = colon ? colon + 1 : nullptr;
                        while (cursor && *cursor && (!end || cursor < end))
                        {
                            char *after = nullptr;
                            const uint32_t address = static_cast<uint32_t>(std::strtoul(cursor, &after, 16)) & 0x1FFFFFCu;
                            if (!after || *after != '=')
                                break;
                            const uint32_t value = static_cast<uint32_t>(std::strtoul(after + 1, &after, 16));
                            std::memcpy(m_memory.getRDRAM() + address, &value, sizeof(value));
                            std::fprintf(stderr, "[poke] vsync=%llu 0x%x = 0x%08x\n", static_cast<unsigned long long>(vsyncNow),
                                         address, value);
                            cursor = (after && *after == ',') ? after + 1 : nullptr;
                        }
                        s_pokeNext = end ? end + 1 : nullptr;
                    }
                }
                // PS2X_IOPDUMP="1900:4d000,7a000": at that vsync print those 4 KB
                // pages of IOP RAM as hex, 8 words a line.
                {
                    static const char *s_iopDump = std::getenv("PS2X_IOPDUMP");
                    static bool s_iopDumpDone = s_iopDump == nullptr;
                    if (!s_iopDumpDone && vsyncNow >= std::strtoull(s_iopDump, nullptr, 10))
                    {
                        s_iopDumpDone = true;
                        ps2x::iop::IopSubsystem *iop = ps2xIopSubsystem();
                        const char *list = std::strchr(s_iopDump, ':');
                        while (iop && list && *list)
                        {
                            ++list;
                            char *endPtr = nullptr;
                            const uint32_t base = static_cast<uint32_t>(std::strtoul(list, &endPtr, 16)) & ~0xFFFu;
                            if (endPtr == list)
                                break;
                            list = endPtr;
                            std::vector<uint32_t> words(1024u, 0u);
                            if (!iop->readMemory(base, words.data(), 4096u))
                                continue;
                            for (uint32_t row = 0; row < 128u; ++row)
                            {
                                std::fprintf(stderr, "[iopdump] %06x:", base + row * 32u);
                                for (uint32_t i = 0; i < 8u; ++i)
                                    std::fprintf(stderr, " %08x", words[row * 8u + i]);
                                std::fprintf(stderr, "\n");
                            }
                        }
                    }
                }
                // PS2X_THREADS_AT="2000,2200": the [freeze] thread report at those vsyncs.
                static std::vector<uint64_t> s_threadsAt = parseVsyncs(std::getenv("PS2X_THREADS_AT"));
                if (!s_threadsAt.empty() && vsyncNow >= s_threadsAt.front())
                {
                    s_threadsAt.erase(s_threadsAt.begin());
                    std::cerr << "[threads] report requested at vsync " << vsyncNow << std::endl;
                    g_freezeReportRequested.store(true, std::memory_order_relaxed);
                }
                if (!s_hashAt.empty() && vsyncNow >= s_hashAt.front())
                {
                    s_hashAt.erase(s_hashAt.begin());
                    auto hashPage = [](const uint8_t *page, size_t bytes)
                    {
                        uint32_t h = 2166136261u;
                        for (size_t i = 0; i < bytes; i += 4u)
                        {
                            uint32_t word = 0u;
                            std::memcpy(&word, page + i, sizeof(word));
                            h = (h ^ word) * 16777619u;
                        }
                        return h;
                    };
                    std::string line = "[pagehash] vsync=" + std::to_string(vsyncNow) + " ram=";
                    line.reserve(line.size() + (PS2_RAM_SIZE / 4096u) * 8u + 64u);
                    char hex[16];
                    const uint8_t *ram = m_memory.getRDRAM();
                    for (uint32_t page = 0; page < PS2_RAM_SIZE / 4096u; ++page)
                    {
                        std::snprintf(hex, sizeof(hex), "%08x", hashPage(ram + static_cast<size_t>(page) * 4096u, 4096u));
                        line += hex;
                    }
                    line += " spr=";
                    if (const uint8_t *spr = m_memory.getScratchpad())
                        for (uint32_t page = 0; page < 4u; ++page)
                        {
                            std::snprintf(hex, sizeof(hex), "%08x", hashPage(spr + page * 4096u, 4096u));
                            line += hex;
                        }
                    // The IOP's 2 MB as well.
                    line += " iop=";
                    if (ps2x::iop::IopSubsystem *iop = ps2xIopSubsystem())
                    {
                        std::vector<uint8_t> page(4096u);
                        for (uint32_t index = 0; index < 512u; ++index)
                        {
                            const bool ok = iop->readMemory(index * 4096u, page.data(), page.size());
                            std::snprintf(hex, sizeof(hex), "%08x", ok ? hashPage(page.data(), page.size()) : 0u);
                            line += hex;
                        }
                    }
                    std::fprintf(stderr, "%s\n", line.c_str());
                }
                static const char *s_peekV = std::getenv("PS2X_PEEKV");
                static bool s_peekVDone = s_peekV == nullptr;
                if (!s_peekVDone && vsyncNow >= std::strtoull(s_peekV, nullptr, 10))
                {
                    s_peekVDone = true;
                    const char *list = std::strchr(s_peekV, ':');
                    while (list && *list)
                    {
                        ++list;
                        char *endPtr = nullptr;
                        const uint32_t base = static_cast<uint32_t>(std::strtoul(list, &endPtr, 16)) & ~3u;
                        if (endPtr == list)
                            break;
                        list = endPtr;
                        const bool inSpr = (base & 0xFFFFC000u) == 0x70000000u;
                        const uint8_t *mem = inSpr ? m_memory.getScratchpad() : m_memory.getRDRAM();
                        const uint32_t offset = inSpr ? (base & 0x3FFFu) : (base & 0x1FFFFFCu);
                        const uint32_t limit = inSpr ? 0x4000u : PS2_RAM_SIZE;
                        for (uint32_t row = 0; row < 8u && mem; ++row)
                        {
                            std::fprintf(stderr, "[peekv] vsync=%llu %08x:", static_cast<unsigned long long>(vsyncNow), base + row * 32u);
                            for (uint32_t i = 0; i < 8u; ++i)
                            {
                                uint32_t value = 0u;
                                const uint32_t at = offset + row * 32u + i * 4u;
                                if (at + 4u <= limit)
                                    std::memcpy(&value, mem + at, sizeof(value));
                                std::fprintf(stderr, " %08x", value);
                            }
                            std::fprintf(stderr, "\n");
                        }
                    }
                }
                // PS2X_WATCHV="35110:60:5af59c,546a74": from that vsync on, for
                // that many vsyncs, print the word at each EE address on one line
                // (compare a good and a bad run frame by frame).
                static const char *s_watchV = std::getenv("PS2X_WATCHV");
                if (s_watchV)
                {
                    static const uint64_t s_watchFrom = std::strtoull(s_watchV, nullptr, 10);
                    static const uint64_t s_watchCount = []()
                    {
                        const char *colon = std::strchr(s_watchV, ':');
                        return colon ? std::strtoull(colon + 1, nullptr, 10) : 0ull;
                    }();
                    static uint64_t s_watchLast = 0u;
                    if (vsyncNow >= s_watchFrom && vsyncNow < s_watchFrom + s_watchCount && vsyncNow != s_watchLast)
                    {
                        s_watchLast = vsyncNow;
                        std::string line = "[watchv] vsync=" + std::to_string(vsyncNow);
                        const char *list = std::strchr(s_watchV, ':');
                        list = list ? std::strchr(list + 1, ':') : nullptr;
                        while (list && *list)
                        {
                            ++list;
                            char *endPtr = nullptr;
                            const uint32_t address = static_cast<uint32_t>(std::strtoul(list, &endPtr, 16)) & 0x1FFFFFCu;
                            if (endPtr == list)
                                break;
                            list = endPtr;
                            uint32_t value = 0u;
                            std::memcpy(&value, m_memory.getRDRAM() + address, sizeof(value));
                            char hex[16];
                            std::snprintf(hex, sizeof(hex), " %08x", value);
                            line += hex;
                        }
                        std::fprintf(stderr, "%s\n", line.c_str());
                    }
                }
            }
            // PS2X_PEEK="seconds:526c00,548a00": once, at that host time, print
            // 32 words of EE RAM at each address.
            static bool s_peekDone = false;
            if (!s_peekDone)
            {
                static const char *s_peekSpec = std::getenv("PS2X_PEEK");
                if (!s_peekSpec)
                    s_peekDone = true;
                else if (ps2xHostSeconds() >= std::strtod(s_peekSpec, nullptr))
                {
                    s_peekDone = true;
                    const char *list = std::strchr(s_peekSpec, ':');
                    const uint8_t *ram = m_memory.getRDRAM();
                    while (list && *list)
                    {
                        ++list;
                        char *endPtr = nullptr;
                        const uint32_t base = static_cast<uint32_t>(std::strtoul(list, &endPtr, 16)) & 0x1FFFFFCu;
                        if (endPtr == list)
                            break;
                        list = endPtr;
                        for (uint32_t row = 0; row < 4u; ++row)
                        {
                            std::fprintf(stderr, "[peek] %07x:", base + row * 32u);
                            for (uint32_t i = 0; i < 8u; ++i)
                            {
                                uint32_t value = 0u;
                                if (base + row * 32u + i * 4u + 4u <= PS2_RAM_SIZE)
                                    std::memcpy(&value, ram + base + row * 32u + i * 4u, sizeof(value));
                                std::fprintf(stderr, " %08x", value);
                            }
                            std::fprintf(stderr, "\n");
                        }
                    }
                }
            }
            // PS2X_FINDWORD="seconds:3025c000,302dc000": once, at that host time,
            // list where those aligned 32-bit words occur in EE RAM (at most 40
            // each, with the words around them). Nothing is written to disk.
            static bool s_findDone = false;
            if (!s_findDone)
            {
                static const char *s_findSpec = std::getenv("PS2X_FINDWORD");
                if (!s_findSpec)
                    s_findDone = true;
                else if (ps2xHostSeconds() >= std::strtod(s_findSpec, nullptr))
                {
                    s_findDone = true;
                    const char *list = std::strchr(s_findSpec, ':');
                    const uint8_t *ram = m_memory.getRDRAM();
                    while (list && *list)
                    {
                        ++list;
                        char *endPtr = nullptr;
                        const uint32_t word = static_cast<uint32_t>(std::strtoul(list, &endPtr, 16));
                        if (endPtr == list)
                            break;
                        list = endPtr;
                        uint32_t hits = 0u;
                        for (uint32_t addr = 0; addr + 4u <= PS2_RAM_SIZE && hits < 40u; addr += 4u)
                        {
                            uint32_t value;
                            std::memcpy(&value, ram + addr, sizeof(value));
                            if (value != word)
                                continue;
                            ++hits;
                            // PS2X_FINDWORD_BEFORE=bytes: show that many bytes before each hit (default 16).
                            static const uint32_t s_before = []()
                            {
                                const char *text = std::getenv("PS2X_FINDWORD_BEFORE");
                                return text ? static_cast<uint32_t>(std::strtoul(text, nullptr, 0)) & ~3u : 16u;
                            }();
                            const uint32_t from = addr >= s_before ? addr - s_before : 0u;
                            std::fprintf(stderr, "[findword] %08x at 0x%07x (from 0x%07x):", word, addr, from);
                            for (uint32_t a = from; a < addr + 20u && a + 4u <= PS2_RAM_SIZE; a += 4u)
                            {
                                uint32_t around;
                                std::memcpy(&around, ram + a, sizeof(around));
                                std::fprintf(stderr, a == addr ? " [%08x]" : " %08x", around);
                            }
                            std::fprintf(stderr, "\n");
                        }
                        std::fprintf(stderr, "[findword] %08x: %u hit(s)\n", word, hits);
                    }
                }
            }
        }
        { // once per window frame: [run:tick], PS2X_WATCH, PS2X_STACKSCAN (not behind the verbose-log switch)
            tick++;
#if defined(PS2X_PGO_GENERATE)
            // Profile-guided build, instrumented: write the counts every 10 s
            // (test runs end with SIGTERM, which skips the write at exit).
            {
                static double s_lastProfileWrite = 0.0;
                const double now = ps2xHostSeconds();
                if (now - s_lastProfileWrite >= 10.0)
                {
                    s_lastProfileWrite = now;
                    __llvm_profile_write_file();
                }
            }
#endif
            {
                // PS2X_WATCH=0x549a18,0x549a20: print those guest words on 8 consecutive
                // host frames every 120 (one sample per 2 s would alias with 2-frame cycles).
                static const std::vector<uint32_t> s_watch = []()
                {
                    std::vector<uint32_t> list;
                    if (const char *text = std::getenv("PS2X_WATCH"))
                    {
                        const char *cursor = text;
                        while (*cursor)
                        {
                            char *end = nullptr;
                            const unsigned long value = std::strtoul(cursor, &end, 16);
                            if (end == cursor)
                                break;
                            list.push_back(static_cast<uint32_t>(value));
                            cursor = (*end == ',') ? end + 1 : end;
                        }
                    }
                    return list;
                }();
                if (!s_watch.empty() && (tick % 120u) < 8u)
                {
                    const auto eeSnapshot = m_eeScheduler->snapshot();
                    std::ostringstream threads;
                    threads << "[threads] tick=" << tick;
                    for (const auto &thread : eeSnapshot.threads)
                        threads << " " << thread.id << ":s" << static_cast<int>(thread.status) << ":w" << static_cast<int>(thread.waitReason)
                                << ":pc=0x" << std::hex << thread.pc << ":sp=0x" << thread.sp << std::dec
                                << ":inv=" << thread.invocationDepth << ":prio=" << thread.currentPriority;
                    std::cerr << threads.str() << std::endl;
                    static const bool s_iopThreads = std::getenv("PS2X_IOPTHREADS") != nullptr;
                    if (s_iopThreads && (tick % 120u) == 0u)
                    {
                        const auto iop = iopDebugSnapshot();
                        if (!iop.diagnostics.empty())
                            std::cerr << "[iop:threads] tick=" << tick << "\n" << iop.diagnostics.back() << std::flush;
                    }
                    // PS2X_STACKSCAN: likely return addresses on each thread's stack
                    // (words whose preceding instruction pair holds a jal/jalr).
                    static const bool s_stackScan = std::getenv("PS2X_STACKSCAN") != nullptr;
                    const uint8_t *scanRam = m_memory.getRDRAM();
                    if (s_stackScan && scanRam && (tick % 120u) == 0u)
                    {
                        for (const auto &thread : eeSnapshot.threads)
                        {
                            std::ostringstream frames;
                            frames << "[stack] thread=" << thread.id << std::hex;
                            uint32_t found = 0u;
                            for (uint32_t offset = 0u; offset < 0x1000u && found < 24u; offset += 4u)
                            {
                                const uint32_t address = (thread.sp + offset) & 0x01FFFFFCu;
                                if (address + 4u > PS2_RAM_SIZE)
                                    break;
                                uint32_t word = 0u;
                                std::memcpy(&word, scanRam + address, 4u);
                                if (word < 0x100008u || word >= 0x548b00u || (word & 3u) != 0u)
                                    continue;
                                uint32_t call = 0u;
                                std::memcpy(&call, scanRam + (word - 8u), 4u);
                                const bool isJal = (call >> 26) == 3u;
                                const bool isJalr = (call >> 26) == 0u && (call & 0x3Fu) == 9u;
                                if (!isJal && !isJalr)
                                    continue;
                                frames << " 0x" << word;
                                ++found;
                            }
                            std::cerr << frames.str() << std::endl;
                        }
                    }
                    std::ostringstream watch;
                    watch << "[watch] tick=" << tick << std::hex;
                    const uint8_t *ram = m_memory.getRDRAM();
                    for (const uint32_t address : s_watch)
                    {
                        const uint32_t physical = address & 0x01FFFFFCu;
                        uint32_t value = 0u;
                        if (ram && physical + 4u <= PS2_RAM_SIZE)
                            std::memcpy(&value, ram + physical, sizeof(value));
                        watch << " " << address << "=" << value;
                    }
                    std::cerr << watch.str() << std::endl;
                }
            }
            // Stall watchdog: when no game frame has been emulated for a second
            // of host time, say where the emulated CPU is (once a second, at most
            // ten times per stall), and how long the stall lasted when it ends.
            // These lines end up in the player's session logs.
            {
                static uint64_t s_lastVsync = 0u;
                static double s_lastChange = 0.0;
                static double s_lastReport = 0.0;
                static uint32_t s_reports = 0u;
                const uint64_t vsyncNow = m_eeScheduler->currentVSyncTick();
                const double now = ps2xHostSeconds();
                if (vsyncNow != s_lastVsync)
                {
                    if (s_reports != 0u)
                        std::cerr << "[stall] resumed after " << (now - s_lastChange) << " s at vsync " << vsyncNow << std::endl;
                    s_lastVsync = vsyncNow;
                    s_lastChange = now;
                    s_reports = 0u;
                }
                else if (s_lastChange > 0.0 && now - s_lastChange >= 1.0 && now - s_lastReport >= 1.0 && s_reports < 10u)
                {
                    ++s_reports;
                    s_lastReport = now;
                    std::cerr << "[stall] no game frame for " << (now - s_lastChange) << " s at vsync " << vsyncNow
                              << ": ee pc=0x" << std::hex << m_debugPc.load(std::memory_order_relaxed)
                              << " ra=0x" << m_debugRa.load(std::memory_order_relaxed) << std::dec
                              << " t=" << now << std::endl;
                }
            }
            // Freeze watchdog: no game frame for 4 s (vsyncs go on, so the stall
            // watchdog above does not see it): ask the game thread for a report.
            {
                static uint64_t s_lastFlips = 0u;
                static double s_lastFlipChange = 0.0;
                static bool s_reported = false;
                const uint64_t flips = g_gameFlipsTotal.load(std::memory_order_relaxed);
                const double now = ps2xHostSeconds();
                // Movies are shown without game flips: not a freeze.
                if (flips != s_lastFlips || s_lastFlipChange == 0.0 || ps2xMpegPlaying())
                {
                    s_lastFlips = flips;
                    s_lastFlipChange = now;
                    s_reported = false;
                }
                else if (!s_reported && now > 30.0 && now - s_lastFlipChange >= 4.0)
                {
                    s_reported = true;
                    std::cerr << "[freeze] no game frame for " << (now - s_lastFlipChange) << " s (t=" << now << ")" << std::endl;
                    g_freezeReportRequested.store(true, std::memory_order_relaxed);
                }
            }
            // PS2X_PAD_TRACE: report once when the game stops reading the pad
            // (3 s of game time without a read after reads had started).
            {
                static const bool s_padWatch = std::getenv("PS2X_PAD_TRACE") != nullptr;
                static bool s_padReported = false;
                if (s_padWatch && !s_padReported)
                {
                    const uint64_t last = g_padLastReadVsync.load(std::memory_order_relaxed);
                    const uint64_t vsyncNow = m_eeScheduler->currentVSyncTick();
                    if (last != 0u && vsyncNow > last + 180u)
                    {
                        s_padReported = true;
                        std::cerr << "[pad] no pad read since vsync " << last << " (thread " << g_padLastReadThread.load()
                                  << "), now vsync " << vsyncNow << " t=" << ps2xHostSeconds() << std::endl;
                        g_freezeReportRequested.store(true, std::memory_order_relaxed);
                        g_callProfileRequest.store(true, std::memory_order_relaxed);
                        g_transferTraceRequest.store(true, std::memory_order_relaxed);
                    }
                }
            }
            // Every 2 s of host time (the window loop runs at the display's rate).
            static double s_lastTickLog = 0.0;
            if (const double tickNow = ps2xHostSeconds(); tickNow - s_lastTickLog >= 2.0)
            {
                s_lastTickLog = tickNow;
                uint64_t curDma = m_memory.dmaStartCount();
                uint64_t curGif = m_memory.gifCopyCount();
                uint64_t curGs = m_memory.gsWriteCount();
                uint64_t curVif = m_memory.vifWriteCount();
                const GSRegisters &gs = m_memory.gs();
                const uint32_t dbgPc = m_debugPc.load(std::memory_order_relaxed);
                const uint32_t dbgRa = m_debugRa.load(std::memory_order_relaxed);
                const uint32_t dbgSp = m_debugSp.load(std::memory_order_relaxed);
                const uint32_t dbgGp = m_debugGp.load(std::memory_order_relaxed);
                const auto eeSnapshot = m_eeScheduler->snapshot();

                RUNTIME_LOG("[run:tick] tick=" << tick
                                               << " t=" << std::fixed << std::setprecision(2) << ps2xHostSeconds() << std::defaultfloat
                                               << " pc=0x" << std::hex << dbgPc
                                               << " ra=0x" << dbgRa
                                               << " sp=0x" << dbgSp
                                               << " gp=0x" << dbgGp
                                               << " pmode=0x" << gs.pmode
                                               << " dispfb1=0x" << gs.dispfb1
                                               << " display1=0x" << gs.display1
                                               << " dispfb2=0x" << gs.dispfb2
                                               << " display2=0x" << gs.display2
                                               << std::dec
                                               << " activeThreads=" << eeSnapshot.threads.size()
                                               << " eeCycle=" << eeSnapshot.eeCycle
                                               << " vsync=" << m_eeScheduler->currentVSyncTick()
                                               << " dma=" << curDma
                                               << " gif=" << curGif
                                               << " gsw=" << curGs
                                               << " vif=" << curVif
                                               << std::endl);

            }
        }
        uint32_t presentWidth = FB_WIDTH;
        uint32_t presentHeight = DEFAULT_DISPLAY_HEIGHT;
        // Window loop phases, for [slowloop] (a pass over 50 ms: a visible stall).
        static double s_uploadMs = 0.0, s_rumbleMs = 0.0, s_presentMs = 0.0;
        const double uploadStart = ps2xHostSeconds();
        UploadFrame(frameTex, this, presentWidth, presentHeight);
        s_uploadMs = (ps2xHostSeconds() - uploadStart) * 1000.0;
        // Higher resolution (PS2X_HIRES): redraw on the GPU what the GS drew
        // since the last pass, and show the scaled copy of the shown buffer.
        bool hiresShown = false;
        Texture2D hiresTex{};
        Rectangle hiresSrc{};
        static bool s_hiresView = true;       // H switches to the PS2's own picture and back
        static double s_hiresNoticeUntil = 0.0;
        // T: smooth textures on/off; Y: the texture pack on/off (read again).
        static double s_textureNoticeUntil = 0.0;
        static std::string s_textureNotice;
        if (gs_hires::scale() != 0 && ps2xHotkeyPressed("switch_texture_filter"))
        {
            gs_hires::setSmoothTextures(!gs_hires::smoothTextures());
            s_textureNotice = gs_hires::smoothTextures() ? "Textures: smooth  (T to change)" : "Textures: as on the PS2  (T to change)";
            s_textureNoticeUntil = GetTime() + 2.0;
            s_hiresNoticeUntil = 0.0;
            std::cerr << "[video] textures: " << (gs_hires::smoothTextures() ? "smooth" : "as on the PS2") << std::endl;
        }
        if (gs_hires::scale() != 0 && ps2xHotkeyPressed("switch_texture_pack"))
        {
            const bool on = !gs_texture_pack::shown();
            gs_texture_pack::setShown(on);
            if (gs_texture_pack::shown())
                s_textureNotice = "Texture pack: on, " + std::to_string(gs_texture_pack::pictureCount()) + " pictures  (Y to change)";
            else if (on)
                s_textureNotice = "Texture pack: no pictures in recomp/textures/replace";
            else
                s_textureNotice = "Texture pack: off  (Y to change)";
            s_textureNoticeUntil = GetTime() + 2.0;
            s_hiresNoticeUntil = 0.0;
            std::cerr << "[video] " << s_textureNotice << std::endl;
        }
        if (gs_hires::scale() != 0 && ps2xHotkeyPressed("switch_resolution"))
        {
            s_textureNoticeUntil = 0.0;
            s_hiresView = !s_hiresView;
            s_hiresNoticeUntil = GetTime() + 2.0;
            std::cerr << "[video] picture: " << (s_hiresView ? "sharp" : "PS2 resolution") << std::endl;
        }
        if (gs_hires::scale() != 0 && gs_hires_gl::update() && s_hiresView)
        {
            static const int s_showFbp = []()
            {
                const char *text = std::getenv("PS2X_HIRES_SHOW"); // debug: show this frame buffer instead
                return text ? std::atoi(text) : -1;
            }();
            uint32_t glTexture = 0, surfaceWidth = 0, surfaceHeight = 0, dbx = 0, dby = 0;
            int hiresScale = 1;
            const bool found = s_showFbp >= 0
                                   ? gs_hires_gl::frameTexture(static_cast<uint32_t>(s_showFbp), glTexture, surfaceWidth, surfaceHeight, hiresScale)
                                   : gs_hires_gl::shownTexture(glTexture, surfaceWidth, surfaceHeight, hiresScale, dbx, dby);
            if (found)
            {
                hiresTex.id = glTexture;
                hiresTex.width = static_cast<int>(surfaceWidth) * hiresScale;
                hiresTex.height = static_cast<int>(surfaceHeight) * hiresScale;
                hiresTex.mipmaps = 1;
                hiresTex.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
                hiresSrc = Rectangle{static_cast<float>(dbx * hiresScale), static_cast<float>(dby * hiresScale),
                                     static_cast<float>(presentWidth * hiresScale), static_cast<float>(presentHeight * hiresScale)};
                hiresShown = true;
            }
        }
        pumpSpu2Stream(*m_iopSubsystem);
        {
            // [perf] every 2 s, also in the player's session logs: game speed, how
            // evenly new frames reached the window, and how the sound kept up.
            std::unique_lock<std::mutex> statsLock(g_presentStatsMutex);
            PresentStats &stats = g_presentStats;
            const double now = ps2xHostSeconds();
            if (stats.lastLoopTime > 0.0)
            {
                const double gapMs = (now - stats.lastLoopTime) * 1000.0;
                stats.maxLoopGapMs = std::max(stats.maxLoopGapMs, gapMs);
                // [slowloop]: where a slow window pass went (at most 300 lines a session).
                static int s_slowLines = 0;
                static const double s_slowMs = []()
                {
                    const char *text = std::getenv("PS2X_SLOWLOOP_MS"); // default 50
                    return text ? std::atof(text) : 50.0;
                }();
                if (gapMs > s_slowMs && s_slowLines < 300)
                {
                    ++s_slowLines;
                    const gs_hires_gl::UpdateStats &u = gs_hires_gl::lastUpdate();
                    std::fprintf(stderr,
                                 "[slowloop] t=%.1f %.0fms: present %.0f, frame %.0f, redraw %.0f, rumble %.0f, rest %.0f; "
                                 "redraw: %u prims, %u new textures (%llu KB, %.0f ms), %u mipmaps (%.0f ms), %u pack pictures (%llu KB, %.0f ms), "
                                 "%u new render targets (%.0f ms), %u textures dropped (%.0f ms), "
                                 "%u frame uploads (%llu KB), %u region copies (%.0f ms), %u frames, %u draws, widescreen %.1f ms (%u pieces)\n",
                                 now, gapMs, s_presentMs, s_uploadMs, u.ms, s_rumbleMs,
                                 gapMs - s_presentMs - s_uploadMs - u.ms - s_rumbleMs, u.prims, u.newTextures,
                                 static_cast<unsigned long long>(u.newTextureBytes / 1024u), u.newTextureMs, u.mipmaps, u.mipmapMs,
                                 u.packPictures, static_cast<unsigned long long>(u.packBytes / 1024u), u.packMs, u.newSurfaces,
                                 u.surfaceMs, u.droppedTextures, u.dropMs, u.frameUploads,
                                 static_cast<unsigned long long>(u.frameUploadBytes / 1024u), u.regionCopies, u.copyMs, u.frames,
                                 u.draws, u.wideMs, u.widePieces);
                }
            }
            stats.lastLoopTime = now;
            ++stats.loops;
            static double s_perfStart = now;
            static uint64_t s_perfVsync = m_eeScheduler->currentVSyncTick();
            ps2xFrameLogFlushIfDone();
            if (now - s_perfStart >= 2.0)
            {
                const uint64_t vsyncNow = m_eeScheduler->currentVSyncTick();
                // (A loaded save state sets the vsync count back: no speed for that window.)
                const double speed = vsyncNow >= s_perfVsync
                                         ? static_cast<double>(vsyncNow - s_perfVsync) / ((now - s_perfStart) * 59.94) * 100.0
                                         : 0.0;
                HostAudio &audio = hostAudio();
                const uint64_t calls = audio.queueCalls.exchange(0u);
                const uint64_t queueSum = audio.queueSum.exchange(0u);
                const uint32_t queueMin = audio.queueMin.exchange(UINT32_MAX);
                const uint64_t silent = audio.silentFrames.exchange(0u);
                const uint64_t under = audio.underruns.exchange(0u);
                const uint64_t dropped = audio.dropped.exchange(0u);
                audio.outFrames.exchange(0u);
                const int32_t rMin = audio.ratioMinPpm.exchange(INT32_MAX);
                const int32_t rMax = audio.ratioMaxPpm.exchange(INT32_MIN);
                const uint64_t gameFlips = g_gameFlips.exchange(0u);
                const double windowNs = (now - s_perfStart) * 1e9;
                const uint64_t presentFlushes = g_gsPresentFlushes.exchange(0u);
                const uint64_t presentClean = g_gsPresentClean.exchange(0u);
                const double vif1Percent = static_cast<double>(g_vif1Ns.exchange(0u)) / windowNs * 100.0;
                char line[640];
                std::snprintf(line, sizeof(line),
                              "[perf] t=%.1f speed=%.1f%% gameframes=%llu shown=%llu vsyncs=%llu skipped=%llu maxgap=%.0fms loops=%llu loopmax=%.0fms "
                              "getframe=%.1f/%.0fms drew=%llu/%llu aa1=%llu "
                              "sound q=%.0fms min=%.0fms gaps=%llu silent=%.0fms pitch=%+.1f..%+.1f%% dropped=%.0fms spu2drop=%.0fms iopahead=%.1fms "
                              "ee vif1=%.0f%% gswait=%.0f%% paced=%.0f%% idle=%.0f%% vu1wait=%.0f%% hdwait=%.0fms",
                              now, speed,
                              static_cast<unsigned long long>(gameFlips),
                              static_cast<unsigned long long>(stats.framesShown),
                              static_cast<unsigned long long>(stats.latches),
                              static_cast<unsigned long long>(stats.vsyncsSkipped),
                              stats.maxLatchGapMs,
                              static_cast<unsigned long long>(stats.loops), stats.maxLoopGapMs,
                              stats.latches ? stats.latchTotalMs / static_cast<double>(stats.latches) : 0.0, stats.latchMaxMs,
                              static_cast<unsigned long long>(presentFlushes),
                              static_cast<unsigned long long>(presentFlushes + presentClean),
                              static_cast<unsigned long long>(g_gsAa1Primitives.exchange(0u)),
                              calls ? static_cast<double>(queueSum) / static_cast<double>(calls) / 48.0 : 0.0,
                              queueMin == UINT32_MAX ? 0.0 : queueMin / 48.0,
                              static_cast<unsigned long long>(under), silent / 48.0,
                              rMin == INT32_MAX ? 0.0 : rMin / 1e4, rMax == INT32_MIN ? 0.0 : rMax / 1e4,
                              dropped / 48.0,
                              static_cast<double>(ps2x::iop::detail::g_spu2DroppedFrames.exchange(0u)) / 48.0,
                              static_cast<double>(m_iopSubsystem->iopLeadCycles()) / 36864.0,
                              vif1Percent,
                              static_cast<double>(g_gsSyncWaitNs.exchange(0u)) / windowNs * 100.0,
                              static_cast<double>(g_eeVblankWaitNs.exchange(0u)) / windowNs * 100.0,
                              static_cast<double>(g_eeIdleWaitNs.exchange(0u)) / windowNs * 100.0,
                              static_cast<double>(g_dmaWorkerWaitNs.exchange(0u)) / windowNs * 100.0,
                              [&]()
                              {
                                  // The GS worker's waits for the window (gs_hires waitForWindow), per window.
                                  static uint64_t s_lastHdWait = 0u;
                                  const uint64_t total = gs_hires::recorder().windowWaitNs();
                                  const double ms = static_cast<double>(total - s_lastHdWait) / 1e6;
                                  s_lastHdWait = total;
                                  return ms;
                              }());
                // Guest work by the cycle model: loop passes and calls (millions).
                static uint64_t s_lastLoops = 0u;
                static uint64_t s_lastCalls = 0u;
                const uint64_t loopsNow = g_eeLoopCheckpoints.load(std::memory_order_relaxed);
                const uint64_t callsNow = g_eeCallCheckpoints.load(std::memory_order_relaxed);
                const double loopsM = static_cast<double>(loopsNow - s_lastLoops) / 1e6;
                const double callsM = static_cast<double>(callsNow - s_lastCalls) / 1e6;
                s_lastLoops = loopsNow;
                s_lastCalls = callsNow;
                const uint32_t peak = audio.peak.exchange(0u);
                const uint32_t quietFrames = audio.longestQuiet.exchange(0u);
                std::cerr << line << " guest loops=" << std::fixed << std::setprecision(1) << loopsM << "M calls=" << callsM
                          << "M level=" << std::setprecision(0)
                          << (peak ? 20.0 * std::log10(static_cast<double>(peak) / 32767.0) : -99.0) << "dB quiet="
                          << quietFrames / 48u << "ms" << std::defaultfloat << std::endl;
                // [textures]: what the texture pack covers, every 30 s while it grows.
                {
                    static double s_lastPackLine = 0.0;
                    static size_t s_lastDrawn = 0u;
                    if (now - s_lastPackLine >= 30.0)
                    {
                        s_lastPackLine = now;
                        const gs_hires_gl::PackCoverage c = gs_hires_gl::packCoverage();
                        if (c.drawn + c.waited != s_lastDrawn)
                        {
                            s_lastDrawn = c.drawn + c.waited;
                            std::string without;
                            for (size_t i = 0; i < c.without.size() && i < 16u; ++i)
                            {
                                char hex[20];
                                std::snprintf(hex, sizeof(hex), " %016llx", static_cast<unsigned long long>(c.without[i]));
                                without += hex;
                            }
                            std::cerr << "[textures] pack: " << c.drawn << " textures from the game files drawn, "
                                      << c.withPicture << " with a picture (" << c.waited
                                      << " first drawn before theirs was decoded; " << c.popped
                                      << " switched to it after being drawn without, the longest wait "
                                      << c.longestWaitMs << " ms); " << c.others
                                      << " others (movie frames, effects)"
                                      << (without.empty() ? std::string() : "; without a picture:" + without)
                                      << std::endl;
                        }
                    }
                }
                // A hitch: full speed but few game frames and little 3D work (the
                // game busy elsewhere, e.g. Manhunt's execution camera search).
                // Profile the guest calls for 3 s, at most four times a session.
                {
                    static int s_hitchProfiles = 0;
                    // After 30 s (boot and menus look like hitches), or once a state was loaded.
                    if (s_hitchProfiles < 6 && (now > 30.0 || g_saveStateLoads.load(std::memory_order_relaxed) > 0u) &&
                        speed >= 95.0 && gameFlips >= 1u && gameFlips <= 30u &&
                        vif1Percent < 35.0 && !ps2xMpegPlaying())
                    {
                        ++s_hitchProfiles;
                        std::cerr << "[hitch] t=" << now << ": " << gameFlips << " game frames in 2 s at full speed; profiling the next 3 s"
                                  << std::endl;
                        g_callProfileRequest.store(true, std::memory_order_relaxed);
                    }
                }
                s_perfStart = now;
                s_perfVsync = vsyncNow;
                stats.latches = 0u;
                stats.vsyncsSkipped = 0u;
                stats.maxLatchGapMs = 0.0;
                stats.loops = 0u;
                stats.maxLoopGapMs = 0.0;
                stats.latchTotalMs = 0.0;
                stats.latchMaxMs = 0.0;
                stats.framesShown = 0u;
            }
        }

        const float srcWidth = static_cast<float>(std::max<uint32_t>(1u, presentWidth));
        const float srcHeight = static_cast<float>(std::max<uint32_t>(1u, presentHeight));
        if (presentHeight >= 64u)
            g_ps2xShownHeight.store(presentHeight, std::memory_order_relaxed);

        // Smoothing: FXAA at the game's resolution into a render texture, then
        // that is scaled to the window (see Smoothing above).
        Smoothing &smooth = smoothing();
        static double s_smoothNoticeUntil = 0.0;
        // Save states: F5 saves, F9 loads (the game thread does it at a quiet
        // moment). PS2X_SAVESTATE_AT="save:SECONDS,load:SECONDS,..." for tests.
        // Controllers: report each one once, with whether its layout is known.
        {
            static bool s_reported[4] = {false, false, false, false};
            for (int pad = 0; pad < 4; ++pad)
            {
                const bool present = glfwJoystickPresent(pad) != 0;
                if (present && !s_reported[pad])
                {
                    s_reported[pad] = true;
                    const char *name = glfwGetJoystickName(pad);
                    const char *guid = glfwGetJoystickGUID(pad);
                    const bool mapped = glfwJoystickIsGamepad(pad) != 0;
                    std::cerr << "[pad] controller " << pad << ": " << (name ? name : "?") << " (id " << (guid ? guid : "?")
                              << ")" << (mapped ? (pad == 0 ? ", in use" : ", ready (only the first is used)")
                                                : ", buttons unknown: not used (tell Claude its id)")
                              << std::endl;
                }
                else if (!present && s_reported[pad])
                {
                    s_reported[pad] = false;
                    std::cerr << "[pad] controller " << pad << " disconnected" << std::endl;
                }
            }
        }
        const double rumbleStart = ps2xHostSeconds();
        ps2xRumbleUpdate(IsWindowFocused());
        s_rumbleMs = (ps2xHostSeconds() - rumbleStart) * 1000.0;
        if (ps2xHotkeyPressed("save_state"))
            g_saveStateRequest.store(1, std::memory_order_release);
        if (ps2xHotkeyPressed("load_state"))
            g_saveStateRequest.store(2, std::memory_order_release);
        if (ps2xHotkeyPressed("save_slot"))
            ps2xNextSaveStateSlot();
        // Fullscreen: the bound key (F11 by default) or Cmd+F, the Mac's own
        // shortcut. A borderless window over the whole screen (no display mode
        // change); the mouse pointer hides while it is on.
        if (ps2xHotkeyPressed("fullscreen") ||
            ((IsKeyDown(KEY_LEFT_SUPER) || IsKeyDown(KEY_RIGHT_SUPER)) && IsKeyPressed(KEY_F)))
        {
            ToggleBorderlessWindowed();
            if (IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE) || ps2xHideMouseSetting())
                HideCursor();
            else
                ShowCursor();
            std::cerr << "[video] fullscreen " << (IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE) ? "on" : "off") << std::endl;
        }
        {
            struct Timed
            {
                int request;
                double at;
                bool done;
            };
            static std::vector<Timed> s_timed = []()
            {
                std::vector<Timed> list;
                if (const char *text = std::getenv("PS2X_SAVESTATE_AT"))
                {
                    std::string spec(text);
                    size_t pos = 0;
                    while (pos < spec.size())
                    {
                        const size_t comma = spec.find(',', pos);
                        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                        const size_t colon = item.find(':');
                        if (colon != std::string::npos)
                            list.push_back({item.substr(0, colon) == "load" ? 2 : 1, std::atof(item.c_str() + colon + 1), false});
                        if (comma == std::string::npos)
                            break;
                        pos = comma + 1;
                    }
                }
                return list;
            }();
            for (Timed &timed : s_timed)
            {
                if (!timed.done && ps2xHostSeconds() >= timed.at)
                {
                    timed.done = true;
                    g_saveStateRequest.store(timed.request, std::memory_order_release);
                }
            }
        }
        if (ps2xHotkeyPressed("picture"))
        {
            smooth.mode = (smooth.mode + 1) % 3;
            s_smoothNoticeUntil = GetTime() + 2.0;
            std::cerr << "[video] picture: " << smoothingName(smooth.mode) << std::endl;
        }
        if (smooth.mode != 0 && !smooth.tried)
        {
            smooth.tried = true;
            smooth.fxaa = LoadShaderFromMemory(nullptr, kFxaaFragment);
            smooth.soft = LoadShaderFromMemory(nullptr, kSoftFragment);
            smooth.target = LoadRenderTexture(FB_WIDTH, FB_HEIGHT);
            smooth.ready = IsShaderValid(smooth.fxaa) && IsShaderValid(smooth.soft) && IsRenderTextureValid(smooth.target);
            if (smooth.ready)
            {
                smooth.fxaaTexel = GetShaderLocation(smooth.fxaa, "texelSize");
                smooth.softTexel = GetShaderLocation(smooth.soft, "texelSize");
                SetTextureFilter(smooth.target.texture, TEXTURE_FILTER_BILINEAR);
            }
            std::cerr << "[video] picture: " << smoothingName(smooth.mode)
                      << (smooth.ready ? "" : " unavailable (shader or render target failed), showing sharp") << std::endl;
        }
        const bool smoothed = smooth.mode != 0 && smooth.ready;
        if (smoothed && smooth.mode == 2 && !hiresShown)
        {
            const float texel[2] = {1.0f / static_cast<float>(FB_WIDTH), 1.0f / static_cast<float>(FB_HEIGHT)};
            BeginTextureMode(smooth.target);
            ClearBackground(BLACK);
            BeginShaderMode(smooth.fxaa);
            SetShaderValue(smooth.fxaa, smooth.fxaaTexel, texel, SHADER_UNIFORM_VEC2);
            DrawTextureRec(frameTex, Rectangle{0.0f, 0.0f, srcWidth, srcHeight}, Vector2{0.0f, 0.0f}, WHITE);
            EndShaderMode();
            EndTextureMode();
        }

        // Repaint only when the picture changed. A 30 fps game on a 100-120 Hz
        // display had the window paint the same 4K picture 3-4 times a game
        // frame, GPU time the redraw needed (the stutter at 6x). Anything drawn
        // over the picture (notices, the F1 panel, a window shot) or a resize
        // repaints too, and at least 4 times a second. PS2X_PRESENT_ALWAYS=1:
        // every pass, as before.
        static const bool s_presentAlways = []()
        {
            const char *text = std::getenv("PS2X_PRESENT_ALWAYS");
            return text && text[0] == '1';
        }();
        // While the scaled picture is shown, the software GS only records
        // (no pixels drawn on the CPU); the PS2 picture (H) needs them again.
        gs_hires::setGpuOnly(hiresShown && s_hiresView);
        static double s_lastPresentTime = -1.0;
        static double s_overlayUntil = 0.0;
        {
            const double t = GetTime();
            std::string stateNoticeNow;
            const bool overlay = t < s_textureNoticeUntil || t < s_hiresNoticeUntil || t < s_smoothNoticeUntil ||
                                 ps2xSaveStateNotice(stateNoticeNow) || !g_windowShotPending.empty() ||
                                 ps2xDebugPanelVisible() || IsKeyPressed(KEY_F1) || IsWindowResized();
            if (overlay)
                s_overlayUntil = t + 0.1; // and a little after, so a notice is painted away
            static uint64_t s_presentedGeneration = ~0ull;
            const uint64_t generation = gs_hires_gl::pictureGeneration();
            const bool changed = (hiresShown && generation != s_presentedGeneration) || (!hiresShown && g_frameTexChanged);
            g_frameTexChanged = false;
            if (!s_presentAlways && !changed && t >= s_overlayUntil && s_lastPresentTime >= 0.0 &&
                t - s_lastPresentTime < 0.25)
            {
                // The same picture: no repaint. Input is still read; a short sleep
                // stands in for the swap's wait.
                PollInputEvents();
                std::this_thread::sleep_for(std::chrono::microseconds(1500));
                if (WindowShouldClose())
                {
                    RUNTIME_LOG("[run] window close requested, breaking out of loop");
                    requestStop();
                    break;
                }
                continue;
            }
            s_lastPresentTime = t;
            s_presentedGeneration = generation;
            // [present] every 2 s: how evenly new pictures reached the screen
            // (a 30 fps game: ~33 ms apart; over 45 ms is a frame shown late).
            static double s_lastNewPicture = -1.0, s_intervalWindow = -1.0, s_maxInterval = 0.0;
            static uint32_t s_newPictures = 0u, s_late = 0u;
            if (changed)
            {
                if (s_lastNewPicture >= 0.0)
                {
                    const double interval = (t - s_lastNewPicture) * 1000.0;
                    s_maxInterval = std::max(s_maxInterval, interval);
                    s_late += interval > 45.0 ? 1u : 0u;
                }
                s_lastNewPicture = t;
                ++s_newPictures;
            }
            if (s_intervalWindow < 0.0)
                s_intervalWindow = t;
            else if (t - s_intervalWindow >= 2.0)
            {
                std::fprintf(stderr, "[present] t=%.1f %u new pictures, the longest %.0f ms apart, %u over 45 ms\n",
                             ps2xHostSeconds(), s_newPictures, s_maxInterval, s_late);
                s_intervalWindow = t;
                s_newPictures = s_late = 0u;
                s_maxInterval = 0.0;
            }
        }
        const double presentStart = ps2xHostSeconds();
        BeginDrawing();
        ClearBackground(BLACK);
        const float screenWidth = static_cast<float>(GetScreenWidth());
        const float screenHeight = static_cast<float>(GetScreenHeight());
        // Present at the TV's 4:3 shape: the GS stretches the framebuffer
        // (often 512 pixels wide) across the whole screen width.
        // PS2X_ASPECT=raw keeps square framebuffer pixels instead.
        static const bool s_rawAspect = []()
        {
            const char *aspect = std::getenv("PS2X_ASPECT");
            return aspect && std::strcmp(aspect, "raw") == 0;
        }();
        // Widescreen (ps2xSetWidescreen, from a game override: the game draws a
        // 16:9 view into its frame buffer): shown at 16:9, movies at 4:3 with
        // side bars. A window that is not full screen takes the 16:9 shape too
        // (and back), keeping its height.
        const bool widescreen = ps2xWidescreen();
        // Flat screens (no 3D world for a second: title cards, loading screens,
        // menus) are left as drawn and shown at 4:3, like movies.
        const bool wideNow = ps2xWidescreenShown() && !(gs_hires::scale() != 0 && s_hiresView && gs_hires_gl::flatScreen());
        {
            static bool s_windowWide = false;
            if (widescreen != s_windowWide && !IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE) && !IsWindowFullscreen())
            {
                s_windowWide = widescreen;
                const int height = GetScreenHeight();
                SetWindowSize(static_cast<int>(std::lround(height * (widescreen ? 16.0 / 9.0 : 4.0 / 3.0))), height);
                std::cerr << "[video] widescreen " << (widescreen ? "on (16:9)" : "off (4:3)") << std::endl;
            }
        }
        const float displayAspect = s_rawAspect ? srcWidth / srcHeight : (wideNow ? 16.0f / 9.0f : 4.0f / 3.0f);
        float dstWidth = screenWidth;
        float dstHeight = screenWidth / displayAspect;
        if (dstHeight > screenHeight)
        {
            dstHeight = screenHeight;
            dstWidth = screenHeight * displayAspect;
        }
        const Rectangle srcRect{0.0f, 0.0f, srcWidth, srcHeight};
        const Rectangle dstRect{
            (screenWidth - dstWidth) * 0.5f,
            (screenHeight - dstHeight) * 0.5f,
            dstWidth,
            dstHeight};
        if (hiresShown)
        {
            // The scaled copy: opaque (its alpha is the GS's, not coverage),
            // with the soft blur at its own texel size unless "sharp".
            SetTextureFilter(hiresTex, TEXTURE_FILTER_BILINEAR);
            rlDrawRenderBatchActive();
            rlDisableColorBlend();
            if (smoothed)
            {
                const float texel[2] = {1.0f / static_cast<float>(hiresTex.width), 1.0f / static_cast<float>(hiresTex.height)};
                BeginShaderMode(smooth.soft);
                SetShaderValue(smooth.soft, smooth.softTexel, texel, SHADER_UNIFORM_VEC2);
                DrawTexturePro(hiresTex, hiresSrc, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
                EndShaderMode();
            }
            else
            {
                DrawTexturePro(hiresTex, hiresSrc, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
            }
            rlDrawRenderBatchActive();
            rlEnableColorBlend();
        }
        else if (smoothed)
        {
            // Soft blur while scaling; in smooth mode from the FXAA render texture,
            // which is stored bottom-up (read its top-left region flipped).
            const float texel[2] = {1.0f / static_cast<float>(FB_WIDTH), 1.0f / static_cast<float>(FB_HEIGHT)};
            BeginShaderMode(smooth.soft);
            SetShaderValue(smooth.soft, smooth.softTexel, texel, SHADER_UNIFORM_VEC2);
            if (smooth.mode == 2)
            {
                const Rectangle smoothRect{0.0f, static_cast<float>(FB_HEIGHT) - srcHeight, srcWidth, -srcHeight};
                DrawTexturePro(smooth.target.texture, smoothRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
            }
            else
            {
                DrawTexturePro(frameTex, srcRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
            }
            EndShaderMode();
        }
        else
        {
            DrawTexturePro(frameTex, srcRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        }
        if (m_debugUiInitialized && m_debugUiDrawCallback)
        {
            m_debugUiDrawCallback(*this, m_debugUiUserData);
        }
        if (GetTime() < s_textureNoticeUntil)
        {
            const int fontSize = std::max(20, GetScreenHeight() / 30);
            DrawRectangle(16, 16, MeasureText(s_textureNotice.c_str(), fontSize) + 24, fontSize + 16, Fade(BLACK, 0.6f));
            DrawText(s_textureNotice.c_str(), 28, 24, fontSize, RAYWHITE);
        }
        else if (GetTime() < s_hiresNoticeUntil)
        {
            const std::string notice = s_hiresView ? "Picture: sharp (drawn at " + std::to_string(gs_hires::scale()) + "x)  (H to change)"
                                                   : std::string("Picture: PS2 resolution  (H to change)");
            const int fontSize = std::max(20, GetScreenHeight() / 30);
            DrawRectangle(16, 16, MeasureText(notice.c_str(), fontSize) + 24, fontSize + 16, Fade(BLACK, 0.6f));
            DrawText(notice.c_str(), 28, 24, fontSize, RAYWHITE);
        }
        else if (GetTime() < s_smoothNoticeUntil)
        {
            const std::string notice = std::string("Picture: ") + smoothingName(smooth.mode) + "  (G to change)";
            const int fontSize = std::max(20, GetScreenHeight() / 30);
            DrawRectangle(16, 16, MeasureText(notice.c_str(), fontSize) + 24, fontSize + 16, Fade(BLACK, 0.6f));
            DrawText(notice.c_str(), 28, 24, fontSize, RAYWHITE);
        }
        if (std::string stateNotice; ps2xSaveStateNotice(stateNotice))
        {
            const int fontSize = std::max(20, GetScreenHeight() / 30);
            const int y = 16 + fontSize + 24;
            DrawRectangle(16, y, MeasureText(stateNotice.c_str(), fontSize) + 24, fontSize + 16, Fade(BLACK, 0.6f));
            DrawText(stateNotice.c_str(), 28, y + 8, fontSize, RAYWHITE);
        }
        if (!g_windowShotPending.empty())
        {
            // Read now, encode the PNG on a thread: encoding stalled the window
            // 0.3-0.5 s, and the game waits for the window's redraw.
            Image window = LoadImageFromScreen();
            g_windowShotsEncoding.fetch_add(1u);
            std::thread([window, name = g_windowShotPending]() mutable
                        {
                            ExportImage(window, name.c_str());
                            UnloadImage(window);
                            g_windowShotsEncoding.fetch_sub(1u);
                        })
                .detach();
            g_windowShotPending.clear();
        }
        EndDrawing();
        s_presentMs = (ps2xHostSeconds() - presentStart) * 1000.0;

        if (WindowShouldClose())
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
    }

    requestStop();
    gs_hires::recorder().windowClosed(); // the GS worker must not wait for a window that is gone
    for (int i = 0; i < 200 && g_windowShotsEncoding.load() != 0u; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10)); // window shots still being written
    presenterStop.store(true, std::memory_order_release);
    if (presenterThread.joinable())
        presenterThread.join();
    g_presenterRunning.store(false, std::memory_order_release);
    if (gameThread.joinable())
    {
        gameThread.join();
    }
    m_memory.stopDmaWorker(); // it feeds the GS worker: stop it first
    g_ps2GsSyncHook = nullptr;
    g_ps2GsDisplayWriteHook = nullptr;
    g_dmaOrderMemory = nullptr;
    g_gsAsync.stop();
    gs_texture_pack::shutdown(); // textures still queued for saving are written
    ps2xRumbleShutdown();

    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }
    UnloadTexture(frameTex);
    CloseWindow();

    RUNTIME_LOG("[run] exiting loop");
}

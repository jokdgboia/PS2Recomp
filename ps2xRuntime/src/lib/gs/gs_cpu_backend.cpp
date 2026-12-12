#include "runtime/gs/gs_hires.h"
#include "runtime/gs/gs_texture_pack.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "ps2_log.h"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

// Seconds since the runner started (ps2_pad.cpp); for time-gated diagnostics.
double ps2xHostSeconds();
// Sequence number shared by the GS order diagnostics (draws and uploads).
static uint64_t g_gsEventSeq = 0;
extern uint8_t g_gifCurrentPath;

namespace
{
    // Set while a band worker draws a deferred batch (FlushPendingUnlocked):
    // primitives draw only rows [t_bandY0, t_bandY1], without nested bands,
    // and indexed textures read the CLUT snapshot taken when they were queued.
    thread_local bool t_inBand = false;
    thread_local int t_bandY0 = 0;
    thread_local int t_bandY1 = -1;
    thread_local const uint16_t *t_clut = nullptr;
    // Decoded texels of the texture the primitive being drawn samples (or
    // null: read VRAM). Exactly what the per-texel VRAM read + CLUT give.
    thread_local const gs_hires::Texture *t_texture = nullptr;

    // PS2X_GS_DECODED=0: always sample textures from VRAM.
    bool gsDecodedSampling()
    {
        static const bool s_on = []()
        {
            const char *text = std::getenv("PS2X_GS_DECODED");
            return !(text && text[0] == '0');
        }();
        return s_on;
    }

    // Texture tracking (page versions, frame buffers, decoded textures) runs
    // for the decoded sampler and for the higher-resolution recording.
    bool gsTracking()
    {
        return gsDecodedSampling() || gs_hires::scale() != 0;
    }
    constexpr int kBandRows = 16;

    // Runs fn(bandY0, bandY1) over [y0, y1] in parallel row bands when a
    // primitive is large enough to be worth it. Bands are 16 rows high and
    // aligned to absolute rows, so no two bands touch the same VRAM word in
    // any pixel format (blocks are 8 or 16 rows tall). Each primitive still
    // finishes completely before the next one starts, so the result is the
    // same as drawing it serially. 4-bit targets (byte shared by two pixels)
    // always draw serially.
    template <typename Fn>
    void forEachRowBand(int y0, int y1, int64_t pixelCount, uint32_t framePsm, Fn &&fn)
    {
        constexpr int64_t kParallelMinPixels = 8192;
        const bool fourBitTarget = framePsm == 0x14u || framePsm == 0x24u || framePsm == 0x2Cu;
        if (y1 < y0)
            return;
        if (t_inBand)
        {
            fn(y0, y1); // already one band of a deferred batch
            return;
        }
        if (pixelCount < kParallelMinPixels || (y1 - y0 + 1) < 2 * kBandRows || fourBitTarget || y0 < 0)
        {
            fn(y0, y1);
            return;
        }
#if defined(__APPLE__)
        struct Job
        {
            Fn *fn;
            int y0;
            int y1;
            int firstBand;
            const uint16_t *clut; // the drawing thread's CLUT snapshot, if any
        } job{&fn, y0, y1, y0 / kBandRows, t_clut};
        const size_t bands = static_cast<size_t>(y1 / kBandRows - y0 / kBandRows + 1);
        dispatch_apply_f(bands, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job,
                         [](void *context, size_t index)
                         {
                             const Job &j = *static_cast<const Job *>(context);
                             const int band = j.firstBand + static_cast<int>(index);
                             const int by0 = std::max(j.y0, band * kBandRows);
                             const int by1 = std::min(j.y1, band * kBandRows + kBandRows - 1);
                             const uint16_t *const savedClut = t_clut;
                             t_clut = j.clut;
                             if (by0 <= by1)
                                 (*j.fn)(by0, by1);
                             t_clut = savedClut;
                         });
#else
        fn(y0, y1);
#endif
    }
}

using namespace GSInternal;

namespace
{
    float fabsQ(float q)
    {
        return (std::fabs(q) > 1.0e-8f) ? q : 1.0f;
    }

    u16 Rgba8888ToRgba5551(u32 c)
    {
        uint32_t r = ((c >> 0) & 0xFF) >> 3;
        uint32_t g = ((c >> 8) & 0xFF) >> 3;
        uint32_t b = ((c >> 16) & 0xFF) >> 3;
        uint32_t a = ((c >> 24) & 0xFF) >> 7;

        return (r | (g << 5) | (b << 10) | (a << 15));
    }

    u32 Rgba5551ToRgba8888(u16 c)
    {
        u32 r = ((c >> 0) & 0x1F) << 3;
        u32 g = ((c >> 5) & 0x1F) << 3;
        u32 b = ((c >> 10) & 0x1F) << 3;
        u32 a = ((c >> 15) & 0x01) << 7;

        return (r | (g << 8) | (b << 16) | (a << 24));
    }

    u32 pack32(u8 r, u8 g, u8 b, u8 a)
    {
        return static_cast<u32>(r) | (g << 8) | (b << 16) | (a << 24);
    }

    uint32_t applyTexa(const GSTexaReg &texa, uint8_t psm, uint32_t texel)
    {
        if (psm == GS_PSM_CT32)
            return texel;

        const uint8_t r = static_cast<uint8_t>(texel & 0xFFu);
        const uint8_t g = static_cast<uint8_t>((texel >> 8) & 0xFFu);
        const uint8_t b = static_cast<uint8_t>((texel >> 16) & 0xFFu);
        const bool rgbZero = r == 0u && g == 0u && b == 0u;
        uint8_t a = static_cast<uint8_t>((texel >> 24) & 0xFFu);

        switch (psm)
        {
        case GS_PSM_CT24:
            a = (texa.aem && rgbZero) ? 0u : texa.ta0;
            break;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            if ((a & 0x80u) != 0u)
                a = texa.ta1;
            else
                a = (texa.aem && rgbZero) ? 0u : texa.ta0;
            break;
        default:
            break;
        }

        return (texel & 0x00FFFFFFu) | (static_cast<uint32_t>(a) << 24);
    }

    uint32_t addrPSMCT16Family(uint32_t basePtr, uint32_t width, uint8_t psm, uint32_t x, uint32_t y)
    {
        switch (psm)
        {
        case GS_PSM_CT16:
            return GSPSMCT16::addrPSMCT16(basePtr, width, x, y);
        case GS_PSM_CT16S:
            return GSPSMCT16::addrPSMCT16S(basePtr, width, x, y);
        case GS_PSM_Z16:
            return GSPSMCT16::addrPSMZ16(basePtr, width, x, y);
        case GS_PSM_Z16S:
            return GSPSMCT16::addrPSMZ16S(basePtr, width, x, y);
        default:
            return 0u;
        }
    }

    std::atomic<uint32_t> s_debugPrimitiveCount{0};
    std::atomic<uint32_t> s_debugPixelCount{0};
    std::atomic<uint32_t> s_debugContext1PrimitiveCount{0};
    std::atomic<uint32_t> s_debugFbp150PixelCount{0};

    int wrapTextureCoordinate(int coordinate,
                              int textureSize,
                              uint8_t mode,
                              uint16_t regionMin,
                              uint16_t regionMax)
    {
        switch (mode & 0x3u)
        {
        case 0: // REPEAT
            return static_cast<int>(static_cast<uint32_t>(coordinate) & static_cast<uint32_t>(textureSize - 1));
        case 1: // CLAMP
            return clampInt(coordinate, 0, textureSize - 1);
        case 2: // REGION_CLAMP
            return std::min(std::max(coordinate, static_cast<int>(regionMin)), static_cast<int>(regionMax));
        case 3: // REGION_REPEAT
            return static_cast<int>((static_cast<uint32_t>(coordinate) & static_cast<uint32_t>(regionMin)) | static_cast<uint32_t>(regionMax));
        default:
            return coordinate;
        }
    }

    bool passesAlphaTest(uint64_t testReg, uint8_t alpha)
    {
        if ((testReg & 0x1u) == 0u)
            return true;

        const uint8_t atst = static_cast<uint8_t>((testReg >> 1) & 0x7u);
        const uint8_t aref = static_cast<uint8_t>((testReg >> 4) & 0xFFu);

        switch (atst)
        {
        case 0:
            return false;
        case 1:
            return true;
        case 2:
            return alpha < aref;
        case 3:
            return alpha <= aref;
        case 4:
            return alpha == aref;
        case 5:
            return alpha >= aref;
        case 6:
            return alpha > aref;
        case 7:
            return alpha != aref;
        default:
            return true;
        }
    }

    struct PixelWriteMask
    {
        bool writeRgb = true;
        bool writeAlpha = true;
        bool writeDepth = true;

        bool writesFramebuffer() const
        {
            return writeRgb || writeAlpha;
        }

        bool writesAnything() const
        {
            return writesFramebuffer() || writeDepth;
        }
    };

    PixelWriteMask classifyAlphaTest(uint64_t testReg, uint8_t alpha, uint8_t framePsm)
    {
        const bool pass = passesAlphaTest(testReg, alpha);
        if (pass)
            return {};

        // TEST.AFAIL controls what happens when the alpha comparison fails.
        switch (static_cast<uint8_t>((testReg >> 12) & 0x3u))
        {
        case 1: // FB_ONLY
            return {true, true, false};
        case 2: // ZB_ONLY
            return {false, false, true};
        case 3: // RGB_ONLY
            // RGB_ONLY is only distinct for RGBA32. The GS treats it as
            // FB_ONLY for RGB24 and RGBA16 framebuffers.
            if (framePsm == GS_PSM_CT32)
                return {true, false, false};
            return {true, true, false};
        case 0: // KEEP
        default:
            return {false, false, false};
        }
    }

    bool passesDestinationAlphaTest(uint64_t testReg, uint8_t framePsm, uint32_t rawFramebufferPixel)
    {
        const bool date = ((testReg >> 14) & 0x1u) != 0u;
        if (!date)
            return true;

        const bool datm = ((testReg >> 15) & 0x1u) != 0u;
        switch (framePsm)
        {
        case GS_PSM_CT32:
            return (((rawFramebufferPixel >> 31) & 0x1u) != 0u) == datm;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            return (((rawFramebufferPixel >> 15) & 0x1u) != 0u) == datm;
        case GS_PSM_CT24:
            // RGB24 has no destination alpha, so DATE always passes.
            return true;
        default:
            return true;
        }
    }

    struct TextureCombineResult
    {
        uint8_t r;
        uint8_t g;
        uint8_t b;
        uint8_t a;
    };

    TextureCombineResult combineTexture(const GSTex0Reg &tex,
                                        uint8_t vr,
                                        uint8_t vg,
                                        uint8_t vb,
                                        uint8_t va,
                                        uint8_t tr,
                                        uint8_t tg,
                                        uint8_t tb,
                                        uint8_t ta)
    {
        const bool textureHasAlpha = tex.tcc != 0u;
        TextureCombineResult out{tr, tg, tb, textureHasAlpha ? ta : va};

        switch (tex.tfx)
        {
        case 0: // MODULATE
            out.r = clampU8((tr * vr) >> 7);
            out.g = clampU8((tg * vg) >> 7);
            out.b = clampU8((tb * vb) >> 7);
            out.a = textureHasAlpha ? clampU8((ta * va) >> 7) : va;
            break;
        case 1: // DECAL
            out.r = tr;
            out.g = tg;
            out.b = tb;
            out.a = textureHasAlpha ? ta : va;
            break;
        case 2: // HIGHLIGHT
            out.r = clampU8(((tr * vr) >> 7) + va);
            out.g = clampU8(((tg * vg) >> 7) + va);
            out.b = clampU8(((tb * vb) >> 7) + va);
            out.a = textureHasAlpha ? clampU8(ta + va) : va;
            break;
        case 3: // HIGHLIGHT2
            out.r = clampU8(((tr * vr) >> 7) + va);
            out.g = clampU8(((tg * vg) >> 7) + va);
            out.b = clampU8(((tb * vb) >> 7) + va);
            out.a = textureHasAlpha ? ta : va;
            break;
        default:
            out.r = tr;
            out.g = tg;
            out.b = tb;
            out.a = textureHasAlpha ? ta : va;
            break;
        }

        return out;
    }

    uint32_t swizzleClutIndexCSM1(uint32_t index)
    {
        // CSM1 swaps address bits 3 and 4. Preserve the remaining bits:
        // 16-bit CLUTs expose a ninth address bit through CSA[4].
        return (index & ~0x18u) | ((index & 0x08u) << 1u) | ((index & 0x10u) >> 1u);
    }

    bool isFourBitIndexedPsm(uint8_t psm)
    {
        return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }

    bool isEightBitIndexedPsm(uint8_t psm)
    {
        return psm == GS_PSM_T8 || psm == GS_PSM_T8H;
    }

    // --- VRAM page footprints for deferred drawing -------------------------
    using VramPageMask = std::array<uint64_t, 8>; // 512 pages of 8 KB = 4 MB

    void vramPageDims(uint32_t psm, uint32_t &pageWidth, uint32_t &pageHeight)
    {
        switch (psm)
        {
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
            pageWidth = 64u;
            pageHeight = 64u;
            return;
        case GS_PSM_T8:
            pageWidth = 128u;
            pageHeight = 64u;
            return;
        case GS_PSM_T4:
            pageWidth = 128u;
            pageHeight = 128u;
            return;
        default: // 32/24-bit colour and depth, T8H, T4HL, T4HH
            pageWidth = 64u;
            pageHeight = 32u;
            return;
        }
    }

    // Pages that pixels (x <= maxX, rows rowLo..rowHi) of a buffer at baseBytes
    // with bufferWidth pixels per row can touch. Page p of the buffer covers
    // blocks base + 32p .. base + 32p + 31, so a base that is not page aligned
    // spills into one more page.
    VramPageMask vramPagesUncached(uint32_t baseBytes, uint32_t bufferWidth, uint32_t maxX, uint32_t psm, int rowLo, int rowHi)
    {
        VramPageMask mask{};
        uint32_t pageWidth = 64u, pageHeight = 32u;
        vramPageDims(psm, pageWidth, pageHeight);
        const uint32_t pagesPerRow = std::max<uint32_t>(1u, (bufferWidth + pageWidth - 1u) / pageWidth);
        const uint32_t lo = static_cast<uint32_t>(std::max(rowLo, 0));
        const uint32_t hi = static_cast<uint32_t>(std::max(rowHi, rowLo < 0 ? 0 : rowLo));
        const uint64_t basePage = baseBytes / 8192u;
        const uint64_t first = basePage + static_cast<uint64_t>(lo / pageHeight) * pagesPerRow;
        const uint64_t last = basePage + static_cast<uint64_t>(hi / pageHeight) * pagesPerRow + maxX / pageWidth +
                              ((baseBytes % 8192u) != 0u ? 1u : 0u);
        if (last - first >= 511u)
        {
            mask.fill(~0ull);
            return mask;
        }
        for (uint64_t page = first; page <= last; ++page)
        {
            const uint32_t wrapped = static_cast<uint32_t>(page % 512u);
            mask[wrapped / 64u] |= 1ull << (wrapped % 64u);
        }
        return mask;
    }

    // Consecutive primitives mostly share their buffers: remember the last few.
    const VramPageMask &vramPages(uint32_t baseBytes, uint32_t bufferWidth, uint32_t maxX, uint32_t psm, int rowLo, int rowHi)
    {
        struct Entry
        {
            uint32_t base = UINT32_MAX, width = 0, maxX = 0, psm = 0;
            int rowLo = 0, rowHi = 0;
            VramPageMask mask{};
        };
        thread_local std::array<Entry, 8> s_cache;
        thread_local uint32_t s_next = 0u;
        for (const Entry &e : s_cache)
        {
            if (e.base == baseBytes && e.width == bufferWidth && e.maxX == maxX && e.psm == psm && e.rowLo == rowLo && e.rowHi == rowHi)
                return e.mask;
        }
        Entry &e = s_cache[s_next++ % s_cache.size()];
        e.base = baseBytes;
        e.width = bufferWidth;
        e.maxX = maxX;
        e.psm = psm;
        e.rowLo = rowLo;
        e.rowHi = rowHi;
        e.mask = vramPagesUncached(baseBytes, bufferWidth, maxX, psm, rowLo, rowHi);
        return e.mask;
    }

    bool pagesIntersect(const VramPageMask &a, const std::array<uint64_t, 8> &b)
    {
        uint64_t any = 0u;
        for (size_t i = 0; i < a.size(); ++i)
            any |= a[i] & b[i];
        return any != 0u;
    }

    void pagesAdd(std::array<uint64_t, 8> &into, const VramPageMask &from)
    {
        for (size_t i = 0; i < into.size(); ++i)
            into[i] |= from[i];
    }

    // Pages a texture can be sampled from (the region clamp/repeat modes can
    // address up to texel 1023).
    const VramPageMask &texturePages(const GSDrawState &state)
    {
        const auto &tex = state.context.tex0;
        const uint64_t clamp = state.context.clamp;
        uint32_t width = std::max<uint32_t>(state.textureWidth, 1u);
        uint32_t height = std::max<uint32_t>(state.textureHeight, 1u);
        if ((clamp & 0x3u) >= 2u)
            width = std::max<uint32_t>(width, 1024u);
        if (((clamp >> 2) & 0x3u) >= 2u)
            height = std::max<uint32_t>(height, 1024u);
        const uint32_t bufferWidth = std::max<uint32_t>(tex.tbw, 1u) * 64u;
        return vramPages(tex.tbp0 * 256u, bufferWidth, width - 1u, tex.psm, 0, static_cast<int>(height) - 1);
    }

    // Frame pages (and depth pages, when written) one primitive can draw
    // into: its bounds with a pixel of margin, inside the scissor. Into
    // frameOnly the frame pages alone.
    VramPageMask primitiveWritePages(const GSPrimitiveBatch &batch, VramPageMask *frameOnly = nullptr)
    {
        const GSContext &ctx = batch.state.context;
        const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
        const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
        float minX = 1.0e9f, maxX = -1.0e9f, minY = 1.0e9f, maxY = -1.0e9f;
        bool ok = batch.vertexCount != 0u;
        for (uint32_t i = 0; i < batch.vertexCount && i < 3u; ++i)
        {
            const float vx = batch.vertices[i].x - ofx, vy = batch.vertices[i].y - ofy;
            if (!(vx == vx) || !(vy == vy))
                ok = false;
            minX = std::min(minX, vx);
            maxX = std::max(maxX, vx);
            minY = std::min(minY, vy);
            maxY = std::max(maxY, vy);
        }
        const int sx0 = static_cast<int>(ctx.scissor.x0), sx1 = static_cast<int>(ctx.scissor.x1);
        const int sy0 = static_cast<int>(ctx.scissor.y0), sy1 = static_cast<int>(ctx.scissor.y1);
        const auto clampTo = [](float value, int lo, int hi)
        {
            const float c = std::min(std::max(value, -65536.0f), 65536.0f);
            return std::clamp(static_cast<int>(c), lo, std::max(lo, hi));
        };
        int y0 = sy0, y1 = sy1, x1 = sx1;
        if (ok)
        {
            y0 = clampTo(std::floor(minY) - 1.0f, sy0, sy1);
            y1 = clampTo(std::ceil(maxY) + 1.0f, sy0, sy1);
            x1 = clampTo(std::ceil(maxX) + 1.0f, sx0, sx1);
        }
        const uint32_t frameWidth = std::max<uint32_t>(ctx.frame.fbw, 1u) * 64u;
        const uint32_t maxX1 = static_cast<uint32_t>(std::max(x1, 0));
        VramPageMask mask = vramPagesUncached(ctx.frame.fbp * 8192u, frameWidth, maxX1, ctx.frame.psm, y0, y1);
        if (frameOnly)
            *frameOnly = mask;
        if (!ctx.zbuf.zmask)
            pagesAdd(mask, vramPagesUncached(ctx.zbuf.zbp * 8192u, frameWidth, maxX1, ctx.zbuf.psm, y0, y1));
        return mask;
    }

    // An opaque fill: an untextured sprite that writes every pixel whatever
    // was there (no blending, alpha or destination-alpha test, frame mask;
    // depth test off or always). Cheap on the CPU.
    bool plainFill(const GSDrawState &state)
    {
        if (state.prim.type != GS_PRIM_SPRITE || state.prim.tme || state.prim.abe)
            return false;
        const GSContext &ctx = state.context;
        if (ctx.frame.fbmsk != 0u)
            return false;
        const uint64_t test = ctx.test;
        if ((test & 1u) && ((test >> 1) & 7u) != 1u)
            return false; // alpha test that can fail
        if ((test >> 14) & 1u)
            return false; // destination alpha test
        if (((test >> 16) & 1u) && ((test >> 17) & 3u) != 1u)
            return false; // depth test that can fail
        return true;
    }

    // Pages of a buffer that a fill sprite covers completely.
    void addCoveredPages(VramPageMask &mask, uint32_t basePage, uint32_t bufferWidth, uint32_t psm, int x0, int y0, int x1, int y1)
    {
        if (psm == GS_PSM_T8 || psm == GS_PSM_T4 || psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH)
            return;
        uint32_t pw = 64u, ph = 32u;
        vramPageDims(psm, pw, ph);
        const int perRow = static_cast<int>(std::max<uint32_t>(1u, (bufferWidth + pw - 1u) / pw));
        const int pxFirst = (x0 + static_cast<int>(pw) - 1) / static_cast<int>(pw);
        const int pxLast = std::min((x1 + 1) / static_cast<int>(pw) - 1, perRow - 1);
        const int pyFirst = (y0 + static_cast<int>(ph) - 1) / static_cast<int>(ph);
        const int pyLast = (y1 + 1) / static_cast<int>(ph) - 1;
        if (pxLast < pxFirst || pyLast < pyFirst || pyLast - pyFirst > 512)
            return;
        for (int py = pyFirst; py <= pyLast; ++py)
            for (int px = pxFirst; px <= pxLast; ++px)
            {
                const uint32_t page = (basePage + static_cast<uint32_t>(py * perRow + px)) % 512u;
                mask[page / 64u] |= 1ull << (page % 64u);
            }
    }

    // The frame (and depth, when written) pages a fill sprite covers
    // completely: its pixels are x0 <= x < x1 (and y), inside the scissor.
    VramPageMask fillCoveredPages(const GSPrimitiveBatch &batch)
    {
        VramPageMask mask{};
        if (batch.vertexCount < 2u)
            return mask;
        const GSContext &ctx = batch.state.context;
        const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
        const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
        const GSVertex &a = batch.vertices[0], &b = batch.vertices[1];
        const float fx0 = std::min(a.x, b.x) - ofx, fx1 = std::max(a.x, b.x) - ofx;
        const float fy0 = std::min(a.y, b.y) - ofy, fy1 = std::max(a.y, b.y) - ofy;
        if (!(fx0 == fx0) || !(fx1 == fx1) || !(fy0 == fy0) || !(fy1 == fy1) || fx0 < -4096.0f || fy0 < -4096.0f ||
            fx1 > 4096.0f || fy1 > 4096.0f)
            return mask;
        const int x0 = std::max(static_cast<int>(std::ceil(fx0)), static_cast<int>(ctx.scissor.x0));
        const int x1 = std::min(static_cast<int>(std::ceil(fx1)) - 1, static_cast<int>(ctx.scissor.x1));
        const int y0 = std::max(static_cast<int>(std::ceil(fy0)), static_cast<int>(ctx.scissor.y0));
        const int y1 = std::min(static_cast<int>(std::ceil(fy1)) - 1, static_cast<int>(ctx.scissor.y1));
        if (x1 < x0 || y1 < y0)
            return mask;
        const uint32_t width = std::max<uint32_t>(ctx.frame.fbw, 1u) * 64u;
        addCoveredPages(mask, ctx.frame.fbp, width, ctx.frame.psm, x0, y0, x1, y1);
        if (!ctx.zbuf.zmask)
        {
            addCoveredPages(mask, ctx.zbuf.zbp, width, ctx.zbuf.psm, x0, y0, x1, y1);
        }
        return mask;
    }

    // Pages holding the texels one primitive samples: its UV/STQ bounds,
    // through the wrap modes. False when they
    // can't be bounded (then use texturePages). A texture's declared size is
    // often far bigger than what is drawn from it (the movie frames are a
    // 1024x1024 texture whose extent wraps around VRAM).
    bool primitiveTexturePages(const GSPrimitiveBatch &batch, VramPageMask &out)
    {
        const GSDrawState &state = batch.state;
        const auto &tex = state.context.tex0;
        const uint64_t clamp = state.context.clamp;
        const float tw = static_cast<float>(std::max<uint32_t>(state.textureWidth, 1u));
        const float th = static_cast<float>(std::max<uint32_t>(state.textureHeight, 1u));
        float u0 = 1e30f, u1 = -1e30f, v0 = 1e30f, v1 = -1e30f;
        int sign = 0;
        for (uint32_t i = 0; i < batch.vertexCount && i < 3u; ++i)
        {
            const GSVertex &vx = batch.vertices[i];
            float u, v;
            if (state.prim.fst)
            {
                u = static_cast<float>(vx.u) / 16.0f;
                v = static_cast<float>(vx.v) / 16.0f;
            }
            else
            {
                // s/q stays between the vertices' values when q keeps its sign.
                const int qs = vx.q > 0.0f ? 1 : (vx.q < 0.0f ? -1 : 0);
                if (qs == 0 || (sign != 0 && qs != sign))
                    return false;
                sign = qs;
                u = vx.s / vx.q * tw;
                v = vx.t / vx.q * th;
            }
            if (!(u == u) || !(v == v))
                return false;
            u0 = std::min(u0, u);
            u1 = std::max(u1, u);
            v0 = std::min(v0, v);
            v1 = std::max(v1, v);
        }
        if (u0 > u1 || u1 - u0 > 4096.0f || v1 - v0 > 4096.0f)
            return false;
        const auto axis = [](uint32_t mode, uint32_t lo, uint32_t hi, float size, float a, float b, int &first, int &last)
        {
            // The texels the pixels land on, with half a texel of tolerance
            // at the far edge (pixels sample short of it; a bilinear tap
            // past them weighs at most half at the outermost pixels). The
            // movie frames (v 0.5..480.5) would trip on row 480, after the
            // uploaded picture, which no pixel really uses.
            const float fa = std::floor(a), fb = std::max(fa, std::ceil(b - 0.5f) - 1.0f);
            const int n = static_cast<int>(size);
            switch (mode)
            {
            case 0: // repeat
                if (fa >= 0.0f && fb <= size - 1.0f)
                {
                    first = static_cast<int>(fa);
                    last = static_cast<int>(fb);
                }
                else
                {
                    first = 0;
                    last = n - 1;
                }
                return true;
            case 1: // clamp
                first = std::clamp(static_cast<int>(std::max(fa, -1.0f)), 0, n - 1);
                last = std::clamp(static_cast<int>(std::min(fb, size)), 0, n - 1);
                return true;
            case 2: // region clamp
                first = std::clamp(static_cast<int>(std::max(fa, -1.0f)), static_cast<int>(lo), static_cast<int>(hi));
                last = std::clamp(static_cast<int>(std::min(fb, 2048.0f)), static_cast<int>(lo), static_cast<int>(hi));
                return true;
            default: // region repeat: any texel the masks allow
                return false;
            }
        };
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
        if (!axis(static_cast<uint32_t>(clamp & 0x3u), static_cast<uint32_t>((clamp >> 4) & 0x3FFu),
                  static_cast<uint32_t>((clamp >> 14) & 0x3FFu), tw, u0, u1, x0, x1) ||
            !axis(static_cast<uint32_t>((clamp >> 2) & 0x3u), static_cast<uint32_t>((clamp >> 24) & 0x3FFu),
                  static_cast<uint32_t>((clamp >> 34) & 0x3FFu), th, v0, v1, y0, y1))
            return false;
        (void)x0;
        const uint32_t bufferWidth = std::max<uint32_t>(tex.tbw, 1u) * 64u;
        out = vramPagesUncached(tex.tbp0 * 256u, bufferWidth, static_cast<uint32_t>(std::max(x1, 0)), tex.psm, y0, y1);
        return true;
    }

    uint8_t lerpChannel(uint8_t c00, uint8_t c10, uint8_t c01, uint8_t c11, float fx, float fy)
    {
        const float top = static_cast<float>(c00) + (static_cast<float>(c10) - static_cast<float>(c00)) * fx;
        const float bottom = static_cast<float>(c01) + (static_cast<float>(c11) - static_cast<float>(c01)) * fx;
        return clampU8(static_cast<int>(std::lround(top + (bottom - top) * fy)));
    }
}

namespace
{
    static constexpr uint32_t kDefaultDisplayWidth = 640u;
    static constexpr uint32_t kDefaultDisplayHeight = 448u;
    static constexpr uint32_t kHostFrameWidth = 640u;
    static constexpr uint32_t kHostFrameHeight = 512u;

    uint16_t encodeFramePixelPSMCT16(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
    {
        return static_cast<uint16_t>(((r >> 3) & 0x1Fu) |
                                     (((g >> 3) & 0x1Fu) << 5) |
                                     (((b >> 3) & 0x1Fu) << 10) |
                                     ((a >= 0x40u) ? 0x8000u : 0u));
    }

    void decodeDisplaySize(uint64_t display64, uint32_t &outWidth, uint32_t &outHeight)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);

        outWidth = (dw + 1u) / (magh + 1u);
        outHeight = dh + 1u;
        if (outWidth < 64u || outHeight < 64u)
        {
            outWidth = kDefaultDisplayWidth;
            outHeight = kDefaultDisplayHeight;
        }
        outWidth = std::min<uint32_t>(outWidth, kHostFrameWidth);
        outHeight = std::min<uint32_t>(outHeight, kHostFrameHeight);
    }

    GSFrameReg decodeDisplayFrame(uint64_t dispfb64)
    {
        GSFrameReg frame{};
        frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
        frame.fbw = static_cast<uint32_t>((dispfb64 >> 9) & 0x3Fu);
        frame.psm = static_cast<uint8_t>((dispfb64 >> 15) & 0x1Fu);
        return frame;
    }

    struct GSDisplayReadOrigin
    {
        uint32_t x = 0u;
        uint32_t y = 0u;
    };

    GSDisplayReadOrigin decodeDisplayReadOrigin(uint64_t dispfb64)
    {
        return {
            static_cast<uint32_t>((dispfb64 >> 32) & 0x7FFu),
            static_cast<uint32_t>((dispfb64 >> 43) & 0x7FFu)};
    }

    bool hasDisplaySetup(uint64_t display64, const GSFrameReg &frame)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);
        return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
    }

    struct GSPmodeState
    {
        bool enableCrt1 = false;
        bool enableCrt2 = false;
        bool mmod = false;
        bool amod = false;
        bool slbg = false;
        uint8_t alp = 0u;
    };

    GSPmodeState decodePmode(uint64_t pmode64)
    {
        return {
            (pmode64 & 0x1ull) != 0ull,
            (pmode64 & 0x2ull) != 0ull,
            ((pmode64 >> 5) & 0x1ull) != 0ull,
            ((pmode64 >> 6) & 0x1ull) != 0ull,
            ((pmode64 >> 7) & 0x1ull) != 0ull,
            static_cast<uint8_t>((pmode64 >> 8) & 0xFFu)};
    }

    struct GSSmode2State
    {
        bool interlaced = false;
        bool frameMode = true;
    };

    GSSmode2State decodeSMode2(uint64_t smode2)
    {
        return {(smode2 & 0x1ull) != 0ull, ((smode2 >> 1) & 0x1ull) != 0ull};
    }

    // Interlaced output, "bob": show only the current field's lines, each
    // doubled. Shown every vsync on a progressive monitor this moves the whole
    // picture up and down by a line 60 times a second and halves the vertical
    // detail (shaking picture, hard-to-read text). Games that draw whole frames
    // (Manhunt: 448 lines, each frame shown for two fields) look right as they
    // are, so the full frame is shown unless PS2X_DEINTERLACE=bob.
    bool bobDeinterlace()
    {
        static const bool s_bob = []()
        {
            const char *text = std::getenv("PS2X_DEINTERLACE");
            return text && std::strcmp(text, "bob") == 0;
        }();
        return s_bob;
    }

    void applyFieldPresentation(std::vector<uint8_t> &pixels, uint32_t width, uint32_t height, bool oddField)
    {
        if (!bobDeinterlace())
            return;
        if (pixels.empty() || width == 0u || height < 2u)
            return;
        const std::vector<uint8_t> source = pixels;
        for (uint32_t y = 0; y < height; ++y)
        {
            uint32_t sourceY = ((y >> 1u) << 1u) + (oddField ? 1u : 0u);
            if (sourceY >= height)
                sourceY = height - 1u;
            std::memcpy(pixels.data() + y * kHostFrameWidth * 4u,
                        source.data() + sourceY * kHostFrameWidth * 4u,
                        width * 4u);
        }
    }

    void normalizePresentationAlpha(std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        for (uint32_t y = 0; y < height; ++y)
        {
            uint8_t *row = pixels.data() + y * kHostFrameWidth * 4u;
            for (uint32_t x = 0; x < width; ++x)
                row[x * 4u + 3u] = 255u;
        }
    }

    uint8_t blendPresentationChannel(uint8_t src, uint8_t dst, uint32_t factor)
    {
        const int delta = static_cast<int>(src) - static_cast<int>(dst);
        return GSInternal::clampU8(static_cast<int>(dst) + ((delta * static_cast<int>(factor)) / 255));
    }

    uint32_t countNonBlackPixels(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        uint32_t count = 0u;
        for (uint32_t y = 0; y < height; ++y)
        {
            const uint8_t *row = pixels.data() + y * kHostFrameWidth * 4u;
            for (uint32_t x = 0; x < width; ++x)
            {
                if (row[x * 4u] != 0u || row[x * 4u + 1u] != 0u || row[x * 4u + 2u] != 0u)
                    ++count;
            }
        }
        return count;
    }
}

GSCpuBackend::GSCpuBackend()
{
    using namespace GSMem;
    static std::once_flag lookupTablesOnce;
    std::call_once(lookupTablesOnce, []()
                   { InitLookupTables(); });
    for (size_t i = 0; i < kPsmHandlerCount; ++i)
    {
        switch (i)
        {
        case GS_PSM_CT32:
            m_readVramFuncs[i] = ReadCT32;
            m_writeVramFuncs[i] = WriteCT32;
            break;
        case GS_PSM_CT24:
            m_readVramFuncs[i] = ReadCT24;
            m_writeVramFuncs[i] = WriteCT24;
            break;
        case GS_PSM_CT16:
            m_readVramFuncs[i] = ReadCT16;
            m_writeVramFuncs[i] = WriteCT16;
            break;
        case GS_PSM_CT16S:
            m_readVramFuncs[i] = ReadCT16S;
            m_writeVramFuncs[i] = WriteCT16S;
            break;
        case GS_PSM_T8:
            m_readVramFuncs[i] = ReadP8;
            m_writeVramFuncs[i] = WriteP8;
            break;
        case GS_PSM_T8H:
            m_readVramFuncs[i] = ReadP8H;
            m_writeVramFuncs[i] = WriteP8H;
            break;
        case GS_PSM_T4:
            m_readVramFuncs[i] = ReadP4;
            m_writeVramFuncs[i] = WriteP4;
            break;
        case GS_PSM_T4HH:
            m_readVramFuncs[i] = ReadP4HH;
            m_writeVramFuncs[i] = WriteP4HH;
            break;
        case GS_PSM_T4HL:
            m_readVramFuncs[i] = ReadP4HL;
            m_writeVramFuncs[i] = WriteP4HL;
            break;
        case GS_PSM_Z32:
            m_readVramFuncs[i] = ReadZ32;
            m_writeVramFuncs[i] = WriteZ32;
            break;
        case GS_PSM_Z24:
            m_readVramFuncs[i] = ReadZ24;
            m_writeVramFuncs[i] = WriteZ24;
            break;
        case GS_PSM_Z16:
            m_readVramFuncs[i] = ReadZ16;
            m_writeVramFuncs[i] = WriteZ16;
            break;
        case GS_PSM_Z16S:
            m_readVramFuncs[i] = ReadZ16S;
            m_writeVramFuncs[i] = WriteZ16S;
            break;
        default:
            m_readVramFuncs[i] = ReadNull;
            m_writeVramFuncs[i] = WriteNull;
            break;
        }
    }
    Reset();
}

GSCpuBackend::~GSCpuBackend()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    WaitInFlightUnlocked();
#if defined(__APPLE__)
    if (m_inFlight.group)
        dispatch_release(static_cast<dispatch_group_t>(m_inFlight.group));
#endif
}

void GSCpuBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    if (vram && vramSize < GSMem::MEMORY_SIZE)
        throw std::invalid_argument("GS CPU backend requires at least 4 MiB of VRAM");

    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
    m_vram = vram;
    m_vramSize = vramSize;
    ResetUnlocked();
}

void GSCpuBackend::Reset()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
    ResetUnlocked();
}

void GSCpuBackend::ResetUnlocked()
{
    m_clut.fill(0u);
    m_clutCbp.fill(0u);
    m_texturePageCache.Invalidate();
    m_transfer = {};
    m_transfer.direction = 3u;
    m_transferState = {};
    m_transferState.direction = 3u;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
}

extern std::atomic<uint64_t> g_gsAa1Primitives;

void GSCpuBackend::Submit(const GSPrimitiveBatch &batch)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_vram || batch.vertexCount == 0u)
        return;
    if (batch.state.prim.aa1)
        g_gsAa1Primitives.fetch_add(1u, std::memory_order_relaxed);
    std::shared_ptr<const gs_hires::Texture> decoded;
    if (gsTracking())
    {
        gs_hires::State st;
        st.draw = batch.state;
        TrackTextureUnlocked(batch.state, st);
        if (gs_hires::scale() != 0)
            RecordHiresUnlocked(batch, st);
        if (gsDecodedSampling() && m_trackLastSoftwareOk)
            decoded = st.texture;
    }
    if (m_trackTexSuspect && gs_hires::gpuOnly())
        CheckGpuOnlyTexelsUnlocked(batch);
    const bool gpuOnlyFill = gs_hires::gpuOnly() && plainFill(batch.state);
    if (gpuOnlyFill)
    {
        // Drawn on the CPU as well (below): what it covers holds real pixels again.
        const VramPageMask covered = fillCoveredPages(batch);
        for (size_t i = 0; i < m_gpuOnlyWritten.size(); ++i)
            m_gpuOnlyWritten[i] &= ~covered[i];
        m_gpuOnlyWasOn = true;
    }
    else if (gs_hires::gpuOnly())
    {
        // The GPU redraw makes the picture: record only (above).
        VramPageMask frameOnly{};
        const VramPageMask drawn = primitiveWritePages(batch, &frameOnly);
        pagesAdd(m_gpuOnlyWritten, drawn);
        m_gpuOnlyWasOn = true;
        static const bool s_dbg = std::getenv("PS2X_GPUONLY_DEBUG") != nullptr;
        if (s_dbg)
        {
            const GSContext &ctx = batch.state.context;
            for (uint32_t page = 0; page < 512u; ++page)
                if (drawn[page / 64u] >> (page % 64u) & 1u)
                    m_gpuOnlyDbgWriter[page] = (frameOnly[page / 64u] >> (page % 64u) & 1u)
                                                   ? (ctx.frame.fbp | (ctx.frame.fbw << 9) | (uint32_t(ctx.frame.psm) << 16))
                                                   : (ctx.zbuf.zbp | (ctx.frame.fbw << 9) | (uint32_t(ctx.zbuf.psm) << 16) | 0x80000000u);
        }
        return;
    }
    if (m_gpuOnlyWasOn && !gpuOnlyFill)
    {
        // CPU drawing resumed (the PS2 picture is shown, or the game read
        // back pixels): frame buffers are redrawn from the next frame on.
        m_gpuOnlyWritten.fill(0u);
        m_gpuOnlyWasOn = false;
    }
    static const bool s_batching = []()
    {
        const char *text = std::getenv("PS2X_GS_BATCH");
        if (text && text[0] == '0')
            return false;
        // These diagnostics look at each draw as it happens.
        return !(std::getenv("PS2X_GSLOAD") || std::getenv("PS2X_TBPTRACE") || std::getenv("PS2X_TEXDUMP") ||
                 std::getenv("PS2X_PROBE") || std::getenv("PS2X_FRAMEDUMP"));
    }();
    if (s_batching && TryDeferUnlocked(batch, decoded))
        return;
    FlushPendingUnlocked();
    t_texture = decoded.get();
    DrawPrimitive(batch);
    t_texture = nullptr;
}

bool GSCpuBackend::TryDeferUnlocked(const GSPrimitiveBatch &batch, const std::shared_ptr<const gs_hires::Texture> &texture)
{
    const GSDrawState &state = batch.state;
    const auto &ctx = state.context;
    const uint32_t fpsm = ctx.frame.psm;
    if (fpsm == GS_PSM_T4 || fpsm == GS_PSM_T4HL || fpsm == GS_PSM_T4HH)
        return false; // two pixels per byte: drawn serially, as before
    if (ctx.scissor.y0 > ctx.scissor.y1 || ctx.scissor.x0 > ctx.scissor.x1 || ctx.scissor.y0 < 0)
        return false;

    // Rows the primitive can touch (a pixel of margin on each side).
    const uint32_t count = std::min<uint32_t>(batch.vertexCount, 3u);
    const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
    const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
    float minY = 1.0e9f, maxY = -1.0e9f, minX = 1.0e9f, maxX = -1.0e9f;
    for (uint32_t i = 0; i < count; ++i)
    {
        const float vy = batch.vertices[i].y - ofy;
        const float vx = batch.vertices[i].x - ofx;
        if (!(vy == vy) || !(vx == vx))
            return false; // NaN
        minY = std::min(minY, vy);
        maxY = std::max(maxY, vy);
        minX = std::min(minX, vx);
        maxX = std::max(maxX, vx);
    }
    const auto clampRow = [&](float value) -> int
    {
        const float clamped = std::min(std::max(value, -65536.0f), 65536.0f);
        return clampInt(static_cast<int>(clamped), ctx.scissor.y0, ctx.scissor.y1);
    };
    const int y0 = clampRow(std::floor(minY) - 1.0f);
    const int y1 = clampRow(std::ceil(maxY) + 1.0f);
    const auto clampCol = [&](float value) -> int
    {
        const float clamped = std::min(std::max(value, -65536.0f), 65536.0f);
        return clampInt(static_cast<int>(clamped), ctx.scissor.x0, ctx.scissor.x1);
    };
    const int x0 = clampCol(std::floor(minX) - 1.0f);
    const int x1 = clampCol(std::ceil(maxX) + 1.0f);

    // VRAM pages read (texture) and written (frame buffer; depth buffer when used).
    const uint32_t frameWidth = std::max<uint32_t>(ctx.frame.fbw, 1u) * 64u;
    const uint32_t maxColumn = static_cast<uint32_t>(std::max<int>(static_cast<int>(ctx.scissor.x1), 0));
    const VramPageMask framePages = vramPages(ctx.frame.fbp * 8192u, frameWidth, maxColumn, fpsm, ctx.scissor.y0, ctx.scissor.y1);
    const bool usesDepth = !ctx.zbuf.zmask || ((ctx.test >> 17) & 0x3u) >= 2u;
    VramPageMask depthPages{};
    if (usesDepth)
        depthPages = vramPages(ctx.zbuf.zbp * 8192u, frameWidth, maxColumn, ctx.zbuf.psm, ctx.scissor.y0, ctx.scissor.y1);
    VramPageMask writePages = framePages;
    pagesAdd(writePages, depthPages);
    VramPageMask readPages{};
    if (state.prim.tme)
    {
        readPages = texturePages(state);
        if (pagesIntersect(readPages, writePages))
            return false; // samples its own target: drawn on its own, as before
    }

    // Two layouts (base, width, format) writing the same pages would map one
    // address to different rows, and so to different bands.
    const auto layoutConflict = [&](uint32_t base, uint32_t psm, const VramPageMask &pages)
    {
        for (const WriteLayout &layout : m_pendingLayouts)
        {
            if (layout.baseBytes == base && layout.widthPixels == frameWidth && layout.psm == psm)
                continue;
            if (pagesIntersect(pages, layout.pages))
                return true;
        }
        return false;
    };
    if (!m_pending.empty() &&
        (pagesIntersect(readPages, m_pendingWritePages) || pagesIntersect(writePages, m_pendingReadPages) ||
         layoutConflict(ctx.frame.fbp * 8192u, fpsm, framePages) ||
         (usesDepth && layoutConflict(ctx.zbuf.zbp * 8192u, ctx.zbuf.psm, depthPages)) ||
         m_pendingLayouts.size() > 8u))
    {
        FlushPendingUnlocked(false); // drawn before the batch this primitive starts
    }

    const auto addLayout = [&](uint32_t base, uint32_t psm, const VramPageMask &pages)
    {
        for (WriteLayout &layout : m_pendingLayouts)
        {
            if (layout.baseBytes == base && layout.widthPixels == frameWidth && layout.psm == psm)
            {
                pagesAdd(layout.pages, pages);
                return;
            }
        }
        WriteLayout layout;
        layout.baseBytes = base;
        layout.widthPixels = frameWidth;
        layout.psm = psm;
        layout.pages = pages;
        m_pendingLayouts.push_back(layout);
    };
    addLayout(ctx.frame.fbp * 8192u, fpsm, framePages);
    if (usesDepth)
        addLayout(ctx.zbuf.zbp * 8192u, ctx.zbuf.psm, depthPages);
    pagesAdd(m_pendingWritePages, writePages);
    pagesAdd(m_pendingReadPages, readPages);

    PendingPrimitive pending;
    pending.batch = batch;
    pending.y0 = y0;
    pending.y1 = y1;
    pending.texture = texture;
    if (state.prim.tme && (isFourBitIndexedPsm(ctx.tex0.psm) || isEightBitIndexedPsm(ctx.tex0.psm)))
    {
        if (!m_pendingClutCurrent)
        {
            m_pendingCluts.push_back(m_clut);
            m_pendingClutCurrent = true;
        }
        pending.clut = static_cast<int32_t>(m_pendingCluts.size() - 1u);
    }
    if (m_pending.empty())
    {
        m_pendingY0 = y0;
        m_pendingY1 = y1;
    }
    else
    {
        m_pendingY0 = std::min(m_pendingY0, y0);
        m_pendingY1 = std::max(m_pendingY1, y1);
    }
    m_pendingArea += static_cast<uint64_t>(x1 - x0 + 1) * static_cast<uint64_t>(y1 - y0 + 1);
    m_pending.push_back(pending);
    if (m_pending.size() >= 4096u)
        FlushPendingUnlocked(false);
    return true;
}

bool GSCpuBackend::PendingTouchesUnlocked(uint32_t baseBytes, uint32_t widthPixels, uint32_t psm, int rowLo, int rowHi) const
{
    if (m_pending.empty())
        return false;
    const VramPageMask &pages = vramPagesUncached(baseBytes, widthPixels, widthPixels, psm, rowLo, rowHi);
    return pagesIntersect(pages, m_pendingReadPages) || pagesIntersect(pages, m_pendingWritePages);
}

void GSCpuBackend::DrawPendingSerialUnlocked()
{
    for (const PendingPrimitive &pending : m_pending)
    {
        t_clut = pending.clut >= 0 ? m_pendingCluts[static_cast<size_t>(pending.clut)].data() : nullptr;
        t_texture = pending.texture.get();
        DrawPrimitiveCore(pending.batch);
    }
    t_clut = nullptr;
    t_texture = nullptr;
}

void GSCpuBackend::CheckGpuOnlyReadUnlocked(const std::array<uint64_t, 8> &pages, const char *what)
{
    if (!m_gpuOnlyWasOn || !pagesIntersect(pages, m_gpuOnlyWritten))
        return;
    static int s_detail = 0;
    if (std::getenv("PS2X_GPUONLY_DEBUG") && s_detail++ < 40)
    {
        std::fprintf(stderr, "[gpuonly] read pages:");
        for (uint32_t page = 0; page < 512u; ++page)
            if (pages[page / 64u] >> (page % 64u) & 1u)
                std::fprintf(stderr, " %u", page);
        std::fprintf(stderr, "\n[gpuonly] GPU-only among them:");
        uint32_t lastWriter = UINT32_MAX;
        for (uint32_t page = 0; page < 512u; ++page)
            if ((pages[page / 64u] & m_gpuOnlyWritten[page / 64u]) >> (page % 64u) & 1u)
            {
                std::fprintf(stderr, " %u", page);
                if (m_gpuOnlyDbgWriter[page] != lastWriter)
                {
                    lastWriter = m_gpuOnlyDbgWriter[page];
                    std::fprintf(stderr, "=%s(bp %u fbw %u psm 0x%x)", (lastWriter & 0x80000000u) ? "Z" : "F",
                                 lastWriter & 0x1FFu, (lastWriter >> 9) & 0x3Fu, (lastWriter >> 16) & 0x3Fu);
                }
            }
        std::fprintf(stderr, "\n");
    }
    char why[160];
    std::snprintf(why, sizeof(why), "the game reads %s, which only the GPU drew", what);
    static const bool s_logOnly = []()
    {
        const char *text = std::getenv("PS2X_GPUONLY_DEBUG");
        return text && text[0] == '2';
    }();
    if (s_logOnly)
    {
        static int s_logged = 0;
        if (s_logged++ < 40)
            std::fprintf(stderr, "[gpuonly] would trip: %s\n", why);
        return;
    }
    gs_hires::tripGpuOnly(why);
}

void GSCpuBackend::CheckGpuOnlyTexelsUnlocked(const GSPrimitiveBatch &batch)
{
    VramPageMask pages{};
    if (!primitiveTexturePages(batch, pages))
        pages = texturePages(batch.state);
    if (!m_gpuOnlyWasOn || !pagesIntersect(pages, m_gpuOnlyWritten))
        return;
    const GSContext &ctx = batch.state.context;
    static int s_detail = 0;
    if (std::getenv("PS2X_GPUONLY_DEBUG") && s_detail++ < 40)
    {
        std::fprintf(stderr, "[gpuonly] fst=%u verts=%u", batch.state.prim.fst, batch.vertexCount);
        for (uint32_t i = 0; i < batch.vertexCount && i < 3u; ++i)
            std::fprintf(stderr, " (u=%u v=%u s=%g t=%g q=%g)", batch.vertices[i].u, batch.vertices[i].v,
                         batch.vertices[i].s, batch.vertices[i].t, batch.vertices[i].q);
        std::fprintf(stderr, " clamp=0x%llx zbp=%u zmsk=%u test=0x%llx tfx=%u tcc=%u abe=%u alpha=0x%llx rgba=(%u,%u,%u,%u)\n",
                     static_cast<unsigned long long>(ctx.clamp), ctx.zbuf.zbp, ctx.zbuf.zmask,
                     static_cast<unsigned long long>(ctx.test), ctx.tex0.tfx, ctx.tex0.tcc, batch.state.prim.abe,
                     static_cast<unsigned long long>(ctx.alpha), batch.vertices[0].r, batch.vertices[0].g,
                     batch.vertices[0].b, batch.vertices[0].a);
    }
    char what[120];
    std::snprintf(what, sizeof(what), "a texture drawn by the game itself (tbp %u tbw %u psm 0x%x %ux%u, frame fbp %u)",
                  ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, batch.state.textureWidth, batch.state.textureHeight,
                  ctx.frame.fbp);
    CheckGpuOnlyReadUnlocked(pages, what);
}

void GSCpuBackend::WaitInFlightUnlocked()
{
    if (!m_inFlight.active)
        return;
#if defined(__APPLE__)
    dispatch_group_wait(static_cast<dispatch_group_t>(m_inFlight.group), DISPATCH_TIME_FOREVER);
#endif
    m_inFlight.active = false;
    m_inFlight.prims.clear();
    m_inFlight.cluts.clear();
    m_inFlight.readPages.fill(0u);
    m_inFlight.writePages.fill(0u);
}

void GSCpuBackend::WaitInFlightForPagesUnlocked(const std::array<uint64_t, 8> &pages, bool writesOnly)
{
    if (m_inFlight.active &&
        (pagesIntersect(pages, m_inFlight.writePages) || (!writesOnly && pagesIntersect(pages, m_inFlight.readPages))))
        WaitInFlightUnlocked();
}

namespace
{
    // One band of rows of a batch: every primitive that reaches it, in order.
    struct BandJob
    {
        GSCpuBackend *self;
        const void *prims;  // const std::vector<PendingPrimitive> *
        const void *cluts;  // const std::vector<std::array<uint16_t, 512>> *
        int firstBand;
    };
}

void GSCpuBackend::DrawBandJob(void *context, size_t index)
{
    const BandJob &j = *static_cast<const BandJob *>(context);
    const auto &prims = *static_cast<const std::vector<PendingPrimitive> *>(j.prims);
    const auto &cluts = *static_cast<const std::vector<std::array<uint16_t, 512>> *>(j.cluts);
    const int by0 = (j.firstBand + static_cast<int>(index)) * kBandRows;
    const int by1 = by0 + kBandRows - 1;
    t_inBand = true;
    t_bandY0 = by0;
    t_bandY1 = by1;
    for (const PendingPrimitive &pending : prims)
    {
        if (pending.y1 < by0 || pending.y0 > by1)
            continue;
        t_clut = pending.clut >= 0 ? cluts[static_cast<size_t>(pending.clut)].data() : nullptr;
        t_texture = pending.texture.get();
        j.self->DrawPrimitiveCore(pending.batch);
    }
    t_inBand = false;
    t_bandY0 = 0;
    t_bandY1 = -1;
    t_clut = nullptr;
    t_texture = nullptr;
}

void GSCpuBackend::FlushPendingUnlocked(bool wait)
{
    if (m_pending.empty())
    {
        if (wait)
            WaitInFlightUnlocked();
        return;
    }
    WaitInFlightUnlocked(); // one batch at a time: this one draws after it

    // PS2X_GS_BATCHCHECK=1: draw each batch band-parallel, then again serially
    // from the same VRAM, and report any byte that differs. Diagnostic (slow).
    static const bool s_check = std::getenv("PS2X_GS_BATCHCHECK") != nullptr;
    // PS2X_GS_ASYNC_DRAW=0: the renderer's thread always waits for its batches.
    static const bool s_async = []()
    {
        const char *text = std::getenv("PS2X_GS_ASYNC_DRAW");
        return !(text && text[0] == '0');
    }();
    thread_local std::vector<uint8_t> s_before, s_banded;
    if (s_check && m_vram)
        s_before.assign(m_vram, m_vram + m_vramSize);

    const int firstBand = std::max(m_pendingY0, 0) / kBandRows;
    const int lastBand = std::max(m_pendingY1, 0) / kBandRows;
    const size_t bands = static_cast<size_t>(lastBand - firstBand + 1);
#if defined(__APPLE__)
    if (!wait && s_async && !s_check && bands >= 2u && m_pendingArea >= 16384u)
    {
        // Hand the batch to the band threads and return: this thread reads
        // the next GIF data meanwhile.
        m_inFlight.prims.swap(m_pending);
        m_inFlight.cluts.swap(m_pendingCluts);
        m_inFlight.readPages = m_pendingReadPages;
        m_inFlight.writePages = m_pendingWritePages;
        m_inFlight.firstBand = firstBand;
        m_inFlight.bands = bands;
        m_inFlight.active = true;
        if (!m_inFlight.group)
            m_inFlight.group = dispatch_group_create();
        dispatch_group_async_f(static_cast<dispatch_group_t>(m_inFlight.group),
                               dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), this,
                               [](void *context)
                               {
                                   GSCpuBackend *self = static_cast<GSCpuBackend *>(context);
                                   BandJob job{self, &self->m_inFlight.prims, &self->m_inFlight.cluts, self->m_inFlight.firstBand};
                                   dispatch_apply_f(self->m_inFlight.bands, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                                    &job, &GSCpuBackend::DrawBandJob);
                               });
        m_pending.clear();
        m_pendingCluts.clear();
        m_pendingClutCurrent = false;
        m_pendingReadPages.fill(0u);
        m_pendingWritePages.fill(0u);
        m_pendingLayouts.clear();
        m_pendingY0 = 0;
        m_pendingY1 = -1;
        m_pendingArea = 0u;
        return;
    }
    if (bands >= 2u && m_pendingArea >= 16384u)
    {
        BandJob job{this, &m_pending, &m_pendingCluts, firstBand};
        dispatch_apply_f(bands, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, &GSCpuBackend::DrawBandJob);
    }
    else
#endif
    {
        DrawPendingSerialUnlocked();
    }

    if (s_check && m_vram)
    {
        static uint64_t s_batches = 0u, s_prims = 0u, s_bad = 0u;
        ++s_batches;
        s_prims += m_pending.size();
        s_banded.assign(m_vram, m_vram + m_vramSize);
        std::memcpy(m_vram, s_before.data(), m_vramSize);
        DrawPendingSerialUnlocked();
        if (std::memcmp(s_banded.data(), m_vram, m_vramSize) != 0)
        {
            ++s_bad;
            if (s_bad <= 6u)
            {
                // Is the serial reference itself repeatable?
                std::vector<uint8_t> serial(m_vram, m_vram + m_vramSize);
                std::memcpy(m_vram, s_before.data(), m_vramSize);
                DrawPendingSerialUnlocked();
                const bool serialRepeatable = std::memcmp(serial.data(), m_vram, m_vramSize) == 0;
                std::fprintf(stderr, "[gsbatch] batch %llu: serial drawing repeatable=%d; primitives by state:\n",
                             static_cast<unsigned long long>(s_batches + 0u), serialRepeatable ? 1 : 0);
                struct Sig
                {
                    uint32_t type, fbp, fbw, fpsm, zbp, zpsm, zmsk, ztst, tme, tbp, tbw, tpsm, tw, th, sx0, sx1, sy0, sy1, clamp;
                    uint32_t count = 0;
                    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
                };
                std::vector<Sig> sigs;
                for (const PendingPrimitive &pending : m_pending)
                {
                    const GSDrawState &st = pending.batch.state;
                    const auto &c = st.context;
                    Sig sig{static_cast<uint32_t>(st.prim.type), c.frame.fbp, c.frame.fbw, c.frame.psm, c.zbuf.zbp, c.zbuf.psm,
                            c.zbuf.zmask ? 1u : 0u, static_cast<uint32_t>((c.test >> 17) & 3u), st.prim.tme ? 1u : 0u,
                            c.tex0.tbp0, c.tex0.tbw, c.tex0.psm, st.textureWidth, st.textureHeight,
                            c.scissor.x0, c.scissor.x1, c.scissor.y0, c.scissor.y1, static_cast<uint32_t>(c.clamp & 0xFu)};
                    Sig *found = nullptr;
                    for (Sig &existing : sigs)
                        if (std::memcmp(&existing, &sig, offsetof(Sig, count)) == 0)
                            found = &existing;
                    if (!found)
                    {
                        sigs.push_back(sig);
                        found = &sigs.back();
                    }
                    ++found->count;
                    const float ofx = static_cast<float>(c.xyoffset.ofx >> 4), ofy = static_cast<float>(c.xyoffset.ofy >> 4);
                    for (uint32_t i = 0; i < std::min<uint32_t>(pending.batch.vertexCount, 3u); ++i)
                    {
                        found->minX = std::min(found->minX, pending.batch.vertices[i].x - ofx);
                        found->maxX = std::max(found->maxX, pending.batch.vertices[i].x - ofx);
                        found->minY = std::min(found->minY, pending.batch.vertices[i].y - ofy);
                        found->maxY = std::max(found->maxY, pending.batch.vertices[i].y - ofy);
                    }
                }
                for (const Sig &sig : sigs)
                    std::fprintf(stderr, "[gsbatch]   x%u type=%u fb=(%u w%u psm%x) z=(%u psm%x msk%u tst%u) tme=%u tex=(%u w%u psm%x %ux%u clamp%x) "
                                         "scissor=(%u-%u,%u-%u) xy=(%.0f..%.0f, %.0f..%.0f)\n",
                                 sig.count, sig.type, sig.fbp, sig.fbw, sig.fpsm, sig.zbp, sig.zpsm, sig.zmsk, sig.ztst, sig.tme, sig.tbp, sig.tbw,
                                 sig.tpsm, sig.tw, sig.th, sig.clamp, sig.sx0, sig.sx1, sig.sy0, sig.sy1, sig.minX, sig.maxX, sig.minY, sig.maxY);
            }
            size_t first = 0u, diffs = 0u;
            for (size_t i = 0; i < m_vramSize; ++i)
            {
                if (s_banded[i] != m_vram[i])
                {
                    if (diffs == 0u)
                        first = i;
                    ++diffs;
                }
            }
            if (s_bad <= 20u)
                std::fprintf(stderr, "[gsbatch] MISMATCH batch=%llu prims=%zu bands=%zu first byte 0x%zx (page %zu) differing bytes=%zu\n",
                             static_cast<unsigned long long>(s_batches), m_pending.size(), bands, first, first / 8192u, diffs);
        }
        if (s_batches % 2000u == 0u)
            std::fprintf(stderr, "[gsbatch] checked %llu batches (%llu primitives), %llu mismatches\n",
                         static_cast<unsigned long long>(s_batches), static_cast<unsigned long long>(s_prims),
                         static_cast<unsigned long long>(s_bad));
    }

    m_pending.clear();
    m_pendingCluts.clear();
    m_pendingClutCurrent = false;
    m_pendingReadPages.fill(0u);
    m_pendingWritePages.fill(0u);
    m_pendingLayouts.clear();
    m_pendingY0 = 0;
    m_pendingY1 = -1;
    m_pendingArea = 0u;
}

void GSCpuBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_vram || (!isFourBitIndexedPsm(tex0.psm) && !isEightBitIndexedPsm(tex0.psm)))
        return;

    switch (tex0.cld)
    {
    case 0u:
    case 6u:
    case 7u:
        return;
    case 1u:
        break;
    case 2u:
        m_clutCbp[0] = tex0.cbp;
        break;
    case 3u:
        m_clutCbp[1] = tex0.cbp;
        break;
    case 4u:
        if (m_clutCbp[0] == tex0.cbp)
            return;
        m_clutCbp[0] = tex0.cbp;
        break;
    case 5u:
        if (m_clutCbp[1] == tex0.cbp)
            return;
        m_clutCbp[1] = tex0.cbp;
        break;
    default:
        return;
    }

    if (!m_pending.empty() || m_inFlight.active)
    {
        const bool csm2 = tex0.csm != 0u;
        const uint32_t width = csm2 ? std::max<uint32_t>(texclut.cbw, 1u) * 64u : 64u;
        const int row = csm2 ? static_cast<int>(texclut.cov) : 0;
        const VramPageMask pages = vramPagesUncached(tex0.cbp * 256u, width,
                                                     csm2 ? static_cast<uint32_t>(texclut.cou) * 16u + 255u : 15u,
                                                     tex0.cpsm, row, csm2 ? row : 15);
        if (pagesIntersect(pages, m_pendingWritePages))
            FlushPendingUnlocked();
        WaitInFlightForPagesUnlocked(pages, true); // a batch still drawing writes the table's source
    }
    if (m_gpuOnlyWasOn)
    {
        const bool csm2 = tex0.csm != 0u;
        const int row = csm2 ? static_cast<int>(texclut.cov) : 0;
        VramPageMask pages{};
        if (!csm2)
        {
            // A CSM1 table (16x16, or 8x2 for 4-bit) is blocks cbp..cbp+3.
            for (uint32_t block = tex0.cbp; block <= tex0.cbp + 3u; block += 3u)
            {
                const uint32_t page = (block / 32u) % 512u;
                pages[page / 64u] |= 1ull << (page % 64u);
            }
        }
        else
            pages = vramPagesUncached(tex0.cbp * 256u, std::max<uint32_t>(texclut.cbw, 1u) * 64u,
                                      static_cast<uint32_t>(texclut.cou) * 16u + 255u, tex0.cpsm, row, row);
        CheckGpuOnlyReadUnlocked(pages, "a palette drawn by the game itself");
    }
    LoadClutUnlocked(tex0, texclut);
    m_pendingClutCurrent = false; // primitives queued from now on use the new table
}

void GSCpuBackend::LoadClutUnlocked(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    ++m_hiresClutGen;
    const bool fourBit = isFourBitIndexedPsm(tex0.psm);
    const bool sixteenBit = tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S;
    const bool thirtyTwoBit = tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24;
    if (!sixteenBit && !thirtyTwoBit)
        return;

    const uint32_t entryCount = fourBit ? 16u : 256u;
    const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
    const uint32_t destinationBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;

    const bool loadCsm1Suffix = tex0.csm == 0u && thirtyTwoBit && !fourBit;
    const uint32_t firstEntry = loadCsm1Suffix ? destinationBase : 0u;

    for (uint32_t entry = firstEntry; entry < entryCount; ++entry)
    {
        uint32_t sourceX = 0u;
        uint32_t sourceY = 0u;
        uint32_t sourceWidth = 1u;

        if (tex0.csm == 0u)
        {
            const uint32_t sourceIndex = swizzleClutIndexCSM1(entry);
            sourceX = sourceIndex & 0x0Fu;
            sourceY = sourceIndex >> 4u;
        }
        else
        {
            sourceWidth = texclut.cbw != 0u ? static_cast<uint32_t>(texclut.cbw) : 1u;
            sourceX = (static_cast<uint32_t>(texclut.cou) << 4u) + entry;
            sourceY = static_cast<uint32_t>(texclut.cov);
        }

        const uint32_t raw = ReadTextureVramUnlocked(tex0.cpsm, tex0.cbp, sourceWidth, sourceX, sourceY); 
        const uint32_t destination = (loadCsm1Suffix ? entry : destinationBase + entry) & (sixteenBit ? 0x1FFu : 0x0FFu);
        if (sixteenBit)
        {
            m_clut[destination] = static_cast<uint16_t>(raw);
        }
        else
        {
            m_clut[destination] = static_cast<uint16_t>(raw & 0xFFFFu);
            m_clut[destination + 256u] = static_cast<uint16_t>(raw >> 16u);
        }
    }
}

void GSCpuBackend::Flush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
}

void GSCpuBackend::TextureFlush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_texturePageCache.Invalidate();
}

void GSCpuBackend::Sync(GSSyncReason)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
}

uint32_t GSCpuBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const_cast<GSCpuBackend *>(this)->FlushPendingUnlocked();
    return ReadVramUnlocked(psm, base, bw, x, y);
}

uint32_t GSCpuBackend::ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    if (!m_vram)
        return 0u;
    return m_readVramFuncs[psm & 0x3Fu](m_vram, base, bw, x, y);
}

uint32_t GSCpuBackend::ReadTextureVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y)
{
    if (!m_vram)
        return 0u;

    return GSMem::ReadTexture(m_texturePageCache, m_vram, psm, base, bw, x, y);
}

void GSCpuBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
    WriteVramUnlocked(psm, base, bw, x, y, value);
}

void GSCpuBackend::WriteVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    if (!m_vram)
        return;
    m_writeVramFuncs[psm & 0x3Fu](m_vram, base, bw, x, y, value);
}

void GSCpuBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const_cast<GSCpuBackend *>(this)->FlushPendingUnlocked();
    if (!m_vram || m_vramSize == 0u)
    {
        out.clear();
        return;
    }
    out.resize(m_vramSize);
    std::memcpy(out.data(), m_vram, m_vramSize);
}

GSTransferSnapshot GSCpuBackend::GetTransferSnapshot() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    GSTransferSnapshot result = m_transferState;
    result.localToHostPendingBytes = m_localToHostReadPos < m_localToHostBuffer.size()
                                         ? m_localToHostBuffer.size() - m_localToHostReadPos
                                         : 0u;
    return result;
}

void GSCpuBackend::DrawPrimitiveCore(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    switch (state.prim.type)
    {
    case GS_PRIM_SPRITE:
        DrawSprite(batch);
        break;
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN:
        DrawTriangle(batch);
        break;
    case GS_PRIM_LINE:
    case GS_PRIM_LINESTRIP:
        DrawLine(batch);
        break;
    case GS_PRIM_POINT:
    {
        const GSVertex &v = batch.vertices[0];
        const auto &ctx = state.context;
        int px = static_cast<int>(v.x) - (ctx.xyoffset.ofx >> 4);
        int py = static_cast<int>(v.y) - (ctx.xyoffset.ofy >> 4);
        if (t_inBand && (py < t_bandY0 || py > t_bandY1))
            break;
        WritePixel(state, px, py, static_cast<u32>(v.z), v.r, v.g, v.b, v.a, v.fog);
        break;
    }
    default:
        break;
    }
}

void GSCpuBackend::DrawPrimitive(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const auto &ctx = state.context;
    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t primitiveIndex = s_debugPrimitiveCount.fetch_add(1u, std::memory_order_relaxed);
        if (primitiveIndex < 64u)
        {
            std::cout << "[gs:prim] idx=" << primitiveIndex
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tw=" << static_cast<uint32_t>(ctx.tex0.tw)
                      << " th=" << static_cast<uint32_t>(ctx.tex0.th)
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec
                      << " v0=(" << batch.vertices[0].x << "," << batch.vertices[0].y << ")"
                      << " uv0=(" << (batch.vertices[0].u >> 4) << "," << (batch.vertices[0].v >> 4) << ")"
                      << " stq0=(" << batch.vertices[0].s << "," << batch.vertices[0].t << "," << batch.vertices[0].q << ")"
                      << " v1=(" << batch.vertices[1].x << "," << batch.vertices[1].y << ")"
                      << " uv1=(" << (batch.vertices[1].u >> 4) << "," << (batch.vertices[1].v >> 4) << ")"
                      << " stq1=(" << batch.vertices[1].s << "," << batch.vertices[1].t << "," << batch.vertices[1].q << ")"
                      << " v2=(" << batch.vertices[2].x << "," << batch.vertices[2].y << ")"
                      << " uv2=(" << (batch.vertices[2].u >> 4) << "," << (batch.vertices[2].v >> 4) << ")"
                      << " stq2=(" << batch.vertices[2].s << "," << batch.vertices[2].t << "," << batch.vertices[2].q << ")"
                      << " rgba0=(" << static_cast<uint32_t>(batch.vertices[0].r) << ","
                      << static_cast<uint32_t>(batch.vertices[0].g) << ","
                      << static_cast<uint32_t>(batch.vertices[0].b) << ","
                      << static_cast<uint32_t>(batch.vertices[0].a) << ")"
                      << " rgba1=(" << static_cast<uint32_t>(batch.vertices[1].r) << ","
                      << static_cast<uint32_t>(batch.vertices[1].g) << ","
                      << static_cast<uint32_t>(batch.vertices[1].b) << ","
                      << static_cast<uint32_t>(batch.vertices[1].a) << ")"
                      << " rgba2=(" << static_cast<uint32_t>(batch.vertices[2].r) << ","
                      << static_cast<uint32_t>(batch.vertices[2].g) << ","
                      << static_cast<uint32_t>(batch.vertices[2].b) << ","
                      << static_cast<uint32_t>(batch.vertices[2].a) << ")"
                      << std::endl;
        }
    });

    PS2_IF_AGRESSIVE_LOGS({
        if ((state.prim.ctxt != 0u || ctx.frame.fbp == 150u) &&
            s_debugContext1PrimitiveCount.fetch_add(1u, std::memory_order_relaxed) < 32u)
        {
            std::cout << "[gs:copy-prim]"
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec << std::endl;
        }
    });

    // PS2X_GSLOAD: every 2 s of host time, print where the renderer's time went,
    // grouped by primitive kind, target frame buffer and texturing. Diagnostic.
    static const bool s_gsLoad = std::getenv("PS2X_GSLOAD") != nullptr;
    struct LoadKey
    {
        uint64_t value;
        bool operator==(const LoadKey &other) const { return value == other.value; }
    };
    struct LoadKeyHash
    {
        size_t operator()(const LoadKey &key) const { return std::hash<uint64_t>()(key.value); }
    };
    struct LoadEntry
    {
        uint64_t count = 0;
        uint64_t area = 0;
        uint64_t nanoseconds = 0;
    };
    static std::unordered_map<LoadKey, LoadEntry, LoadKeyHash> s_load;
    static auto s_loadStart = std::chrono::steady_clock::now();
    const auto drawStart = s_gsLoad ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    DrawPrimitiveCore(batch);

    // PS2X_FRAMEDUMP=seconds: from that host time, for 0.1 s (about three game
    // frames), every draw in order; consecutive draws with the same state on
    // one line (how many, their bounding box). Shows how a frame is composed:
    // which buffers are drawn into and read as textures, with which blending.
    {
        static const double s_dumpAt = []()
        {
            const char *text = std::getenv("PS2X_FRAMEDUMP");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        struct DumpRun
        {
            std::string key;
            uint32_t count = 0;
            float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
        };
        static DumpRun s_run;
        static bool s_dumpDone = false;
        if (s_dumpAt >= 0.0 && !s_dumpDone)
        {
            const double now = ps2xHostSeconds();
            const auto flushRun = []()
            {
                if (s_run.count != 0u)
                    std::fprintf(stderr, "[framedump] %s n=%u box=%.0f,%.0f-%.0f,%.0f\n", s_run.key.c_str(), s_run.count,
                                 s_run.x0, s_run.y0, s_run.x1, s_run.y1);
                s_run = DumpRun{};
            };
            if (now >= s_dumpAt + 0.1)
            {
                flushRun();
                s_dumpDone = true;
            }
            else if (now >= s_dumpAt)
            {
                const GSContext &c = state.context;
                const uint64_t a = c.alpha;
                const uint64_t t = c.test;
                char key[400];
                std::snprintf(key, sizeof(key),
                              "type=%u fb=%u/%u/%02x msk=%08x z=%u/%02x/%s ztst=%u ate=%u atst=%u aref=%u afail=%u date=%u "
                              "tme=%u tex=%u/%u/%02x %ux%u tfx=%u tcc=%u clut=%u/%02x lin=%u fst=%u "
                              "abe=%u blend=%u%u%u%u/fix%u fge=%u iip=%u sc=%u,%u-%u,%u",
                              static_cast<unsigned>(state.prim.type), c.frame.fbp, c.frame.fbw, c.frame.psm, c.frame.fbmsk,
                              c.zbuf.zbp, c.zbuf.psm, c.zbuf.zmask ? "ro" : "rw", static_cast<unsigned>((t >> 17) & 3u),
                              static_cast<unsigned>(t & 1u), static_cast<unsigned>((t >> 1) & 7u),
                              static_cast<unsigned>((t >> 4) & 0xFFu), static_cast<unsigned>((t >> 12) & 3u),
                              static_cast<unsigned>((t >> 14) & 1u),
                              state.prim.tme ? 1u : 0u, c.tex0.tbp0, c.tex0.tbw, c.tex0.psm, 1u << c.tex0.tw, 1u << c.tex0.th,
                              c.tex0.tfx, c.tex0.tcc, c.tex0.cbp, c.tex0.cpsm, state.linearFilter ? 1u : 0u,
                              state.prim.fst ? 1u : 0u, state.prim.abe ? 1u : 0u,
                              static_cast<unsigned>(a & 3u), static_cast<unsigned>((a >> 2) & 3u),
                              static_cast<unsigned>((a >> 4) & 3u), static_cast<unsigned>((a >> 6) & 3u),
                              static_cast<unsigned>((a >> 32) & 0xFFu), state.prim.fge ? 1u : 0u, state.prim.iip ? 1u : 0u,
                              c.scissor.x0, c.scissor.y0, c.scissor.x1, c.scissor.y1);
                if (s_run.key != key)
                {
                    flushRun();
                    s_run.key = key;
                    s_run.x0 = s_run.y0 = 1e9f;
                    s_run.x1 = s_run.y1 = -1e9f;
                }
                ++s_run.count;
                for (uint32_t i = 0; i < batch.vertexCount; ++i)
                {
                    s_run.x0 = std::min(s_run.x0, batch.vertices[i].x);
                    s_run.y0 = std::min(s_run.y0, batch.vertices[i].y);
                    s_run.x1 = std::max(s_run.x1, batch.vertices[i].x);
                    s_run.y1 = std::max(s_run.y1, batch.vertices[i].y);
                }
            }
        }
    }

    // PS2X_TBPTRACE=tbp,seconds: after that time, log the first 200 draws
    // that sample from that texture base and (with PS2X_UPLOADPROBE covering
    // it) the uploads, with a shared sequence number, to check their order.
    {
        static const std::pair<uint32_t, double> s_trace = []()
        {
            uint32_t tbp = UINT32_MAX;
            double after = 0.0;
            if (const char *text = std::getenv("PS2X_TBPTRACE"))
                std::sscanf(text, "%u,%lf", &tbp, &after);
            return std::make_pair(tbp, after);
        }();
        static uint32_t s_logged = 0u;
        if (s_trace.first != UINT32_MAX && state.prim.tme && ctx.tex0.tbp0 == s_trace.first && s_logged < 200u &&
            ps2xHostSeconds() >= s_trace.second)
        {
            ++s_logged;
            std::fprintf(stderr, "[tbptrace] seq=%llu draw type=%u tbp=%u tbw=%u psm=0x%x tw=%u th=%u cbp=%u fbp=%u\n",
                         static_cast<unsigned long long>(g_gsEventSeq++), static_cast<uint32_t>(state.prim.type),
                         ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, ctx.tex0.tw, ctx.tex0.th, ctx.tex0.cbp, ctx.frame.fbp);
        }
    }

    // PS2X_TEXDUMP=psm,seconds (psm in hex, e.g. 14 for 4-bit): after that
    // many seconds, save the next 8 distinct textures of that format that are
    // drawn with, decoded through the current CLUT exactly as the sampler
    // sees them, as texdump_<tbp>_<psm>.bmp in the working directory.
    {
        struct TexDump
        {
            bool on = false;
            uint32_t psm = 0;
            double after = 0.0;
        };
        static const TexDump s_dump = []()
        {
            TexDump d;
            if (const char *text = std::getenv("PS2X_TEXDUMP"))
                d.on = std::sscanf(text, "%x,%lf", &d.psm, &d.after) == 2;
            return d;
        }();
        static std::vector<uint32_t> s_dumped;
        if (s_dump.on && state.prim.tme && ctx.tex0.psm == s_dump.psm && s_dumped.size() < 8u &&
            ps2xHostSeconds() >= s_dump.after &&
            std::find(s_dumped.begin(), s_dumped.end(), ctx.tex0.tbp0) == s_dumped.end())
        {
            s_dumped.push_back(ctx.tex0.tbp0);
            const int w = state.textureWidth;
            const int h = state.textureHeight;
            std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3u);
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    const uint32_t raw = ReadTextureVramUnlocked(ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw, x, y);
                    uint32_t rgba = raw;
                    if (isFourBitIndexedPsm(ctx.tex0.psm) || isEightBitIndexedPsm(ctx.tex0.psm))
                        rgba = LookupCLUT(state, static_cast<u8>(raw), ctx.tex0.cpsm, ctx.tex0.csm, ctx.tex0.csa, ctx.tex0.psm);
                    uint8_t *px = &bgr[(static_cast<size_t>(h - 1 - y) * w + x) * 3u]; // BMP rows go bottom-up
                    px[0] = static_cast<uint8_t>(rgba >> 16);
                    px[1] = static_cast<uint8_t>(rgba >> 8);
                    px[2] = static_cast<uint8_t>(rgba);
                }
            }
            char name[64];
            std::snprintf(name, sizeof(name), "texdump_%u_%02x.bmp", ctx.tex0.tbp0, ctx.tex0.psm);
            if (std::FILE *f = std::fopen(name, "wb"))
            {
                const uint32_t rowBytes = static_cast<uint32_t>(w) * 3u; // w is a power of two >= 4: rows are 4-byte aligned
                const uint32_t dataBytes = rowBytes * static_cast<uint32_t>(h);
                uint8_t header[54] = {'B', 'M'};
                auto put32 = [&](int at, uint32_t v) { std::memcpy(header + at, &v, 4); };
                put32(2, 54u + dataBytes);
                put32(10, 54u);
                put32(14, 40u);
                put32(18, static_cast<uint32_t>(w));
                put32(22, static_cast<uint32_t>(h));
                header[26] = 1;
                header[28] = 24;
                put32(34, dataBytes);
                std::fwrite(header, 1, sizeof(header), f);
                std::fwrite(bgr.data(), 1, bgr.size(), f);
                std::fclose(f);
                std::fprintf(stderr, "[texdump] %s %dx%d tbw=%u cbp=%u cpsm=0x%x csa=%u\n", name, w, h, ctx.tex0.tbw, ctx.tex0.cbp, ctx.tex0.cpsm, ctx.tex0.csa);
            }
        }
    }

    // PS2X_PROBE=x,y,seconds[,count]: after that many seconds, log the next 60
    // (or count) primitives whose bounding box covers framebuffer pixel (x, y),
    // with the state that decides their colour. Finds what draws a wrong-looking
    // spot. x = -1: any position, but only bounding boxes of at least 64x64.
    // PS2X_PROBE_ADD=1: only additively blended ones (Cs*a + Cd: glows, lights).
    // PS2X_PROBE_SELF=1 with x = -1: only primitives textured from the buffer
    // they draw into (any size): render-to-texture chains such as reductions.
    {
        struct Probe
        {
            bool on = false;
            int x = 0, y = 0;
            double after = 0.0;
            unsigned count = 60u;
            bool additiveOnly = false;
            bool selfOnly = false;
            int alphaOnly = -1;
        };
        static const Probe s_probe = []()
        {
            Probe p;
            if (const char *text = std::getenv("PS2X_PROBE"))
            {
                const int fields = std::sscanf(text, "%d,%d,%lf,%u", &p.x, &p.y, &p.after, &p.count);
                p.on = fields >= 3;
                if (fields < 4)
                    p.count = 60u;
            }
            p.additiveOnly = std::getenv("PS2X_PROBE_ADD") != nullptr;
            p.selfOnly = std::getenv("PS2X_PROBE_SELF") != nullptr;
            // PS2X_PROBE_ALPHA=0x48: only primitives with that ALPHA register low byte (any size).
            if (const char *alphaText = std::getenv("PS2X_PROBE_ALPHA"))
                p.alphaOnly = static_cast<int>(std::strtol(alphaText, nullptr, 0));
            return p;
        }();
        static uint32_t s_probed = 0u;
        // ALPHA = (A - B) * C + D: additive is A = Cs (0), B = 0 (2), D = Cd (1).
        const bool additive = state.prim.abe && (ctx.alpha & 0x3u) == 0u && ((ctx.alpha >> 2) & 0x3u) == 2u &&
                              ((ctx.alpha >> 6) & 0x3u) == 1u;
        if (s_probe.on && s_probed < s_probe.count && batch.vertexCount > 0u && ps2xHostSeconds() >= s_probe.after &&
            (!s_probe.additiveOnly || additive) &&
            (!s_probe.selfOnly || (state.prim.tme && ctx.tex0.tbp0 == ctx.frame.fbp * 32u)) &&
            (s_probe.alphaOnly < 0 || (state.prim.abe && static_cast<int>(ctx.alpha & 0xFFu) == s_probe.alphaOnly)))
        {
            const int pofx = ctx.xyoffset.ofx >> 4;
            const int pofy = ctx.xyoffset.ofy >> 4;
            const uint32_t count = std::min<uint32_t>(batch.vertexCount, 3u);
            float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
            for (uint32_t i = 0; i < count; ++i)
            {
                minX = std::min(minX, batch.vertices[i].x - pofx);
                maxX = std::max(maxX, batch.vertices[i].x - pofx);
                minY = std::min(minY, batch.vertices[i].y - pofy);
                maxY = std::max(maxY, batch.vertices[i].y - pofy);
            }
            const bool covers = s_probe.x < 0 ? (s_probe.selfOnly || s_probe.alphaOnly >= 0 || (maxX - minX >= 64.0f && maxY - minY >= 64.0f))
                                               : (s_probe.x >= minX && s_probe.x <= maxX && s_probe.y >= minY && s_probe.y <= maxY);
            if (covers)
            {
                ++s_probed;
                std::fprintf(stderr,
                             "[probe] t=%.2f type=%u iip=%u tme=%u fge=%u abe=%u fst=%u fbp=%u fpsm=0x%x fbmsk=0x%x zbp=%u zmsk=%u "
                             "tex=(tbp=%u tbw=%u psm=0x%x tw=%u th=%u tcc=%u tfx=%u cbp=%u cpsm=0x%x csa=%u) "
                             "tex1=0x%llx clamp=0x%llx alpha=0x%llx test=0x%llx fba=0x%llx texa=(%u,%u,%u) fog=(%u,%u,%u) xyoffset16=(%u,%u)\n",
                             ps2xHostSeconds(), static_cast<uint32_t>(state.prim.type), state.prim.iip, state.prim.tme, state.prim.fge,
                             state.prim.abe, state.prim.fst, ctx.frame.fbp, ctx.frame.psm, ctx.frame.fbmsk, ctx.zbuf.zbp, static_cast<uint32_t>(ctx.zbuf.zmask),
                             ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, ctx.tex0.tw, ctx.tex0.th, ctx.tex0.tcc, ctx.tex0.tfx,
                             ctx.tex0.cbp, ctx.tex0.cpsm, ctx.tex0.csa,
                             static_cast<unsigned long long>(ctx.tex1), static_cast<unsigned long long>(ctx.clamp),
                             static_cast<unsigned long long>(ctx.alpha), static_cast<unsigned long long>(ctx.test),
                             static_cast<unsigned long long>(ctx.fba), state.texa.ta0, state.texa.aem, state.texa.ta1,
                             state.fogR, state.fogG, state.fogB,
                             static_cast<unsigned>(ctx.xyoffset.ofx), static_cast<unsigned>(ctx.xyoffset.ofy));
                for (uint32_t i = 0; i < count; ++i)
                {
                    const GSVertex &vx = batch.vertices[i];
                    std::fprintf(stderr, "[probe]   v%u xy=(%.4f,%.4f) z=%.0f stq=(%.9g,%.9g,%.9g) uv=(%u,%u) rgba=(%u,%u,%u,%u) fog=%u\n",
                                 i, vx.x - static_cast<float>(ctx.xyoffset.ofx) / 16.0f, vx.y - static_cast<float>(ctx.xyoffset.ofy) / 16.0f, static_cast<double>(vx.z), vx.s, vx.t, vx.q, vx.u >> 4, vx.v >> 4,
                                 vx.r, vx.g, vx.b, vx.a, vx.fog);
                }
                // The probed pixel once this primitive is drawn.
                if (s_probe.x >= 0)
                    std::fprintf(stderr, "[probe]   pixel after: 0x%08x\n",
                                 ReadVramUnlocked(ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp),
                                                  std::max<uint32_t>(ctx.frame.fbw, 1u), static_cast<uint32_t>(s_probe.x),
                                                  static_cast<uint32_t>(s_probe.y)));
            }
        }
    }

    if (s_gsLoad)
    {
        const auto drawEnd = std::chrono::steady_clock::now();
        const int ofx = ctx.xyoffset.ofx >> 4;
        const int ofy = ctx.xyoffset.ofy >> 4;
        const uint32_t vertexCount = std::min<uint32_t>(batch.vertexCount, 3u);
        float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
        for (uint32_t i = 0; i < vertexCount; ++i)
        {
            minX = std::min(minX, batch.vertices[i].x - ofx);
            maxX = std::max(maxX, batch.vertices[i].x - ofx);
            minY = std::min(minY, batch.vertices[i].y - ofy);
            maxY = std::max(maxY, batch.vertices[i].y - ofy);
        }
        const float x0 = std::max(minX, static_cast<float>(ctx.scissor.x0));
        const float x1 = std::min(maxX, static_cast<float>(ctx.scissor.x1));
        const float y0 = std::max(minY, static_cast<float>(ctx.scissor.y0));
        const float y1 = std::min(maxY, static_cast<float>(ctx.scissor.y1));
        const uint64_t area = (x1 >= x0 && y1 >= y0) ? static_cast<uint64_t>((x1 - x0 + 1.0f) * (y1 - y0 + 1.0f)) : 0u;
        const uint64_t key = (static_cast<uint64_t>(state.prim.type) << 40) |
                             (static_cast<uint64_t>(ctx.frame.fbp & 0x1FFu) << 24) |
                             (static_cast<uint64_t>(state.prim.tme) << 20) |
                             (static_cast<uint64_t>(state.prim.abe) << 16) |
                             (static_cast<uint64_t>(state.linearFilter ? 1u : 0u) << 12) |
                             (static_cast<uint64_t>(ctx.tex0.psm) << 4);
        static uint32_t s_bigDumped = 0u;
        if (area > 100000u && s_bigDumped < 24u && state.prim.type == GS_PRIM_TRISTRIP)
        {
            ++s_bigDumped;
            std::fprintf(stderr, "[gs:big] fbp=%u fbw=%u fpsm=0x%x scissor=(%d,%d)-(%d,%d) ofs=(%d,%d) tex=(tbp=%u tbw=%u psm=0x%x tw=%u th=%u) fst=%u\n",
                         ctx.frame.fbp, ctx.frame.fbw, ctx.frame.psm, ctx.scissor.x0, ctx.scissor.y0, ctx.scissor.x1, ctx.scissor.y1,
                         ofx, ofy, ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, ctx.tex0.tw, ctx.tex0.th, state.prim.fst);
            for (uint32_t i = 0; i < vertexCount; ++i)
            {
                const GSVertex &vx = batch.vertices[i];
                std::fprintf(stderr, "[gs:big]   v%u xy=(%.1f,%.1f) z=%.0f stq=(%g,%g,%g) uv=(%u,%u) rgba=(%u,%u,%u,%u)\n",
                             i, vx.x, vx.y, static_cast<double>(vx.z), vx.s, vx.t, vx.q, vx.u >> 4, vx.v >> 4, vx.r, vx.g, vx.b, vx.a);
            }
        }
        LoadEntry &entry = s_load[LoadKey{key}];
        ++entry.count;
        entry.area += area;
        entry.nanoseconds += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(drawEnd - drawStart).count());
        if (drawEnd - s_loadStart >= std::chrono::seconds(2))
        {
            s_loadStart = drawEnd;
            std::vector<std::pair<uint64_t, LoadEntry>> ranked;
            uint64_t totalNs = 0;
            for (const auto &[k, e] : s_load)
            {
                ranked.emplace_back(k.value, e);
                totalNs += e.nanoseconds;
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b)
                      { return a.second.nanoseconds > b.second.nanoseconds; });
            std::fprintf(stderr, "[gs:load] %.0f ms drawing in 2 s:\n", totalNs / 1e6);
            for (size_t i = 0; i < ranked.size() && i < 10u; ++i)
            {
                const uint64_t k = ranked[i].first;
                const LoadEntry &e = ranked[i].second;
                std::fprintf(stderr, "[gs:load]  type=%u fbp=%u tme=%u abe=%u linear=%u tpsm=0x%02x prims=%llu area=%llu ms=%.1f ns/px=%.1f\n",
                             static_cast<unsigned>((k >> 40) & 0xFF), static_cast<unsigned>((k >> 24) & 0x1FF),
                             static_cast<unsigned>((k >> 20) & 1), static_cast<unsigned>((k >> 16) & 1),
                             static_cast<unsigned>((k >> 12) & 1), static_cast<unsigned>((k >> 4) & 0x3F),
                             static_cast<unsigned long long>(e.count), static_cast<unsigned long long>(e.area),
                             e.nanoseconds / 1e6, e.area ? static_cast<double>(e.nanoseconds) / static_cast<double>(e.area) : 0.0);
            }
            s_load.clear();
        }
    }
}

void GSCpuBackend::WritePixel(const GSDrawState &state, int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog)
{
    const auto &ctx = state.context;
    if (x < ctx.scissor.x0 || x > ctx.scissor.x1 || y < ctx.scissor.y0 || y > ctx.scissor.y1)
        return;

    if (state.prim.fge)
    {
        const uint32_t inverseFog = 255u - fog;
        auto applyFog = [&](uint8_t input, uint8_t fogColor) -> uint8_t
        {
            return static_cast<uint8_t>(((static_cast<uint32_t>(fog) * input) >> 8) + ((inverseFog * fogColor) >> 8));
        };

        r = applyFog(r, state.fogR);
        g = applyFog(g, state.fogG);
        b = applyFog(b, state.fogB);
    }

    const u32 fbp = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
    const u32 fbw = std::max<u32>(ctx.frame.fbw, 1u);
    const u32 fpsm = ctx.frame.psm;
    const u32 zbp = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
    const u32 zpsm = ctx.zbuf.psm;

    const PixelWriteMask writeMask = classifyAlphaTest(ctx.test, a, static_cast<uint8_t>(fpsm));
    if (!writeMask.writesAnything())
    {
        return;
    }

    const uint32_t ztestMethod = static_cast<uint32_t>((ctx.test >> 17) & 3u);
    const bool alphaBlendEnabled = state.prim.abe;
    const bool preserveDestinationAlpha = writeMask.writeRgb && !writeMask.writeAlpha && fpsm == GS_PSM_CT32;
    const bool destinationAlphaTestNeedsRead = ((ctx.test >> 14) & 0x1u) != 0u && (fpsm == GS_PSM_CT32 || fpsm == GS_PSM_CT16 || fpsm == GS_PSM_CT16S);

    // small optimization, avoid reading the framebuffer for simple draws
    // TODO: only one address lookup for rmw
    const bool frmw = destinationAlphaTestNeedsRead || (writeMask.writesFramebuffer() && ((ctx.frame.fbmsk != 0) || alphaBlendEnabled || preserveDestinationAlpha));

    u32 rawFramebufferPixel = 0;
    u32 fbrgba = 0;
    if (frmw)
    {
        rawFramebufferPixel = ReadVramUnlocked(fpsm, fbp, fbw, x, y);
        fbrgba = rawFramebufferPixel;

        if (bitsPerPixel(fpsm) == 16)
        {
            fbrgba = Rgba5551ToRgba8888(fbrgba);
        }
        else if (fpsm == GS_PSM_CT24)
        {
            // The GS supplies 0x80 as destination alpha for RGB24 blending.
            fbrgba |= 0x80000000u;
        }
    }

    if (!passesDestinationAlphaTest(ctx.test, static_cast<uint8_t>(fpsm), rawFramebufferPixel))
    {
        return;
    }

    bool zpass = false;
    uint32_t storedZ = 0u;
    switch (ztestMethod)
    {
    case 0:
        zpass = false;
        break;
    case 1:
        zpass = true;
        break;
    case 2:
        storedZ = ReadVramUnlocked(zpsm, zbp, fbw, x, y);
        zpass = static_cast<uint32_t>(z) >= storedZ;
        break;
    case 3:
        storedZ = ReadVramUnlocked(zpsm, zbp, fbw, x, y);
        zpass = static_cast<uint32_t>(z) > storedZ;
        break;
    }

    if (!zpass)
    {
        return;
    }

    if (writeMask.writesFramebuffer())
    {
        const u8 srcR = r;
        const u8 srcG = g;
        const u8 srcB = b;

        if (state.prim.abe)
        {
            uint8_t dr = fbrgba & 0xFF;
            uint8_t dg = (fbrgba >> 8) & 0xFF;
            uint8_t db = (fbrgba >> 16) & 0xFF;
            uint8_t da = (fbrgba >> 24) & 0xFF;

            // PABE disables alpha blending when the source alpha MSB is clear.
            if (!(state.pabe && (a & 0x80u) == 0u))
            {
                uint64_t alphaReg = ctx.alpha;
                uint8_t asel = alphaReg & 3;
                uint8_t bsel = (alphaReg >> 2) & 3;
                uint8_t csel = (alphaReg >> 4) & 3;
                uint8_t dsel = (alphaReg >> 6) & 3;
                uint8_t fix = static_cast<uint8_t>((alphaReg >> 32) & 0xFF);

                auto pickRGB = [&](uint8_t sel, int cs, int cd) -> int
                {
                    if (sel == 0)
                        return cs;
                    if (sel == 1)
                        return cd;
                    return 0;
                };
                int cAlpha = (csel == 0) ? a : (csel == 1) ? da
                                                           : fix;

                r = clampU8(((pickRGB(asel, r, dr) - pickRGB(bsel, r, dr)) * cAlpha >> 7) + pickRGB(dsel, r, dr));
                g = clampU8(((pickRGB(asel, g, dg) - pickRGB(bsel, g, dg)) * cAlpha >> 7) + pickRGB(dsel, g, dg));
                b = clampU8(((pickRGB(asel, b, db) - pickRGB(bsel, b, db)) * cAlpha >> 7) + pickRGB(dsel, b, db));
            }
            else
            {
                r = srcR;
                g = srcG;
                b = srcB;
            }
        }

        if (writeMask.writeAlpha && (ctx.fba & 0x1ull) != 0ull && ctx.frame.psm != GS_PSM_CT24)
        {
            a = static_cast<uint8_t>(a | 0x80u);
        }

        u32 pixel = pack32(r, g, b, a);

        if (ctx.frame.fbmsk != 0)
        {
            pixel = (pixel & ~ctx.frame.fbmsk) | (fbrgba & ctx.frame.fbmsk);
        }

        if (preserveDestinationAlpha)
        {
            pixel = (pixel & 0x00FFFFFFu) | (fbrgba & 0xFF000000u);
        }

        // format conversion
        if (bitsPerPixel(fpsm) == 16)
        {
            pixel = Rgba8888ToRgba5551(pixel);
        }

        WriteVramUnlocked(fpsm, fbp, fbw, x, y, pixel);
    }

    if (writeMask.writeDepth && !ctx.zbuf.zmask)
    {
        WriteVramUnlocked(zpsm, zbp, fbw, x, y, z);
    }
}

uint32_t GSCpuBackend::LookupCLUT(const GSDrawState &state,
                                  uint8_t index,
                                  uint8_t cpsm,
                                  uint8_t csm,
                                  uint8_t csa,
                                  uint8_t sourcePsm)
{
    const bool sixteenBit = cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
    const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
    const uint32_t clutBase = (static_cast<uint32_t>(csa) & csaMask) << 4u;
    const uint32_t sourceIndex = isFourBitIndexedPsm(sourcePsm)
                                     ? (static_cast<uint32_t>(index) & 0x0Fu)
                                     : static_cast<uint32_t>(index);

    uint32_t clutIndex = (clutBase + sourceIndex) & (sixteenBit ? 0x1FFu : 0x0FFu);
    if (!sixteenBit && csm == 0u && isEightBitIndexedPsm(sourcePsm))
    {
        const uint32_t block = std::min((sourceIndex & 0xF0u) + clutBase, 240u);
        clutIndex = block + (sourceIndex & 0x0Fu);
    }

    const uint16_t *clut = t_clut ? t_clut : m_clut.data();
    switch (cpsm)
    {
    case GS_PSM_CT32:
    {
        const uint32_t raw = static_cast<uint32_t>(clut[clutIndex]) | (static_cast<uint32_t>(clut[clutIndex + 256u]) << 16u);
        return applyTexa(state.texa, cpsm, raw);
    }
    case GS_PSM_CT24:
    {
        const uint32_t raw = static_cast<uint32_t>(clut[clutIndex]) | (static_cast<uint32_t>(clut[clutIndex + 256u]) << 16u);
        return applyTexa(state.texa, cpsm, raw & 0x00FFFFFFu);
    }
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
        return applyTexa(state.texa, cpsm, Rgba5551ToRgba8888(clut[clutIndex]));
    default:
        break;
    }

    return 0xFFFF00FFu;
}

// GS pixel and texel rules (PS2X_GS_PIXEL=center restores the old ones):
// pixels are sampled at their integer corner with a top-left fill rule, and
// texels are addressed half a texel back, (u - 0.5), by both filters: nearest
// takes floor(u - 0.5), bilinear blends from there. Manhunt's light glows
// depend on it: each light's visibility is averaged down 16->8->4->2->1 pixel
// with bilinear reads at exact texel corners, and the glow reads the result
// with a nearest lookup at (x + 1.0, y + 1.0). Sampling pixel centres shifted
// every step by a texel into the surrounding world (alpha 0x80), so lights
// shone through walls at full strength.
static bool gsPixelRules()
{
    static const bool s_gs = []()
    {
        const char *text = std::getenv("PS2X_GS_PIXEL");
        return !(text && std::strcmp(text, "center") == 0);
    }();
    return s_gs;
}

uint32_t GSCpuBackend::SampleTexture(const GSDrawState &state, float s, float t, float q, uint16_t u, uint16_t v)
{
    const auto &ctx = state.context;
    const auto &tex = ctx.tex0;

    const int texW = state.textureWidth;
    const int texH = state.textureHeight;
    const uint64_t clamp = ctx.clamp;
    const uint8_t wrapU = static_cast<uint8_t>(clamp & 0x3u);
    const uint8_t wrapV = static_cast<uint8_t>((clamp >> 2) & 0x3u);
    const uint16_t minU = static_cast<uint16_t>((clamp >> 4) & 0x3FFu);
    const uint16_t maxU = static_cast<uint16_t>((clamp >> 14) & 0x3FFu);
    const uint16_t minV = static_cast<uint16_t>((clamp >> 24) & 0x3FFu);
    const uint16_t maxV = static_cast<uint16_t>((clamp >> 34) & 0x3FFu);

    float texUf, texVf;
    if (state.prim.fst)
    {
        texUf = static_cast<float>(u) / 16.0f;
        texVf = static_cast<float>(v) / 16.0f;
    }
    else
    {
        const float invQ = 1.0f / fabsQ(q);
        texUf = s * invQ * static_cast<float>(texW);
        texVf = t * invQ * static_cast<float>(texH);
    }

    // PS2X_GS_TEXCHECK=1: compare every decoded texel with the VRAM read.
    static const bool s_texCheck = std::getenv("PS2X_GS_TEXCHECK") != nullptr;

    // Decoded texels (repeat/clamp only): the same coordinates, wrapping and
    // blending arithmetic as below, without a VRAM read and CLUT lookup (or
    // a thread-local access) per texel.
    const gs_hires::Texture *const decodedTex = t_texture;
    const auto fastSample = [&]() -> uint32_t
    {
        const uint32_t *texels = decodedTex->rgba.data();
        const size_t stride = decodedTex->width;
        const auto at = [&](int u, int v) -> uint32_t
        {
            u = wrapTextureCoordinate(u, texW, wrapU, minU, maxU);
            v = wrapTextureCoordinate(v, texH, wrapV, minV, maxV);
            return texels[static_cast<size_t>(v) * stride + static_cast<size_t>(u)];
        };
        if (!state.linearFilter)
        {
            if (gsPixelRules())
                return at(static_cast<int>(std::floor(texUf - 0.5f)), static_cast<int>(std::floor(texVf - 0.5f)));
            return at(static_cast<int>(texUf), static_cast<int>(texVf));
        }
        const float sampleU = texUf - 0.5f;
        const float sampleV = texVf - 0.5f;
        const int u0 = static_cast<int>(std::floor(sampleU));
        const int v0 = static_cast<int>(std::floor(sampleV));
        const float fx = sampleU - static_cast<float>(u0);
        const float fy = sampleV - static_cast<float>(v0);
        const uint32_t c00 = at(u0, v0), c10 = at(u0 + 1, v0), c01 = at(u0, v0 + 1), c11 = at(u0 + 1, v0 + 1);
        uint32_t out = 0u;
        for (uint32_t shift = 0; shift < 32u; shift += 8u)
            out |= static_cast<uint32_t>(lerpChannel(static_cast<uint8_t>(c00 >> shift), static_cast<uint8_t>(c10 >> shift),
                                                     static_cast<uint8_t>(c01 >> shift), static_cast<uint8_t>(c11 >> shift), fx, fy))
                   << shift;
        return out;
    };
    if (decodedTex)
    {
        if (!s_texCheck)
            return fastSample();
        // Check: the full VRAM path must give the same texel.
        const uint32_t fast = fastSample();
        t_texture = nullptr;
        const uint32_t slow = SampleTexture(state, s, t, q, u, v);
        t_texture = decodedTex;
        static std::atomic<uint64_t> s_checked{0u}, s_bad{0u};
        const uint64_t n = s_checked.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (fast != slow && s_bad.fetch_add(1u, std::memory_order_relaxed) < 20u)
            std::fprintf(stderr, "[gstex] decoded sample differs: tbp=%u psm=0x%x linear=%d fast=%08x vram=%08x\n", tex.tbp0,
                         tex.psm, state.linearFilter ? 1 : 0, fast, slow);
        if ((n & ((1u << 24) - 1u)) == 0u)
            std::fprintf(stderr, "[gstex] checked %llu decoded samples, %llu differ\n", static_cast<unsigned long long>(n),
                         static_cast<unsigned long long>(s_bad.load()));
        return slow;
    }

    auto samplePoint = [&](int sampleU, int sampleV) -> uint32_t
    {
        sampleU = wrapTextureCoordinate(sampleU, texW, wrapU, minU, maxU);
        sampleV = wrapTextureCoordinate(sampleV, texH, wrapV, minV, maxV);

        u32 out = ReadTextureVramUnlocked(tex.psm, tex.tbp0, tex.tbw, sampleU, sampleV);
        uint32_t viaVram = 0xFFFF00FFu;
        switch (tex.psm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        case GS_PSM_CT24:
        case GS_PSM_Z24:
            viaVram = applyTexa(state.texa, tex.psm, out);
            break;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
            viaVram = applyTexa(state.texa, tex.psm, Rgba5551ToRgba8888(static_cast<u16>(out)));
            break;
        case GS_PSM_T8:
        case GS_PSM_T8H:
        case GS_PSM_T4:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH:
            viaVram = LookupCLUT(state, static_cast<u8>(out), tex.cpsm, tex.csm, tex.csa, tex.psm);
            break;
        default:
            break;
        }
        return viaVram;
    };

    if (!state.linearFilter)
    {
        if (gsPixelRules())
            return samplePoint(static_cast<int>(std::floor(texUf - 0.5f)), static_cast<int>(std::floor(texVf - 0.5f)));
        return samplePoint(static_cast<int>(texUf), static_cast<int>(texVf));
    }

    const float sampleU = texUf - 0.5f;
    const float sampleV = texVf - 0.5f;
    const int u0 = static_cast<int>(std::floor(sampleU));
    const int v0 = static_cast<int>(std::floor(sampleV));
    const int u1 = u0 + 1;
    const int v1 = v0 + 1;
    const float fx = sampleU - static_cast<float>(u0);
    const float fy = sampleV - static_cast<float>(v0);

    const uint32_t c00 = samplePoint(u0, v0);
    const uint32_t c10 = samplePoint(u1, v0);
    const uint32_t c01 = samplePoint(u0, v1);
    const uint32_t c11 = samplePoint(u1, v1);

    const uint8_t r = lerpChannel(static_cast<uint8_t>(c00 & 0xFFu),
                                  static_cast<uint8_t>(c10 & 0xFFu),
                                  static_cast<uint8_t>(c01 & 0xFFu),
                                  static_cast<uint8_t>(c11 & 0xFFu),
                                  fx, fy);
    const uint8_t g = lerpChannel(static_cast<uint8_t>((c00 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 8) & 0xFFu),
                                  fx, fy);
    const uint8_t b = lerpChannel(static_cast<uint8_t>((c00 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 16) & 0xFFu),
                                  fx, fy);
    const uint8_t a = lerpChannel(static_cast<uint8_t>((c00 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 24) & 0xFFu),
                                  fx, fy);

    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8) |
           (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(a) << 24);
}

void GSCpuBackend::DrawSprite(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const auto &ctx = state.context;

    int ofx = ctx.xyoffset.ofx >> 4;
    int ofy = ctx.xyoffset.ofy >> 4;

    int x0 = static_cast<int>(v0.x) - ofx;
    int y0 = static_cast<int>(v0.y) - ofy;
    int x1 = static_cast<int>(v1.x) - ofx;
    int y1 = static_cast<int>(v1.y) - ofy;
    u32 z1 = static_cast<u32>(v1.z);

    if (x0 > x1)
        std::swap(x0, x1);
    if (y0 > y1)
        std::swap(y0, y1);

    // GS rules: exact 12.4 corners, pixels ceil(x0) .. ceil(x1) - 1 sampled at
    // their integer corner (see gsPixelRules). The old path truncated the
    // corners and sampled pixel centres.
    const bool gsRules = gsPixelRules();
    const float ex0 = v0.x - static_cast<float>(ctx.xyoffset.ofx) / 16.0f;
    const float ex1 = v1.x - static_cast<float>(ctx.xyoffset.ofx) / 16.0f;
    const float ey0 = v0.y - static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const float ey1 = v1.y - static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    int unclippedX0 = x0;
    int unclippedY0 = y0;
    const int spanX = std::max(1, x1 - x0);
    const int spanY = std::max(1, y1 - y0);
    int unclippedX1 = unclippedX0 + spanX - 1;
    int unclippedY1 = unclippedY0 + spanY - 1;
    if (gsRules)
    {
        unclippedX0 = static_cast<int>(std::ceil(std::min(ex0, ex1)));
        unclippedX1 = static_cast<int>(std::ceil(std::max(ex0, ex1))) - 1;
        unclippedY0 = static_cast<int>(std::ceil(std::min(ey0, ey1)));
        unclippedY1 = static_cast<int>(std::ceil(std::max(ey0, ey1))) - 1;
        if (unclippedX1 < unclippedX0 || unclippedY1 < unclippedY0)
            return;
    }

    // If the sprite rectangle is fully outside scissor, nothing should render.
    if (unclippedX1 < ctx.scissor.x0 || unclippedX0 > ctx.scissor.x1 ||
        unclippedY1 < ctx.scissor.y0 || unclippedY0 > ctx.scissor.y1)
        return;

    const int drawX0 = clampInt(unclippedX0, ctx.scissor.x0, ctx.scissor.x1);
    int drawY0 = clampInt(unclippedY0, ctx.scissor.y0, ctx.scissor.y1);
    const int drawX1 = clampInt(unclippedX1, ctx.scissor.x0, ctx.scissor.x1);
    int drawY1 = clampInt(unclippedY1, ctx.scissor.y0, ctx.scissor.y1);
    if (t_inBand)
    {
        drawY0 = std::max(drawY0, t_bandY0);
        drawY1 = std::min(drawY1, t_bandY1);
        if (drawY0 > drawY1)
            return;
    }

    const uint64_t alphaReg = ctx.alpha;
    const uint8_t alphaMode = static_cast<uint8_t>(alphaReg & 0xFFu);
    const uint8_t alphaFix = static_cast<uint8_t>((alphaReg >> 32) & 0xFFu);

    uint8_t r = v1.r, g = v1.g, b = v1.b, a = v1.a;

    if (state.prim.tme)
    {
        const auto &tex = ctx.tex0;
        const int texW = state.textureWidth;
        const int texH = state.textureHeight;

        float u0f, v0f, u1f, v1f;
        if (state.prim.fst && gsRules)
        {
            u0f = static_cast<float>(v0.u) / 16.0f; // 14.4 fixed point, fraction kept
            v0f = static_cast<float>(v0.v) / 16.0f;
            u1f = static_cast<float>(v1.u) / 16.0f;
            v1f = static_cast<float>(v1.v) / 16.0f;
        }
        else if (state.prim.fst)
        {
            u0f = static_cast<float>(v0.u >> 4);
            v0f = static_cast<float>(v0.v >> 4);
            u1f = static_cast<float>(v1.u >> 4);
            v1f = static_cast<float>(v1.v >> 4);
        }
        else
        {
            const float q0 = fabsQ(v0.q);
            const float q1 = fabsQ(v1.q);
            u0f = (v0.s / q0) * static_cast<float>(texW);
            v0f = (v0.t / q0) * static_cast<float>(texH);
            u1f = (v1.s / q1) * static_cast<float>(texW);
            v1f = (v1.t / q1) * static_cast<float>(texH);
        }

        float spriteW = static_cast<float>(spanX);
        float spriteH = static_cast<float>(spanY);
        if (spriteW < 1.0f)
            spriteW = 1.0f;
        if (spriteH < 1.0f)
            spriteH = 1.0f;

        const int64_t spritePixels = static_cast<int64_t>(drawX1 - drawX0 + 1) * (drawY1 - drawY0 + 1);
        forEachRowBand(drawY0, drawY1, spritePixels, ctx.frame.psm, [&](int bandY0, int bandY1) {
        for (int y = bandY0; y <= bandY1; ++y)
        {
            float ty = gsRules ? (ey1 != ey0 ? (static_cast<float>(y) - ey0) / (ey1 - ey0) : 0.0f)
                               : (static_cast<float>(y - unclippedY0) + 0.5f) / spriteH;
            float texVf = v0f + (v1f - v0f) * ty;

            for (int x = drawX0; x <= drawX1; ++x)
            {
                float tx = gsRules ? (ex1 != ex0 ? (static_cast<float>(x) - ex0) / (ex1 - ex0) : 0.0f)
                                   : (static_cast<float>(x - unclippedX0) + 0.5f) / spriteW;
                float texUf = u0f + (u1f - u0f) * tx;
                uint32_t texel = 0xFFFF00FFu;
                if (state.prim.fst)
                {
                    const int fixedU = static_cast<int>((texUf * 16.0f) + 0.5f);
                    const int fixedV = static_cast<int>((texVf * 16.0f) + 0.5f);
                    const uint16_t sampleU = static_cast<uint16_t>(clampInt(fixedU, 0, 0xFFFF));
                    const uint16_t sampleV = static_cast<uint16_t>(clampInt(fixedV, 0, 0xFFFF));
                    texel = SampleTexture(state, 0.0f, 0.0f, 1.0f, sampleU, sampleV);
                }
                else
                {
                    texel = SampleTexture(state, texUf / static_cast<float>(texW), texVf / static_cast<float>(texH), 1.0f, 0u, 0u);
                }

                uint8_t tr = static_cast<uint8_t>(texel & 0xFF);
                uint8_t tg = static_cast<uint8_t>((texel >> 8) & 0xFF);
                uint8_t tb = static_cast<uint8_t>((texel >> 16) & 0xFF);
                uint8_t ta = static_cast<uint8_t>((texel >> 24) & 0xFF);

                const TextureCombineResult color = combineTexture(tex, r, g, b, a, tr, tg, tb, ta);
                WritePixel(state, x, y, z1, color.r, color.g, color.b, color.a, v1.fog);
            }
        }
        });
    }
    else
    {
        const int64_t spritePixels = static_cast<int64_t>(drawX1 - drawX0 + 1) * (drawY1 - drawY0 + 1);
        forEachRowBand(drawY0, drawY1, spritePixels, ctx.frame.psm, [&](int bandY0, int bandY1) {
        for (int y = bandY0; y <= bandY1; ++y)
            for (int x = drawX0; x <= drawX1; ++x)
                WritePixel(state, x, y, z1, r, g, b, a, v1.fog);
        });
    }
}

void GSCpuBackend::DrawTriangle(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const GSVertex &v2 = batch.vertices[2];
    const auto &ctx = state.context;

    const bool gsRules = gsPixelRules();
    // Exact 12.4 offsets with the GS rules (the old path dropped the fraction).
    const float ofxf = gsRules ? static_cast<float>(ctx.xyoffset.ofx) / 16.0f : static_cast<float>(ctx.xyoffset.ofx >> 4);
    const float ofyf = gsRules ? static_cast<float>(ctx.xyoffset.ofy) / 16.0f : static_cast<float>(ctx.xyoffset.ofy >> 4);
    // Where a pixel is sampled: its integer corner on the GS, its centre in the old path.
    const float kSample = gsRules ? 0.0f : 0.5f;

    float fx0 = v0.x - ofxf;
    float fy0 = v0.y - ofyf;
    float fx1 = v1.x - ofxf;
    float fy1 = v1.y - ofyf;
    float fx2 = v2.x - ofxf;
    float fy2 = v2.y - ofyf;

    int minX = static_cast<int>(std::floor(std::min({fx0, fx1, fx2})));
    int maxX = static_cast<int>(std::ceil(std::max({fx0, fx1, fx2})));
    int minY = static_cast<int>(std::floor(std::min({fy0, fy1, fy2})));
    int maxY = static_cast<int>(std::ceil(std::max({fy0, fy1, fy2})));

    minX = clampInt(minX, ctx.scissor.x0, ctx.scissor.x1);
    maxX = clampInt(maxX, ctx.scissor.x0, ctx.scissor.x1);
    minY = clampInt(minY, ctx.scissor.y0, ctx.scissor.y1);
    maxY = clampInt(maxY, ctx.scissor.y0, ctx.scissor.y1);
    if (t_inBand)
    {
        minY = std::max(minY, t_bandY0);
        maxY = std::min(maxY, t_bandY1);
        if (minY > maxY)
            return;
    }

    float denom = (fy1 - fy2) * (fx0 - fx2) + (fx2 - fx1) * (fy0 - fy2);
    if (std::fabs(denom) < 0.001f)
        return;

    const float winding = (denom < 0.0f) ? -1.0f : 1.0f;
    const float invAbsDenom = 1.0f / std::fabs(denom);
    constexpr float kEdgeEpsilon = 1.0e-4f;

    // GS coverage: edge functions in double are exact for 12.4 coordinates and
    // integer sample points; a pixel exactly on an edge belongs to the triangle
    // only if that edge is a top or left one (inward normal pointing +x, or
    // straight down), so two triangles sharing an edge never both draw it.
    const double windingD = static_cast<double>(winding);
    const double ge0x = (static_cast<double>(fy1) - fy2) * windingD, ge0y = (static_cast<double>(fx2) - fx1) * windingD;
    const double ge1x = (static_cast<double>(fy2) - fy0) * windingD, ge1y = (static_cast<double>(fx0) - fx2) * windingD;
    const double ge2x = (static_cast<double>(fy0) - fy1) * windingD, ge2y = (static_cast<double>(fx1) - fx0) * windingD;
    const bool topLeft0 = ge0x > 0.0 || (ge0x == 0.0 && ge0y > 0.0);
    const bool topLeft1 = ge1x > 0.0 || (ge1x == 0.0 && ge1y > 0.0);
    const bool topLeft2 = ge2x > 0.0 || (ge2x == 0.0 && ge2y > 0.0);
    const double denomD = ((static_cast<double>(fy1) - fy2) * (static_cast<double>(fx0) - fx2) +
                           (static_cast<double>(fx2) - fx1) * (static_cast<double>(fy0) - fy2)) * windingD;
    const double invAbsDenomD = 1.0 / denomD;

    const int64_t boxPixels = static_cast<int64_t>(maxX - minX + 1) * (maxY - minY + 1);
    // Each barycentric weight is linear in x along a row (w = a*px + b), so the
    // pixels a row can cover form one span. Visiting only that span (plus a
    // pixel of margin; the per-pixel test below still decides coverage) avoids
    // walking the empty part of the bounding box, which for thin triangles and
    // ones reaching far off-screen is most of it.
    const float edgeScale = winding * invAbsDenom;
    const float a0 = (fy1 - fy2) * edgeScale;
    const float a1 = (fy2 - fy0) * edgeScale;
    const float a2 = -a0 - a1;
    forEachRowBand(minY, maxY, boxPixels, ctx.frame.psm, [&](int bandY0, int bandY1) {
    for (int y = bandY0; y <= bandY1; ++y)
    {
        float py = static_cast<float>(y) + kSample;
        const float b0 = ((fy1 - fy2) * (-fx2) + (fx2 - fx1) * (py - fy2)) * edgeScale;
        const float b1 = ((fy2 - fy0) * (-fx2) + (fx0 - fx2) * (py - fy2)) * edgeScale;
        const float b2 = 1.0f - b0 - b1;
        float spanLo = static_cast<float>(minX) + kSample;
        float spanHi = static_cast<float>(maxX) + kSample;
        bool rowEmpty = false;
        auto clipSpan = [&](float a, float b)
        {
            const float limit = -kEdgeEpsilon - b;
            if (a > 0.0f)
                spanLo = std::max(spanLo, limit / a);
            else if (a < 0.0f)
                spanHi = std::min(spanHi, limit / a);
            else if (b < -kEdgeEpsilon)
                rowEmpty = true;
        };
        clipSpan(a0, b0);
        clipSpan(a1, b1);
        clipSpan(a2, b2);
        if (rowEmpty || !(spanLo <= spanHi + 2.0f))
            continue;
        const int spanX0 = std::max(minX, static_cast<int>(std::floor(spanLo - kSample)) - 1);
        const int spanX1 = std::min(maxX, static_cast<int>(std::ceil(spanHi - kSample)) + 1);
        for (int x = spanX0; x <= spanX1; ++x)
        {
            float px = static_cast<float>(x) + kSample;

            float w0, w1, w2;
            if (gsRules)
            {
                const double dx = static_cast<double>(px) - fx2, dy = static_cast<double>(py) - fy2;
                const double e0 = ge0x * dx + ge0y * dy;
                const double e1 = ge1x * dx + ge1y * dy;
                const double e2 = denomD - e0 - e1;
                if (e0 < 0.0 || e1 < 0.0 || e2 < 0.0 ||
                    (e0 == 0.0 && !topLeft0) || (e1 == 0.0 && !topLeft1) || (e2 == 0.0 && !topLeft2))
                    continue;
                w0 = static_cast<float>(e0 * invAbsDenomD);
                w1 = static_cast<float>(e1 * invAbsDenomD);
                w2 = 1.0f - w0 - w1;
            }
            else
            {
                w0 = (((fy1 - fy2) * (px - fx2) + (fx2 - fx1) * (py - fy2)) * winding) * invAbsDenom;
                w1 = (((fy2 - fy0) * (px - fx2) + (fx0 - fx2) * (py - fy2)) * winding) * invAbsDenom;
                w2 = 1.0f - w0 - w1;

                if (w0 < -kEdgeEpsilon || w1 < -kEdgeEpsilon || w2 < -kEdgeEpsilon)
                    continue;
            }

            double z = v0.z * w0 + v1.z * w1 + v2.z * w2;

            uint8_t r, g, b, a;
            if (state.prim.iip)
            {
                r = clampU8(static_cast<int>(v0.r * w0 + v1.r * w1 + v2.r * w2));
                g = clampU8(static_cast<int>(v0.g * w0 + v1.g * w1 + v2.g * w2));
                b = clampU8(static_cast<int>(v0.b * w0 + v1.b * w1 + v2.b * w2));
                a = clampU8(static_cast<int>(v0.a * w0 + v1.a * w1 + v2.a * w2));
            }
            else
            {
                r = v2.r;
                g = v2.g;
                b = v2.b;
                a = v2.a;
            }

            if (state.prim.tme)
            {
                float is, it, iq;
                uint16_t iu, iv;
                if (state.prim.fst)
                {
                    iu = static_cast<uint16_t>(v0.u * w0 + v1.u * w1 + v2.u * w2);
                    iv = static_cast<uint16_t>(v0.v * w0 + v1.v * w1 + v2.v * w2);
                    is = 0.0f;
                    it = 0.0f;
                    iq = 1.0f;
                }
                else
                {
                    // The GS DDA interpolates the homogeneous S, T and Q
                    // values. Texel coordinates are calculated from S/Q and
                    // T/Q only after interpolation.
                    is = v0.s * w0 + v1.s * w1 + v2.s * w2;
                    it = v0.t * w0 + v1.t * w1 + v2.t * w2;
                    iq = v0.q * w0 + v1.q * w1 + v2.q * w2;
                    iu = 0;
                    iv = 0;
                }

                uint32_t texel = SampleTexture(state, is, it, iq, iu, iv);

                uint8_t tr = static_cast<uint8_t>(texel & 0xFF);
                uint8_t tg = static_cast<uint8_t>((texel >> 8) & 0xFF);
                uint8_t tb = static_cast<uint8_t>((texel >> 16) & 0xFF);
                uint8_t ta = static_cast<uint8_t>((texel >> 24) & 0xFF);

                const auto &tex = ctx.tex0;
                const uint8_t shadeR = r;
                const uint8_t shadeG = g;
                const uint8_t shadeB = b;
                const uint8_t shadeA = a;
                const TextureCombineResult color = combineTexture(tex, shadeR, shadeG, shadeB, shadeA, tr, tg, tb, ta);

                r = color.r;
                g = color.g;
                b = color.b;
                a = color.a;
            }

            const uint8_t fog = clampU8(static_cast<int>(v0.fog * w0 + v1.fog * w1 + v2.fog * w2));
            WritePixel(state, x, y, static_cast<u32>(z + 0.5), r, g, b, a, fog);
        }
    }
    });
}

void GSCpuBackend::DrawLine(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const auto &ctx = state.context;

    int ofx = ctx.xyoffset.ofx >> 4;
    int ofy = ctx.xyoffset.ofy >> 4;

    int x0 = static_cast<int>(v0.x) - ofx;
    int y0 = static_cast<int>(v0.y) - ofy;
    int x1 = static_cast<int>(v1.x) - ofx;
    int y1 = static_cast<int>(v1.y) - ofy;

    int dx = std::abs(x1 - x0);
    int dy = -std::abs(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;

    int totalSteps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
    if (totalSteps == 0)
        totalSteps = 1;
    int step = 0;

    for (;;)
    {
        float t = static_cast<float>(step) / static_cast<float>(totalSteps);
        uint8_t r, g, b, a;
        if (state.prim.iip)
        {
            r = clampU8(static_cast<int>(v0.r + (v1.r - v0.r) * t));
            g = clampU8(static_cast<int>(v0.g + (v1.g - v0.g) * t));
            b = clampU8(static_cast<int>(v0.b + (v1.b - v0.b) * t));
            a = clampU8(static_cast<int>(v0.a + (v1.a - v0.a) * t));
        }
        else
        {
            r = v1.r;
            g = v1.g;
            b = v1.b;
            a = v1.a;
        }

        double z = (v0.z + (v1.z - v0.z) * t);
        const uint8_t fog = clampU8(static_cast<int>(v0.fog + (v1.fog - v0.fog) * t));
        if (!t_inBand || (y0 >= t_bandY0 && y0 <= t_bandY1))
            WritePixel(state, x0, y0, static_cast<u32>(z), r, g, b, a, fog);

        if (x0 == x1 && y0 == y1)
            break;

        int e2 = 2 * err;
        if (e2 >= dy)
        {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx)
        {
            err += dx;
            y0 += sy;
        }
        ++step;
    }
}

void GSCpuBackend::BeginTransfer(const GSTransferCommand &command)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_transfer = command;
    m_transferState.x = command.trxpos.dsax;
    m_transferState.y = command.trxpos.dsay;
    m_transferState.totalPixels = static_cast<uint32_t>(command.trxreg.rrw) * static_cast<uint32_t>(command.trxreg.rrh);
    m_transferState.copiedPixels = 0u;
    m_transferState.direction = command.direction;
    m_transferState.localToHostPendingBytes = 0u;

    // PS2X_UPLOADPROBE=lo,hi: log the first 40 transfers whose destination
    // block pointer is in [lo, hi] (decimal GS block numbers, as TEX0.TBP0).
    {
        static const std::pair<uint32_t, uint32_t> s_range = []()
        {
            uint32_t lo = 1u, hi = 0u;
            if (const char *text = std::getenv("PS2X_UPLOADPROBE"))
                std::sscanf(text, "%u,%u", &lo, &hi);
            return std::make_pair(lo, hi);
        }();
        // PS2X_UPLOADPROBE_AFTER=seconds: start logging only after that time.
        static const double s_after = []()
        {
            const char *text = std::getenv("PS2X_UPLOADPROBE_AFTER");
            return text ? std::strtod(text, nullptr) : 0.0;
        }();
        static uint32_t s_logged = 0u;
        if (s_range.first <= s_range.second && s_logged < 40u && ps2xHostSeconds() >= s_after &&
            command.bitbltbuf.dbp >= s_range.first && command.bitbltbuf.dbp <= s_range.second)
        {
            ++s_logged;
            std::fprintf(stderr, "[uploadprobe] path=%u seq=%llu t=%.2f dir=%u dbp=%u dbw=%u dpsm=0x%x sbp=%u spsm=0x%x pos=(%u,%u) size=%ux%u\n",
                         static_cast<unsigned>(g_gifCurrentPath), static_cast<unsigned long long>(g_gsEventSeq++), ps2xHostSeconds(), command.direction, command.bitbltbuf.dbp, command.bitbltbuf.dbw,
                         command.bitbltbuf.dpsm, command.bitbltbuf.sbp, command.bitbltbuf.spsm,
                         command.trxpos.dsax, command.trxpos.dsay, command.trxreg.rrw, command.trxreg.rrh);
        }
    }

    if ((command.direction == 2u || command.direction == 1u) && m_gpuOnlyWasOn)
    {
        const uint32_t sbw = std::max<uint32_t>(command.bitbltbuf.sbw, 1u) * 64u;
        CheckGpuOnlyReadUnlocked(vramPagesUncached(command.bitbltbuf.sbp * 256u, sbw,
                                                   std::max<uint32_t>(sbw, command.trxpos.ssax + command.trxreg.rrw) - 1u,
                                                   command.bitbltbuf.spsm, static_cast<int>(command.trxpos.ssay),
                                                   static_cast<int>(command.trxpos.ssay + command.trxreg.rrh) - 1),
                                 command.direction == 1u ? "a read-back of GS memory" : "a copy inside GS memory");
    }
    if (command.direction == 2u || command.direction == 1u)
        FlushPendingUnlocked();
    if (command.direction == 2u)
        PerformLocalToLocalTransfer();
    else if (command.direction == 1u)
        PerformLocalToHostTransfer();
}

void GSCpuBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!data || sizeBytes == 0u || !m_vram || m_transferState.direction != 0u)
        return;
    if (m_transfer.trxreg.rrw == 0u || m_transfer.trxreg.rrh == 0u || m_transferState.totalPixels == 0u)
        return;

    const uint32_t dbp = m_transfer.bitbltbuf.dbp;
    const uint32_t dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
    const uint8_t dpsm = m_transfer.bitbltbuf.dpsm;
    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t dsax = m_transfer.trxpos.dsax;
    uint32_t offset = 0u;

    // Queued primitives that read or write the destination draw first, and a
    // batch still drawing on the band threads finishes with those pages.
    if (!m_pending.empty() || m_inFlight.active)
    {
        const int rowLo = static_cast<int>(m_transfer.trxpos.dsay);
        const int rowHi = rowLo + static_cast<int>(m_transfer.trxreg.rrh) - 1;
        const VramPageMask pages = vramPagesUncached(dbp * 256u, dbw * 64u, std::max<uint32_t>(dbw * 64u, dsax + rrw) - 1u, dpsm, rowLo, rowHi);
        if (pagesIntersect(pages, m_pendingReadPages) || pagesIntersect(pages, m_pendingWritePages))
            FlushPendingUnlocked();
        WaitInFlightForPagesUnlocked(pages, false);
    }

    auto advancePixel = [&](uint32_t count)
    {
        const uint32_t totalPixels = m_transferState.totalPixels;
        m_transferState.copiedPixels =
            std::min<uint32_t>(totalPixels, m_transferState.copiedPixels + count);

        if (m_transferState.copiedPixels >= totalPixels)
        {
            if (gsTracking())
                NoteHiresWriteUnlocked(dbp, dbw * 64u, dpsm, dsax, m_transfer.trxpos.dsay, rrw, m_transfer.trxreg.rrh);
            m_transferState.direction = 3u;
            m_transferState.totalPixels = 0u;
            return;
        }

        m_transferState.x = dsax + (m_transferState.copiedPixels % rrw);
        m_transferState.y = m_transfer.trxpos.dsay + (m_transferState.copiedPixels / rrw);
    };

    while (offset < sizeBytes && m_transferState.direction == 0u)
    {
        switch (dpsm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        {
            if (sizeBytes - offset < 4u)
                return;
            uint32_t value = 0u;
            std::memcpy(&value, data + offset, sizeof(value));
            WriteVramUnlocked(dpsm, dbp, dbw, m_transferState.x, m_transferState.y, value);
            offset += 4u;
            advancePixel(1u);
            break;
        }
        case GS_PSM_CT24:
        case GS_PSM_Z24:
        {
            if (sizeBytes - offset < 3u)
                return;
            const uint32_t value = static_cast<uint32_t>(data[offset]) |
                                   (static_cast<uint32_t>(data[offset + 1u]) << 8u) |
                                   (static_cast<uint32_t>(data[offset + 2u]) << 16u);
            WriteVramUnlocked(dpsm, dbp, dbw, m_transferState.x, m_transferState.y, value);
            offset += 3u;
            advancePixel(1u);
            break;
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
        {
            if (sizeBytes - offset < 2u)
                return;
            uint16_t value = 0u;
            std::memcpy(&value, data + offset, sizeof(value));
            WriteVramUnlocked(dpsm, dbp, dbw, m_transferState.x, m_transferState.y, value);
            offset += 2u;
            advancePixel(1u);
            break;
        }
        case GS_PSM_T8:
        case GS_PSM_T8H:
            WriteVramUnlocked(dpsm, dbp, dbw, m_transferState.x, m_transferState.y, data[offset++]);
            advancePixel(1u);
            break;
        case GS_PSM_T4:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH:
        {
            const uint8_t packed = data[offset++];
            const uint32_t firstPixel = m_transferState.copiedPixels;
            WriteVramUnlocked(dpsm, dbp, dbw,
                              dsax + (firstPixel % rrw),
                              m_transfer.trxpos.dsay + (firstPixel / rrw),
                              packed & 0x0Fu);
            if (firstPixel + 1u < m_transferState.totalPixels)
            {
                const uint32_t secondPixel = firstPixel + 1u;
                WriteVramUnlocked(dpsm, dbp, dbw,
                                  dsax + (secondPixel % rrw),
                                  m_transfer.trxpos.dsay + (secondPixel / rrw),
                                  (packed >> 4u) & 0x0Fu);
            }
            advancePixel(std::min<uint32_t>(2u, m_transferState.totalPixels - firstPixel));
            break;
        }
        default:
            return;
        }
    }
}

void GSCpuBackend::PerformLocalToLocalTransfer()
{
    if (!m_vram)
        return;

    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t total = rrw * rrh;
    if (total == 0u)
    {
        m_transferState.direction = 3u;
        return;
    }

    for (uint32_t pixel = 0; pixel < total; ++pixel)
    {
        uint32_t x = pixel % rrw;
        uint32_t y = pixel / rrw;
        if ((m_transfer.trxpos.dir & 0x2u) != 0u)
            x = rrw - x - 1u;
        if ((m_transfer.trxpos.dir & 0x1u) != 0u)
            y = rrh - y - 1u;

        const uint32_t value = ReadVramUnlocked(m_transfer.bitbltbuf.spsm,
                                                m_transfer.bitbltbuf.sbp,
                                                std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u),
                                                x + m_transfer.trxpos.ssax,
                                                y + m_transfer.trxpos.ssay);
        WriteVramUnlocked(m_transfer.bitbltbuf.dpsm,
                          m_transfer.bitbltbuf.dbp,
                          std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                          x + m_transfer.trxpos.dsax,
                          y + m_transfer.trxpos.dsay,
                          value);
    }

    m_transferState.copiedPixels = total;
    m_transferState.direction = 3u;
    if (gsTracking())
        NoteHiresWriteUnlocked(m_transfer.bitbltbuf.dbp, std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u) * 64u,
                               m_transfer.bitbltbuf.dpsm, m_transfer.trxpos.dsax, m_transfer.trxpos.dsay, rrw, rrh);
}

void GSCpuBackend::PerformLocalToHostTransfer()
{
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
    if (!m_vram)
        return;

    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t sbw = std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u);
    const uint8_t spsm = m_transfer.bitbltbuf.spsm;
    const uint32_t bpp = static_cast<uint32_t>(GSMem::BitsPerPixel(static_cast<GSMem::PixelStorageMode>(spsm)));
    const uint32_t total = rrw * rrh;
    m_localToHostBuffer.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

    for (uint32_t pixel = 0u; pixel < total; ++pixel)
    {
        const uint32_t x = pixel % rrw;
        const uint32_t y = pixel / rrw;
        const uint32_t value = ReadVramUnlocked(spsm,
                                                m_transfer.bitbltbuf.sbp,
                                                sbw,
                                                x + m_transfer.trxpos.ssax,
                                                y + m_transfer.trxpos.ssay);
        switch (bpp)
        {
        case 32:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 24u));
            break;
        case 24:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
            break;
        case 16:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            break;
        case 8:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            break;
        case 4:
        {
            if ((pixel & 1u) != 0u)
                break;
            uint32_t next = 0u;
            if (pixel + 1u < total)
            {
                const uint32_t nextPixel = pixel + 1u;
                const uint32_t nextX = nextPixel % rrw;
                const uint32_t nextY = nextPixel / rrw;
                next = ReadVramUnlocked(spsm, m_transfer.bitbltbuf.sbp, sbw,
                                        nextX + m_transfer.trxpos.ssax,
                                        nextY + m_transfer.trxpos.ssay);
            }
            m_localToHostBuffer.push_back(static_cast<uint8_t>((value & 0x0Fu) | ((next & 0x0Fu) << 4u)));
            break;
        }
        default:
            break;
        }
    }

    m_transferState.copiedPixels = total;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size();
}

uint32_t GSCpuBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!dst || maxBytes == 0u || m_localToHostReadPos >= m_localToHostBuffer.size())
        return 0u;
    const size_t count = std::min<size_t>(maxBytes, m_localToHostBuffer.size() - m_localToHostReadPos);
    std::memcpy(dst, m_localToHostBuffer.data() + m_localToHostReadPos, count);
    m_localToHostReadPos += count;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size() - m_localToHostReadPos;
    return static_cast<uint32_t>(count);
}

bool GSCpuBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUnlocked();
    if (!m_vram || context.frame.fbw == 0u)
        return false;

    const uint32_t x0 = context.scissor.x0;
    const uint32_t x1 = std::max<uint32_t>(x0, context.scissor.x1);
    const uint32_t y0 = context.scissor.y0;
    const uint32_t y1 = std::max<uint32_t>(y0, context.scissor.y1);
    uint8_t r = static_cast<uint8_t>(rgba);
    uint8_t g = static_cast<uint8_t>(rgba >> 8u);
    uint8_t b = static_cast<uint8_t>(rgba >> 16u);
    uint8_t a = static_cast<uint8_t>(rgba >> 24u);
    if ((context.fba & 1ull) != 0ull && context.frame.psm != GS_PSM_CT24)
        a |= 0x80u;

    const uint32_t fbp = GSInternal::framePageBaseToBlock(context.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(context.frame.fbw, 1u);
    if (context.frame.psm == GS_PSM_CT32 || context.frame.psm == GS_PSM_CT24)
    {
        const uint32_t source = static_cast<uint32_t>(r) |
                                (static_cast<uint32_t>(g) << 8u) |
                                (static_cast<uint32_t>(b) << 16u) |
                                (static_cast<uint32_t>(a) << 24u);
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x)
            {
                uint32_t pixel = source;
                if (context.frame.fbmsk != 0u)
                {
                    const uint32_t old = ReadVramUnlocked(context.frame.psm, fbp, fbw, x, y);
                    pixel = (pixel & ~context.frame.fbmsk) | (old & context.frame.fbmsk);
                }
                WriteVramUnlocked(context.frame.psm, fbp, fbw, x, y, pixel);
            }
        if (gsTracking())
            RecordHiresClearUnlocked(context, (rgba & 0x00FFFFFFu) | (static_cast<uint32_t>(a) << 24u), x0, y0, x1, y1);
        return true;
    }

    if (context.frame.psm == GS_PSM_CT16 || context.frame.psm == GS_PSM_CT16S)
    {
        const uint16_t source = encodeFramePixelPSMCT16(r, g, b, a);
        const uint16_t mask = static_cast<uint16_t>(context.frame.fbmsk);
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x)
            {
                uint16_t pixel = source;
                if (mask != 0u)
                {
                    const uint16_t old = static_cast<uint16_t>(ReadVramUnlocked(context.frame.psm, fbp, fbw, x, y));
                    pixel = static_cast<uint16_t>((pixel & ~mask) | (old & mask));
                }
                WriteVramUnlocked(context.frame.psm, fbp, fbw, x, y, pixel);
            }
        if (gsTracking())
            RecordHiresClearUnlocked(context, (rgba & 0x00FFFFFFu) | (static_cast<uint32_t>(a) << 24u), x0, y0, x1, y1);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Higher-resolution recording (runtime/gs/gs_hires.h). Each draw is recorded
// in stream order with its registers, its vertices relative to the frame
// buffer, and its texture: a frame buffer drawn earlier (then the GPU side
// samples its scaled copy) or texels decoded from VRAM exactly as the sampler
// reads them, cached by content.
// ---------------------------------------------------------------------------
namespace
{
    bool hiresColorPsm(uint32_t psm)
    {
        return psm == GS_PSM_CT32 || psm == GS_PSM_CT24 || psm == GS_PSM_CT16 || psm == GS_PSM_CT16S;
    }

    uint64_t hiresMix(uint64_t hash, uint64_t value)
    {
        hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
        return hash * 0xFF51AFD7ED558CCDull;
    }

    // Field by field: the structs have padding.
    bool hiresSameDraw(const GSDrawState &a, const GSDrawState &b)
    {
        const GSContext &x = a.context, &y = b.context;
        return x.frame.fbp == y.frame.fbp && x.frame.fbw == y.frame.fbw && x.frame.psm == y.frame.psm &&
               x.frame.fbmsk == y.frame.fbmsk && x.scissor.x0 == y.scissor.x0 && x.scissor.x1 == y.scissor.x1 &&
               x.scissor.y0 == y.scissor.y0 && x.scissor.y1 == y.scissor.y1 && x.tex0.tbp0 == y.tex0.tbp0 &&
               x.tex0.tbw == y.tex0.tbw && x.tex0.psm == y.tex0.psm && x.tex0.tw == y.tex0.tw && x.tex0.th == y.tex0.th &&
               x.tex0.tcc == y.tex0.tcc && x.tex0.tfx == y.tex0.tfx && x.tex0.cbp == y.tex0.cbp &&
               x.tex0.cpsm == y.tex0.cpsm && x.tex0.csm == y.tex0.csm && x.tex0.csa == y.tex0.csa &&
               x.xyoffset.ofx == y.xyoffset.ofx && x.xyoffset.ofy == y.xyoffset.ofy && x.zbuf.zbp == y.zbuf.zbp &&
               x.zbuf.psm == y.zbuf.psm && x.zbuf.zmask == y.zbuf.zmask && x.tex1 == y.tex1 && x.clamp == y.clamp &&
               x.alpha == y.alpha && x.test == y.test && x.fba == y.fba && a.prim.type == b.prim.type &&
               a.prim.iip == b.prim.iip && a.prim.tme == b.prim.tme && a.prim.fge == b.prim.fge &&
               a.prim.abe == b.prim.abe && a.prim.fst == b.prim.fst && a.texa.ta0 == b.texa.ta0 &&
               a.texa.aem == b.texa.aem && a.texa.ta1 == b.texa.ta1 && a.pabe == b.pabe && a.dthe == b.dthe &&
               a.colclamp == b.colclamp && a.fogR == b.fogR && a.fogG == b.fogG && a.fogB == b.fogB &&
               a.textureWidth == b.textureWidth && a.textureHeight == b.textureHeight &&
               a.linearFilter == b.linearFilter;
    }
}

void GSCpuBackend::DecodeHiresTextureUnlocked(const GSDrawState &state, std::vector<uint32_t> &out)
{
    const GSTex0Reg &tex = state.context.tex0;
    const uint32_t width = std::max<uint32_t>(state.textureWidth, 1u);
    const uint32_t height = std::max<uint32_t>(state.textureHeight, 1u);
    out.resize(static_cast<size_t>(width) * height);
    for (uint32_t v = 0; v < height; ++v)
    {
        for (uint32_t u = 0; u < width; ++u)
        {
            const uint32_t raw = ReadTextureVramUnlocked(tex.psm, tex.tbp0, tex.tbw, u, v);
            uint32_t rgba = 0xFFFF00FFu;
            switch (tex.psm)
            {
            case GS_PSM_CT32:
            case GS_PSM_Z32:
            case GS_PSM_CT24:
            case GS_PSM_Z24:
                rgba = applyTexa(state.texa, tex.psm, raw);
                break;
            case GS_PSM_CT16:
            case GS_PSM_CT16S:
            case GS_PSM_Z16:
            case GS_PSM_Z16S:
                rgba = applyTexa(state.texa, tex.psm, Rgba5551ToRgba8888(static_cast<u16>(raw)));
                break;
            case GS_PSM_T8:
            case GS_PSM_T8H:
            case GS_PSM_T4:
            case GS_PSM_T4HL:
            case GS_PSM_T4HH:
                rgba = LookupCLUT(state, static_cast<u8>(raw), tex.cpsm, tex.csm, tex.csa, tex.psm);
                break;
            default:
                break;
            }
            out[static_cast<size_t>(v) * width + u] = rgba;
        }
    }
}

void GSCpuBackend::NoteHiresWriteUnlocked(uint32_t blockBase, uint32_t bufferWidth, uint8_t psm,
                                          uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    if (w == 0u || h == 0u || bufferWidth == 0u)
        return;
    gs_hires::Recorder &rec = gs_hires::recorder();
    const uint32_t widthPixels = bufferWidth; // in pixels
    const VramPageMask rectPages = vramPagesUncached(blockBase * 256u, widthPixels, std::max(widthPixels, x + w) - 1u, psm,
                                                     static_cast<int>(y), static_cast<int>(y + h - 1u));
    rec.touchPages(rectPages);
    ++m_hiresWriteGen;
    // Real pixels in VRAM again (an upload, copy or clear): reading them back
    // is fine even in GPU-only drawing.
    for (size_t i = 0; i < m_gpuOnlyWritten.size(); ++i)
        m_gpuOnlyWritten[i] &= ~rectPages[i];
    if (gs_hires::scale() == 0)
        return; // only the page versions matter without the GPU copies
    WaitInFlightForPagesUnlocked(rectPages, true); // read back below
    uint32_t fbWidth = 0;
    if ((blockBase % 32u) != 0u || !hiresColorPsm(psm) || !rec.isFrameBuffer(blockBase / 32u, fbWidth) || fbWidth != widthPixels)
        return;
    // Written into a frame buffer: its scaled copy takes the new pixels over.
    gs_hires::Upload upload;
    upload.fbp = blockBase / 32u;
    upload.fbw = fbWidth;
    upload.x = x;
    upload.y = y;
    upload.w = w;
    upload.h = h;
    upload.rgba.resize(static_cast<size_t>(w) * h);
    const uint32_t bw = widthPixels / 64u;
    for (uint32_t row = 0; row < h; ++row)
        for (uint32_t col = 0; col < w; ++col)
        {
            uint32_t value = ReadVramUnlocked(psm, blockBase, bw, x + col, y + row);
            if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S)
                value = Rgba5551ToRgba8888(static_cast<u16>(value));
            else if (psm == GS_PSM_CT24)
                value |= 0x80000000u;
            upload.rgba[static_cast<size_t>(row) * w + col] = value;
        }
    rec.pushUpload(std::move(upload));
}

// A clear done without a draw: recorded as a flat sprite that writes only the
// colour (no blending, tests or depth).
void GSCpuBackend::RecordHiresClearUnlocked(const GSContext &context, uint32_t rgba,
                                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
    GSPrimitiveBatch batch{};
    batch.state.context = context;
    batch.state.context.zbuf.zmask = true;
    batch.state.context.test = 1ull << 16; // ZTE on, ZTST = always
    batch.state.context.alpha = 0;
    batch.state.prim.type = GS_PRIM_SPRITE;
    batch.state.prim.iip = false;
    batch.state.prim.tme = false;
    batch.state.prim.abe = false;
    batch.state.prim.fge = false;
    batch.state.colclamp = 1;
    batch.vertexCount = 2;
    const float ofx = static_cast<float>(context.xyoffset.ofx >> 4);
    const float ofy = static_cast<float>(context.xyoffset.ofy >> 4);
    for (uint32_t i = 0; i < 2u; ++i)
    {
        GSVertex &v = batch.vertices[i];
        v.x = static_cast<float>(i == 0u ? x0 : x1 + 1u) + ofx;
        v.y = static_cast<float>(i == 0u ? y0 : y1 + 1u) + ofy;
        v.z = 0.0;
        v.r = static_cast<uint8_t>(rgba);
        v.g = static_cast<uint8_t>(rgba >> 8u);
        v.b = static_cast<uint8_t>(rgba >> 16u);
        v.a = static_cast<uint8_t>(rgba >> 24u);
    }
    gs_hires::State st;
    st.draw = batch.state;
    TrackTextureUnlocked(batch.state, st);
    if (gs_hires::scale() != 0)
        RecordHiresUnlocked(batch, st);
    // The CPU wrote these pixels: not GPU-only any more.
    const uint32_t width = std::max<uint32_t>(context.frame.fbw, 1u) * 64u;
    const VramPageMask cleared = vramPagesUncached(context.frame.fbp * 8192u, width, width - 1u, context.frame.psm,
                                                   static_cast<int>(y0), static_cast<int>(y1));
    for (size_t i = 0; i < m_gpuOnlyWritten.size(); ++i)
        m_gpuOnlyWritten[i] &= ~cleared[i];
}

void GSCpuBackend::TrackTextureUnlocked(const GSDrawState &state, gs_hires::State &st)
{
    gs_hires::Recorder &rec = gs_hires::recorder();
    const GSContext &ctx = state.context;
    const uint32_t frameWidth = std::max<uint32_t>(ctx.frame.fbw, 1u) * 64u;

    const bool unchanged = m_hiresHaveLast && m_hiresLastWriteGen == m_hiresWriteGen &&
                           m_hiresLastClutGen == m_hiresClutGen && hiresSameDraw(state, m_hiresLastDraw);
    if (unchanged)
    {
        st.texture = m_hiresLastTexture;
        st.sourceFbp = m_hiresLastSource;
        st.sourceWidth = m_hiresLastSourceWidth;
    }
    else
    {
        // This draw (and the ones after it with the same state) writes its
        // frame and depth pages: textures read from there are stale.
        rec.noteFrameBuffer(ctx.frame.fbp, frameWidth);
        VramPageMask written = vramPages(ctx.frame.fbp * 8192u, frameWidth, frameWidth - 1u, ctx.frame.psm,
                                         ctx.scissor.y0, ctx.scissor.y1);
        if (!ctx.zbuf.zmask)
            pagesAdd(written, vramPages(ctx.zbuf.zbp * 8192u, frameWidth, frameWidth - 1u, ctx.zbuf.psm,
                                        ctx.scissor.y0, ctx.scissor.y1));
        rec.touchPages(written);
        ++m_hiresWriteGen;
        m_trackTexSuspect = false;

        if (state.prim.tme)
        {
            const uint32_t tbp = ctx.tex0.tbp0;
            const uint32_t texBufferWidth = std::max<uint32_t>(ctx.tex0.tbw, 1u) * 64u;
            uint32_t width = 0;
            if ((tbp % 32u) == 0u && hiresColorPsm(ctx.tex0.psm) && rec.isFrameBuffer(tbp / 32u, width) &&
                width == texBufferWidth)
            {
                st.sourceFbp = static_cast<int32_t>(tbp / 32u);
                st.sourceWidth = width;
            }
            else
            {
                const VramPageMask &pages = texturePages(state);
                // GPU-only drawing: when the texture's extent reaches pages
                // only the GPU drew (or that these draws will write), check
                // each primitive's sampled texels (Submit).
                // A 1x1 texture is a placeholder (models without one use
                // TEX0 = 0: the frame buffer's first pixel), not a picture
                // read back; its texel hardly shows.
                VramPageMask risky = m_gpuOnlyWritten;
                pagesAdd(risky, written);
                m_trackTexSuspect = pagesIntersect(pages, risky) && (state.textureWidth > 1u || state.textureHeight > 1u);
                if (pagesIntersect(pages, m_pendingWritePages))
                    FlushPendingUnlocked(); // queued draws write these texels first
                WaitInFlightForPagesUnlocked(pages, true);
                const bool indexed = ctx.tex0.psm == GS_PSM_T8 || ctx.tex0.psm == GS_PSM_T8H || ctx.tex0.psm == GS_PSM_T4 ||
                                     ctx.tex0.psm == GS_PSM_T4HL || ctx.tex0.psm == GS_PSM_T4HH;
                if (indexed && m_hiresClutHashGen != m_hiresClutGen)
                {
                    // The CLUT is reloaded with every texture switch; hash its
                    // content once per load.
                    uint64_t h = 0;
                    const uint64_t *clut = reinterpret_cast<const uint64_t *>(m_clut.data());
                    for (uint32_t i = 0; i < m_clut.size() / 4u; ++i)
                        h = hiresMix(h, clut[i]);
                    m_hiresClutHash = h;
                    m_hiresClutHashGen = m_hiresClutGen;
                }
                uint64_t regKey = hiresMix(0, tbp);
                regKey = hiresMix(regKey, ctx.tex0.tbw | (static_cast<uint64_t>(ctx.tex0.psm) << 8) |
                                              (static_cast<uint64_t>(state.textureWidth) << 16) |
                                              (static_cast<uint64_t>(state.textureHeight) << 32));
                regKey = hiresMix(regKey, state.texa.ta0 | (static_cast<uint64_t>(state.texa.ta1) << 8) |
                                              (static_cast<uint64_t>(state.texa.aem) << 16) |
                                              (static_cast<uint64_t>(ctx.tex0.cpsm) << 24) |
                                              (static_cast<uint64_t>(ctx.tex0.csm) << 32) |
                                              (static_cast<uint64_t>(ctx.tex0.csa) << 40));
                const uint64_t version = rec.pagesVersion(pages);
                const uint64_t clutHash = indexed ? m_hiresClutHash : 0u;
                HiresTexFast &fast = m_hiresTexFast[regKey];
                if (fast.texture && fast.version == version && fast.clutHash == clutHash)
                    st.texture = fast.texture;
                else
                {
                uint64_t key = hiresMix(0, tbp);
                key = hiresMix(key, ctx.tex0.tbw | (static_cast<uint64_t>(ctx.tex0.psm) << 8) |
                                        (static_cast<uint64_t>(state.textureWidth) << 16) |
                                        (static_cast<uint64_t>(state.textureHeight) << 32));
                key = hiresMix(key, state.texa.ta0 | (static_cast<uint64_t>(state.texa.ta1) << 8) |
                                        (static_cast<uint64_t>(state.texa.aem) << 16));
                // Content, not write counts: the game re-uploads the same
                // textures every frame.
                for (uint32_t word = 0; word < 8u; ++word)
                {
                    uint64_t bits = pages[word];
                    while (bits != 0u)
                    {
                        const uint32_t page = word * 64u + static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= bits - 1u;
                        const uint64_t *data = reinterpret_cast<const uint64_t *>(m_vram + page * 8192u);
                        uint64_t h = page;
                        for (uint32_t i = 0; i < 1024u; i += 4u)
                            h = hiresMix(h, data[i] ^ (data[i + 1] * 3u) ^ (data[i + 2] * 5u) ^ (data[i + 3] * 7u));
                        key = hiresMix(key, h);
                    }
                }
                if (indexed)
                {
                    key = hiresMix(key, ctx.tex0.cpsm | (static_cast<uint64_t>(ctx.tex0.csm) << 8) |
                                            (static_cast<uint64_t>(ctx.tex0.csa) << 16));
                    key = hiresMix(key, m_hiresClutHash);
                }
                st.texture = rec.findTexture(key);
                if (!st.texture)
                {
                    std::vector<uint32_t> rgba;
                    DecodeHiresTextureUnlocked(state, rgba);
                    st.texture = rec.addTexture(key, std::max<uint32_t>(state.textureWidth, 1u),
                                                std::max<uint32_t>(state.textureHeight, 1u), std::move(rgba));
                }
                fast.texture = st.texture;
                fast.version = version;
                fast.clutHash = clutHash;
                if (m_hiresTexFast.size() > 8192u)
                    m_hiresTexFast.clear();
                }
            }
        }
        // The software sampler may read the decoded texels unless they can
        // change under this run of draws: a draw reading pages it writes
        // (the light-visibility averaging), or region wrap modes that read
        // outside the texture.
        m_trackLastSoftwareOk = false;
        if (st.texture && (ctx.clamp & 3u) < 2u && ((ctx.clamp >> 2) & 3u) < 2u)
        {
            const VramPageMask &texPages = texturePages(state);
            const bool feedback =
                pagesIntersect(texPages, vramPages(ctx.frame.fbp * 8192u, frameWidth, frameWidth - 1u, ctx.frame.psm,
                                                   ctx.scissor.y0, ctx.scissor.y1)) ||
                (!ctx.zbuf.zmask && pagesIntersect(texPages, vramPages(ctx.zbuf.zbp * 8192u, frameWidth, frameWidth - 1u,
                                                                         ctx.zbuf.psm, ctx.scissor.y0, ctx.scissor.y1)));
            m_trackLastSoftwareOk = !feedback;
        }
        // controls.txt "dump_textures": save the textures drawn with.
        if (st.texture && gs_texture_pack::dumping())
            gs_texture_pack::noteUse(st.texture, rec.displayCount());
        m_hiresHaveLast = true;
        m_hiresLastDraw = state;
        m_hiresLastWriteGen = m_hiresWriteGen;
        m_hiresLastClutGen = m_hiresClutGen;
        m_hiresLastTexture = st.texture;
        m_hiresLastSource = st.sourceFbp;
        m_hiresLastSourceWidth = st.sourceWidth;
    }
}

void GSCpuBackend::RecordHiresUnlocked(const GSPrimitiveBatch &batch, const gs_hires::State &st)
{
    gs_hires::Recorder &rec = gs_hires::recorder();
    const GSDrawState &state = batch.state;
    const GSContext &ctx = state.context;

    gs_hires::Prim prim;
    prim.type = static_cast<uint8_t>(state.prim.type);
    prim.count = static_cast<uint8_t>(std::min<uint32_t>(batch.vertexCount, 3u));
    const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
    const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
    for (uint32_t i = 0; i < prim.count; ++i)
    {
        const GSVertex &in = batch.vertices[i];
        gs_hires::Vertex &v = prim.v[i];
        v.x = in.x - ofx;
        v.y = in.y - ofy;
        v.z = in.z;
        v.r = in.r;
        v.g = in.g;
        v.b = in.b;
        v.a = in.a;
        if (state.prim.fst)
        {
            v.s = static_cast<float>(in.u) / 16.0f;
            v.t = static_cast<float>(in.v) / 16.0f;
            v.q = 1.0f;
        }
        else
        {
            v.s = in.s;
            v.t = in.t;
            v.q = in.q;
        }
        v.fog = in.fog;
    }
    rec.pushPrim(st, prim);
}

bool GSCpuBackend::CopyFrameToHostRgba(const GSFrameReg &frame,
                                       uint32_t width,
                                       uint32_t height,
                                       std::vector<uint8_t> &outPixels,
                                       bool preserveAlpha,
                                       bool useLocalMemoryLayout,
                                       bool frameBaseIsPages,
                                       uint32_t sourceOriginX,
                                       uint32_t sourceOriginY) const
{
    if (!m_vram || m_vramSize == 0u)
        return false;

    outPixels.assign(kHostFrameWidth * kHostFrameHeight * 4u, 0u);
    const uint32_t baseBytes = frameBaseIsPages ? frame.fbp * 8192u : frame.fbp * 256u;
    const uint32_t basePtr = frameBaseIsPages ? GSInternal::framePageBaseToBlock(frame.fbp) : frame.fbp;
    const uint32_t fbw = frame.fbw ? frame.fbw : kHostFrameWidth / 64u;
    const uint32_t bytesPerPixel = (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S) ? 2u : 4u;
    const uint32_t stride = fbw * 64u * bytesPerPixel;

    for (uint32_t y = 0; y < height; ++y)
    {
        uint8_t *dst = outPixels.data() + y * kHostFrameWidth * 4u;
        for (uint32_t x = 0; x < width; ++x)
        {
            const uint32_t sx = sourceOriginX + x;
            const uint32_t sy = sourceOriginY + y;
            if (frame.psm == GS_PSM_CT32 || frame.psm == GS_PSM_CT24)
            {
                uint32_t color = 0u;
                if (useLocalMemoryLayout)
                    color = ReadVramUnlocked(frame.psm, basePtr, fbw, sx, sy);
                else
                {
                    const uint32_t pixelBytes = frame.psm == GS_PSM_CT24 ? 3u : 4u;
                    const uint64_t offset = static_cast<uint64_t>(baseBytes) + static_cast<uint64_t>(sy) * stride + static_cast<uint64_t>(sx) * pixelBytes;
                    if (offset + pixelBytes > m_vramSize)
                        return false;
                    color = m_vram[offset] | (static_cast<uint32_t>(m_vram[offset + 1u]) << 8u) |
                            (static_cast<uint32_t>(m_vram[offset + 2u]) << 16u);
                    if (pixelBytes == 4u)
                        color |= static_cast<uint32_t>(m_vram[offset + 3u]) << 24u;
                }
                dst[x * 4u] = static_cast<uint8_t>(color);
                dst[x * 4u + 1u] = static_cast<uint8_t>(color >> 8u);
                dst[x * 4u + 2u] = static_cast<uint8_t>(color >> 16u);
                dst[x * 4u + 3u] = preserveAlpha && frame.psm != GS_PSM_CT24 ? static_cast<uint8_t>(color >> 24u) : 255u;
            }
            else if (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S)
            {
                uint16_t color = 0u;
                if (useLocalMemoryLayout)
                    color = static_cast<uint16_t>(ReadVramUnlocked(frame.psm, basePtr, fbw, sx, sy));
                else
                {
                    const uint64_t offset = static_cast<uint64_t>(baseBytes) + static_cast<uint64_t>(sy) * stride + static_cast<uint64_t>(sx) * 2u;
                    if (offset + 2u > m_vramSize)
                        return false;
                    std::memcpy(&color, m_vram + offset, sizeof(color));
                }
                const uint32_t r = color & 31u;
                const uint32_t g = (color >> 5u) & 31u;
                const uint32_t b = (color >> 10u) & 31u;
                dst[x * 4u] = static_cast<uint8_t>((r << 3u) | (r >> 2u));
                dst[x * 4u + 1u] = static_cast<uint8_t>((g << 3u) | (g >> 2u));
                dst[x * 4u + 2u] = static_cast<uint8_t>((b << 3u) | (b >> 2u));
                dst[x * 4u + 3u] = preserveAlpha ? ((color & 0x8000u) ? 0x80u : 0u) : 255u;
            }
            else
            {
                outPixels.clear();
                return false;
            }
        }
    }
    return true;
}

// How often presenting a frame had to draw queued primitives first (they wrote
// a buffer on screen) and how often it did not; shown in the [perf] line.
std::atomic<uint64_t> g_gsPresentFlushes{0}, g_gsPresentClean{0};
// Primitives drawn with PRIM.AA1 (GS edge antialiasing, not emulated yet).
std::atomic<uint64_t> g_gsAa1Primitives{0};

namespace
{
    // Pages that presenting `request` reads, following PresentFromLocalMemory:
    // each enabled display circuit's `height` rows from its read origin (field
    // modes reuse those rows) and, with a single circuit, the preferred source. Not the context
    // frames it falls back to when buffer 0 is all black: those are the frames
    // being drawn, incomplete either way.
    VramPageMask presentationPages(const GSPresentationRequest &request)
    {
        VramPageMask mask{};
        auto add = [&](const GSFrameReg &frame, uint32_t originY, uint32_t height)
        {
            const uint32_t bufferWidth = std::max<uint32_t>(frame.fbw, 1u) * 64u;
            pagesAdd(mask, vramPagesUncached(frame.fbp * 8192u, bufferWidth, bufferWidth - 1u, frame.psm,
                                             static_cast<int>(originY), static_cast<int>(originY + height) - 1));
        };
        const GSPmodeState pmode = decodePmode(request.pmode);
        const GSFrameReg frame1 = decodeDisplayFrame(request.dispfb1);
        const GSFrameReg frame2 = decodeDisplayFrame(request.dispfb2);
        uint32_t width1 = 0u, height1 = 0u, width2 = 0u, height2 = 0u;
        decodeDisplaySize(request.display1, width1, height1);
        decodeDisplaySize(request.display2, width2, height2);
        const bool valid1 = pmode.enableCrt1 && hasDisplaySetup(request.display1, frame1);
        const bool valid2 = pmode.enableCrt2 && hasDisplaySetup(request.display2, frame2);
        if (valid1)
            add(frame1, decodeDisplayReadOrigin(request.dispfb1).y, height1);
        if (valid2)
            add(frame2, decodeDisplayReadOrigin(request.dispfb2).y, height2);
        if (valid1 != valid2 && request.hasPreferredSource)
        {
            const GSFrameReg &shown = valid1 ? frame1 : frame2;
            if (request.preferredDestFbp == shown.fbp)
                add(request.preferredSource, 0u, valid1 ? height1 : height2);
        }
        return mask;
    }
}

PresentationFrame GSCpuBackend::Present(const GSPresentationRequest &request)
{
    // Snapshot local memory under the backend lock, then perform the expensive
    // display conversion without holding the producer-side raster lock.
    // Queued primitives are drawn first only if they write a buffer that is on
    // screen. Usually they are the next frame, drawn into the other buffer:
    // drawing them here made every frame pick-up wait 8-17 ms in heavy scenes
    // (and cut the renderer's batches short).
    thread_local std::vector<uint8_t> snapshot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        // PS2X_PRESENT_NOFLUSH=1: experiment only, never draw queued primitives here.
        static const bool s_noFlush = std::getenv("PS2X_PRESENT_NOFLUSH") != nullptr;
        const VramPageMask shownPages = presentationPages(request);
        if (!s_noFlush && pagesIntersect(shownPages, m_pendingWritePages))
        {
            FlushPendingUnlocked();
            g_gsPresentFlushes.fetch_add(1u, std::memory_order_relaxed);
        }
        else
        {
            g_gsPresentClean.fetch_add(1u, std::memory_order_relaxed);
        }
        WaitInFlightForPagesUnlocked(shownPages, true); // a batch still drawing into the shown buffer
        if (!m_vram || m_vramSize == 0u)
            return {};
        snapshot.resize(m_vramSize);
        std::memcpy(snapshot.data(), m_vram, m_vramSize);
    }

    thread_local GSCpuBackend snapshotBackend;
    snapshotBackend.Initialize(snapshot.data(), static_cast<uint32_t>(snapshot.size()));
    return snapshotBackend.PresentFromLocalMemory(request);
}

PresentationFrame GSCpuBackend::PresentFromLocalMemory(const GSPresentationRequest &request)
{
    PresentationFrame result{};
    const GSPmodeState pmode = decodePmode(request.pmode);
    const GSSmode2State smode2 = decodeSMode2(request.smode2);
    const bool fieldMode = smode2.interlaced && !smode2.frameMode;
    const bool oddField = (request.vsyncTick & 1ull) != 0ull;
    const GSFrameReg displayFrame1 = decodeDisplayFrame(request.dispfb1);
    const GSFrameReg displayFrame2 = decodeDisplayFrame(request.dispfb2);
    const GSDisplayReadOrigin origin1 = decodeDisplayReadOrigin(request.dispfb1);
    const GSDisplayReadOrigin origin2 = decodeDisplayReadOrigin(request.dispfb2);
    uint32_t width1 = 0u, height1 = 0u, width2 = 0u, height2 = 0u;
    decodeDisplaySize(request.display1, width1, height1);
    decodeDisplaySize(request.display2, width2, height2);
    const bool valid1 = pmode.enableCrt1 && hasDisplaySetup(request.display1, displayFrame1);
    const bool valid2 = pmode.enableCrt2 && hasDisplaySetup(request.display2, displayFrame2);
    if (!valid1 && !valid2)
        return result;

    auto copySource = [&](const GSFrameReg &displayFrame,
                          const GSDisplayReadOrigin &origin,
                          uint32_t width,
                          uint32_t height,
                          bool allowPreferred,
                          bool preserveAlpha,
                          GSFrameReg &selected,
                          std::vector<uint8_t> &pixels,
                          bool &usedPreferred) -> bool
    {
        selected = displayFrame;
        pixels.clear();
        usedPreferred = false;
        if (allowPreferred && request.hasPreferredSource && request.preferredDestFbp == displayFrame.fbp &&
            (request.preferredSource.fbw != 0u || request.preferredSource.fbp != displayFrame.fbp) &&
            CopyFrameToHostRgba(request.preferredSource, width, height, pixels, preserveAlpha, true, false, 0u, 0u))
        {
            selected = request.preferredSource;
            usedPreferred = true;
        }
        if (pixels.empty() && !CopyFrameToHostRgba(displayFrame, width, height, pixels, preserveAlpha, true, true, origin.x, origin.y))
            return false;

        if (!usedPreferred && displayFrame.fbp == 0u && countNonBlackPixels(pixels, width, height) == 0u)
        {
            for (const GSFrameReg &candidate : request.contextFrames)
            {
                if (candidate.fbp == selected.fbp && candidate.fbw == selected.fbw && candidate.psm == selected.psm)
                    continue;
                std::vector<uint8_t> candidatePixels;
                if (!CopyFrameToHostRgba(candidate, width, height, candidatePixels, preserveAlpha, true, true, 0u, 0u))
                    continue;
                if (countNonBlackPixels(candidatePixels, width, height) == 0u)
                    continue;
                selected = candidate;
                pixels.swap(candidatePixels);
                break;
            }
        }
        return true;
    };

    if (valid1 && valid2)
    {
        GSFrameReg selected1{}, selected2{};
        std::vector<uint8_t> crt1, crt2;
        bool preferred1 = false, preferred2 = false;
        if (copySource(displayFrame1, origin1, width1, height1, false, true, selected1, crt1, preferred1) &&
            copySource(displayFrame2, origin2, width2, height2, false, true, selected2, crt2, preferred2))
        {
            result.width = std::max(width1, width2);
            result.height = std::max(height1, height2);
            result.pixels.assign(kHostFrameWidth * kHostFrameHeight * 4u, 0u);
            const uint8_t bgR = static_cast<uint8_t>(request.bgcolor);
            const uint8_t bgG = static_cast<uint8_t>(request.bgcolor >> 8u);
            const uint8_t bgB = static_cast<uint8_t>(request.bgcolor >> 16u);
            for (uint32_t y = 0; y < result.height; ++y)
                for (uint32_t x = 0; x < result.width; ++x)
                {
                    uint8_t *dst = result.pixels.data() + (y * kHostFrameWidth + x) * 4u;
                    dst[0] = bgR;
                    dst[1] = bgG;
                    dst[2] = bgB;
                    dst[3] = pmode.alp;
                }
            if (!pmode.slbg)
                for (uint32_t y = 0; y < height2; ++y)
                    std::memcpy(result.pixels.data() + y * kHostFrameWidth * 4u, crt2.data() + y * kHostFrameWidth * 4u, width2 * 4u);
            for (uint32_t y = 0; y < height1; ++y)
                for (uint32_t x = 0; x < width1; ++x)
                {
                    const uint8_t *src = crt1.data() + (y * kHostFrameWidth + x) * 4u;
                    uint8_t *dst = result.pixels.data() + (y * kHostFrameWidth + x) * 4u;
                    const uint32_t factor = pmode.mmod ? pmode.alp : std::min<uint32_t>(255u, static_cast<uint32_t>(src[3]) * 2u);
                    dst[0] = blendPresentationChannel(src[0], dst[0], factor);
                    dst[1] = blendPresentationChannel(src[1], dst[1], factor);
                    dst[2] = blendPresentationChannel(src[2], dst[2], factor);
                    dst[3] = pmode.amod ? dst[3] : src[3];
                }
            normalizePresentationAlpha(result.pixels, result.width, result.height);
            if (fieldMode)
                applyFieldPresentation(result.pixels, result.width, result.height, oddField);
            result.displayFbp = displayFrame1.fbp;
            result.sourceFbp = selected1.fbp;
            return result;
        }
    }

    const GSFrameReg &displayFrame = valid1 ? displayFrame1 : displayFrame2;
    const GSDisplayReadOrigin &origin = valid1 ? origin1 : origin2;
    result.width = valid1 ? width1 : width2;
    result.height = valid1 ? height1 : height2;
    GSFrameReg selected = displayFrame;
    if (!copySource(displayFrame, origin, result.width, result.height, true, false, selected, result.pixels, result.usedPreferred))
        return {};
    if (fieldMode)
        applyFieldPresentation(result.pixels, result.width, result.height, oddField);
    normalizePresentationAlpha(result.pixels, result.width, result.height);
    result.displayFbp = displayFrame.fbp;
    result.sourceFbp = selected.fbp;
    return result;
}

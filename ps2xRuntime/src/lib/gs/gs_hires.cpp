#include "runtime/gs/gs_hires.h"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

int ps2xResolutionSetting(); // ps2_pad.cpp: controls.txt "resolution"
bool ps2xSmoothTexturesSetting(); // ps2_pad.cpp: controls.txt "texture_filter"

double ps2xHostSeconds(); // ps2_pad.cpp: seconds since the runner started

namespace gs_hires
{
    int scale()
    {
        // PS2X_HIRES=N, else controls.txt "resolution = N" (4 by default);
        // 1 means the PS2's own picture (no GPU redraw).
        static const int s_scale = []()
        {
            int value = 0;
            if (const char *text = std::getenv("PS2X_HIRES"))
                value = std::atoi(text);
            else
                value = ps2xResolutionSetting();
            return value <= 1 ? 0 : (value > 6 ? 6 : value);
        }();
        return s_scale;
    }

    namespace
    {
        // Field by field (the structs have padding).
        bool sameDraw(const GSDrawState &a, const GSDrawState &b)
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

    bool Recorder::isFrameBuffer(uint32_t fbp, uint32_t &width) const
    {
        const auto it = m_frameBuffers.find(fbp);
        if (it == m_frameBuffers.end())
            return false;
        width = it->second;
        return true;
    }

    void Recorder::noteFrameBuffer(uint32_t fbp, uint32_t width)
    {
        m_frameBuffers[fbp] = width;
    }

    void Recorder::touchPages(const std::array<uint64_t, 8> &pages)
    {
        for (uint32_t word = 0; word < 8u; ++word)
        {
            uint64_t bits = pages[word];
            while (bits != 0u)
            {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= bits - 1u;
                ++m_pageGen[word * 64u + bit];
            }
        }
    }

    uint64_t Recorder::pagesVersion(const std::array<uint64_t, 8> &pages) const
    {
        uint64_t hash = 1469598103934665603ull;
        for (uint32_t word = 0; word < 8u; ++word)
        {
            uint64_t bits = pages[word];
            while (bits != 0u)
            {
                const uint32_t page = word * 64u + static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= bits - 1u;
                hash = (hash ^ (static_cast<uint64_t>(page) << 32 | m_pageGen[page])) * 1099511628211ull;
            }
        }
        return hash;
    }

    std::shared_ptr<const Texture> Recorder::findTexture(uint64_t key)
    {
        const auto it = m_textures.find(key);
        if (it == m_textures.end())
            return nullptr;
        it->second.lastUse = displayCount();
        return it->second.texture;
    }

    std::shared_ptr<const Texture> Recorder::addTexture(uint64_t key, uint32_t width, uint32_t height, std::vector<uint32_t> rgba)
    {
        if (m_textures.size() > 2048u)
        {
            // Drop the textures not drawn with in the last ~4 s (clearing them
            // all made the next frames decode hundreds again at once); all of
            // them only if that is not enough.
            const uint64_t now = displayCount();
            for (auto it = m_textures.begin(); it != m_textures.end();)
                it = (it->second.lastUse + 240u < now) ? m_textures.erase(it) : std::next(it);
            if (m_textures.size() > 3072u)
                m_textures.clear();
        }
        auto texture = std::make_shared<Texture>();
        texture->id = m_nextTextureId++;
        texture->width = width;
        texture->height = height;
        texture->rgba = std::move(rgba);
        uint32_t minAlpha = 255u;
        for (uint32_t texel : texture->rgba)
            minAlpha = std::min(minAlpha, texel >> 24);
        texture->minAlpha = static_cast<uint8_t>(minAlpha);
        texture->hash = contentHash(width, height, texture->rgba.data(), texture->rgba.size());
        m_textures[key] = CachedTexture{texture, displayCount()};
        return texture;
    }

    void Recorder::pushPrim(const State &state, Prim prim)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!(m_haveLast && state.texture == m_last.texture && state.sourceFbp == m_last.sourceFbp &&
              sameDraw(state.draw, m_last.draw)))
        {
            m_stream->states.push_back(state);
            m_last = state;
            m_haveLast = true;
            m_lastIndex = static_cast<uint32_t>(m_stream->states.size() - 1u);
        }
        prim.state = m_lastIndex;
        m_stream->prims.push_back(prim);
    }

    void Recorder::pushUpload(Upload upload)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        upload.beforePrim = m_stream->prims.size();
        m_stream->uploads.push_back(std::move(upload));
    }

    void Recorder::pushDisplay(uint32_t fbp, uint32_t x, uint32_t y)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_stream->displays.empty() || m_stream->displays.back().beforePrim != m_stream->prims.size())
            ++m_frames; // a flip may write several display registers: one frame
        m_stream->displays.push_back(Display{m_stream->prims.size(), fbp, x, y});
        m_displays.fetch_add(1u, std::memory_order_relaxed);
    }

    namespace
    {
        // RGBA8 lanes spread to 16 bits each, so four texels add up without carries.
        inline uint64_t spreadTexel(uint32_t v)
        {
            return (static_cast<uint64_t>(v) & 0x00FF00FFull) | ((static_cast<uint64_t>(v) & 0xFF00FF00ull) << 24);
        }
    }

    void mipLevelsBelow(const uint32_t *level0, uint32_t width, uint32_t height, std::vector<uint32_t> &out)
    {
        out.clear();
        size_t total = 0;
        for (uint32_t w = width, h = height; w > 1u || h > 1u;)
        {
            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);
            total += static_cast<size_t>(w) * h;
        }
        out.resize(total);
        const uint32_t *src = level0;
        uint32_t *dst = out.data();
        for (uint32_t w = width, h = height; w > 1u || h > 1u;)
        {
            const uint32_t nw = std::max(1u, w / 2u), nh = std::max(1u, h / 2u);
            for (uint32_t y = 0; y < nh; ++y)
            {
                const uint32_t *row0 = src + static_cast<size_t>(std::min(2u * y, h - 1u)) * w;
                const uint32_t *row1 = src + static_cast<size_t>(std::min(2u * y + 1u, h - 1u)) * w;
                for (uint32_t x = 0; x < nw; ++x)
                {
                    const uint32_t x0 = std::min(2u * x, w - 1u), x1 = std::min(2u * x + 1u, w - 1u);
                    const uint64_t sum = spreadTexel(row0[x0]) + spreadTexel(row0[x1]) + spreadTexel(row1[x0]) +
                                         spreadTexel(row1[x1]) + 0x0002000200020002ull;
                    dst[static_cast<size_t>(y) * nw + x] =
                        static_cast<uint32_t>((sum >> 2) & 0x00FF00FFull) | static_cast<uint32_t>((sum >> 26) & 0xFF00FF00ull);
                }
            }
            src = dst;
            dst += static_cast<size_t>(nw) * nh;
            w = nw;
            h = nh;
        }
    }

    uint64_t contentHash(uint32_t width, uint32_t height, const uint32_t *rgba, size_t count)
    {
        // Never change this: dumped textures and replacement packs are named
        // by it. Two texels (RGBA8, the GS's alpha) at a time, multiply and
        // xor-shift, then a final mix.
        uint64_t h = 0x4D414E48554E5458ull ^ ((static_cast<uint64_t>(width) << 32) | height);
        size_t i = 0;
        for (; i + 1u < count; i += 2u)
        {
            uint64_t pair;
            std::memcpy(&pair, rgba + i, sizeof(pair));
            h = (h ^ pair) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        if (i < count)
        {
            h = (h ^ rgba[i]) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
        return h;
    }

    std::unique_ptr<Stream> Recorder::take()
    {
        std::unique_ptr<Stream> out;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            out = std::move(m_stream);
            m_stream = std::make_unique<Stream>();
            m_stream->states.reserve(out->states.capacity());
            m_stream->prims.reserve(out->prims.capacity());
            m_haveLast = false; // state indices start over in the new stream
            m_frames = 0;
            m_lastTake = ps2xHostSeconds();
            m_windowBusy = true;
        }
        m_taken.notify_all();
        return out;
    }

    void Recorder::passDone()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_windowBusy = false;
        m_lastTake = ps2xHostSeconds(); // alive: counts from the end of a long pass
    }

    void Recorder::windowClosed()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_windowClosed = true;
            m_windowBusy = false;
        }
        m_taken.notify_all();
    }

    void Recorder::waitForWindow()
    {
        static const uint32_t s_ahead = []()
        {
            const char *text = std::getenv("PS2X_HIRES_AHEAD");
            return text ? static_cast<uint32_t>(std::max(0, std::atoi(text))) : 1u;
        }();
        if (s_ahead == 0u)
            return;
        std::unique_lock<std::mutex> lock(m_mutex);
        const auto caughtUp = [&]()
        {
            // Behind by s_ahead frames, and this display change starts another
            // (primitives follow the last recorded one).
            return m_frames < s_ahead || m_stream->displays.empty() ||
                   m_stream->displays.back().beforePrim == m_stream->prims.size();
        };
        const auto windowAlive = [&]()
        {
            return !m_windowClosed && (m_windowBusy || (m_lastTake >= 0.0 && ps2xHostSeconds() - m_lastTake <= 1.0));
        };
        if (caughtUp() || !windowAlive())
            return;
        const auto start = std::chrono::steady_clock::now();
        while (!caughtUp() && windowAlive() && std::chrono::steady_clock::now() - start < std::chrono::seconds(2))
            m_taken.wait_for(lock, std::chrono::milliseconds(50));
        m_windowWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - start).count()),
                                 std::memory_order_relaxed);
    }

    Recorder &recorder()
    {
        static Recorder s_recorder;
        return s_recorder;
    }

    namespace
    {
        std::atomic<bool> g_gpuOnly{false};
        std::atomic<bool> g_gpuOnlyTripped{false};
    }

    namespace
    {
        std::atomic<int> g_smoothTextures{-1};
    }

    bool smoothTextures()
    {
        int value = g_smoothTextures.load(std::memory_order_relaxed);
        if (value < 0)
        {
            const char *text = std::getenv("PS2X_TEXTURE_FILTER");
            value = text ? (text[0] != '0' ? 1 : 0) : (ps2xSmoothTexturesSetting() ? 1 : 0);
            g_smoothTextures.store(value, std::memory_order_relaxed);
        }
        return value != 0;
    }

    void setSmoothTextures(bool on)
    {
        g_smoothTextures.store(on ? 1 : 0, std::memory_order_relaxed);
    }

    bool gpuOnlyAllowed()
    {
        static const bool s_allowed = []()
        {
            const char *text = std::getenv("PS2X_GPU_ONLY");
            return !(text && text[0] == '0');
        }();
        return s_allowed && scale() != 0;
    }

    void setGpuOnly(bool on)
    {
        g_gpuOnly.store(on && gpuOnlyAllowed() && !g_gpuOnlyTripped.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    bool gpuOnly()
    {
        return g_gpuOnly.load(std::memory_order_relaxed);
    }

    void tripGpuOnly(const char *why)
    {
        if (!g_gpuOnlyTripped.exchange(true))
            std::fprintf(stderr, "[gs] drawing on the CPU again for this session: %s\n", why);
        g_gpuOnly.store(false, std::memory_order_relaxed);
    }

    bool gpuOnlyTripped()
    {
        return g_gpuOnlyTripped.load(std::memory_order_relaxed);
    }
}

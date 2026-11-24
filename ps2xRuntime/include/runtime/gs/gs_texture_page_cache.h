#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace GSMem
{
    class TexturePageCache
    {
    public:
        static constexpr uint32_t kPageSize = 8192u;

        void Invalidate() noexcept
        {
            m_pageBase = UINT32_MAX;
        }

        // byteAddress is the wrapped, swizzled VRAM address. The returned
        // pointer is valid only until the next miss or invalidation.
        const uint8_t* Resolve(const uint8_t* vram, uint32_t byteAddress) noexcept
        {
            // Read texels straight from VRAM. The old single-page snapshot
            // copied 8 KB on every page miss, and swizzled textures (plus the
            // second row of bilinear filtering) miss constantly: that copying
            // was a large share of the CPU renderer's time. The snapshot's
            // only effect was stale texels within one page while a draw also
            // rendered into that page, which games rarely rely on.
            return vram + byteAddress;
        }

    private:
        alignas(64) std::array<uint8_t, kPageSize> m_bytes{};
        uint32_t m_pageBase = UINT32_MAX;
    };
}

#include "runtime/gs/ps2_gif_arbiter.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Path of the packet being processed (diagnostics; read by GS upload probes).
uint8_t g_gifCurrentPath = 0;

GifArbiter::GifArbiter(ProcessPacketFn processFn)
    : m_processFn(std::move(processFn))
{
}

bool GifArbiter::isImagePacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16u)
        return false;

    uint64_t tagLo = 0;
    std::memcpy(&tagLo, data, sizeof(tagLo));
    const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
    // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
    return flg == 2u || flg == 3u;
}

void GifArbiter::submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl)
{
    if (!data || sizeBytes < 16 || !m_processFn)
        return;

    // PS2X_GIFSTATS=1: every 2 s, print how many packets and image (texture
    // upload) packets each GIF path carried.
    {
        static const bool s_stats = std::getenv("PS2X_GIFSTATS") != nullptr;
        if (s_stats)
        {
            static uint64_t s_packets[4] = {}, s_images[4] = {};
            static auto s_last = std::chrono::steady_clock::now();
            const unsigned index = static_cast<unsigned>(pathId) & 3u;
            ++s_packets[index];
            if (isImagePacket(data, sizeBytes))
                ++s_images[index];
            const auto now = std::chrono::steady_clock::now();
            if (now - s_last >= std::chrono::seconds(2))
            {
                s_last = now;
                std::fprintf(stderr, "[gifstats] path1 %llu (images %llu)  path2 %llu (images %llu)  path3 %llu (images %llu)\n",
                             (unsigned long long)s_packets[1], (unsigned long long)s_images[1],
                             (unsigned long long)s_packets[2], (unsigned long long)s_images[2],
                             (unsigned long long)s_packets[3], (unsigned long long)s_images[3]);
                for (int i = 0; i < 4; ++i)
                    s_packets[i] = s_images[i] = 0;
            }
        }
    }

    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path2DirectHl = (pathId == GifPathId::Path2) && path2DirectHl;
    pkt.path3Image = (pathId == GifPathId::Path3) && isImagePacket(data, sizeBytes);
    pkt.data.resize(sizeBytes);
    std::memcpy(pkt.data.data(), data, sizeBytes);
    m_queue.push_back(std::move(pkt));
}

void GifArbiter::drain()
{
    if (!m_processFn)
        return;

    std::stable_sort(m_queue.begin(), m_queue.end(),
                     [](const GifArbiterPacket &a, const GifArbiterPacket &b)
                     {
                         // DIRECTHL cannot preempt PATH3 IMAGE transfers.
                         if (a.path2DirectHl != b.path2DirectHl || a.path3Image != b.path3Image)
                         {
                             if (a.path3Image && b.path2DirectHl)
                                 return true;
                             if (a.path2DirectHl && b.path3Image)
                                 return false;
                         }
                         return pathPriority(a.pathId) < pathPriority(b.pathId);
                     });

    for (size_t i = 0; i < m_queue.size(); ++i)
    {
        auto &pkt = m_queue[i];
        if (!pkt.data.empty())
        {
            g_gifCurrentPath = static_cast<uint8_t>(pkt.pathId); // diagnostics only
            m_processFn(pkt.data.data(), static_cast<uint32_t>(pkt.data.size()));
        }
    }
    m_queue.clear();
}

uint8_t GifArbiter::pathPriority(GifPathId id)
{
    return static_cast<uint8_t>(id);
}

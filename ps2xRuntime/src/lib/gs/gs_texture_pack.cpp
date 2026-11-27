// Texture dumps and replacement packs (runtime/gs/gs_texture_pack.h).

#include "runtime/gs/gs_texture_pack.h"
#include "raylib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

bool ps2xDumpTexturesSetting(); // ps2_pad.cpp: controls.txt "dump_textures"
bool ps2xTexturePackSetting();  // ps2_pad.cpp: controls.txt "texture_pack"

namespace gs_texture_pack
{
    namespace
    {
        namespace fs = std::filesystem;

        bool envFlag(const char *name, bool fallback)
        {
            const char *text = std::getenv(name);
            return text ? text[0] != '0' : fallback;
        }

        // "0123456789abcdef..." -> the hash; false if the name does not start
        // with 16 hex digits.
        bool hashFromName(const std::string &name, uint64_t &hash)
        {
            if (name.size() < 16u)
                return false;
            uint64_t value = 0;
            for (size_t i = 0; i < 16u; ++i)
            {
                const char c = name[i];
                uint64_t digit;
                if (c >= '0' && c <= '9')
                    digit = static_cast<uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f')
                    digit = static_cast<uint64_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F')
                    digit = static_cast<uint64_t>(c - 'A' + 10);
                else
                    return false;
                value = (value << 4) | digit;
            }
            hash = value;
            return true;
        }

        std::string hashName(uint64_t hash)
        {
            char text[17];
            std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
            return text;
        }

        bool lowerExtensionIs(const fs::path &path, const char *ext)
        {
            std::string e = path.extension().string();
            for (char &c : e)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return e == ext;
        }

        // GS alpha (0x80 = opaque) <-> PNG alpha (255 = opaque).
        uint8_t alphaToPng(uint32_t a)
        {
            return a >= 128u ? 255u : static_cast<uint8_t>((a * 255u + 64u) / 128u);
        }
        uint32_t alphaFromPng(uint32_t a)
        {
            return (a * 128u + 127u) / 255u;
        }

        // ---- Dumping (written on a background thread) ----

        struct Seen
        {
            uint64_t lastFrame = 0;
            uint8_t frames = 0;
            bool queued = false;
        };

        struct Dumper
        {
            std::mutex mutex;
            std::condition_variable wake;
            std::deque<std::shared_ptr<const gs_hires::Texture>> queue;
            std::thread thread;
            bool stop = false;
            bool started = false;
            std::unordered_set<uint64_t> onDisk; // dumped in earlier sessions
            std::unordered_map<uint64_t, Seen> seen; // GS worker only
            uint64_t written = 0;
        };

        // Never destroyed: its thread may still run at exit (shutdown() drains it).
        Dumper &dumper()
        {
            static Dumper *s_dumper = new Dumper;
            return *s_dumper;
        }

        void writeDump(Dumper &d, const gs_hires::Texture &t)
        {
            const fs::path dir = fs::path(folder()) / "dump";
            std::vector<uint8_t> bytes(t.rgba.size() * 4u);
            uint32_t maxAlpha = 0;
            for (size_t i = 0; i < t.rgba.size(); ++i)
            {
                const uint32_t v = t.rgba[i];
                bytes[i * 4u + 0u] = static_cast<uint8_t>(v);
                bytes[i * 4u + 1u] = static_cast<uint8_t>(v >> 8);
                bytes[i * 4u + 2u] = static_cast<uint8_t>(v >> 16);
                bytes[i * 4u + 3u] = alphaToPng(v >> 24);
                maxAlpha = std::max(maxAlpha, v >> 24);
            }
            Image image{bytes.data(), static_cast<int>(t.width), static_cast<int>(t.height), 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
            int size = 0;
            unsigned char *png = ExportImageToMemory(image, ".png", &size);
            if (!png || size <= 0)
                return;
            const std::string name = hashName(t.hash) + ".png";
            const fs::path temp = dir / (name + ".part");
            if (std::FILE *file = std::fopen(temp.c_str(), "wb"))
            {
                const bool ok = std::fwrite(png, 1, static_cast<size_t>(size), file) == static_cast<size_t>(size);
                std::fclose(file);
                std::error_code ec;
                if (ok)
                    fs::rename(temp, dir / name, ec);
                else
                    fs::remove(temp, ec);
            }
            MemFree(png);
            if (std::FILE *index = std::fopen((dir / "index.csv").c_str(), "a"))
            {
                std::fprintf(index, "%s,%u,%u,%u\n", hashName(t.hash).c_str(), t.width, t.height, maxAlpha);
                std::fclose(index);
            }
            if (++d.written % 100u == 0u)
                std::fprintf(stderr, "[textures] %llu textures saved to %s\n", static_cast<unsigned long long>(d.written),
                             dir.c_str());
        }

        void startDumper(Dumper &d)
        {
            d.started = true;
            const fs::path dir = fs::path(folder()) / "dump";
            std::error_code ec;
            fs::create_directories(dir, ec);
            if (ec)
            {
                std::fprintf(stderr, "[textures] cannot create %s: %s (not saving textures)\n", dir.c_str(),
                             ec.message().c_str());
                d.stop = true;
                return;
            }
            const bool newIndex = !fs::exists(dir / "index.csv");
            if (newIndex)
                if (std::FILE *index = std::fopen((dir / "index.csv").c_str(), "a"))
                {
                    std::fprintf(index, "hash,width,height,max_alpha\n");
                    std::fclose(index);
                }
            for (const auto &entry : fs::directory_iterator(dir, ec))
            {
                uint64_t hash = 0;
                if (lowerExtensionIs(entry.path(), ".png") && hashFromName(entry.path().filename().string(), hash))
                    d.onDisk.insert(hash);
            }
            std::fprintf(stderr, "[textures] saving the game's textures to %s (%zu there already)\n", dir.c_str(),
                         d.onDisk.size());
            d.thread = std::thread([&d]()
                                   {
                for (;;)
                {
                    std::shared_ptr<const gs_hires::Texture> texture;
                    {
                        std::unique_lock<std::mutex> lock(d.mutex);
                        d.wake.wait(lock, [&]() { return d.stop || !d.queue.empty(); });
                        if (d.queue.empty())
                            return; // stopping, all written
                        texture = std::move(d.queue.front());
                        d.queue.pop_front();
                    }
                    writeDump(d, *texture);
                } });
        }

        // ---- Replacement pack (loaded on a background thread) ----

        struct Loaded
        {
            enum State
            {
                Loading,
                Ready,
                Failed
            } state = Loading;
            std::vector<uint32_t> rgba;
            uint32_t width = 0, height = 0;
        };

        struct Pack
        {
            // Window thread only.
            bool scanned = false;
            int shown = -1;
            uint64_t generation = 0;
            std::unordered_map<uint64_t, std::string> index; // hash -> file
            // Shared with the loader thread.
            std::mutex mutex;
            std::condition_variable wake;
            std::deque<std::pair<uint64_t, std::string>> queue;
            std::unordered_map<uint64_t, Loaded> loaded;
            std::thread thread;
            bool stop = false;
            bool started = false;
        };

        Pack &pack()
        {
            static Pack *s_pack = new Pack;
            return *s_pack;
        }

        void scan(Pack &p)
        {
            p.scanned = true;
            p.index.clear();
            const fs::path dir = fs::path(folder()) / "replace";
            std::error_code ec;
            if (!fs::is_directory(dir, ec))
                return;
            for (const auto &entry : fs::recursive_directory_iterator(dir, ec))
            {
                uint64_t hash = 0;
                if (entry.is_regular_file(ec) && lowerExtensionIs(entry.path(), ".png") &&
                    hashFromName(entry.path().filename().string(), hash))
                    p.index[hash] = entry.path().string();
            }
            if (!p.index.empty())
                std::fprintf(stderr, "[textures] texture pack: %zu pictures in %s\n", p.index.size(), dir.c_str());
        }

        bool loadPicture(const std::string &path, Loaded &out)
        {
            int size = 0;
            unsigned char *data = LoadFileData(path.c_str(), &size);
            if (!data)
                return false;
            Image image = LoadImageFromMemory(".png", data, size);
            UnloadFileData(data);
            if (!image.data || image.width <= 0 || image.height <= 0)
                return false;
            ImageFormat(&image, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
            const uint8_t *bytes = static_cast<const uint8_t *>(image.data);
            out.width = static_cast<uint32_t>(image.width);
            out.height = static_cast<uint32_t>(image.height);
            out.rgba.resize(static_cast<size_t>(out.width) * out.height);
            for (size_t i = 0; i < out.rgba.size(); ++i)
                out.rgba[i] = bytes[i * 4u] | (static_cast<uint32_t>(bytes[i * 4u + 1u]) << 8) |
                              (static_cast<uint32_t>(bytes[i * 4u + 2u]) << 16) | (alphaFromPng(bytes[i * 4u + 3u]) << 24);
            UnloadImage(image);
            return true;
        }

        void startLoader(Pack &p)
        {
            p.started = true;
            p.thread = std::thread([&p]()
                                   {
                for (;;)
                {
                    std::pair<uint64_t, std::string> job;
                    {
                        std::unique_lock<std::mutex> lock(p.mutex);
                        p.wake.wait(lock, [&]() { return p.stop || !p.queue.empty(); });
                        if (p.stop)
                            return;
                        job = std::move(p.queue.front());
                        p.queue.pop_front();
                    }
                    Loaded result;
                    const bool ok = loadPicture(job.second, result);
                    if (!ok)
                        std::fprintf(stderr, "[textures] cannot read %s (not a PNG?)\n", job.second.c_str());
                    std::lock_guard<std::mutex> lock(p.mutex);
                    Loaded &slot = p.loaded[job.first];
                    if (ok)
                    {
                        slot.state = Loaded::Ready;
                        slot.rgba = std::move(result.rgba);
                        slot.width = result.width;
                        slot.height = result.height;
                    }
                    else
                        slot.state = Loaded::Failed;
                } });
        }
    }

    std::string folder()
    {
        static const std::string s_folder = []()
        {
            const char *dir = std::getenv("PS2X_TEXTURE_DIR");
            return std::string(dir && dir[0] ? dir : "../textures");
        }();
        return s_folder;
    }

    bool dumping()
    {
        static const bool s_dumping = envFlag("PS2X_TEXTURE_DUMP", ps2xDumpTexturesSetting());
        return s_dumping;
    }

    void noteUse(const std::shared_ptr<const gs_hires::Texture> &texture, uint64_t frame)
    {
        if (!texture || !dumping() || texture->width < 8u || texture->height < 8u)
            return;
        Dumper &d = dumper();
        Seen &seen = d.seen[texture->hash];
        if (seen.queued)
            return;
        if (seen.frames == 0u || seen.lastFrame != frame)
        {
            seen.lastFrame = frame;
            ++seen.frames;
        }
        if (seen.frames < 3u)
            return;
        seen.queued = true;
        std::lock_guard<std::mutex> lock(d.mutex);
        if (!d.started)
            startDumper(d);
        if (d.stop || d.onDisk.count(texture->hash))
            return;
        d.queue.push_back(texture);
        d.wake.notify_one();
    }

    bool available()
    {
        Pack &p = pack();
        if (!p.scanned)
        {
            if (!envFlag("PS2X_TEXTURE_PACK", ps2xTexturePackSetting()))
            {
                p.scanned = true;
                p.shown = 0;
                return false;
            }
            scan(p);
        }
        return !p.index.empty();
    }

    size_t pictureCount()
    {
        return pack().index.size();
    }

    bool shown()
    {
        Pack &p = pack();
        if (p.shown < 0)
            p.shown = available() ? 1 : 0;
        return p.shown != 0;
    }

    void setShown(bool on)
    {
        Pack &p = pack();
        if (on)
        {
            scan(p); // pictures added or changed while playing
            ++p.generation;
            std::lock_guard<std::mutex> lock(p.mutex);
            p.loaded.clear();
        }
        p.shown = on && !p.index.empty() ? 1 : 0;
    }

    uint64_t generation()
    {
        return pack().generation;
    }

    bool lookup(uint64_t hash, bool &ready, std::vector<uint32_t> &rgba, uint32_t &width, uint32_t &height)
    {
        ready = false;
        if (!shown())
            return false;
        Pack &p = pack();
        const auto file = p.index.find(hash);
        if (file == p.index.end())
            return false;
        std::lock_guard<std::mutex> lock(p.mutex);
        auto it = p.loaded.find(hash);
        if (it == p.loaded.end())
        {
            if (!p.started)
                startLoader(p);
            p.loaded[hash].state = Loaded::Loading;
            p.queue.emplace_back(hash, file->second);
            p.wake.notify_one();
            return true;
        }
        if (it->second.state == Loaded::Loading)
            return true;
        if (it->second.state == Loaded::Failed)
            return false;
        rgba = std::move(it->second.rgba);
        width = it->second.width;
        height = it->second.height;
        p.loaded.erase(it); // asked again (after the GPU copy was dropped): loaded again
        ready = true;
        return true;
    }

    void shutdown()
    {
        Dumper &d = dumper();
        {
            std::lock_guard<std::mutex> lock(d.mutex);
            d.stop = true;
        }
        d.wake.notify_all();
        if (d.thread.joinable())
            d.thread.join(); // writes what is queued first
        Pack &p = pack();
        {
            std::lock_guard<std::mutex> lock(p.mutex);
            p.stop = true;
        }
        p.wake.notify_all();
        if (p.thread.joinable())
            p.thread.join();
    }
}

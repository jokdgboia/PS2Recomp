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
#if defined(__APPLE__)
#include <pthread.h>
#endif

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
            if (std::FILE *file = std::fopen(temp.string().c_str(), "wb"))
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
            if (std::FILE *index = std::fopen((dir / "index.csv").string().c_str(), "a"))
            {
                std::fprintf(index, "%s,%u,%u,%u\n", hashName(t.hash).c_str(), t.width, t.height, maxAlpha);
                std::fclose(index);
            }
            if (++d.written % 100u == 0u)
                std::fprintf(stderr, "[textures] %llu textures saved to %s\n", static_cast<unsigned long long>(d.written),
                             dir.string().c_str());
        }

        void startDumper(Dumper &d)
        {
            d.started = true;
            const fs::path dir = fs::path(folder()) / "dump";
            std::error_code ec;
            fs::create_directories(dir, ec);
            if (ec)
            {
                std::fprintf(stderr, "[textures] cannot create %s: %s (not saving textures)\n", dir.string().c_str(),
                             ec.message().c_str());
                d.stop = true;
                return;
            }
            const bool newIndex = !fs::exists(dir / "index.csv");
            if (newIndex)
                if (std::FILE *index = std::fopen((dir / "index.csv").string().c_str(), "a"))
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
            std::fprintf(stderr, "[textures] saving the game's textures to %s (%zu there already)\n", dir.string().c_str(),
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
            std::vector<uint32_t> rgba; // the picture, then its mip levels (appendMipLevels)
            uint32_t width = 0, height = 0;
            uint8_t minAlpha = 0;
            bool preload = false; // asked for by noteDiscFile, not by a draw (yet)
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
            std::vector<std::thread> threads;
            bool stop = false;
            bool started = false;
            // Level preloads: texture files the game started reading (any thread),
            // and the pictures decoded for them and not drawn yet.
            std::deque<std::string> preloadRequests;
            std::atomic<bool> preloadPending{false};
            std::deque<uint64_t> readyPreloads; // decoded ahead, not handed over yet (takeReadyPicture)
            std::unordered_set<uint64_t> handedOver; // this level's pictures already given to the renderer
            std::unordered_set<uint64_t> preloaded;
            uint64_t preloadBytes = 0;
            // Window thread only: files/index.csv (texture file -> hashes, sizes).
            bool fileIndexRead = false;
            std::unordered_map<std::string, std::vector<std::pair<uint64_t, uint64_t>>> fileHashes; // hash, bytes at 4x
            std::unordered_set<uint64_t> fileHashSet; // every texture in the game files
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> textureSizes; // hash -> the texture's own size
            std::string preloadLevel; // LEVELS/<name>/ of the last preload
        };

        // Decoded preloads waiting for their first draw: at most this much memory.
        constexpr uint64_t kPreloadBudget = 1024ull << 20;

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
                std::fprintf(stderr, "[textures] texture pack: %zu pictures in %s\n", p.index.size(), dir.string().c_str());
        }

        // The mip levels below a picture, appended after it: the window thread only
        // copies them to the GPU (glGenerateMipmap there took 10-16 ms for a
        // 2048x2048 picture, a visible hitch).
        void appendMipLevels(std::vector<uint32_t> &rgba, uint32_t width, uint32_t height)
        {
            std::vector<uint32_t> below;
            gs_hires::mipLevelsBelow(rgba.data(), width, height, below);
            rgba.insert(rgba.end(), below.begin(), below.end());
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
            uint32_t minAlpha = 255u;
            for (size_t i = 0; i < out.rgba.size(); ++i)
            {
                const uint32_t alpha = alphaFromPng(bytes[i * 4u + 3u]);
                minAlpha = std::min(minAlpha, alpha);
                out.rgba[i] = bytes[i * 4u] | (static_cast<uint32_t>(bytes[i * 4u + 1u]) << 8) |
                              (static_cast<uint32_t>(bytes[i * 4u + 2u]) << 16) | (alpha << 24);
            }
            out.minAlpha = static_cast<uint8_t>(minAlpha);
            UnloadImage(image);
            appendMipLevels(out.rgba, out.width, out.height);
            return true;
        }

        void startLoader(Pack &p)
        {
            p.started = true;
            // Several decoders: a new level brings hundreds of pictures (PNG
            // decoding is most of the cost), and the drawn ones go first. They
            // work mostly while a loading screen is up: half the cores (5 of an
            // M4's 10; 7 cut the title music for ~10 ms while the menu decoded).
            const unsigned cores = std::max(std::thread::hardware_concurrency(), 4u);
            const unsigned threads = std::clamp(cores / 2u, 2u, 6u);
            for (unsigned t = 0; t < threads; ++t)
            p.threads.emplace_back([&p]()
                                   {
#if defined(__APPLE__)
                // Below the game's and the sound's threads: 7 decoders at the same
                // level starved the sound for 8 ms while the menu's pictures decoded.
                pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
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
                        slot.minAlpha = result.minAlpha;
                        if (slot.preload)
                        {
                            p.preloadBytes += slot.rgba.size() * 4u;
                            p.readyPreloads.push_back(job.first);
                        }
                    }
                    else
                        slot.state = Loaded::Failed;
                } });
        }

        std::string discKey(std::string_view path)
        {
            std::string key(path);
            for (char &c : key)
                c = c == '\\' ? '/' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            const size_t semi = key.find(';');
            if (semi != std::string::npos)
                key.resize(semi);
            while (!key.empty() && key.front() == '/')
                key.erase(key.begin());
            return key;
        }

        // files/index.csv from tools/textures.py extract: hash,width,height,
        // max_alpha,format,file,name.
        void readFileIndex(Pack &p)
        {
            p.fileIndexRead = true;
            const fs::path path = fs::path(folder()) / "files" / "index.csv";
            FILE *f = std::fopen(path.string().c_str(), "r");
            if (!f)
                return;
            char line[1024];
            size_t rows = 0;
            while (std::fgets(line, sizeof(line), f))
            {
                std::vector<std::string> cols;
                std::string cur;
                for (const char *c = line; *c && *c != '\n' && *c != '\r'; ++c)
                {
                    if (*c == ',' && cols.size() < 6u)
                    {
                        cols.push_back(cur);
                        cur.clear();
                    }
                    else
                        cur += *c;
                }
                cols.push_back(cur);
                uint64_t hash = 0;
                if (cols.size() < 6u || !hashFromName(cols[0], hash))
                    continue;
                const uint64_t w = std::strtoull(cols[1].c_str(), nullptr, 10);
                const uint64_t h = std::strtoull(cols[2].c_str(), nullptr, 10);
                const uint64_t side = std::min<uint64_t>(std::max(w, h) * 4u, 2048u);
                const uint64_t bytes = std::max<uint64_t>(side * side * 4u * std::min(w, h) / std::max<uint64_t>(std::max(w, h), 1u), 4096u);
                p.fileHashes[discKey(cols[5])].emplace_back(hash, bytes);
                p.fileHashSet.insert(hash);
                p.textureSizes[hash] = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                ++rows;
            }
            std::fclose(f);
            if (rows)
                std::fprintf(stderr, "[textures] %zu textures in %zu game files known (files/index.csv): levels are preloaded\n",
                             rows, p.fileHashes.size());
        }

        // Window thread: queue the pictures of the texture files the game began reading.
        void processPreloads(Pack &p)
        {
            if (!p.preloadPending.exchange(false))
                return;
            std::deque<std::string> requests;
            {
                std::lock_guard<std::mutex> lock(p.mutex);
                requests.swap(p.preloadRequests);
            }
            if (!p.fileIndexRead)
                readFileIndex(p);
            // A level's loading picture (LEVELS/X/PICLOAD.TXD) is read seconds
            // before the level's own texture files: decode their pictures from then.
            for (size_t i = 0; i < requests.size(); ++i)
            {
                const std::string &file = requests[i];
                static const std::string kLoading = "/PICLOAD.TXD";
                if (file.rfind("LEVELS/", 0) == 0 && file.size() > kLoading.size() &&
                    file.compare(file.size() - kLoading.size(), kLoading.size(), kLoading) == 0)
                {
                    const std::string level = file.substr(0, file.size() - kLoading.size() + 1u);
                    requests.insert(requests.begin() + static_cast<std::ptrdiff_t>(i) + 1, {level + "SCENE1.TXD", level + "MODELS.TXD"});
                    i += 2;
                }
            }
            for (const std::string &file : requests)
            {
                const auto it = p.fileHashes.find(file);
                if (it == p.fileHashes.end())
                    continue;
                std::lock_guard<std::mutex> lock(p.mutex);
                if (file.rfind("LEVELS/", 0) == 0)
                {
                    const std::string level = file.substr(0, file.find('/', 7u) + 1u);
                    if (level != p.preloadLevel)
                    {
                        // Another level: pictures decoded for the last one and never drawn go.
                        for (auto h = p.preloaded.begin(); h != p.preloaded.end();)
                        {
                            const auto l = p.loaded.find(*h);
                            if (l != p.loaded.end() && l->second.state == Loaded::Ready && l->second.preload)
                            {
                                p.preloadBytes -= std::min<uint64_t>(p.preloadBytes, l->second.rgba.size() * 4u);
                                p.loaded.erase(l);
                                h = p.preloaded.erase(h);
                            }
                            else
                                ++h;
                        }
                        p.preloadLevel = level;
                        p.handedOver.clear();
                    }
                }
                if (!p.started)
                    startLoader(p);
                size_t queued = 0;
                uint64_t planned = p.preloadBytes;
                for (const auto &[hash, bytes] : it->second)
                {
                    const auto picture = p.index.find(hash);
                    if (picture == p.index.end() || p.loaded.count(hash) || p.handedOver.count(hash))
                        continue;
                    if (planned + bytes > kPreloadBudget)
                        break;
                    planned += bytes;
                    Loaded &slot = p.loaded[hash];
                    slot.state = Loaded::Loading;
                    slot.preload = true;
                    p.preloaded.insert(hash);
                    p.queue.emplace_back(hash, picture->second);
                    ++queued;
                }
                if (queued)
                {
                    p.wake.notify_all();
                    std::fprintf(stderr, "[textures] %s read: decoding %zu of its pictures ahead\n", file.c_str(), queued);
                }
            }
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
            p.preloaded.clear();
            p.preloadBytes = 0;
        }
        p.shown = on && !p.index.empty() ? 1 : 0;
    }

    uint64_t generation()
    {
        return pack().generation;
    }

    namespace
    {
        // addAlias: drawn hash -> the hash of the texture in the game's files.
        std::mutex g_aliasMutex;
        std::unordered_map<uint64_t, uint64_t> g_aliases;

        uint64_t fileHashOf(uint64_t hash)
        {
            std::lock_guard<std::mutex> lock(g_aliasMutex);
            const auto it = g_aliases.find(hash);
            return it == g_aliases.end() ? hash : it->second;
        }
    }

    void addAlias(uint64_t drawnHash, uint64_t fileHash)
    {
        std::lock_guard<std::mutex> lock(g_aliasMutex);
        g_aliases[drawnHash] = fileHash;
    }

    bool hasPicture(uint64_t hash)
    {
        return shown() && pack().index.count(fileHashOf(hash)) != 0u;
    }

    uint64_t fileHash(uint64_t drawnHash)
    {
        return fileHashOf(drawnHash);
    }

    int inGameFiles(uint64_t hash)
    {
        Pack &p = pack();
        if (!p.fileIndexRead)
            readFileIndex(p);
        if (p.fileHashSet.empty())
            return -1;
        return p.fileHashSet.count(fileHashOf(hash)) ? 1 : 0;
    }

    void noteDiscFile(std::string_view path)
    {
        static const bool s_preload = envFlag("PS2X_TEXTURE_PRELOAD", true); // 0: decode only when drawn
        if (!s_preload)
            return;
        std::string key = discKey(path);
        if (key.size() < 4u || key.compare(key.size() - 4u, 4u, ".TXD") != 0)
            return;
        Pack &p = pack();
        std::lock_guard<std::mutex> lock(p.mutex);
        if (!p.preloadRequests.empty() && p.preloadRequests.back() == key)
            return;
        if (p.preloadRequests.size() >= 32u)
            p.preloadRequests.pop_front();
        p.preloadRequests.push_back(std::move(key));
        p.preloadPending.store(true);
    }

    bool lookup(uint64_t hash, bool &ready, std::vector<uint32_t> &rgba, uint32_t &width, uint32_t &height,
                uint8_t &minAlpha)
    {
        ready = false;
        if (!shown())
            return false;
        hash = fileHashOf(hash);
        Pack &p = pack();
        processPreloads(p);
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
            p.queue.emplace_front(hash, file->second); // drawn now: before any preloads
            p.wake.notify_one();
            return true;
        }
        if (it->second.state == Loaded::Loading)
            return true;
        if (it->second.state == Loaded::Failed)
            return false;
        if (it->second.preload)
        {
            p.preloadBytes -= std::min<uint64_t>(p.preloadBytes, it->second.rgba.size() * 4u);
            p.preloaded.erase(hash);
        }
        rgba = std::move(it->second.rgba);
        width = it->second.width;
        height = it->second.height;
        minAlpha = it->second.minAlpha;
        p.loaded.erase(it); // asked again (after the GPU copy was dropped): loaded again
        p.handedOver.insert(hash);
        ready = true;
        return true;
    }

    bool takeReadyPicture(uint64_t &hash, std::vector<uint32_t> &rgba, uint32_t &width, uint32_t &height,
                          uint8_t &minAlpha, uint32_t &textureWidth, uint32_t &textureHeight)
    {
        if (!shown())
            return false;
        Pack &p = pack();
        processPreloads(p);
        std::lock_guard<std::mutex> lock(p.mutex);
        while (!p.readyPreloads.empty())
        {
            const uint64_t h = p.readyPreloads.front();
            p.readyPreloads.pop_front();
            const auto it = p.loaded.find(h);
            const auto size = p.textureSizes.find(h);
            if (it == p.loaded.end() || it->second.state != Loaded::Ready || !it->second.preload ||
                size == p.textureSizes.end())
                continue; // drawn and handed over already, or dropped with its level
            p.preloadBytes -= std::min<uint64_t>(p.preloadBytes, it->second.rgba.size() * 4u);
            p.preloaded.erase(h);
            hash = h;
            rgba = std::move(it->second.rgba);
            width = it->second.width;
            height = it->second.height;
            minAlpha = it->second.minAlpha;
            textureWidth = size->second.first;
            textureHeight = size->second.second;
            p.loaded.erase(it);
            p.handedOver.insert(h);
            return true;
        }
        return false;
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
        for (std::thread &t : p.threads)
            if (t.joinable())
                t.join();
    }
}

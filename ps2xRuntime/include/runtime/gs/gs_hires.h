#pragma once

#include "runtime/gs/gs_types.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

// Higher internal resolution (PS2X_HIRES=2..4). The software GS stays the
// reference: it draws at the PS2's own size into emulated VRAM, which the game
// can read back and reuse. Every draw is also recorded here, in order, on the
// GS worker, and redrawn on the GPU (gs_hires_gl.cpp, on the window's thread)
// into scaled copies of the frame buffers; the shown buffer is presented from
// its scaled copy. A frame buffer the game reads back as a texture is sampled
// from its scaled copy too, so post passes (glow, blur, the final copy into
// the shown buffer) keep the resolution.
namespace gs_hires
{
    // 0 = off, else the scale of the GPU copies (PS2X_HIRES).
    int scale();

    // A texture decoded from VRAM to RGBA8 (alpha as the GS stores it,
    // 0x80 = 1.0), shared by the draws that use the same content.
    struct Texture
    {
        uint64_t id = 0;
        uint64_t hash = 0;  // of the pixels and size (contentHash): names dumped and replacement pictures
        uint32_t width = 0;
        uint32_t height = 0;
        uint8_t minAlpha = 0; // lowest texel alpha (lets the GPU side skip alpha-test passes)
        std::vector<uint32_t> rgba;
    };

    struct Vertex
    {
        float x = 0.0f; // pixels in the frame buffer (XYOFFSET removed)
        float y = 0.0f;
        double z = 0.0; // GS depth units
        uint8_t r = 0, g = 0, b = 0, a = 0;
        float s = 0.0f, t = 0.0f, q = 1.0f; // STQ, or texel coordinates when fst
        uint8_t fog = 0xFF;
    };

    struct State
    {
        GSDrawState draw{};                      // the registers as the software GS used them
        std::shared_ptr<const Texture> texture;  // decoded texture (tme, not a frame buffer)
        int32_t sourceFbp = -1;                  // >= 0: the texture is this frame buffer
        uint32_t sourceWidth = 0;                // its width in pixels (TBW * 64)
    };

    struct Prim
    {
        uint32_t state = 0; // index into Stream::states
        uint8_t type = 0;   // GSPrimType
        uint8_t count = 0;  // vertices used (1..3)
        Vertex v[3];
    };

    // Image data the game writes into a frame buffer (movies, copies): the
    // scaled copy takes it over (upscaled).
    struct Upload
    {
        size_t beforePrim = 0; // applied before this primitive
        uint32_t fbp = 0, fbw = 0;
        uint32_t x = 0, y = 0, w = 0, h = 0;
        std::vector<uint32_t> rgba;
    };

    // The shown frame buffer changed (as the GS applies display registers,
    // in stream order): present this one from here on.
    struct Display
    {
        size_t beforePrim = 0;
        uint32_t fbp = 0;
        uint32_t x = 0, y = 0; // DBX, DBY
    };

    // What the GS drew since the last hand-over.
    struct Stream
    {
        std::vector<State> states;
        std::vector<Prim> prims;
        std::vector<Upload> uploads;
        std::vector<Display> displays;
    };

    // GS worker side: GSCpuBackend feeds it under its lock.
    class Recorder
    {
    public:
        // Frame buffers seen as draw targets (by FBP), with their width.
        bool isFrameBuffer(uint32_t fbp, uint32_t &width) const;
        void noteFrameBuffer(uint32_t fbp, uint32_t width);

        // VRAM pages written since a texture was decoded make it stale.
        void touchPages(const std::array<uint64_t, 8> &pages);
        uint64_t pagesVersion(const std::array<uint64_t, 8> &pages) const;

        // Decoded textures by key (place, format and content in GS memory);
        // entries unused for a while are dropped when there are too many.
        std::shared_ptr<const Texture> findTexture(uint64_t key);
        std::shared_ptr<const Texture> addTexture(uint64_t key, uint32_t width, uint32_t height, std::vector<uint32_t> rgba);

        // Appends the primitive, and its state unless equal to the last one,
        // in one step (the window thread may take the stream in between).
        void pushPrim(const State &state, Prim prim);
        void pushUpload(Upload upload);
        void pushDisplay(uint32_t fbp, uint32_t x, uint32_t y);
        // Display changes recorded so far (about one per game frame).
        uint64_t displayCount() const { return m_displays.load(std::memory_order_relaxed); }

        // Window side: everything recorded since the last call.
        std::unique_ptr<Stream> take();

        // GS worker side, before a display change: when the window has not yet
        // taken the previous frame (its display change is still in the stream
        // and this change starts a new frame), wait for it, as a PS2 waits for
        // its GS. Without this a redraw slower than the game fell further behind
        // with every pass (each pass replays all frames recorded meanwhile) until
        // the picture froze. Waits while the window is replaying or took a stream
        // in the last second (not while it is stopped, e.g. dragged), at most 2 s
        // at once. PS2X_HIRES_AHEAD=N frames (default 1, 0: never wait).
        void waitForWindow();
        // Window side: the replay of the stream taken last is done.
        void passDone();
        // Window side: the window loop has ended; never wait again.
        void windowClosed();
        // Time the GS worker has waited for the window (nanoseconds, cumulative).
        uint64_t windowWaitNs() const { return m_windowWaitNs.load(std::memory_order_relaxed); }

    private:
        mutable std::mutex m_mutex; // the stream only (taken by the window thread)
        std::unique_ptr<Stream> m_stream = std::make_unique<Stream>();
        std::condition_variable m_taken; // take() happened
        uint32_t m_frames = 0;           // frames (display changes at distinct primitives) in m_stream
        double m_lastTake = -1.0;        // host seconds
        bool m_windowBusy = false;       // between take() and passDone()
        bool m_windowClosed = false;
        std::atomic<uint64_t> m_windowWaitNs{0};
        bool m_haveLast = false;
        State m_last{};
        uint32_t m_lastIndex = 0;
        std::unordered_map<uint32_t, uint32_t> m_frameBuffers;
        std::array<uint32_t, 512> m_pageGen{};
        struct CachedTexture
        {
            std::shared_ptr<const Texture> texture;
            uint64_t lastUse = 0; // displayCount()
        };
        std::unordered_map<uint64_t, CachedTexture> m_textures;
        uint64_t m_nextTextureId = 1;
        std::atomic<uint64_t> m_displays{0};
    };

    // The content hash of decoded pixels. Fixed: texture packs are named by it.
    uint64_t contentHash(uint32_t width, uint32_t height, const uint32_t *rgba, size_t count);
    // The mip levels below a width x height RGBA8 picture: 2x2 averages (as
    // glGenerateMipmap makes them) down to 1x1, each level after the previous.
    void mipLevelsBelow(const uint32_t *level0, uint32_t width, uint32_t height, std::vector<uint32_t> &out);

    Recorder &recorder();

    // GPU-only drawing: while the scaled picture is shown, the software GS
    // skips drawing pixels into frame buffers (the GPU redraw makes the
    // picture). The window thread sets it each frame; the GS reads it.
    // It stops for good (tripped) when the game reads back pixels that only
    // the GPU drew. PS2X_GPU_ONLY=0 keeps the CPU drawing everything.
    bool gpuOnlyAllowed();
    // Smoother textures on 3D surfaces: mip levels and anisotropic filtering
    // (controls.txt "texture_filter", PS2X_TEXTURE_FILTER=0/1); T switches it.
    bool smoothTextures();
    void setSmoothTextures(bool on);
    void setGpuOnly(bool on);
    bool gpuOnly();
    void tripGpuOnly(const char *why);
    bool gpuOnlyTripped();
}

// Window side (gs_hires_gl.cpp): replays the recorded stream into the scaled
// frame buffers. Call on the thread that owns the GL context.
namespace gs_hires_gl
{
    // Replays everything recorded so far. Returns false if the GPU path is
    // unavailable (then present the PS2-sized picture).
    bool update();
    // Counts changes of the shown picture (a flip, or a draw into the shown
    // buffer): the window presents when it moved.
    uint64_t pictureGeneration();
    // The scaled copy of the shown frame buffer (as of the last replayed
    // display change): texture id, its size in PS2 pixels, the scale and the
    // display origin. False if there is none yet.
    bool shownTexture(uint32_t &glTexture, uint32_t &width, uint32_t &height, int &scale, uint32_t &originX, uint32_t &originY);
    // Widescreen: the shown frames are a 2D screen (a title card, loading screen,
    // menu: a layout of text or pictures and no 3D world for a few frames): show
    // them at 4:3 like movies (nothing in them is narrowed). 3D switches back at
    // once; TV static and black frames keep the mode. PS2X_FLAT_SCREEN_FRAMES=N
    // frames of layout (default 4, 0: never).
    bool flatScreen();
    // The scaled copy of the frame buffer at FBP (debugging).
    bool frameTexture(uint32_t fbp, uint32_t &glTexture, uint32_t &width, uint32_t &height, int &scale);
    void shutdown();

    // What the last update() did (the window loop logs slow passes with it).
    struct UpdateStats
    {
        double ms = 0.0;
        uint32_t prims = 0;
        uint32_t newTextures = 0;  // decoded textures uploaded to the GPU
        uint32_t mipmaps = 0;      // mip levels made
        uint32_t packPictures = 0; // texture pack pictures uploaded
        uint32_t frameUploads = 0; // pictures the game wrote into frame buffers, copied in
        uint32_t regionCopies = 0; // copies for draws that read their own target
        double copyMs = 0.0;       // CPU time of those copies
        uint32_t frames = 0;       // game frames replayed (display changes at new primitives)
        uint32_t draws = 0;        // draw runs (one state each)
        double wideMs = 0.0;       // widescreen grouping of 2D draws
        uint32_t widePieces = 0;
        uint64_t newTextureBytes = 0;
        uint64_t packBytes = 0;
        uint64_t frameUploadBytes = 0;
        // CPU time of the window thread's uploads and allocations in this pass.
        double newTextureMs = 0.0, mipmapMs = 0.0, packMs = 0.0;
        uint32_t newSurfaces = 0; // render targets created (colour + depth at the scale)
        double surfaceMs = 0.0;
        uint32_t droppedTextures = 0; // textures deleted from the GPU (not drawn with for a while)
        double dropMs = 0.0;
    };
    const UpdateStats &lastUpdate();

    // Texture pack coverage so far: the different textures drawn in the sharp
    // picture while the pack was shown, how many had a picture, and the first
    // ones without. The window loop logs it every 30 s while it grows
    // ("[textures] pack: ..."), so a test run shows what the pack misses.
    struct PackCoverage
    {
        size_t drawn = 0;       // textures from the game files (all, without files/index.csv)
        size_t withPicture = 0;
        size_t waited = 0;      // first drawn as the original: the picture was still decoding
        size_t others = 0;      // not in the game files: movie frames, effects the game draws
        size_t popped = 0;      // drawn as the original while their picture existed, then switched
        uint32_t longestWaitMs = 0; // the longest of those waits
        std::vector<uint64_t> without; // the first 32
    };
    PackCoverage packCoverage();
}

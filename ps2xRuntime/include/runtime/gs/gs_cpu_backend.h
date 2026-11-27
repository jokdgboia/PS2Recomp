#pragma once

#include <memory>

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_texture_page_cache.h"

#include <array>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "runtime/gs/gs_hires.h"

class GSCpuBackend final : public GSRasterBackend
{
public:
    GSCpuBackend();
    ~GSCpuBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

private:
    void ResetUnlocked();
    void LoadClutUnlocked(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    uint32_t ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;
    uint32_t ReadTextureVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y);
    void WriteVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);

    void DrawPrimitive(const GSPrimitiveBatch &batch);
    void DrawPrimitiveCore(const GSPrimitiveBatch &batch);

    // Deferred drawing. Consecutive primitives are kept in m_pending and drawn
    // together, band-parallel: every band of rows draws each pending primitive
    // in submission order, so every pixel sees the same sequence of writes as
    // serial drawing. A primitive is not deferred alongside others when one
    // could read VRAM pages another writes (texture vs. render target), or when
    // two different buffer layouts write the same pages. Everything else that
    // touches VRAM draws what is pending first. PS2X_GS_BATCH=0 turns it off;
    // PS2X_GS_BATCHCHECK=1 redraws every batch serially and compares VRAM.
    static constexpr uint32_t kVramPages = 512u; // 4 MB in 8 KB pages
    using PageMask = std::array<uint64_t, kVramPages / 64u>;
    struct WriteLayout
    {
        uint32_t baseBytes = 0;
        uint32_t widthPixels = 0;
        uint32_t psm = 0;
        PageMask pages{};
    };
    struct PendingPrimitive
    {
        GSPrimitiveBatch batch;
        int y0 = 0;
        int y1 = -1;
        int32_t clut = -1; // index into m_pendingCluts, or -1
        std::shared_ptr<const gs_hires::Texture> texture; // decoded texels to sample, or null (read VRAM)
    };
    bool TryDeferUnlocked(const GSPrimitiveBatch &batch, const std::shared_ptr<const gs_hires::Texture> &texture);
    // Draws the queued primitives. wait = false (the renderer's own batch
    // flushes) may leave them drawing on the band threads while this thread
    // goes on reading GIF data: at most one batch in flight, drawn before
    // the next one. Anything that reads or writes VRAM waits for it first
    // (WaitInFlightUnlocked, or ...ForPages when it touches only some pages).
    void FlushPendingUnlocked(bool wait = true);
    void WaitInFlightUnlocked();
    static void DrawBandJob(void *context, size_t index); // one band of a batch (dispatch_apply)
    void WaitInFlightForPagesUnlocked(const std::array<uint64_t, 8> &pages, bool writesOnly);
    struct InFlight
    {
        std::vector<PendingPrimitive> prims;
        std::vector<std::array<uint16_t, 512>> cluts;
        std::array<uint64_t, 8> readPages{};
        std::array<uint64_t, 8> writePages{};
        int firstBand = 0;
        size_t bands = 0;
        bool active = false;
        void *group = nullptr; // dispatch_group_t
    };
    InFlight m_inFlight;
    void DrawPendingSerialUnlocked();
    bool PendingTouchesUnlocked(uint32_t baseBytes, uint32_t widthPixels, uint32_t psm, int rowLo, int rowHi) const;
    std::vector<PendingPrimitive> m_pending;
    std::vector<std::array<uint16_t, 512>> m_pendingCluts;
    bool m_pendingClutCurrent = false;
    PageMask m_pendingReadPages{};
    PageMask m_pendingWritePages{};
    std::vector<WriteLayout> m_pendingLayouts;
    int m_pendingY0 = 0;
    int m_pendingY1 = -1;
    uint64_t m_pendingArea = 0;
    // Texture tracking (VRAM page versions, frame buffers, decoded textures),
    // shared by the software sampler and the higher-resolution recording.
    // Fills the texture fields of st; m_trackLastSoftwareOk says whether the
    // software sampler may read the decoded texels for this draw.
    void TrackTextureUnlocked(const GSDrawState &state, gs_hires::State &st);
    bool m_trackLastSoftwareOk = false;
    // GPU-only drawing (gs_hires::gpuOnly): pages whose pixels only the GPU
    // drew. The game reading them back (texture, CLUT, transfer source)
    // switches CPU drawing back on.
    std::array<uint64_t, 8> m_gpuOnlyWritten{};
    bool m_gpuOnlyWasOn = false;
    bool m_trackTexSuspect = false; // the current texture's extent reaches such pages: check per primitive
    void CheckGpuOnlyReadUnlocked(const std::array<uint64_t, 8> &pages, const char *what);
    void CheckGpuOnlyTexelsUnlocked(const GSPrimitiveBatch &batch);
    std::array<uint32_t, 512> m_gpuOnlyDbgWriter{}; // PS2X_GPUONLY_DEBUG: last GPU-only writer of each page
    // Higher-resolution recording (runtime/gs/gs_hires.h, PS2X_HIRES).
    void RecordHiresUnlocked(const GSPrimitiveBatch &batch, const gs_hires::State &st);
    void NoteHiresWriteUnlocked(uint32_t blockBase, uint32_t bufferWidth, uint8_t psm,
                                uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    void DecodeHiresTextureUnlocked(const GSDrawState &state, std::vector<uint32_t> &out);
    void RecordHiresClearUnlocked(const GSContext &context, uint32_t rgba, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
    uint64_t m_hiresClutGen = 0;  // m_clut changes
    uint64_t m_hiresWriteGen = 0; // VRAM writes the recorder has heard of
    bool m_hiresHaveLast = false;
    GSDrawState m_hiresLastDraw{};
    uint64_t m_hiresLastWriteGen = 0;
    uint64_t m_hiresLastClutGen = 0;
    std::shared_ptr<const gs_hires::Texture> m_hiresLastTexture;
    int32_t m_hiresLastSource = -1;
    uint32_t m_hiresLastSourceWidth = 0;
    // Texture fast path: registers -> (VRAM page versions, CLUT content) at
    // the last lookup and the texture found then.
    struct HiresTexFast
    {
        uint64_t version = 0;
        uint64_t clutHash = 0;
        std::shared_ptr<const gs_hires::Texture> texture;
    };
    std::unordered_map<uint64_t, HiresTexFast> m_hiresTexFast;
    uint64_t m_hiresClutHash = 0;
    uint64_t m_hiresClutHashGen = ~0ull;

    void DrawSprite(const GSPrimitiveBatch &batch);
    void DrawTriangle(const GSPrimitiveBatch &batch);
    void DrawLine(const GSPrimitiveBatch &batch);
    void WritePixel(const GSDrawState &state, int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog);
    uint32_t SampleTexture(const GSDrawState &state, float s, float t, float q, uint16_t u, uint16_t v);
    uint32_t LookupCLUT(const GSDrawState &state, uint8_t index, uint8_t cpsm, uint8_t csm, uint8_t csa, uint8_t sourcePsm);

    void PerformLocalToLocalTransfer();
    void PerformLocalToHostTransfer();
    PresentationFrame PresentFromLocalMemory(const GSPresentationRequest &request);
    bool CopyFrameToHostRgba(const GSFrameReg &frame,
                             uint32_t width,
                             uint32_t height,
                             std::vector<uint8_t> &outPixels,
                             bool preserveAlpha,
                             bool useLocalMemoryLayout,
                             bool frameBaseIsPages,
                             uint32_t sourceOriginX,
                             uint32_t sourceOriginY) const;

    using WriteVramFunc = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    using ReadVramFunc = uint32_t (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);

    static constexpr size_t kPsmHandlerCount = 1u << 6u;
    mutable std::mutex m_mutex;
    uint8_t *m_vram = nullptr;
    uint32_t m_vramSize = 0;
    std::array<ReadVramFunc, kPsmHandlerCount> m_readVramFuncs{};
    std::array<WriteVramFunc, kPsmHandlerCount> m_writeVramFuncs{};
    std::array<uint16_t, 512> m_clut{};
    std::array<uint32_t, 2> m_clutCbp{};
    GSMem::TexturePageCache m_texturePageCache;

    GSTransferCommand m_transfer{};
    GSTransferSnapshot m_transferState{};
    std::vector<uint8_t> m_localToHostBuffer;
    size_t m_localToHostReadPos = 0;
};

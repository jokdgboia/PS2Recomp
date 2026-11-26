#pragma once

#include "ps2x/iop/iop_host.h"
#include "ps2x/iop/iop_types.h"
#include "ps2x/iop/savestate.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ps2x::iop
{
    class IopSubsystem
    {
    public:
        explicit IopSubsystem(IopHost &host);
        ~IopSubsystem();

        IopSubsystem(const IopSubsystem &) = delete;
        IopSubsystem &operator=(const IopSubsystem &) = delete;
        IopSubsystem(IopSubsystem &&) noexcept;
        IopSubsystem &operator=(IopSubsystem &&) noexcept;

        void reset();

        [[nodiscard]] ModuleLoadResult loadModule(std::string_view path, const void *arguments = nullptr, uint32_t argumentSize = 0);
        [[nodiscard]] ModuleLoadResult loadModuleBuffer(uint32_t guestAddress, const void *arguments = nullptr, uint32_t argumentSize = 0);
        [[nodiscard]] bool stopModule(int32_t moduleId, int32_t *result = nullptr);
        void runEeCycles(uint64_t eeCycles) noexcept;
        // Run the IOP ahead of the EE clock, e.g. so a status poll right after an
        // RPC sees the server's reaction; later EE steps wait until the EE catches up.
        void runIopAhead(uint64_t iopCycles) noexcept;
        // IOP cycles the IOP clock is ahead of the EE clock / 8 (for diagnostics).
        [[nodiscard]] int64_t iopLeadCycles() const noexcept;
        // Interleaved 48 kHz stereo frames from the emulated sound processor.
        size_t takeAudioSamples(int16_t *out, size_t maxFrames);
        // Save states (savestate.h): refused while IOP code runs or an RPC is in flight.
        [[nodiscard]] bool canSaveState(std::string &why) const;
        void saveState(ps2x::savestate::Writer &w) const;
        void loadState(ps2x::savestate::Reader &r);
        // PCM streamed to the sound processor from IOP RAM (sceSdBlockTrans,
        // movie sound): start, position (sceSdBlockTransStatus) and stop.
        void startPcmInput(int core, uint32_t address, uint32_t size, uint32_t startOffset, bool loop);
        [[nodiscard]] uint32_t pcmInputStatus(int core);
        uint32_t stopPcmInput(int core);

        [[nodiscard]] RpcAbi selectRpcAbi(const RpcAbiRequest &request) const;
        [[nodiscard]] bool canBindRpc(uint32_t sid) const noexcept;
        [[nodiscard]] RpcResult handleRpc(const RpcRequest &request);
        void onSifTransfer(const SifTransfer &transfer);

        // Physical IOP RAM access shared by the emulator, SIF DMA, and HLE services. Addresses are IOP addresses.
        [[nodiscard]] uint32_t allocateMemory(uint32_t size, uint32_t alignment = 16u);
        [[nodiscard]] bool freeMemory(uint32_t address);
        [[nodiscard]] bool readMemory(uint32_t address, void *destination, size_t size) const;
        [[nodiscard]] bool writeMemory(uint32_t address, const void *source, size_t size);
        [[nodiscard]] bool zeroMemory(uint32_t address, size_t size);
        [[nodiscard]] bool isMemoryRange(uint32_t address, size_t size) const;

        [[nodiscard]] DebugSnapshot debugSnapshot() const;

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
}

#pragma once

#include "ps2x/iop/savestate.h"

#include "ps2x/iop/iop_host.h"
#include "ps2x/iop/iop_types.h"

#include <cstdint>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ps2x::iop::detail
{
    class IopEmulator
    {
    public:
        explicit IopEmulator(IopHost &host);
        ~IopEmulator();

        IopEmulator(const IopEmulator &) = delete;
        IopEmulator &operator=(const IopEmulator &) = delete;

        void reset();
        [[nodiscard]] ModuleLoadResult loadModule(std::string_view path, const void *arguments, uint32_t argumentSize);
        [[nodiscard]] ModuleLoadResult loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize);
        [[nodiscard]] bool stopModule(int32_t moduleId, int32_t *result);
        void runEeCycles(uint64_t eeCycles) noexcept;
        // Run the IOP ahead of the EE clock (an RPC burst); later EE steps wait for it.
        void runAhead(uint64_t iopCycles) noexcept;
        // IOP cycles the IOP is ahead of the EE clock (EE cycles / 8).
        [[nodiscard]] int64_t leadCycles() const noexcept;
        [[nodiscard]] RpcResult handleRpc(const RpcRequest &request);
        [[nodiscard]] bool hasRpcServer(uint32_t sid) const noexcept;
        void onSifTransfer(const SifTransfer &transfer);

        [[nodiscard]] uint32_t allocateMemory(uint32_t size, uint32_t alignment = 16u);
        [[nodiscard]] bool freeMemory(uint32_t address);
        [[nodiscard]] bool readMemory(uint32_t address, void *destination, size_t size) const;
        [[nodiscard]] bool writeMemory(uint32_t address, const void *source, size_t size);
        [[nodiscard]] bool zeroMemory(uint32_t address, size_t size);
        [[nodiscard]] bool isMemoryRange(uint32_t address, size_t size) const;

        [[nodiscard]] uint64_t cycles() const noexcept;
        [[nodiscard]] uint64_t instructions() const noexcept;
        [[nodiscard]] uint32_t loadedModuleCount() const noexcept;
        [[nodiscard]] uint32_t threadCount() const noexcept;
        // One line per IOP thread (state, pc, ra, wait object) for diagnostics.
        [[nodiscard]] std::string describeThreads() const;
        // Interleaved 48 kHz stereo frames mixed by the emulated SPU2.
        size_t takeAudioSamples(int16_t *out, size_t maxFrames);
        // Save states: refused while IOP code is running or an RPC is in flight.
        [[nodiscard]] bool canSaveState(std::string &why) const;
        void saveState(ps2x::savestate::Writer &w) const;
        void loadState(ps2x::savestate::Reader &r);
        // The SPU2's auto-DMA PCM input (sceSdBlockTrans; see IopSpu2).
        void startPcmInput(int core, uint32_t address, uint32_t size, uint32_t startOffset, bool loop);
        [[nodiscard]] uint32_t pcmInputStatus(int core);
        uint32_t stopPcmInput(int core);
        [[nodiscard]] uint32_t rpcServerCount() const noexcept;

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
}

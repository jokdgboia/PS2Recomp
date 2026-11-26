#pragma once

#include "ps2x/iop/savestate.h"
#include <string>

#include "ps2x/iop/iop_types.h"

#include "../core/iop_cpu.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ps2x::iop
{
    class IopHost;
}

namespace ps2x::iop::detail
{
    struct IopCpuState;
    struct IopThread;
    class IopKernel;
    class IopMemory;

    class IopGuestExecutor
    {
    public:
        virtual ~IopGuestExecutor() = default;

        [[nodiscard]] virtual uint32_t executeGuestFunction(uint32_t address,
                                                            uint32_t a0,
                                                            uint32_t a1,
                                                            uint32_t a2,
                                                            uint32_t a3,
                                                            uint32_t gp) = 0;
        [[nodiscard]] virtual uint32_t executeGuestFunctionWithBudget(uint32_t address,
                                                                      uint32_t a0,
                                                                      uint32_t a1,
                                                                      uint32_t a2,
                                                                      uint32_t a3,
                                                                      uint32_t gp,
                                                                      uint32_t instructionBudget)
        {
            return executeGuestFunction(address, a0, a1, a2, a3, gp);
        }
        // Runs the IOP thread scheduler until done() holds or maxCycles IOP
        // cycles pass. Returns done(). Unsupported executors return false.
        [[nodiscard]] virtual bool runSchedulerUntil(const std::function<bool()> &done, uint64_t maxCycles)
        {
            (void)done;
            (void)maxCycles;
            return false;
        }
        [[nodiscard]] virtual bool schedulerActive() const noexcept { return false; }
    };

    class IopRpcBridge
    {
    public:
        IopRpcBridge(IopHost &host, IopMemory &memory, IopKernel &kernel) noexcept;

        void reset();
        [[nodiscard]] bool dispatchSifManImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] bool dispatchSifCmdImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] RpcResult handleRpc(const RpcRequest &request, IopGuestExecutor &executor);
        void onSifTransfer(const SifTransfer &transfer);
        void removeServersInRange(uint32_t base, uint32_t size);
        // Called when a server thread returns from its RPC handler (pc reached
        // kRpcReturnSentinel): sends the reply and puts the thread back to
        // waiting in sceSifRpcLoop. Returns false if no request was pending.
        bool finishThreadHandler(IopCpuState &cpu);
        void setCurrentCycle(uint64_t cycle) noexcept { m_currentCycle = cycle; }

        // Save states: only with no call in flight and every server idle.
        [[nodiscard]] bool canSaveState(std::string &why) const;
        void saveState(ps2x::savestate::Writer &w) const;
        void loadState(ps2x::savestate::Reader &r);

        [[nodiscard]] bool hasServer(uint32_t sid) const noexcept;
        [[nodiscard]] size_t serverCount() const noexcept { return m_servers.size(); }

    private:
        struct RpcServer
        {
            uint32_t sid = 0;
            uint32_t serverData = 0;
            uint32_t function = 0;
            uint32_t gp = 0;
            uint32_t buffer = 0;
            uint32_t callback = 0;
            uint32_t callbackBuffer = 0;
            uint32_t queue = 0;
        };

        // A request for a server whose thread waits in sceSifRpcLoop. It runs
        // on that thread, as on the real IOP, so handlers may block on CD
        // reads, semaphores, vblank waits or calls back into the EE.
        struct ThreadRequest
        {
            RpcRequest request;
            uint32_t serverFunction = 0;
            uint32_t serverBuffer = 0;
            uint32_t serverGp = 0;
            bool async = false; // the EE was told the call is pending
        };
        struct ServerThread
        {
            IopCpuState saved; // state waiting in sceSifRpcLoop
            bool busy = false;
            ThreadRequest current;
            std::deque<ThreadRequest> queued;
        };
        // An IOP -> EE call in flight.
        struct EeCall
        {
            uint32_t receive = 0;
            uint32_t receiveSize = 0;
            int waiterThreadId = 0;
        };

        [[nodiscard]] bool replyToEe(const RpcRequest &request, uint32_t returnPointer, uint32_t serverBuffer);
        void startThreadRequest(IopThread &thread, ServerThread &state, ThreadRequest request);
        void completeEeCall(uint64_t token, const std::vector<uint8_t> &reply);

        IopHost &m_host;
        IopMemory &m_memory;
        IopKernel &m_kernel;
        std::unordered_map<uint32_t, RpcServer> m_servers;
        std::unordered_map<uint32_t, int> m_loopThreadByQueue;
        std::unordered_map<int, ServerThread> m_serverThreads;
        std::unordered_set<uint64_t> m_outstanding; // EE -> IOP calls not yet replied to
        std::unordered_map<uint32_t, uint32_t> m_eeClients; // IOP client data -> EE sid
        std::unordered_map<uint64_t, EeCall> m_eeCalls;
        uint64_t m_nextToken = 1ull << 62;
        uint64_t m_nextEeCall = 1;
        uint64_t m_currentCycle = 0;
        bool m_eeWaitSeen = false;
        uint32_t m_nextDmaId = 1u;
        bool m_sifInitialized = false;
    };
}

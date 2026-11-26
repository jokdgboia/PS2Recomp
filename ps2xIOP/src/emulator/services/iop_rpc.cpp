#include "iop_rpc.h"

#include "../core/iop_cpu.h"
#include "../core/iop_kernel.h"
#include "../core/iop_memory.h"
#include "../iop_emulator_const.h"
#include "ps2x/iop/iop_host.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

double ps2xHostSeconds(); // ps2xRuntime: seconds since start (log timestamps)

namespace ps2x::iop::detail
{
    IopRpcBridge::IopRpcBridge(IopHost &host, IopMemory &memory, IopKernel &kernel) noexcept
        : m_host(host), m_memory(memory), m_kernel(kernel)
    {
    }

    void IopRpcBridge::reset()
    {
        m_servers.clear();
        m_loopThreadByQueue.clear();
        m_serverThreads.clear();
        m_outstanding.clear();
        m_eeClients.clear();
        m_eeCalls.clear();
        m_eeWaitSeen = false;
        m_nextDmaId = 1u;
        m_sifInitialized = false;
    }

    bool IopRpcBridge::dispatchSifManImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        switch (ordinal)
        {
        case 4: // sceSifDma2Init
        case 5: // sceSifInit
            m_sifInitialized = true;
            setV0(0u);
            return true;
        case 7: // sceSifSetDma
        {
            constexpr uint32_t kDescriptorSize = 16u;
            constexpr uint32_t kMaxDescriptors = 32u;
            const uint32_t descriptorAddress = cpu.gpr[4];
            const uint32_t descriptorCount = cpu.gpr[5];
            if (descriptorAddress == 0u || descriptorCount == 0u || descriptorCount > kMaxDescriptors)
            {
                setV0(0u);
                return true;
            }

            struct PendingTransfer
            {
                uint32_t source = 0u;
                uint32_t destination = 0u;
                uint32_t size = 0u;
            };

            std::array<uint32_t, kMaxDescriptors * 4u> descriptorWords{};
            const size_t descriptorBytes = static_cast<size_t>(descriptorCount) * kDescriptorSize;
            if (!m_memory.readRam(descriptorAddress, descriptorWords.data(), descriptorBytes))
            {
                setV0(0u);
                return true;
            }

            std::array<PendingTransfer, kMaxDescriptors> pending{};
            uint32_t pendingCount = 0u;
            uint32_t largestTransfer = 0u;
            for (uint32_t i = 0u; i < descriptorCount; ++i)
            {
                const uint32_t source = descriptorWords[i * 4u + 0u];
                const uint32_t destination = descriptorWords[i * 4u + 1u];
                const int32_t signedSize = static_cast<int32_t>(descriptorWords[i * 4u + 2u]);
                if (signedSize <= 0)
                    continue;

                const uint32_t size = static_cast<uint32_t>(signedSize);
                if (!m_memory.ownsRamRange(source, size))
                {
                    setV0(0u);
                    return true;
                }
                pending[pendingCount++] = {source, destination, size};
                largestTransfer = std::max(largestTransfer, size);
            }

            // IOP-side sceSifSetDma sends IOP RAM to the EE. Validate all EE
            // destinations before committing any write so a bad chain cannot
            // partially update guest memory, but maybe we could skip this check if we trust the EE-side SIF driver to validate the chain ?!
            // TODO check later
            std::vector<uint8_t> scratch(largestTransfer);
            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                if (!m_host.readGuest(transfer.destination, scratch.data(), transfer.size))
                {
                    setV0(0u);
                    return true;
                }
            }

            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                if (!m_memory.readRam(transfer.source, scratch.data(), transfer.size) || !m_host.writeGuest(transfer.destination, scratch.data(), transfer.size))
                {
                    setV0(0u);
                    return true;
                }
                // PS2X_SIF_WATCH=f80000-1000000: log IOP-to-EE transfers into that EE range.
                static const std::pair<uint32_t, uint32_t> s_watch = []()
                {
                    std::pair<uint32_t, uint32_t> range{0u, 0u};
                    if (const char *text = std::getenv("PS2X_SIF_WATCH"))
                        std::sscanf(text, "%x-%x", &range.first, &range.second);
                    return range;
                }();
                const uint32_t ee = transfer.destination & 0x1FFFFFFFu;
                if (s_watch.second > s_watch.first && ee < s_watch.second && ee + transfer.size > s_watch.first)
                {
                    uint32_t sum = 2166136261u;
                    for (uint32_t b = 0; b < transfer.size; ++b)
                        sum = (sum ^ scratch[b]) * 16777619u;
                    std::fprintf(stderr, "[sif:iop->ee] t=%.3f dst=0x%x size=0x%x src=0x%x sum=%08x\n", ps2xHostSeconds(), ee,
                                 transfer.size, transfer.source, sum);
                }
            }

            const uint32_t dmaId = m_nextDmaId++;
            if (m_nextDmaId == 0u || m_nextDmaId > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            {
                m_nextDmaId = 1u;
            }
            setV0(dmaId);
            return true;
        }
        case 8: // sceSifDmaStat
            setV0(0xFFFFFFFFu);
            return true;
        case 29: // sceSifCheckInit
            setV0(m_sifInitialized ? 1u : 0u);
            return true;
        default:
            setV0(0u);
            return true;
        }
    }

    bool IopRpcBridge::dispatchSifCmdImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        switch (ordinal)
        {
        case 4: // InitCmd
        case 5:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 14: // InitRpc
            setV0(0);
            return true;
        case 15: // sceSifBindRpc: the IOP as a client of an EE server
        {
            const uint32_t client = cpu.gpr[4];
            const uint32_t sid = cpu.gpr[5];
            IopHost::EeRpcServerInfo info;
            if (client != 0u && m_host.findEeRpcServer(sid, info))
            {
                // SifRpcClientData_t: buf +0x14, cbuf +0x18, server +0x24.
                m_memory.write32(client + 0x14u, info.buffer);
                m_memory.write32(client + 0x18u, info.callbackBuffer);
                m_memory.write32(client + 0x24u, info.serverData != 0u ? info.serverData : 1u);
                m_eeClients[client] = sid;
            }
            else
            {
                // Not registered on the EE yet. A real bind is a SIF round
                // trip that blocks the caller, so wait ~1 ms: bind-retry
                // loops then let other threads, and the EE, make progress.
                m_eeWaitSeen = true;
                m_kernel.delayCurrentUntil(m_currentCycle + kIopClockHz / 1000u, cpu);
            }
            setV0(0);
            return true;
        }
        case 16: // sceSifCallRpc: IOP -> EE call
        {
            const uint32_t client = cpu.gpr[4];
            const auto bound = m_eeClients.find(client);
            if (bound == m_eeClients.end())
            {
                setV0(0);
                return true;
            }
            const uint32_t function = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            const uint32_t send = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            const uint32_t sendSize = m_memory.read32(stackPointer + 16u);
            const uint32_t receive = m_memory.read32(stackPointer + 20u);
            const uint32_t receiveSize = m_memory.read32(stackPointer + 24u);
            const uint32_t endFunction = m_memory.read32(stackPointer + 28u);

            std::vector<uint8_t> payload;
            const uint32_t physicalSend = IopMemory::physicalAddress(send);
            if (sendSize != 0u && physicalSend < IopMemory::RamSize && sendSize <= IopMemory::RamSize - physicalSend)
                payload.assign(m_memory.ram().begin() + physicalSend, m_memory.ram().begin() + physicalSend + sendSize);

            IopThread *self = m_kernel.currentThread();
            const bool nowait = (mode & 1u) != 0u;
            const uint64_t token = m_nextEeCall++;
            EeCall call;
            call.receive = receive;
            call.receiveSize = receiveSize;
            call.waiterThreadId = (!nowait && self != nullptr) ? self->id : 0;
            m_eeCalls[token] = call;
            const bool queued = m_host.callEeRpc(bound->second, function, std::move(payload), receiveSize,
                                                 [this, token](const std::vector<uint8_t> &reply)
                                                 { completeEeCall(token, reply); });
            if (!queued)
            {
                m_eeCalls.erase(token);
                setV0(0);
                return true;
            }
            if (endFunction != 0u)
            {
                static bool s_warned = false;
                if (!s_warned)
                {
                    s_warned = true;
                    m_host.log(LogLevel::Warning, "[IOP] sceSifCallRpc to the EE with an end function: end functions are not run yet");
                }
            }
            if (call.waiterThreadId != 0)
            {
                // Blocks until the EE handler has run (completeEeCall).
                m_eeWaitSeen = true;
                m_kernel.sleepCurrent(cpu);
            }
            setV0(0);
            return true;
        }
        case 12: // sceSifSendCmd
        case 13: // isceSifSendCmd
        {
            constexpr uint32_t kHeaderSize = 16u;
            constexpr uint32_t kMaxPacketSize = 112u;
            const uint32_t commandId = cpu.gpr[4];
            const uint32_t packetAddress = cpu.gpr[5];
            const uint32_t packetSize = cpu.gpr[6];
            const uint32_t extraSource = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            const uint32_t extraDestination = m_memory.read32(stackPointer + 16u);
            const int32_t signedExtraSize = static_cast<int32_t>(m_memory.read32(stackPointer + 20u));

            if (packetAddress == 0u || packetSize < kHeaderSize || packetSize > kMaxPacketSize ||
                !m_memory.ownsRamRange(packetAddress, packetSize))
            {
                setV0(0u);
                return true;
            }

            std::array<uint8_t, kMaxPacketSize> packet{};
            if (!m_memory.readRam(packetAddress, packet.data(), packetSize))
            {
                setV0(0u);
                return true;
            }

            uint32_t extraSize = 0u;
            if (signedExtraSize > 0)
            {
                extraSize = static_cast<uint32_t>(signedExtraSize);
                if (extraSource == 0u || extraDestination == 0u ||
                    !m_memory.ownsRamRange(extraSource, extraSize) ||
                    !m_host.writeGuest(extraDestination, m_memory.ram().data() + IopMemory::physicalAddress(extraSource), extraSize))
                {
                    setV0(0u);
                    return true;
                }
            }

            const uint32_t sizeWord = packetSize | (extraSize << 8u);
            std::memcpy(packet.data() + 0u, &sizeWord, sizeof(sizeWord));
            std::memcpy(packet.data() + 4u, &extraDestination, sizeof(extraDestination));
            std::memcpy(packet.data() + 8u, &commandId, sizeof(commandId));

            if (!m_host.sendSifCommand(commandId, packet.data(), packetSize))
            {
                // A command without an EE handler is still a completed DMA on  real hardware. Only malformed packets fail above.
            }

            const uint32_t dmaId = m_nextDmaId++;
            if (m_nextDmaId == 0u || m_nextDmaId > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
                m_nextDmaId = 1u;
            setV0(dmaId);
            return true;
        }
        case 17: // sceSifRegisterRpc
        {
            RpcServer server;
            server.serverData = cpu.gpr[4];
            server.sid = cpu.gpr[5];
            server.function = cpu.gpr[6];
            server.gp = cpu.gpr[28];
            server.buffer = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            server.callback = m_memory.read32(stackPointer + 16u);
            server.callbackBuffer = m_memory.read32(stackPointer + 20u);
            server.queue = m_memory.read32(stackPointer + 24u);
            m_servers[server.sid] = server;
            if (server.serverData != 0u)
            {
                m_memory.write32(server.serverData + 0x20u, server.sid);
                m_memory.write32(server.serverData + 0x28u, server.function);
                m_memory.write32(server.serverData + 0x2Cu, server.buffer);
            }
            setV0(server.serverData);
            return true;
        }
        case 18:
            setV0(0);
            return true;
        case 19: // SetRpcQueue
            setV0(cpu.gpr[4]);
            return true;
        case 20:
        case 21:
            setV0(0);
            return true;
        case 22: // RpcLoop
            // Remember which thread serves this queue: requests then run on
            // that thread (see handleRpc), so handlers may block.
            if (const IopThread *thread = m_kernel.currentThread())
                m_loopThreadByQueue[cpu.gpr[4]] = thread->id;
            m_kernel.sleepCurrent(cpu);
            setV0(0);
            return true;
        case 23:
            setV0(0);
            return true;
        case 24: // RemoveRpc
        {
            const uint32_t serverData = cpu.gpr[4];
            for (auto server = m_servers.begin(); server != m_servers.end(); ++server)
            {
                if (server->second.serverData == serverData)
                {
                    m_servers.erase(server);
                    break;
                }
            }
            setV0(0);
            return true;
        }
        case 25:
        case 26:
        case 27:
        case 28:
        case 29:
            setV0(0);
            return true;
        default:
            return false;
        }
    }

    bool IopRpcBridge::replyToEe(const RpcRequest &request, uint32_t returnPointer, uint32_t serverBuffer)
    {
        if (returnPointer == 0u)
            returnPointer = serverBuffer;
        if (request.receive.address == 0u || request.receive.size == 0u || returnPointer == 0u)
            return false;
        const uint32_t physical = IopMemory::physicalAddress(returnPointer);
        if (physical >= IopMemory::RamSize)
            return false;
        const uint32_t copySize = std::min<uint32_t>(request.receive.size, IopMemory::RamSize - physical);
        (void)m_host.writeGuest(request.receive.address, m_memory.ram().data() + physical, copySize);
        if (copySize < request.receive.size)
            (void)m_host.zeroGuest(request.receive.address + copySize, request.receive.size - copySize);
        return true;
    }

    void IopRpcBridge::startThreadRequest(IopThread &thread, ServerThread &state, ThreadRequest request)
    {
        // The send data reaches the server buffer when the server takes the
        // request (queued requests share that buffer).
        if (request.request.send.size != 0u && request.serverBuffer != 0u)
        {
            const uint32_t physical = IopMemory::physicalAddress(request.serverBuffer);
            if (physical < IopMemory::RamSize)
            {
                const uint32_t copySize = std::min<uint32_t>(request.request.send.size, IopMemory::RamSize - physical);
                std::vector<uint8_t> payload(copySize);
                if (copySize != 0u && m_host.readGuest(request.request.send.address, payload.data(), payload.size()))
                    (void)m_memory.writeRam(request.serverBuffer, payload.data(), payload.size());
            }
        }
        if (!state.busy)
            state.saved = thread.cpu;
        state.busy = true;
        state.current = std::move(request);

        IopCpuState &cpu = thread.cpu;
        cpu = state.saved;
        cpu.pc = state.current.serverFunction;
        cpu.branchPending = false;
        cpu.pendingLoad = false;
        cpu.stopped = false;
        cpu.yielded = false;
        cpu.gpr[4] = state.current.request.function;
        cpu.gpr[5] = state.current.serverBuffer;
        cpu.gpr[6] = state.current.request.send.size;
        cpu.gpr[7] = 0u;
        cpu.gpr[28] = state.current.serverGp;
        cpu.gpr[29] = (state.saved.gpr[29] - 64u) & ~15u;
        cpu.gpr[31] = kRpcReturnSentinel;
        thread.state = IopThreadState::Ready;
    }

    bool IopRpcBridge::finishThreadHandler(IopCpuState &cpu)
    {
        IopThread *thread = m_kernel.currentThread();
        if (thread == nullptr)
            return false;
        const auto it = m_serverThreads.find(thread->id);
        if (it == m_serverThreads.end() || !it->second.busy)
            return false;
        ServerThread &state = it->second;
        (void)replyToEe(state.current.request, cpu.gpr[2], state.current.serverBuffer);
        const uint64_t token = state.current.request.callToken;
        const bool async = state.current.async;
        m_outstanding.erase(token);
        state.busy = false;

        // Back to waiting in sceSifRpcLoop.
        cpu = state.saved;
        cpu.stopped = false;
        cpu.yielded = true;
        thread->state = IopThreadState::Sleep;
        if (async)
            m_host.rpcCompleted(token);

        if (!state.queued.empty())
        {
            ThreadRequest next = std::move(state.queued.front());
            state.queued.pop_front();
            startThreadRequest(*thread, state, std::move(next));
            cpu.yielded = true;
        }
        return true;
    }

    void IopRpcBridge::completeEeCall(uint64_t token, const std::vector<uint8_t> &reply)
    {
        const auto it = m_eeCalls.find(token);
        if (it == m_eeCalls.end())
            return;
        const EeCall call = it->second;
        m_eeCalls.erase(it);
        if (call.receive != 0u && call.receiveSize != 0u && !reply.empty())
            (void)m_memory.writeRam(call.receive, reply.data(), std::min<size_t>(reply.size(), call.receiveSize));
        if (call.waiterThreadId != 0)
        {
            IopThread *waiter = m_kernel.thread(call.waiterThreadId);
            if (waiter != nullptr && waiter->state == IopThreadState::Sleep)
                waiter->state = IopThreadState::Ready;
        }
    }

    RpcResult IopRpcBridge::handleRpc(const RpcRequest &request, IopGuestExecutor &executor)
    {
        RpcResult result{};
        const auto serverIt = m_servers.find(request.sid);
        if (serverIt == m_servers.end() || serverIt->second.function == 0u)
            return result;

        RpcServer &server = serverIt->second;

        // Preferred path: run the handler on the server's own thread, as the
        // real IOP does. The IOP scheduler runs for a short while so quick
        // handlers still answer synchronously; a handler that waits longer
        // (or waits on the EE) becomes pending and the EE caller blocks until
        // rpcCompleted().
        IopThread *serverThread = nullptr;
        if (const auto loop = m_loopThreadByQueue.find(server.queue); loop != m_loopThreadByQueue.end())
            serverThread = m_kernel.thread(loop->second);
        if (serverThread != nullptr && !executor.schedulerActive())
        {
            ServerThread &state = m_serverThreads[serverThread->id];
            if (state.busy || serverThread->state == IopThreadState::Sleep)
            {
                ThreadRequest pending;
                pending.request = request;
                if (pending.request.callToken == 0u)
                    pending.request.callToken = m_nextToken++;
                pending.serverFunction = server.function;
                pending.serverBuffer = server.buffer;
                pending.serverGp = server.gp;
                const uint64_t token = pending.request.callToken;
                m_outstanding.insert(token);

                bool done = false;
                if (state.busy)
                {
                    pending.async = true;
                    state.queued.push_back(std::move(pending));
                }
                else
                {
                    startThreadRequest(*serverThread, state, std::move(pending));
                    m_eeWaitSeen = false;
                    constexpr uint64_t kSyncCycles = kIopClockHz / 100u; // 10 ms of IOP time
                    (void)executor.runSchedulerUntil([this, token]()
                                                     { return m_outstanding.count(token) == 0u || m_eeWaitSeen; },
                                                     kSyncCycles);
                    done = m_outstanding.count(token) == 0u;
                    if (!done && state.busy && state.current.request.callToken == token)
                        state.current.async = true;
                }
                if (!done)
                    m_host.rpcPending(token);

                result.handled = true;
                result.resultAddress = request.receive.address;
                result.serverDispatchPolicy = ServerDispatchPolicy::Suppress;
                result.signalNowaitCompletion = done;
                result.signalCompletion = done;
                return result;
            }
        }

        if (request.send.size != 0u && server.buffer != 0u)
        {
            const uint32_t copySize = std::min<uint32_t>(request.send.size, IopMemory::RamSize - std::min(server.buffer, IopMemory::RamSize));
            if (copySize != 0u)
            {
                std::vector<uint8_t> payload(copySize);
                if (m_host.readGuest(request.send.address, payload.data(), payload.size()))
                    (void)m_memory.writeRam(server.buffer, payload.data(), payload.size());
            }
        }

        uint32_t returnPointer = executor.executeGuestFunction(server.function,
                                                               request.function,
                                                               server.buffer,
                                                               request.send.size,
                                                               0u,
                                                               server.gp);
        (void)replyToEe(request, returnPointer, server.buffer);

        result.handled = true;
        result.resultAddress = request.receive.address;
        result.serverDispatchPolicy = ServerDispatchPolicy::Suppress;
        result.signalNowaitCompletion = true;
        result.signalCompletion = true;
        return result;
    }

    void IopRpcBridge::onSifTransfer(const SifTransfer &transfer)
    {
        // The EE SIF transport owns the actual directional memory movement.
        // Services still receive both phases through IopSubsystem, but mirroring
        // IOP bytes through an equal-numbered EE address would alias two distinct
        // PS2 address spaces and can overwrite live game data.
        (void)transfer;
    }

    void IopRpcBridge::removeServersInRange(uint32_t base, uint32_t size)
    {
        for (auto server = m_servers.begin(); server != m_servers.end();)
        {
            const uint32_t function = IopMemory::physicalAddress(server->second.function);
            if (function >= base && function < base + size)
                server = m_servers.erase(server);
            else
                ++server;
        }
    }

    bool IopRpcBridge::hasServer(uint32_t sid) const noexcept
    {
        const auto server = m_servers.find(sid);
        return server != m_servers.end() && server->second.function != 0u;
    }
}

namespace ps2x::iop::detail
{
    bool IopRpcBridge::canSaveState(std::string &why) const
    {
        if (!m_outstanding.empty())
        {
            why = "a call from the EE to the I/O processor is in flight";
            return false;
        }
        if (!m_eeCalls.empty())
        {
            why = "a call from the I/O processor to the EE is in flight";
            return false;
        }
        for (const auto &[id, server] : m_serverThreads)
            if (server.busy || !server.queued.empty())
            {
                why = "an I/O processor server is busy";
                return false;
            }
        return true;
    }

    void IopRpcBridge::saveState(ps2x::savestate::Writer &w) const
    {
        w.begin("IRPC");
        w.u64(m_servers.size());
        for (const auto &[sid, server] : m_servers)
        {
            for (const uint32_t value : {server.sid, server.serverData, server.function, server.gp, server.buffer,
                                         server.callback, server.callbackBuffer, server.queue})
                w.u32(value);
        }
        w.u64(m_loopThreadByQueue.size());
        for (const auto &[queue, thread] : m_loopThreadByQueue)
        {
            w.u32(queue);
            w.i32(thread);
        }
        w.u64(m_serverThreads.size());
        for (const auto &[id, server] : m_serverThreads)
        {
            w.i32(id);
            w.pod(server.saved);
        }
        ps2x::savestate::writePodMap<uint32_t, uint32_t>(w, m_eeClients);
        w.u64(m_nextToken);
        w.u64(m_nextEeCall);
        w.u64(m_currentCycle);
        w.boolean(m_eeWaitSeen);
        w.u32(m_nextDmaId);
        w.boolean(m_sifInitialized);
        w.end();
    }

    void IopRpcBridge::loadState(ps2x::savestate::Reader &r)
    {
        r.begin("IRPC");
        m_servers.clear();
        const uint64_t serverCount = r.u64();
        for (uint64_t i = 0; i < serverCount; ++i)
        {
            RpcServer server{};
            for (uint32_t *value : {&server.sid, &server.serverData, &server.function, &server.gp, &server.buffer,
                                    &server.callback, &server.callbackBuffer, &server.queue})
                *value = r.u32();
            m_servers[server.sid] = server;
        }
        m_loopThreadByQueue.clear();
        const uint64_t loopCount = r.u64();
        for (uint64_t i = 0; i < loopCount; ++i)
        {
            const uint32_t queue = r.u32();
            m_loopThreadByQueue[queue] = r.i32();
        }
        m_serverThreads.clear();
        const uint64_t threadCount = r.u64();
        for (uint64_t i = 0; i < threadCount; ++i)
        {
            const int id = r.i32();
            ServerThread server{};
            r.pod(server.saved);
            m_serverThreads[id] = std::move(server);
        }
        ps2x::savestate::readPodMap<uint32_t, uint32_t>(r, m_eeClients);
        m_outstanding.clear();
        m_eeCalls.clear();
        m_nextToken = r.u64();
        m_nextEeCall = r.u64();
        m_currentCycle = r.u64();
        m_eeWaitSeen = r.boolean();
        m_nextDmaId = r.u32();
        m_sifInitialized = r.boolean();
        r.end();
    }

}

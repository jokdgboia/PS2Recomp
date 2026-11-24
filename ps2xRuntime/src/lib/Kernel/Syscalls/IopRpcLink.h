#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

class PS2Runtime;

// Glue between the EE RPC syscalls (RPC.cpp) and the IOP emulator's RPC
// bridge for calls that do not finish synchronously, in both directions.
namespace ps2_syscalls
{
    // EE -> IOP: the IOP handler for the current sceSifCallRpc is still
    // running (called while the call is being handled), and later done.
    void noteIopRpcPending(uint64_t callToken);
    void noteIopRpcCompleted(PS2Runtime *runtime, uint64_t callToken);
    // Called from EeScheduler::processPendingEvents: finishes calls whose
    // IOP handler completed (wakes blocked callers, runs end functions).
    void processIopRpcCompletions(PS2Runtime *runtime);
    // Completed calls waiting for processIopRpcCompletions.
    extern std::atomic<uint32_t> g_completedIopCallCount;

    // IOP -> EE: an IOP module binding to / calling an EE-registered server.
    bool findEeRpcServer(uint8_t *rdram, uint32_t sid, uint32_t &serverData, uint32_t &buffer, uint32_t &callbackBuffer);
    bool dispatchIopToEeRpc(uint8_t *rdram,
                            PS2Runtime *runtime,
                            uint32_t sid,
                            uint32_t function,
                            std::vector<uint8_t> sendData,
                            uint32_t receiveSize,
                            std::function<void(const std::vector<uint8_t> &)> done);
}

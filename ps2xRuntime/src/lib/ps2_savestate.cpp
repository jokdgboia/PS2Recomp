// Save states (see ps2x/iop/savestate.h): the EE side.
//
// Sections, in order: EMEM (main memory, scratchpad, I/O and GS/VIF/DMA
// registers, VU memories, GS memory, EE timers). More follow as the
// prototype grows: the scheduler and its threads, the vector units, the GS
// renderer's registers, the I/O processor and the sound chip, the kernel
// stand-ins and the host-side allocators.

#include "ps2x/iop/savestate.h"
#include "ps2x/iop/iop_subsystem.h"
#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_memory.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

double ps2xHostSeconds();                       // ps2_pad.cpp
ps2x::iop::IopSubsystem *ps2xIopSubsystem();     // ps2_runtime.cpp
bool ps2xMpegPlaying();                          // Kernel/Stubs/MPEG.cpp
extern void (*g_ps2GsSyncHook)();               // ps2_runtime.cpp: waits for the GS worker

namespace ps2x::savestate
{
    namespace
    {
        void writeGsRegisters(Writer &w, const GSRegisters &g)
        {
            for (const uint64_t value : {g.pmode, g.smode1, g.smode2, g.srfsh, g.synch1, g.synch2, g.syncv,
                                         g.dispfb1, g.display1, g.dispfb2, g.display2, g.extbuf, g.extdata,
                                         g.extwrite, g.bgcolor})
                w.u64(value);
            w.u64(g.csr.load(std::memory_order_relaxed));
            w.u64(g.vsyncTick.load(std::memory_order_relaxed));
            w.u64(g.imr);
            w.u64(g.busdir);
            w.u64(g.siglblid);
        }

        void readGsRegisters(Reader &r, GSRegisters &g)
        {
            for (uint64_t *value : {&g.pmode, &g.smode1, &g.smode2, &g.srfsh, &g.synch1, &g.synch2, &g.syncv,
                                    &g.dispfb1, &g.display1, &g.dispfb2, &g.display2, &g.extbuf, &g.extdata,
                                    &g.extwrite, &g.bgcolor})
                *value = r.u64();
            g.csr.store(r.u64(), std::memory_order_relaxed);
            g.vsyncTick.store(r.u64(), std::memory_order_relaxed);
            g.imr = r.u64();
            g.busdir = r.u64();
            g.siglblid = r.u64();
        }
    }

    // Main memory, scratchpad, I/O registers, GS privileged registers, VIF and
    // DMA registers, TLB, VU micro and data memories, GS local memory, PATH3
    // state, EE timers. Taken with the DMA worker idle and nothing pending.
    void saveMemory(Writer &w, PS2Memory &m)
    {
        w.begin("EMEM");
        w.bytes(m.m_rdram, PS2_RAM_SIZE);
        w.bytes(m.m_scratchpad, PS2_SCRATCHPAD_SIZE);
        writePodMap<uint32_t, uint32_t>(w, m.m_ioRegisters);
        writeGsRegisters(w, m.gs_regs);
        w.pod(m.vif0_regs);
        w.pod(m.vif1_regs);
        w.bytes(m.dma_regs, sizeof(m.dma_regs));
        w.u64(m.m_tlbEntries.size());
        for (const auto &entry : m.m_tlbEntries)
        {
            w.u32(entry.vpn);
            w.u32(entry.pfn);
            w.u32(entry.mask);
            w.boolean(entry.valid);
        }
        w.bytes(m.m_vu0Code, PS2_VU0_CODE_SIZE);
        w.bytes(m.m_vu0Data, PS2_VU0_DATA_SIZE);
        w.bytes(m.m_vu1Code, PS2_VU1_CODE_SIZE);
        w.bytes(m.m_vu1Data, PS2_VU1_DATA_SIZE);
        w.bytes(m.m_gsVRAM, PS2_GS_VRAM_SIZE);
        w.boolean(m.m_path3Masked);
        w.u32(m.m_vif1PendingPath2ImageQwc);
        w.boolean(m.m_vif1PendingPath2DirectHl);
        w.u64(m.m_path3MaskedFifo.size());
        for (const auto &packet : m.m_path3MaskedFifo)
            w.podVector(packet);
        for (const auto &timer : m.m_eeTimers)
        {
            w.u32(timer.count);
            w.u32(timer.mode);
            w.u32(timer.compare);
            w.u32(timer.hold);
            w.u64(timer.clockRemainder);
        }
        w.boolean(m.m_seenGifCopy);
        w.end();
    }

    void loadMemory(Reader &r, PS2Memory &m)
    {
        r.begin("EMEM");
        r.bytes(m.m_rdram, PS2_RAM_SIZE);
        r.bytes(m.m_scratchpad, PS2_SCRATCHPAD_SIZE);
        readPodMap<uint32_t, uint32_t>(r, m.m_ioRegisters);
        readGsRegisters(r, m.gs_regs);
        r.pod(m.vif0_regs);
        r.pod(m.vif1_regs);
        r.bytes(m.dma_regs, sizeof(m.dma_regs));
        m.m_tlbEntries.resize(static_cast<size_t>(r.u64()));
        for (auto &entry : m.m_tlbEntries)
        {
            entry.vpn = r.u32();
            entry.pfn = r.u32();
            entry.mask = r.u32();
            entry.valid = r.boolean();
        }
        r.bytes(m.m_vu0Code, PS2_VU0_CODE_SIZE);
        r.bytes(m.m_vu0Data, PS2_VU0_DATA_SIZE);
        r.bytes(m.m_vu1Code, PS2_VU1_CODE_SIZE);
        r.bytes(m.m_vu1Data, PS2_VU1_DATA_SIZE);
        r.bytes(m.m_gsVRAM, PS2_GS_VRAM_SIZE);
        m.m_path3Masked = r.boolean();
        m.m_vif1PendingPath2ImageQwc = r.u32();
        m.m_vif1PendingPath2DirectHl = r.boolean();
        m.m_path3MaskedFifo.resize(static_cast<size_t>(r.u64()));
        for (auto &packet : m.m_path3MaskedFifo)
            r.podVector(packet);
        for (auto &timer : m.m_eeTimers)
        {
            timer.count = r.u32();
            timer.mode = r.u32();
            timer.compare = r.u32();
            timer.hold = r.u32();
            timer.clockRemainder = r.u64();
        }
        m.m_seenGifCopy = r.boolean();
        r.end();
        // New micro code: translated VU blocks are looked up again.
        m.markVU0CodeModified();
        m.markVU1CodeModified();
    }
}

// ---------------------------------------------------------------------------
// Taking and loading a state (F5 / F9 in the window; PS2X_SAVESTATE_AT for
// tests). The window thread only sets a request; the game thread serves it
// between dispatches, at a moment when everything can be written down: no
// interrupt handler or callback pending, no thread waiting on the I/O
// processor, a disc read or a movie, the DMA worker idle, the GS synced, the
// I/O processor between instructions with no RPC in flight. If the moment is
// not quiet it tries again for up to two seconds.
// ---------------------------------------------------------------------------
std::atomic<int> g_saveStateRequest{0}; // 1 save, 2 load
std::atomic<uint32_t> g_saveStateLoads{0};

namespace
{
    std::mutex g_noticeMutex;
    std::string g_notice;
    double g_noticeUntil = 0.0;
    double g_requestSince = 0.0;

    void notice(const std::string &text)
    {
        std::cerr << "[savestate] " << text << std::endl;
        std::lock_guard<std::mutex> lock(g_noticeMutex);
        g_notice = text;
        g_noticeUntil = ps2xHostSeconds() + 3.0;
    }

    std::filesystem::path statePath()
    {
        const char *dir = std::getenv("PS2X_SAVESTATE_DIR");
        std::filesystem::path base = dir && dir[0] ? std::filesystem::path(dir) : std::filesystem::path("../savestates");
        return base / "quick.ps2state";
    }

    constexpr uint32_t kStateVersion = 1u;

    bool quietMoment(PS2Runtime &runtime, std::string &why)
    {
        if (ps2xMpegPlaying())
        {
            why = "a movie is playing";
            return false;
        }
        if (!runtime.eeScheduler().canSaveState(why))
            return false;
        PS2Memory &memory = runtime.memory();
        memory.waitDmaWorkerIdle();
        memory.applyDmaWorkerCompletions();
        {
            std::lock_guard<std::mutex> lock(memory.m_completedDmacMutex);
            if (!memory.m_completedDmacCauses.empty())
            {
                why = "a DMA transfer is finishing";
                return false;
            }
        }
        if (!memory.m_pendingGifTransfers.empty() || !memory.m_pendingVif0Transfers.empty() ||
            !memory.m_pendingVif1Transfers.empty())
        {
            why = "a DMA transfer is starting";
            return false;
        }
        ps2x::iop::IopSubsystem *iop = ps2xIopSubsystem();
        if (!iop)
        {
            why = "no I/O processor";
            return false;
        }
        if (!iop->canSaveState(why))
            return false;
        if (g_ps2GsSyncHook)
            g_ps2GsSyncHook();
        return true;
    }

    std::vector<uint8_t> takeState(PS2Runtime &runtime)
    {
        ps2x::savestate::Writer w;
        w.begin("PS2X");
        w.u32(kStateVersion);
        w.u32(PS2_RAM_SIZE);
        w.end();
        ps2x::savestate::saveMemory(w, runtime.memory());
        w.begin("ECPU");
        w.pod(runtime.cpu());
        w.end();
        w.begin("VUNT");
        w.pod(runtime.vu0().state());
        w.pod(runtime.vu1().state());
        w.end();
        runtime.gs().saveState(w);
        runtime.eeScheduler().saveState(w);
        ps2xIopSubsystem()->saveState(w);
        return w.take();
    }

    void putState(PS2Runtime &runtime, const std::vector<uint8_t> &bytes)
    {
        ps2x::savestate::Reader r(bytes.data(), bytes.size());
        r.begin("PS2X");
        if (r.u32() != kStateVersion)
            throw ps2x::savestate::Error("savestate: made by another version");
        if (r.u32() != PS2_RAM_SIZE)
            throw ps2x::savestate::Error("savestate: different memory size");
        r.end();
        ps2x::savestate::loadMemory(r, runtime.memory());
        r.begin("ECPU");
        r.pod(runtime.cpu());
        r.end();
        r.begin("VUNT");
        r.pod(runtime.vu0().state());
        r.pod(runtime.vu1().state());
        r.end();
        runtime.gs().loadState(r);
        runtime.eeScheduler().loadState(r);
        ps2xIopSubsystem()->loadState(r);
        if (!r.atEnd())
            throw ps2x::savestate::Error("savestate: unread data at the end");
    }
}

// The window's notice line, if one is showing.
bool ps2xSaveStateNotice(std::string &text)
{
    std::lock_guard<std::mutex> lock(g_noticeMutex);
    if (g_notice.empty() || ps2xHostSeconds() > g_noticeUntil)
        return false;
    text = g_notice;
    return true;
}

// Game thread, between dispatches (EeScheduler::run).
void ps2xServiceSaveStateRequest(PS2Runtime &runtime)
{
    const int request = g_saveStateRequest.load(std::memory_order_acquire);
    if (request == 0)
        return;
    const double now = ps2xHostSeconds();
    if (g_requestSince == 0.0)
        g_requestSince = now;
    std::string why;
    if (!quietMoment(runtime, why))
    {
        if (now - g_requestSince > 2.0)
        {
            notice(std::string(request == 1 ? "Could not save: " : "Could not load: ") + why);
            g_saveStateRequest.store(0, std::memory_order_release);
            g_requestSince = 0.0;
        }
        return;
    }
    g_saveStateRequest.store(0, std::memory_order_release);
    g_requestSince = 0.0;
    const std::filesystem::path path = statePath();
    if (request == 1)
    {
        try
        {
            const auto start = std::chrono::steady_clock::now();
            const std::vector<uint8_t> bytes = takeState(runtime);
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!out)
                throw ps2x::savestate::Error("savestate: cannot write " + path.string());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            char text[160];
            std::snprintf(text, sizeof(text), "State saved (%.0f MB, %.0f ms). F9 loads it.", bytes.size() / 1048576.0, ms);
            notice(text);
        }
        catch (const std::exception &error)
        {
            notice(std::string("Could not save: ") + error.what());
        }
        return;
    }
    // Load: keep the current state, to put it back if the file is bad.
    std::vector<uint8_t> bytes;
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
        {
            notice("No saved state yet (F5 saves one)");
            return;
        }
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    std::vector<uint8_t> backup;
    try
    {
        backup = takeState(runtime);
        putState(runtime, bytes);
        g_saveStateLoads.fetch_add(1u, std::memory_order_acq_rel);
        notice("State loaded");
    }
    catch (const std::exception &error)
    {
        try
        {
            if (!backup.empty())
                putState(runtime, backup);
        }
        catch (const std::exception &)
        {
        }
        notice(std::string("Could not load: ") + error.what());
    }
}

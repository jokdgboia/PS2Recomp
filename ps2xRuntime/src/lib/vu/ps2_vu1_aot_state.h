#ifndef PS2_VU1_AOT_STATE_H
#define PS2_VU1_AOT_STATE_H

// Private state of VU1Interpreter for translated blocks (ps2_vu1_aot.cpp).

#include "runtime/ps2_vu1.h"
#include "runtime/ps2_vu1_aot.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// ps2_vu1_aot.cpp
bool vu1AotHaveBlocks();
void vu1AotCaptureImage(const uint8_t *code, uint32_t size, uint64_t generation);
void vu1AotCaptureEntry(uint32_t pc, char kind);

struct VU1Interpreter::AotState
{
    // Per-pc lookup result, valid while the micro memory generation matches.
    struct Entry
    {
        uint64_t generation = UINT64_MAX;
        Vu1AotFn fn = nullptr;
        uint32_t pairs = 0u;
        bool flagless = false; // fn is the block's variant without MAC/status flags
    };
    std::array<Entry, kMaxDecodedPairs> cache{};

    // MAC/status flags: when no instruction in micro memory reads them
    // (FSEQ/FSAND/FSOR/FMEQ/FMAND/FMOR), nothing can observe them, so blocks
    // run their variant that leaves them out (values, clip flags, Q/P, stores
    // and timing are the same). Decided once per micro memory generation;
    // PS2X_VU1_FLAGS=1 keeps them everywhere.
    uint64_t flagsGeneration = UINT64_MAX;
    bool flaglessImage = false;

    Vu1AotFn lookup(const uint8_t *code, uint32_t codeSize, uint64_t generation, uint32_t pc, uint32_t &pairs,
                    bool &flagless);

    // Check mode (PS2X_VU1AOT_CHECK=N: every Nth block runs translated, is
    // undone, runs again in the interpreter, and the two results are compared).
    // While set, XGKICK packets are appended to gifCapture (and not sent to
    // the GS when gifSuppress), and committed stores are logged in storeLog.
    std::vector<uint8_t> *gifCapture = nullptr;
    bool gifSuppress = false;
    struct StoreUndo
    {
        uint32_t address;
        uint8_t old[16];
    };
    std::vector<StoreUndo> *storeLog = nullptr;

    // Everything a block can change except micro/data memory and caches.
    struct Snapshot
    {
        VU1State state{};
        std::array<FlagPipelineEntry, kMaxFlagEntries> flagPipeline{};
        ScalarPipelineEntry fdiv{};
        std::array<ScalarPipelineEntry, 2> efu{};
        std::array<PendingStore, kMaxPendingStores> storePipeline{};
        uint32_t flagHead = 0, flagCount = 0, storeHead = 0, storeCount = 0;
        uint32_t vfQueued = 0, viQueued = 0, accQueued = 0;
        std::array<PendingVfWrite, kMaxPendingVfWrites> vfWritePipeline{};
        std::array<PendingViWrite, kMaxPendingViWrites> viWritePipeline{};
        std::array<PendingAccWrite, kMaxPendingAccWrites> accWritePipeline{};
        // XGKICK: the scalar fields, plus the packet bytes copied so far.
        uint32_t xgSource = 0, xgTotal = 0, xgCopied = 0, xgTagEnd = 0, xgCredit = 0;
        uint64_t xgIssue = 0;
        bool xgActive = false, xgTagEop = false;
        std::vector<uint8_t> xgPacket;
        std::array<std::array<uint64_t, 4>, 32> vfReady{};
        std::array<uint64_t, 32> vfReadyMax{};
        uint64_t accReadyMax = 0;
        std::array<uint64_t, 16> viReady{};
        std::array<uint64_t, 4> accReady{};
        std::array<std::array<uint64_t, 4>, 32> vfLatestWrite{};
        std::array<uint64_t, 16> viLatestWrite{};
        std::array<uint64_t, 4> accLatestWrite{};
        uint64_t cycle = 0, nextCommitCycle = 0, nextWriteSequence = 0, efuResourceReady = 0;
        uint32_t workingClip = 0;
        int32_t viBranchBackupValue = 0;
        uint8_t viBranchBackupReg = 0;
        bool viBranchBackupValid = false;
        bool stopRequested = false, pendingHaltD = false, pendingHaltT = false;
    };
    static void save(const VU1Interpreter &vu, Snapshot &s);
    static void load(VU1Interpreter &vu, const Snapshot &s);
    // Appends a description of every difference to out; true when equal.
    // flagless: a block ran without MAC/status flags; those registers, their
    // pipeline entries and the commit schedule they set are left out (clip
    // entries are compared).
    static bool compare(const Snapshot &a, const Snapshot &b, std::string &out, bool flagless = false);
};

#endif

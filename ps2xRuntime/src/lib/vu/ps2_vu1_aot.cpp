// Runtime side of ahead-of-time translated VU1 code: block registry and
// lookup, capture of micro-memory images for the generator, and the snapshot
// helpers of check mode. See runtime/ps2_vu1_aot.h.

#include "ps2_vu1_aot_state.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace
{
    struct Registry
    {
        // Key: block hash mixed with pc and length; value: candidates.
        std::unordered_multimap<uint64_t, const Vu1AotBlockInfo *> blocks;
        size_t count = 0;
    };

    uint64_t registryKey(uint32_t pc, uint32_t pairs, uint64_t hash)
    {
        return hash ^ (static_cast<uint64_t>(pc) * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(pairs) << 48);
    }

    const Registry &registry()
    {
        static const Registry r = []()
        {
            Registry built;
            size_t count = 0;
            const Vu1AotBlockInfo *blocks = vu1AotBlocks(count);
            built.blocks.reserve(count);
            for (size_t i = 0; i < count; ++i)
                built.blocks.emplace(registryKey(blocks[i].pc, blocks[i].pairs, blocks[i].hash), &blocks[i]);
            built.count = count;
            std::fprintf(stderr, "[vu1aot] %zu translated blocks available\n", count);
            return built;
        }();
        return r;
    }

    const Vu1AotBlockInfo *registryFind(uint32_t pc, uint32_t pairs, uint64_t hash)
    {
        const Registry &r = registry();
        auto [it, end] = r.blocks.equal_range(registryKey(pc, pairs, hash));
        for (; it != end; ++it)
        {
            const Vu1AotBlockInfo *info = it->second;
            if (info->pc == pc && info->pairs == pairs && info->hash == hash)
                return info;
        }
        return nullptr;
    }

    // PS2X_VU1_FLAGS=1: MAC/status flags in every block (the flagged variants).
    // PS2X_VU1_FLAGS=0: experiment only, flagless wherever a block has the
    // variant even if micro memory reads the flags (FMAND results can then be
    // wrong): measures what the flag work costs.
    int flagsMode()
    {
        static const int mode = []()
        {
            const char *text = std::getenv("PS2X_VU1_FLAGS");
            return text && text[0] == '1' ? 1 : text && text[0] == '0' ? 0 : -1;
        }();
        return mode;
    }

    // PS2X_VU1CAPTURE=<dir>: every distinct 16 KB micro-memory image a VU1
    // program runs in (img_<hash>.bin) and the entry points seen in it
    // (entries.txt: "<image hash> <pc> <S|R|J>": program start, resume
    // after MSCNT or a budget stop, JR/JALR target).
    struct Capture
    {
        std::filesystem::path dir;
        const uint8_t *code = nullptr;
        uint64_t generation = UINT64_MAX;
        uint64_t imageHash = 0;
        std::unordered_set<uint64_t> images;
        std::unordered_set<std::string> entries;
        FILE *index = nullptr;
    };

    Capture &capture()
    {
        static Capture c;
        return c;
    }

    bool initCapture()
    {
        const char *dir = std::getenv("PS2X_VU1CAPTURE");
        if (!dir || !*dir)
            return false;
        Capture &c = capture();
        c.dir = dir;
        std::error_code ec;
        std::filesystem::create_directories(c.dir, ec);
        c.index = std::fopen((c.dir / "entries.txt").string().c_str(), "a");
        if (!c.index)
        {
            std::fprintf(stderr, "[vu1aot] cannot write %s\n", (c.dir / "entries.txt").string().c_str());
            return false;
        }
        std::fprintf(stderr, "[vu1aot] capturing VU1 code to %s\n", c.dir.string().c_str());
        return true;
    }
}

bool g_vu1AotCapture = initCapture();
bool g_vu1AotChecking = []()
{
    const char *text = std::getenv("PS2X_VU1AOT_CHECK");
    return text != nullptr && *text != '\0';
}();

void vu1AotCaptureImage(const uint8_t *code, uint32_t size, uint64_t generation)
{
    Capture &c = capture();
    if (c.code == code && c.generation == generation)
        return;
    c.code = code;
    c.generation = generation;
    c.imageHash = vu1AotHash(code, size);
    if (!c.images.insert(c.imageHash).second)
        return;
    char name[64];
    std::snprintf(name, sizeof(name), "img_%016" PRIx64 ".bin", c.imageHash);
    const std::filesystem::path path = c.dir / name;
    std::error_code ec;
    if (std::filesystem::exists(path, ec))
        return;
    if (FILE *f = std::fopen(path.string().c_str(), "wb"))
    {
        std::fwrite(code, 1, size, f);
        std::fclose(f);
    }
}

void vu1AotCaptureEntry(uint32_t pc, char kind)
{
    Capture &c = capture();
    if (!c.index)
        return;
    char line[64];
    std::snprintf(line, sizeof(line), "%016" PRIx64 " %04x %c", c.imageHash, pc, kind);
    // Deduplicate on image and pc only.
    if (!c.entries.insert(std::string(line, 21)).second)
        return;
    std::fprintf(c.index, "%s\n", line);
    std::fflush(c.index);
}

void vu1AotCaptureJump(uint32_t target)
{
    vu1AotCaptureEntry(target, 'J');
}

Vu1AotFn VU1Interpreter::AotState::lookup(const uint8_t *code, uint32_t codeSize, uint64_t generation,
                                          uint32_t pc, uint32_t &pairs, bool &flagless)
{
    if (flagsGeneration != generation)
    {
        flagsGeneration = generation;
        flaglessImage = flagsMode() == 0 || (flagsMode() == -1 && !vu1AotImageReadsMacStatus(code, codeSize));
    }
    Entry &entry = cache[(pc >> 3) & (kMaxDecodedPairs - 1u)];
    if (entry.generation != generation)
    {
        entry.generation = generation;
        entry.fn = nullptr;
        entry.pairs = 0u;
        entry.flagless = false;
        const uint32_t n = vu1AotBlockPairs(code, codeSize, pc);
        if (n != 0u)
        {
            if (const Vu1AotBlockInfo *info = registryFind(pc, n, vu1AotHash(code + pc, n * 8u)))
            {
                entry.flagless = flaglessImage && info->fnFlagless != nullptr;
                entry.fn = entry.flagless ? info->fnFlagless : info->fn;
            }
            entry.pairs = n;
        }
    }
    pairs = entry.pairs;
    flagless = entry.flagless;
    return entry.fn;
}

bool vu1AotHaveBlocks()
{
    return registry().count != 0;
}

void VU1Interpreter::AotState::save(const VU1Interpreter &vu, Snapshot &s)
{
    s.state = vu.m_state;
    s.flagPipeline = vu.m_flagPipeline;
    s.fdiv = vu.m_fdiv;
    s.efu = vu.m_efu;
    s.storePipeline = vu.m_storePipeline;
    s.flagHead = vu.m_flagHead;
    s.flagCount = vu.m_flagCount;
    s.storeHead = vu.m_storeHead;
    s.storeCount = vu.m_storeCount;
    s.vfQueued = vu.m_vfQueued;
    s.viQueued = vu.m_viQueued;
    s.accQueued = vu.m_accQueued;
    s.vfWritePipeline = vu.m_vfWritePipeline;
    s.viWritePipeline = vu.m_viWritePipeline;
    s.accWritePipeline = vu.m_accWritePipeline;
    s.xgSource = vu.m_xgkick.sourceAddress;
    s.xgTotal = vu.m_xgkick.totalBytes;
    s.xgCopied = vu.m_xgkick.copiedBytes;
    s.xgTagEnd = vu.m_xgkick.currentTagEnd;
    s.xgCredit = vu.m_xgkick.cycleCredit;
    s.xgIssue = vu.m_xgkick.issueCycle;
    s.xgActive = vu.m_xgkick.active;
    s.xgTagEop = vu.m_xgkick.currentTagEop;
    s.xgPacket.assign(vu.m_xgkick.packet.begin(),
                      vu.m_xgkick.packet.begin() + std::min<uint32_t>(vu.m_xgkick.copiedBytes, XgkickPipeline::kBufferSize));
    s.vfReady = vu.m_vfReady;
    s.vfReadyMax = vu.m_vfReadyMax;
    s.accReadyMax = vu.m_accReadyMax;
    s.viReady = vu.m_viReady;
    s.accReady = vu.m_accReady;
    s.vfLatestWrite = vu.m_vfLatestWrite;
    s.viLatestWrite = vu.m_viLatestWrite;
    s.accLatestWrite = vu.m_accLatestWrite;
    s.cycle = vu.m_cycle;
    s.nextCommitCycle = vu.m_nextCommitCycle;
    s.nextWriteSequence = vu.m_nextWriteSequence;
    s.efuResourceReady = vu.m_efuResourceReady;
    s.workingClip = vu.m_workingClip;
    s.viBranchBackupValue = vu.m_viBranchBackupValue;
    s.viBranchBackupReg = vu.m_viBranchBackupReg;
    s.viBranchBackupValid = vu.m_viBranchBackupValid;
    s.stopRequested = vu.m_stopRequested;
    s.pendingHaltD = vu.m_pendingHaltD;
    s.pendingHaltT = vu.m_pendingHaltT;
}

void VU1Interpreter::AotState::load(VU1Interpreter &vu, const Snapshot &s)
{
    vu.m_state = s.state;
    vu.m_flagPipeline = s.flagPipeline;
    vu.m_fdiv = s.fdiv;
    vu.m_efu = s.efu;
    vu.m_storePipeline = s.storePipeline;
    vu.m_flagHead = s.flagHead;
    vu.m_flagCount = s.flagCount;
    vu.m_storeHead = s.storeHead;
    vu.m_storeCount = s.storeCount;
    vu.m_vfQueued = s.vfQueued;
    vu.m_viQueued = s.viQueued;
    vu.m_accQueued = s.accQueued;
    vu.m_vfWritePipeline = s.vfWritePipeline;
    vu.m_viWritePipeline = s.viWritePipeline;
    vu.m_accWritePipeline = s.accWritePipeline;
    vu.m_xgkick.sourceAddress = s.xgSource;
    vu.m_xgkick.totalBytes = s.xgTotal;
    vu.m_xgkick.copiedBytes = s.xgCopied;
    vu.m_xgkick.currentTagEnd = s.xgTagEnd;
    vu.m_xgkick.cycleCredit = s.xgCredit;
    vu.m_xgkick.issueCycle = s.xgIssue;
    vu.m_xgkick.active = s.xgActive;
    vu.m_xgkick.currentTagEop = s.xgTagEop;
    std::copy(s.xgPacket.begin(), s.xgPacket.end(), vu.m_xgkick.packet.begin());
    vu.m_vfReady = s.vfReady;
    vu.m_vfReadyMax = s.vfReadyMax;
    vu.m_accReadyMax = s.accReadyMax;
    vu.m_viReady = s.viReady;
    vu.m_accReady = s.accReady;
    vu.m_vfLatestWrite = s.vfLatestWrite;
    vu.m_viLatestWrite = s.viLatestWrite;
    vu.m_accLatestWrite = s.accLatestWrite;
    vu.m_cycle = s.cycle;
    vu.m_nextCommitCycle = s.nextCommitCycle;
    vu.m_nextWriteSequence = s.nextWriteSequence;
    vu.m_efuResourceReady = s.efuResourceReady;
    vu.m_workingClip = s.workingClip;
    vu.m_viBranchBackupValue = s.viBranchBackupValue;
    vu.m_viBranchBackupReg = s.viBranchBackupReg;
    vu.m_viBranchBackupValid = s.viBranchBackupValid;
    vu.m_stopRequested = s.stopRequested;
    vu.m_pendingHaltD = s.pendingHaltD;
    vu.m_pendingHaltT = s.pendingHaltT;
}

namespace
{
    void note(std::string &out, const char *format, ...) __attribute__((format(printf, 2, 3)));
    void note(std::string &out, const char *format, ...)
    {
        char buffer[256];
        va_list args;
        va_start(args, format);
        std::vsnprintf(buffer, sizeof(buffer), format, args);
        va_end(args);
        out += buffer;
    }

    bool sameBits(const void *a, const void *b, size_t size)
    {
        return std::memcmp(a, b, size) == 0;
    }
}

bool VU1Interpreter::AotState::compare(const Snapshot &a, const Snapshot &b, std::string &out, bool flagless)
{
    const size_t before = out.size();
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 4; ++c)
            if (!sameBits(&a.state.vf[r][c], &b.state.vf[r][c], 4))
                note(out, " vf%d.%c=%08x/%08x", r, "xyzw"[c], Vu1Aot::bits(a.state.vf[r][c]), Vu1Aot::bits(b.state.vf[r][c]));
    for (int r = 0; r < 16; ++r)
        if (a.state.vi[r] != b.state.vi[r])
            note(out, " vi%d=%d/%d", r, a.state.vi[r], b.state.vi[r]);
    for (int c = 0; c < 4; ++c)
        if (!sameBits(&a.state.acc[c], &b.state.acc[c], 4))
            note(out, " acc.%c=%08x/%08x", "xyzw"[c], Vu1Aot::bits(a.state.acc[c]), Vu1Aot::bits(b.state.acc[c]));
    const auto scalar = [&](const char *name, float x, float y)
    {
        if (!sameBits(&x, &y, 4))
            note(out, " %s=%08x/%08x", name, Vu1Aot::bits(x), Vu1Aot::bits(y));
    };
    scalar("q", a.state.q, b.state.q);
    scalar("p", a.state.p, b.state.p);
    scalar("i", a.state.i, b.state.i);
    const auto word = [&](const char *name, uint64_t x, uint64_t y)
    {
        if (x != y)
            note(out, " %s=%llx/%llx", name, static_cast<unsigned long long>(x), static_cast<unsigned long long>(y));
    };
    word("r", a.state.r, b.state.r);
    word("pc", a.state.pc, b.state.pc);
    if (!flagless)
        word("mac", a.state.mac, b.state.mac);
    word("clip", a.state.clip, b.state.clip);
    if (!flagless)
        word("status", a.state.status, b.state.status);
    word("cycles", a.state.cycles, b.state.cycles);
    word("ebit", a.state.ebit, b.state.ebit);
    word("haltAfterDelaySlot", a.state.haltAfterDelaySlot, b.state.haltAfterDelaySlot);
    word("branchPending", a.state.branchPending, b.state.branchPending);
    word("cycle", a.cycle, b.cycle);
    if (!flagless) // FMAC flag entries pull the next commit forward; nothing else differs
        word("nextCommit", a.nextCommitCycle, b.nextCommitCycle);
    word("efuReady", a.efuResourceReady, b.efuResourceReady);
    word("workingClip", a.workingClip, b.workingClip);
    word("viBackupValid", a.viBranchBackupValid, b.viBranchBackupValid);
    if (a.viBranchBackupValid && b.viBranchBackupValid)
    {
        word("viBackupReg", a.viBranchBackupReg, b.viBranchBackupReg);
        word("viBackupValue", static_cast<uint32_t>(a.viBranchBackupValue), static_cast<uint32_t>(b.viBranchBackupValue));
    }
    word("stop", a.stopRequested, b.stopRequested);
    if (flagless)
    {
        // Only the clip entries can be observed: compare those, in order.
        const auto clipEntries = [](const Snapshot &x)
        {
            std::vector<FlagPipelineEntry> list;
            for (uint32_t i = 0; i < x.flagCount; ++i)
            {
                const FlagPipelineEntry &e = x.flagPipeline[(x.flagHead + i) & (kMaxFlagEntries - 1u)];
                if (e.writesClip)
                    list.push_back(e);
            }
            return list;
        };
        const std::vector<FlagPipelineEntry> ca = clipEntries(a), cb = clipEntries(b);
        word("clipEntries", ca.size(), cb.size());
        for (size_t i = 0; i < std::min(ca.size(), cb.size()); ++i)
            if (ca[i].readyCycle != cb[i].readyCycle || ca[i].clip != cb[i].clip)
                note(out, " clipEntry[%zu]=(%llu cl%x)/(%llu cl%x)", i, (unsigned long long)ca[i].readyCycle, ca[i].clip,
                     (unsigned long long)cb[i].readyCycle, cb[i].clip);
    }
    else
        word("flagCount", a.flagCount, b.flagCount);
    if (!flagless && a.flagCount == b.flagCount)
    {
        for (uint32_t i = 0; i < a.flagCount; ++i)
        {
            const FlagPipelineEntry &x = a.flagPipeline[(a.flagHead + i) & (kMaxFlagEntries - 1u)];
            const FlagPipelineEntry &y = b.flagPipeline[(b.flagHead + i) & (kMaxFlagEntries - 1u)];
            if (x.readyCycle != y.readyCycle || x.issueCycle != y.issueCycle || x.mac != y.mac || x.status != y.status ||
                x.extraSticky != y.extraSticky || x.clip != y.clip || x.writesMac != y.writesMac ||
                x.writesStatus != y.writesStatus || x.writesSticky != y.writesSticky || x.writesClip != y.writesClip)
                note(out, " flag[%u]=(%llu mac%x st%x sk%x cl%x %d%d%d%d)/(%llu mac%x st%x sk%x cl%x %d%d%d%d)", i,
                     (unsigned long long)x.readyCycle, x.mac, x.status, x.extraSticky, x.clip, x.writesMac, x.writesStatus, x.writesSticky, x.writesClip,
                     (unsigned long long)y.readyCycle, y.mac, y.status, y.extraSticky, y.clip, y.writesMac, y.writesStatus, y.writesSticky, y.writesClip);
        }
    }
    word("storeCount", a.storeCount, b.storeCount);
    if (a.storeCount == b.storeCount)
    {
        for (uint32_t i = 0; i < a.storeCount; ++i)
        {
            const PendingStore &x = a.storePipeline[(a.storeHead + i) & (kMaxPendingStores - 1u)];
            const PendingStore &y = b.storePipeline[(b.storeHead + i) & (kMaxPendingStores - 1u)];
            if (x.readyCycle != y.readyCycle || x.address != y.address || x.laneMask != y.laneMask || x.words != y.words)
                note(out, " store[%u]=(%llu @%x m%x)/(%llu @%x m%x)", i, (unsigned long long)x.readyCycle, x.address, x.laneMask,
                     (unsigned long long)y.readyCycle, y.address, y.laneMask);
        }
    }
    if (a.fdiv.valid != b.fdiv.valid || (a.fdiv.valid && (a.fdiv.readyCycle != b.fdiv.readyCycle ||
                                                          !sameBits(&a.fdiv.value, &b.fdiv.value, 4) || a.fdiv.statusDi != b.fdiv.statusDi)))
        note(out, " fdiv=(%d %llu %08x)/(%d %llu %08x)", a.fdiv.valid, (unsigned long long)a.fdiv.readyCycle, Vu1Aot::bits(a.fdiv.value),
             b.fdiv.valid, (unsigned long long)b.fdiv.readyCycle, Vu1Aot::bits(b.fdiv.value));
    for (int e = 0; e < 2; ++e)
        if (a.efu[e].valid != b.efu[e].valid || (a.efu[e].valid && (a.efu[e].readyCycle != b.efu[e].readyCycle ||
                                                                    !sameBits(&a.efu[e].value, &b.efu[e].value, 4))))
            note(out, " efu%d differs", e);
    word("xgActive", a.xgActive, b.xgActive);
    word("xgCopied", a.xgCopied, b.xgCopied);
    word("xgTotal", a.xgTotal, b.xgTotal);
    word("xgSource", a.xgSource, b.xgSource);
    word("xgCredit", a.xgCredit, b.xgCredit);
    if (a.xgPacket != b.xgPacket)
        note(out, " xgPacket differs");
    // Ready times by their effect: one that has passed waits for nothing, so
    // every value up to the current cycle means "ready now". (Translated
    // blocks store a ready time only where something can still wait for it.)
    const auto ready = [](uint64_t value, uint64_t now) { return value > now ? value : now; };
    const uint64_t na = a.cycle, nb = b.cycle;
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 4; ++c)
            if (ready(a.vfReady[r][c], na) != ready(b.vfReady[r][c], nb))
                note(out, " vfReady%d.%c=%llu/%llu", r, "xyzw"[c], (unsigned long long)a.vfReady[r][c], (unsigned long long)b.vfReady[r][c]);
    for (int r = 0; r < 32; ++r)
        if (ready(a.vfReadyMax[r], na) != ready(b.vfReadyMax[r], nb))
            note(out, " vfReadyMax%d=%llu/%llu", r, (unsigned long long)a.vfReadyMax[r], (unsigned long long)b.vfReadyMax[r]);
    for (int r = 0; r < 16; ++r)
        if (ready(a.viReady[r], na) != ready(b.viReady[r], nb))
            note(out, " viReady%d=%llu/%llu", r, (unsigned long long)a.viReady[r], (unsigned long long)b.viReady[r]);
    for (int c = 0; c < 4; ++c)
        if (ready(a.accReady[c], na) != ready(b.accReady[c], nb))
            note(out, " accReady.%c=%llu/%llu", "xyzw"[c], (unsigned long long)a.accReady[c], (unsigned long long)b.accReady[c]);
    if (ready(a.accReadyMax, na) != ready(b.accReadyMax, nb))
        word("accReadyMax", a.accReadyMax, b.accReadyMax);
    return out.size() == before;
}

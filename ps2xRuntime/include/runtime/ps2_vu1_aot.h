#ifndef PS2_VU1_AOT_H
#define PS2_VU1_AOT_H

// Ahead-of-time translated VU1 microcode.
//
// tools/vu1_aot.py turns captured micro-memory images (PS2X_VU1CAPTURE) into
// C++ blocks (src/lib/vu/aot/vu1aot_part*.cpp). A block runs from an entry pc
// to the delay slot of the first branch (or of the E bit), and does exactly
// what VU1Interpreter's fast mode does pair by pair: the same stall model,
// flag/Q/P/store/XGKICK pipelines and commit order. Only the decoding is done
// ahead of time. VU1Interpreter::run looks blocks up by (pc, pairs, hash of
// their code bytes) and falls back to the interpreter for anything else.

#include "runtime/ps2_vu1.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#define VU1AOT_NEON 1
#else
#define VU1AOT_NEON 0
#endif

using Vu1AotFn = uint32_t (*)(VU1Interpreter &);

struct Vu1AotBlockInfo
{
    uint32_t pc;    // byte address of the first pair
    uint32_t pairs; // instruction pairs in the block, delay slot included
    uint64_t hash;  // vu1AotHash of the block's pairs * 8 code bytes
    Vu1AotFn fn;
    // The same block without status flags and with MAC flags only where an
    // FMEQ/FMAND/FMOR or the next block can see them (null if the block reads
    // the status flag), for micro memory where nothing reads the status flag
    // (vu1AotImageReadsStatus; tools/vu1_aot.py, "Lean variants").
    Vu1AotFn fnLean;
};

// Lower opcodes that read the status flag (FSEQ, FSAND, FSOR). FSSET writes
// its sticky bits only.
inline bool vu1AotReadsStatus(uint32_t lower)
{
    switch ((lower >> 25) & 0x7Fu)
    {
    case 0x14: case 0x16: case 0x17:
        return true;
    default:
        return false;
    }
}

// Whether any pair in micro memory reads the status flag (a lower word under
// an I bit is an immediate, not an instruction). Data that happens to decode
// as such an instruction only costs the lean variants.
inline bool vu1AotImageReadsStatus(const uint8_t *code, uint32_t size)
{
    for (uint32_t pc = 0; pc + 8u <= size; pc += 8u)
    {
        uint32_t lower, upper;
        std::memcpy(&lower, code + pc, 4);
        std::memcpy(&upper, code + pc + 4, 4);
        if ((upper & 0x80000000u) == 0u && vu1AotReadsStatus(lower))
            return true;
    }
    return false;
}

// FNV-1a 64 over the code bytes; tools/vu1_aot.py computes the same value.
inline uint64_t vu1AotHash(const uint8_t *data, uint32_t size)
{
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t i = 0; i < size; ++i)
        hash = (hash ^ data[i]) * 1099511628211ull;
    return hash;
}

// Block length rule shared with the generator: up to and including the pair
// after the first branch or E-bit pair, at most kVu1AotMaxPairs; 0 when the
// block would run past the end of micro memory.
constexpr uint32_t kVu1AotMaxPairs = 256u;

inline bool vu1AotIsBranch(uint32_t lower)
{
    switch ((lower >> 25) & 0x7Fu)
    {
    case 0x20: case 0x21: case 0x24: case 0x25: case 0x28:
    case 0x29: case 0x2C: case 0x2D: case 0x2E: case 0x2F:
        return true;
    default:
        return false;
    }
}

inline uint32_t vu1AotBlockPairs(const uint8_t *code, uint32_t codeSize, uint32_t pc)
{
    uint32_t pairs = 0u;
    for (uint32_t p = pc;; p += 8u)
    {
        if (p + 8u > codeSize)
            return 0u;
        uint32_t lower, upper;
        std::memcpy(&lower, code + p, 4);
        std::memcpy(&upper, code + p + 4, 4);
        ++pairs;
        const bool iBit = (upper & 0x80000000u) != 0u;
        const bool eBit = (upper & 0x40000000u) != 0u;
        if ((!iBit && vu1AotIsBranch(lower)) || eBit)
            return p + 16u > codeSize ? 0u : pairs + 1u;
        if (pairs >= kVu1AotMaxPairs)
            return pairs;
    }
}

// Every generated block (src/lib/vu/aot/vu1aot_index.cpp).
const Vu1AotBlockInfo *vu1AotBlocks(size_t &count);

// PS2X_VU1CAPTURE: record a dynamic jump target (JR/JALR) of the running image.
extern bool g_vu1AotCapture;
// PS2X_VU1AOT_CHECK is set: stores commit through the interpreter's function,
// which keeps the undo log the checker needs.
extern bool g_vu1AotChecking;
void vu1AotCaptureJump(uint32_t target);

#define VU1AOT_INLINE inline __attribute__((always_inline))

struct Vu1Aot
{
    using V = VU1Interpreter;
    static constexpr uint32_t kContinue = 0u;
    static constexpr uint32_t kEnded = 1u;

    static VU1AOT_INLINE uint32_t bits(float value)
    {
        uint32_t b;
        std::memcpy(&b, &value, sizeof(b));
        return b;
    }
    static VU1AOT_INLINE float fromBits(uint32_t b)
    {
        float value;
        std::memcpy(&value, &b, sizeof(value));
        return value;
    }
    static VU1AOT_INLINE int32_t bitsI(float value)
    {
        int32_t b;
        std::memcpy(&b, &value, sizeof(b));
        return b;
    }

    // VU1Interpreter::normalizeOperand.
    static VU1AOT_INLINE float N(float value)
    {
        uint32_t b = bits(value);
        const uint32_t exponent = (b >> 23) & 0xFFu;
        if (exponent == 0u)
            b &= 0x80000000u;
        else if (exponent == 0xFFu)
            b = (b & 0x80000000u) | 0x7F7FFFFFu;
        return fromBits(b);
    }

    // commitReadyPipelines, inline for what fast mode queues: flags, Q and P
    // in the same order; a due store (or exact-mode leftovers) hands over to
    // the interpreter's function, which recomputes the next commit cycle.
    // Applies every flag entry whose FMAC latency has passed, in issue order
    // (what commitReadyPipelines does for flags at each cycle).
    static VU1AOT_INLINE void popReadyFlags(V &vu)
    {
        const uint64_t now = vu.m_cycle;
        while (vu.m_flagCount != 0u)
        {
            V::FlagPipelineEntry &entry = vu.m_flagPipeline[vu.m_flagHead];
            if (entry.readyCycle > now)
                break;
            if (entry.writesMac)
                vu.m_state.mac = entry.mac;
            if (entry.writesStatus)
            {
                const uint32_t current = entry.status & 0xFu;
                vu.m_state.status = (vu.m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
            }
            if (entry.writesSticky)
                vu.m_state.status = (vu.m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
            if (entry.writesClip)
                vu.m_state.clip = entry.clip;
            entry.valid = false;
            vu.m_flagHead = (vu.m_flagHead + 1u) & (V::kMaxFlagEntries - 1u);
            --vu.m_flagCount;
        }
    }

    // Lazy flags: inside a translated block, FMAC flag entries do not wake the
    // per-cycle commit. They are applied (in order, before anything else that
    // commits) when a commit runs anyway, when an instruction reads MAC,
    // status or clip flags, when the queue fills, and at the end of the block,
    // where blockEnd() leaves exactly the interpreter's state.
    static VU1AOT_INLINE void blockEnd(V &vu)
    {
        popReadyFlags(vu);
        if (vu.m_flagCount != 0u)
            vu.m_nextCommitCycle = std::min(vu.m_nextCommitCycle, vu.m_flagPipeline[vu.m_flagHead].readyCycle);
    }

    static VU1AOT_INLINE void commit(V &vu)
    {
        if ((vu.m_vfQueued | vu.m_viQueued | vu.m_accQueued) != 0u)
        {
            vu.commitReadyPipelines();
            return;
        }
        const uint64_t now = vu.m_cycle;
        uint64_t next = UINT64_MAX;
        popReadyFlags(vu);
        if (vu.m_fdiv.valid)
        {
            if (vu.m_fdiv.readyCycle > now)
                next = std::min(next, vu.m_fdiv.readyCycle);
            else
            {
                vu.m_state.q = vu.m_fdiv.value;
                const uint32_t currentDi = vu.m_fdiv.statusDi & 0x30u;
                vu.m_state.status = (vu.m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
                vu.m_fdiv = {};
            }
        }
        for (auto &entry : vu.m_efu)
        {
            if (!entry.valid)
                continue;
            if (entry.readyCycle > now)
                next = std::min(next, entry.readyCycle);
            else
            {
                vu.m_state.p = entry.value;
                entry = {};
            }
        }
        while (vu.m_storeCount != 0u)
        {
            V::PendingStore &store = vu.m_storePipeline[vu.m_storeHead];
            if (store.readyCycle > now)
            {
                next = std::min(next, store.readyCycle);
                break;
            }
            if (g_vu1AotChecking)
            {
                // The checker's undo log lives in the interpreter's commit.
                vu.commitReadyPipelines();
                return;
            }
            if (vu.m_activeVuData && store.address + 16u <= vu.m_activeVuDataSize)
            {
                uint32_t words[4];
                std::memcpy(words, vu.m_activeVuData + store.address, sizeof(words));
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if ((store.laneMask & (8u >> c)) != 0u)
                        words[c] = store.words[c];
                }
                std::memcpy(vu.m_activeVuData + store.address, words, sizeof(words));
            }
            store.valid = false;
            vu.m_storeHead = (vu.m_storeHead + 1u) & (V::kMaxPendingStores - 1u);
            --vu.m_storeCount;
        }
        vu.m_nextCommitCycle = next;
    }

    // advanceOneCycle.
    static VU1AOT_INLINE void tick(V &vu)
    {
        ++vu.m_cycle;
        vu.m_state.cycles = vu.m_cycle;
        if (vu.m_cycle >= vu.m_nextCommitCycle)
            commit(vu);
        if (vu.m_xgkick.active)
            vu.progressXgkick();
    }

    // PATH1 (XGKICK) in translated blocks is advanced in batches: `done` is
    // the last cycle a running kick has been advanced for (a local of the
    // block, the cycle at its start). It must be current where the kick can
    // tell the difference: before VU stores become visible (the kick copies
    // VU memory), before anything reads the kick's state (a new XGKICK's
    // stall, cycle-by-cycle stalls, the interpreter) and at the end of the
    // block. progressXgkickCycles makes the same copies at the same cycles.
    static VU1AOT_INLINE void xgCatchUp(V &vu, uint64_t &done, uint64_t target)
    {
        if (target > done)
        {
            if (vu.m_xgkick.active)
                vu.progressXgkickCycles(target - done);
            done = target;
        }
    }

    // tick at the end of a translated pair. A commit at cycle t happens
    // before PATH1's step for t (advanceOneCycle), so the kick catches up to
    // t - 1 first. m_state.cycles (read by nothing but the checker) is
    // written at the end of the block.
    static VU1AOT_INLINE void step(V &vu, uint64_t &xg)
    {
        ++vu.m_cycle;
        if (vu.m_cycle >= vu.m_nextCommitCycle)
        {
            xgCatchUp(vu, xg, vu.m_cycle - 1u);
            commit(vu);
        }
    }

    // A stall inside a translated block: cycle by cycle, as the interpreter.
    static VU1AOT_INLINE void stallTo(V &vu, uint64_t &xg, uint64_t target)
    {
        xgCatchUp(vu, xg, vu.m_cycle);
        advanceTo(vu, target);
        xg = vu.m_cycle;
    }

    static __attribute__((noinline)) void advanceTo(V &vu, uint64_t target)
    {
        while (vu.m_cycle < target)
            tick(vu);
    }

    // Stall terms that change while the VU waits (calculatePairReadyCycle).
    static VU1AOT_INLINE uint64_t waitFdiv(const V &vu, uint64_t ready)
    {
        return vu.m_fdiv.valid ? std::max(ready, vu.m_fdiv.readyCycle) : ready;
    }
    static VU1AOT_INLINE uint64_t waitEfuResource(const V &vu, uint64_t ready)
    {
        return std::max(ready, vu.m_efuResourceReady);
    }
    static VU1AOT_INLINE uint64_t waitP(const V &vu, uint64_t ready)
    {
        for (const auto &entry : vu.m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
        return ready;
    }
    static VU1AOT_INLINE uint64_t waitXgkick(const V &vu, uint64_t ready)
    {
        return vu.m_xgkick.active ? std::max(ready, vu.m_cycle + 1u) : ready;
    }

    // readBranchVi with the dynamic backup state (first pair of a block).
    static VU1AOT_INLINE int32_t branchVi(const V &vu, uint8_t reg)
    {
        if (vu.m_viBranchBackupValid && vu.m_viBranchBackupReg == reg)
            return vu.m_viBranchBackupValue;
        return vu.m_state.vi[reg];
    }

    // Four lanes at once for the common FMAC case (NEON on arm64). Results are
    // bit for bit those of the scalar code: the same operations per lane, with
    // multiply-add fused exactly as the compiler contracts `acc + a * b`.
    struct F4
    {
#if VU1AOT_NEON
        float32x4_t v;
#else
        float v[4];
#endif
    };

    static VU1AOT_INLINE F4 load4(const float *p)
    {
#if VU1AOT_NEON
        return {vld1q_f32(p)};
#else
        return {{p[0], p[1], p[2], p[3]}};
#endif
    }
    static VU1AOT_INLINE F4 dup4(float x)
    {
#if VU1AOT_NEON
        return {vdupq_n_f32(x)};
#else
        return {{x, x, x, x}};
#endif
    }
    // normalizeOperand on four lanes.
    static VU1AOT_INLINE F4 N4(F4 a)
    {
#if VU1AOT_NEON
        uint32x4_t b = vreinterpretq_u32_f32(a.v);
        const uint32x4_t exponent = vandq_u32(b, vdupq_n_u32(0x7F800000u));
        const uint32x4_t sign = vandq_u32(b, vdupq_n_u32(0x80000000u));
        b = vbslq_u32(vceqzq_u32(exponent), sign, b);
        b = vbslq_u32(vceqq_u32(exponent, vdupq_n_u32(0x7F800000u)), vorrq_u32(sign, vdupq_n_u32(0x7F7FFFFFu)), b);
        return {vreinterpretq_f32_u32(b)};
#else
        return {{N(a.v[0]), N(a.v[1]), N(a.v[2]), N(a.v[3])}};
#endif
    }
    static VU1AOT_INLINE F4 add4(F4 a, F4 b)
    {
#if VU1AOT_NEON
        return {vaddq_f32(a.v, b.v)};
#else
        return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
#endif
    }
    static VU1AOT_INLINE F4 sub4(F4 a, F4 b)
    {
#if VU1AOT_NEON
        return {vsubq_f32(a.v, b.v)};
#else
        return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
#endif
    }
    static VU1AOT_INLINE F4 mul4(F4 a, F4 b)
    {
#if VU1AOT_NEON
        return {vmulq_f32(a.v, b.v)};
#else
        return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
#endif
    }
    // acc + a * b and acc - a * b, fused (as the scalar expressions are on arm64).
    static VU1AOT_INLINE F4 madd4(F4 acc, F4 a, F4 b)
    {
#if VU1AOT_NEON
        return {vfmaq_f32(acc.v, a.v, b.v)};
#else
        return {{acc.v[0] + a.v[0] * b.v[0], acc.v[1] + a.v[1] * b.v[1], acc.v[2] + a.v[2] * b.v[2], acc.v[3] + a.v[3] * b.v[3]}};
#endif
    }
    static VU1AOT_INLINE F4 msub4(F4 acc, F4 a, F4 b)
    {
#if VU1AOT_NEON
        return {vfmsq_f32(acc.v, a.v, b.v)};
#else
        return {{acc.v[0] - a.v[0] * b.v[0], acc.v[1] - a.v[1] * b.v[1], acc.v[2] - a.v[2] * b.v[2], acc.v[3] - a.v[3] * b.v[3]}};
#endif
    }
    // Masked store of the Dest lanes.
    template <uint8_t Dest>
    static VU1AOT_INLINE void store4(float *dst, F4 r)
    {
#if VU1AOT_NEON
        if constexpr (Dest == 0xFu)
            vst1q_f32(dst, r.v);
        else
        {
            const uint32x4_t mask = {(Dest & 8u) ? 0xFFFFFFFFu : 0u, (Dest & 4u) ? 0xFFFFFFFFu : 0u,
                                     (Dest & 2u) ? 0xFFFFFFFFu : 0u, (Dest & 1u) ? 0xFFFFFFFFu : 0u};
            vst1q_f32(dst, vbslq_f32(mask, r.v, vld1q_f32(dst)));
        }
#else
        applyDest<Dest>(dst, r.v);
#endif
    }
#if VU1AOT_NEON
    // Bit per lane (x = 8 ... w = 1) of a lane mask vector.
    static VU1AOT_INLINE uint32_t laneBits(uint32x4_t m)
    {
        const uint32x4_t weights = {8u, 4u, 2u, 1u};
        return vaddvq_u32(vandq_u32(m, weights));
    }
#endif
    // Flags of an FMAC result on four lanes, or false when a Dest lane needs
    // the exact path (normalizeFmacResult). Ordinary floats below FLT_MAX give
    // sign only. A lane that is exactly +-0 is decided here too when its exact
    // value is certainly zero: ZeroRule 1 (add/sub of normal operands: a
    // nonzero exact sum is at least 2^-149, so it cannot round to zero) or
    // ZeroRule 2 (mul, madd, msub: when a product operand lane is zero, the
    // product is exactly zero). Its flags are Z plus the zero's sign, which
    // follows the same IEEE rules in float and in double.
    template <uint8_t Dest, int ZeroRule>
    static VU1AOT_INLINE bool flags4(F4 r, F4 x, F4 y, uint32_t &mac, uint32_t &status)
    {
#if VU1AOT_NEON
        const uint32x4_t b = vreinterpretq_u32_f32(r.v);
        const uint32x4_t magnitude = vandq_u32(b, vdupq_n_u32(0x7FFFFFFFu));
        const uint32x4_t exponent = vandq_u32(b, vdupq_n_u32(0x7F800000u));
        const uint32x4_t zero = vceqzq_u32(magnitude);
        uint32x4_t special = vorrq_u32(vceqzq_u32(exponent), vceqq_u32(exponent, vdupq_n_u32(0x7F800000u)));
        special = vorrq_u32(special, vceqq_u32(magnitude, vdupq_n_u32(0x7F7FFFFFu)));
        const uint32_t zeroLanes = laneBits(zero) & Dest;
        if ((laneBits(vbicq_u32(special, zero)) & Dest) != 0u)
            return false;
        if (zeroLanes != 0u)
        {
            if constexpr (ZeroRule == 0)
                return false;
            if constexpr (ZeroRule == 2)
            {
                const uint32x4_t operandZero =
                    vorrq_u32(vceqzq_u32(vandq_u32(vreinterpretq_u32_f32(x.v), vdupq_n_u32(0x7FFFFFFFu))),
                              vceqzq_u32(vandq_u32(vreinterpretq_u32_f32(y.v), vdupq_n_u32(0x7FFFFFFFu))));
                if ((zeroLanes & ~laneBits(operandZero)) != 0u)
                    return false;
            }
        }
        const uint32_t signs = laneBits(vcltzq_s32(vreinterpretq_s32_u32(b))) & Dest;
        mac = (signs << 4) | zeroLanes;
        status = (signs != 0u ? 0x2u : 0u) | (zeroLanes != 0u ? 0x1u : 0u);
        return true;
#else
        mac = 0u;
        status = 0u;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            const uint32_t lane = 8u >> c;
            if ((Dest & lane) == 0u)
                continue;
            const uint32_t bb = bits(r.v[c]);
            const uint32_t e = (bb >> 23) & 0xFFu;
            const bool isZero = (bb & 0x7FFFFFFFu) == 0u;
            if (!isZero && (e == 0u || e == 0xFFu || (bb & 0x7FFFFFFFu) == 0x7F7FFFFFu))
                return false;
            if (isZero)
            {
                if (ZeroRule == 0)
                    return false;
                if (ZeroRule == 2 && (bits(x.v[c]) & 0x7FFFFFFFu) != 0u && (bits(y.v[c]) & 0x7FFFFFFFu) != 0u)
                    return false;
                mac |= lane;
                status |= 0x1u;
            }
            if (bb & 0x80000000u)
            {
                mac |= lane << 4;
                status |= 0x2u;
            }
        }
        return true;
#endif
    }

    // prodSticky when every Dest lane's product is zero (an operand is zero)
    // or inside [FLT_MIN, FLT_MAX) by its exponents; false otherwise.
    template <uint8_t Dest>
    static VU1AOT_INLINE bool sticky4(F4 left, F4 right, uint32_t &sticky)
    {
#if VU1AOT_NEON
        const uint32x4_t lb = vreinterpretq_u32_f32(left.v);
        const uint32x4_t rb = vreinterpretq_u32_f32(right.v);
        const int32x4_t le = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(lb, 23), vdupq_n_u32(0xFFu)));
        const int32x4_t re = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(rb, 23), vdupq_n_u32(0xFFu)));
        const uint32x4_t zero = vorrq_u32(vceqzq_s32(le), vceqzq_s32(re));
        const int32x4_t sum = vsubq_s32(vaddq_s32(le, re), vdupq_n_s32(254));
        const uint32x4_t inRange = vandq_u32(vcgeq_s32(sum, vdupq_n_s32(-126)), vcleq_s32(sum, vdupq_n_s32(125)));
        const uint32_t zeroLanes = laneBits(zero) & Dest;
        if ((laneBits(vorrq_u32(zero, inRange)) & Dest) != Dest)
            return false;
        const uint32_t signLanes = laneBits(vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(lb, rb)))) & Dest;
        sticky = (zeroLanes != 0u ? 0x1u : 0u) | (signLanes != 0u ? 0x2u : 0u);
        return true;
#else
        sticky = 0u;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((Dest & (8u >> c)) == 0u)
                continue;
            const uint32_t lb = bits(left.v[c]);
            const uint32_t rb = bits(right.v[c]);
            const uint32_t signFlag = ((lb ^ rb) & 0x80000000u) != 0u ? 0x2u : 0u;
            const int le = static_cast<int>((lb >> 23) & 0xFFu);
            const int re = static_cast<int>((rb >> 23) & 0xFFu);
            if (le == 0 || re == 0)
            {
                sticky |= 0x1u | signFlag;
                continue;
            }
            const int sum = (le - 127) + (re - 127);
            if (sum < -126 || sum > 125)
                return false;
            sticky |= signFlag;
        }
        return true;
#endif
    }

    // Value-only FMAC ops (lean blocks): a result's stored value needs the exact path only for
    // a denormal lane (the VU flushes it to a signed zero) or an infinite/NaN
    // one (clamped). Zeros and +-FLT_MAX differ from the exact path in their
    // flags alone: an underflow rounds toward zero to the exact result's
    // signed zero, an overflow under round-toward-zero gives FLT_MAX.
    template <uint8_t Dest>
    static VU1AOT_INLINE bool plain4(F4 r)
    {
#if VU1AOT_NEON
        const uint32x4_t b = vreinterpretq_u32_f32(r.v);
        const uint32x4_t exponent = vandq_u32(b, vdupq_n_u32(0x7F800000u));
        const uint32x4_t magnitude = vandq_u32(b, vdupq_n_u32(0x7FFFFFFFu));
        const uint32x4_t denormal = vbicq_u32(vceqzq_u32(exponent), vceqzq_u32(magnitude));
        const uint32x4_t special = vorrq_u32(denormal, vceqq_u32(exponent, vdupq_n_u32(0x7F800000u)));
        const uint32x4_t dest = {(Dest & 8u) ? 0xFFFFFFFFu : 0u, (Dest & 4u) ? 0xFFFFFFFFu : 0u,
                                 (Dest & 2u) ? 0xFFFFFFFFu : 0u, (Dest & 1u) ? 0xFFFFFFFFu : 0u};
        return vmaxvq_u32(vandq_u32(special, dest)) == 0u;
#else
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((Dest & (8u >> c)) == 0u)
                continue;
            const uint32_t b = bits(r.v[c]);
            const uint32_t exponent = b & 0x7F800000u;
            if ((exponent == 0u && (b & 0x7FFFFFFFu) != 0u) || exponent == 0x7F800000u)
                return false;
        }
        return true;
#endif
    }

    // sticky4's test without the sticky bits: every Dest lane's product is
    // zero or inside [FLT_MIN, FLT_MAX) by its exponents (else the exact path,
    // as in the flagged blocks).
    template <uint8_t Dest>
    static VU1AOT_INLINE bool prodRange4(F4 left, F4 right)
    {
#if VU1AOT_NEON
        const uint32x4_t lb = vreinterpretq_u32_f32(left.v);
        const uint32x4_t rb = vreinterpretq_u32_f32(right.v);
        const int32x4_t le = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(lb, 23), vdupq_n_u32(0xFFu)));
        const int32x4_t re = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(rb, 23), vdupq_n_u32(0xFFu)));
        const uint32x4_t zero = vorrq_u32(vceqzq_s32(le), vceqzq_s32(re));
        const int32x4_t sum = vsubq_s32(vaddq_s32(le, re), vdupq_n_s32(254));
        const uint32x4_t inRange = vandq_u32(vcgeq_s32(sum, vdupq_n_s32(-126)), vcleq_s32(sum, vdupq_n_s32(125)));
        const uint32x4_t dest = {(Dest & 8u) ? 0xFFFFFFFFu : 0u, (Dest & 4u) ? 0xFFFFFFFFu : 0u,
                                 (Dest & 2u) ? 0xFFFFFFFFu : 0u, (Dest & 1u) ? 0xFFFFFFFFu : 0u};
        return vminvq_u32(vorrq_u32(vorrq_u32(zero, inRange), vmvnq_u32(dest))) != 0u;
#else
        uint32_t sticky = 0u;
        return sticky4<Dest>(left, right, sticky);
#endif
    }

    template <uint8_t Dest>
    static VU1AOT_INLINE void applyDest(float *dst, const float *result)
    {
        if (Dest & 0x8u)
            dst[0] = result[0];
        if (Dest & 0x4u)
            dst[1] = result[1];
        if (Dest & 0x2u)
            dst[2] = result[2];
        if (Dest & 0x1u)
            dst[3] = result[3];
    }

    // pushFlagEntry + the fields queueFmacFlagsFast sets, written in one go
    // (the same entry contents, without clearing it first), for an FMAC op
    // issued at cycle `issue`: translated blocks keep FMAC flags in locals
    // and queue an entry only when something could still see it pending
    // (tools/vu1_aot.py, emit_block).
    static VU1AOT_INLINE void pushFmacFlagsAt(V &vu, uint32_t mac, uint32_t status, uint32_t sticky, uint64_t issue)
    {
        if (vu.m_flagCount >= 8u)
            popReadyFlags(vu);
        if (vu.m_flagCount >= V::kMaxFlagEntries)
        {
            vu.reportReservedInstruction(true, 0xFFFFFFFFu);
            return;
        }
        V::FlagPipelineEntry &entry = vu.m_flagPipeline[(vu.m_flagHead + vu.m_flagCount) & (V::kMaxFlagEntries - 1u)];
        ++vu.m_flagCount;
        entry.readyCycle = issue + V::kFmacLatency;
        entry.issueCycle = issue;
        entry.mac = mac;
        entry.status = status;
        entry.extraSticky = sticky;
        entry.clip = 0u;
        entry.valid = true;
        entry.writesMac = true;
        entry.writesStatus = true;
        entry.writesSticky = false;
        entry.writesClip = false;
        // No noteCommitCycle: lazy flags (see blockEnd).
    }

    static VU1AOT_INLINE void pushFmacFlags(V &vu, uint32_t mac, uint32_t status, uint32_t sticky)
    {
        pushFmacFlagsAt(vu, mac, status, sticky, vu.m_cycle);
    }

    // What popReadyFlags leaves after applying FMAC entries in order: the last
    // one's MAC and current status bits, and the sticky bits of all of them
    // (stickyOr = OR of each entry's status | extra sticky, all within 0xF).
    static VU1AOT_INLINE void applyFoldedFmacFlags(V &vu, uint32_t mac, uint32_t current, uint32_t stickyOr)
    {
        vu.m_state.mac = mac;
        vu.m_state.status = (vu.m_state.status & 0xFF0u) | (current & 0xFu) | ((stickyOr & 0xFu) << 6);
    }

    // normalizeFmacExactResult: flags (and the stored value) of a lane whose
    // float result is zero, denormal, infinite/NaN or exactly +-FLT_MAX, from
    // the exact result computed in double (long double on this target).
    static VU1AOT_INLINE uint32_t exactFlags(float &value, double exact)
    {
        const bool negative = std::signbit(exact);
        const double magnitude = std::fabs(exact);
        uint32_t flags = negative ? 0x2u : 0u;
        const uint32_t sign = negative ? 0x80000000u : 0u;
        if (magnitude == 0.0)
        {
            flags |= 0x1u;
            value = fromBits(sign);
        }
        else if (magnitude > static_cast<double>(std::numeric_limits<float>::max()))
        {
            flags |= 0x8u;
            value = fromBits(sign | 0x7F7FFFFFu);
        }
        else if (magnitude < static_cast<double>(std::numeric_limits<float>::min()))
        {
            flags |= 0x5u;
            value = fromBits(sign);
        }
        return flags;
    }

    // applyFmacDest / applyFmacDestAcc: flags of each written lane (sign only
    // for an ordinary float below FLT_MAX, else from the exact result, as
    // normalizeFmacResult does), queued with the FMAC latency, then the
    // masked write.
    // fmacOut without the queue: the flags go back to the translated block.
    struct FmacFlags
    {
        uint32_t mac;
        uint32_t status;
        uint32_t sticky;
    };
    template <uint8_t Dest, typename Exact>
    static VU1AOT_INLINE FmacFlags fmacOutFlags(float *dst, float *result, const Exact &exact, uint32_t sticky)
    {
        uint32_t mac = 0u;
        uint32_t status = 0u;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            const uint32_t lane = 8u >> c;
            if ((Dest & lane) == 0u)
                continue;
            const uint32_t b = bits(result[c]);
            const uint32_t exponent = (b >> 23) & 0xFFu;
            uint32_t flags;
            if (exponent != 0u && exponent != 0xFFu && (b & 0x7FFFFFFFu) != 0x7F7FFFFFu)
                flags = (b & 0x80000000u) != 0u ? 0x2u : 0u;
            else
                flags = exactFlags(result[c], exact(c));
            if (flags & 0x1u)
                mac |= lane;
            if (flags & 0x2u)
                mac |= lane << 4;
            if (flags & 0x4u)
                mac |= lane << 8;
            if (flags & 0x8u)
                mac |= lane << 12;
            status |= flags;
        }
        applyDest<Dest>(dst, result);
        return FmacFlags{mac, status, sticky};
    }

    template <uint8_t Dest, typename Exact>
    static VU1AOT_INLINE void fmacOut(V &vu, float *dst, float *result, const Exact &exact, uint32_t sticky)
    {
        uint32_t mac = 0u;
        uint32_t status = 0u;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            const uint32_t lane = 8u >> c;
            if ((Dest & lane) == 0u)
                continue;
            const uint32_t b = bits(result[c]);
            const uint32_t exponent = (b >> 23) & 0xFFu;
            uint32_t flags;
            if (exponent != 0u && exponent != 0xFFu && (b & 0x7FFFFFFFu) != 0x7F7FFFFFu)
                flags = (b & 0x80000000u) != 0u ? 0x2u : 0u;
            else
                flags = exactFlags(result[c], exact(c));
            if (flags & 0x1u)
                mac |= lane;
            if (flags & 0x2u)
                mac |= lane << 4;
            if (flags & 0x4u)
                mac |= lane << 8;
            if (flags & 0x8u)
                mac |= lane << 12;
            status |= flags;
        }
        pushFmacFlags(vu, mac, status, sticky);
        applyDest<Dest>(dst, result);
    }

    // calculateFmacProductSticky for one product-sum instruction: left/right
    // are the normalised product operands of each lane.
    template <uint8_t Dest>
    static VU1AOT_INLINE uint32_t prodSticky(const V &vu, const float *left, const float *right)
    {
        uint32_t sticky = 0u;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((Dest & (8u >> c)) == 0u)
                continue;
            const uint32_t lb = bits(left[c]);
            const uint32_t rb = bits(right[c]);
            const uint32_t signFlag = ((lb ^ rb) & 0x80000000u) != 0u ? 0x2u : 0u;
            const int le = static_cast<int>((lb >> 23) & 0xFFu);
            const int re = static_cast<int>((rb >> 23) & 0xFFu);
            if (le == 0 || re == 0)
            {
                sticky |= 0x1u | signFlag;
                continue;
            }
            const int exponentSum = (le - 127) + (re - 127);
            if (exponentSum >= -126 && exponentSum <= 125)
            {
                sticky |= signFlag;
                continue;
            }
            float product = left[c] * right[c];
            const long double exact = static_cast<long double>(left[c]) * static_cast<long double>(right[c]);
            sticky |= vu.normalizeFmacExactResult(product, exact) & 0xFu;
        }
        return sticky;
    }

    // vuFloatToInt (FTOIx).
    static VU1AOT_INLINE int32_t ftoi(float value, float scale)
    {
        const double scaled = static_cast<double>(value) * static_cast<double>(scale);
        if (scaled >= static_cast<double>(std::numeric_limits<int32_t>::max()))
            return std::numeric_limits<int32_t>::max();
        if (scaled <= static_cast<double>(std::numeric_limits<int32_t>::min()))
            return std::numeric_limits<int32_t>::min();
        return static_cast<int32_t>(scaled);
    }

    // CLIP (upper special 0x1F): judge fs.xyz against |ft.w|.
    static VU1AOT_INLINE void clip(V &vu, uint8_t fs, uint8_t ft)
    {
        const uint32_t wBits = bits(vu.m_state.vf[ft][3]);
        const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
        const auto exceeds = [limit](float value, uint32_t signMask)
        {
            const int32_t ordered = static_cast<int32_t>(bits(value) ^ signMask);
            return ordered > limit;
        };
        uint32_t flags = 0u;
        const float *v = vu.m_state.vf[fs];
        if (exceeds(v[0], 0x00000000u)) flags |= 0x01u;
        if (exceeds(v[0], 0x80000000u)) flags |= 0x02u;
        if (exceeds(v[1], 0x00000000u)) flags |= 0x04u;
        if (exceeds(v[1], 0x80000000u)) flags |= 0x08u;
        if (exceeds(v[2], 0x00000000u)) flags |= 0x10u;
        if (exceeds(v[2], 0x80000000u)) flags |= 0x20u;
        vu.queueClip(flags);
    }

    // queueStore.
    static VU1AOT_INLINE void store(V &vu, uint32_t address, const uint32_t words[4], uint8_t laneMask)
    {
        if (vu.m_storeCount >= V::kMaxPendingStores)
        {
            vu.reportReservedInstruction(false, 0xFFFFFFFCu);
            return;
        }
        V::PendingStore &st = vu.m_storePipeline[(vu.m_storeHead + vu.m_storeCount) & (V::kMaxPendingStores - 1u)];
        ++vu.m_storeCount;
        st.valid = true;
        st.readyCycle = vu.m_cycle + 1u;
        vu.noteCommitCycle(st.readyCycle);
        st.address = address;
        st.laneMask = laneMask;
        std::copy(words, words + 4, st.words.begin());
    }

    static VU1AOT_INLINE void storeVf(V &vu, uint32_t address, const float *value, uint8_t laneMask)
    {
        uint32_t words[4];
        std::memcpy(words, value, sizeof(words));
        store(vu, address, words, laneMask);
    }

    static VU1AOT_INLINE void storeVi(V &vu, uint32_t address, int32_t value, uint8_t laneMask)
    {
        const uint32_t v = static_cast<uint32_t>(static_cast<uint16_t>(value & 0xFFFF));
        const uint32_t words[4] = {v, v, v, v};
        store(vu, address, words, laneMask);
    }

    // DIV / SQRT / RSQRT (lower special 0x38..0x3A).
    static VU1AOT_INLINE void div(V &vu, float numIn, float denIn)
    {
        const float num = N(numIn);
        const float den = N(denIn);
        uint32_t statusDi = 0u;
        float result;
        if (den == 0.0f)
        {
            statusDi = num == 0.0f ? 0x10u : 0x20u;
            result = std::signbit(num) != std::signbit(den) ? -std::numeric_limits<float>::max()
                                                            : std::numeric_limits<float>::max();
        }
        else
            result = num / den;
        uint32_t ignored = 0u;
        result = vu.normalizeResult(result, ignored);
        vu.queueQ(result, 7u, statusDi);
    }
    static VU1AOT_INLINE void sqrt(V &vu, float valueIn)
    {
        const float value = N(valueIn);
        vu.queueQ(std::sqrt(std::fabs(value)), 7u, value < 0.0f ? 0x10u : 0u);
    }
    static VU1AOT_INLINE void rsqrt(V &vu, float numIn, float radIn)
    {
        const float num = N(numIn);
        const float radicand = N(radIn);
        const float den = std::sqrt(std::fabs(radicand));
        uint32_t statusDi = radicand < 0.0f ? 0x10u : 0u;
        float result = 0.0f;
        if (den != 0.0f)
            result = num / den;
        else
        {
            statusDi = num == 0.0f ? 0x10u : 0x20u;
            result = std::signbit(num) ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
        }
        uint32_t ignored = 0u;
        result = vu.normalizeResult(result, ignored);
        vu.queueQ(result, 13u, statusDi);
    }

    // Runs a rarely taken path out of line (its body is compiled into a cold
    // function), keeping the hot translated code compact.
    template <typename Fn>
    static __attribute__((noinline, cold)) void cold(const Fn &fn)
    {
        fn();
    }

    // cold, for a path that returns a value.
    template <typename Fn>
    static __attribute__((noinline, cold)) auto coldValue(const Fn &fn) -> decltype(fn())
    {
        return fn();
    }

    // Anything rarely used goes through the interpreter's own code.
    static __attribute__((noinline)) void lowerSlow(V &vu, uint32_t lower, uint32_t upper)
    {
        vu.execLower(lower, vu.m_activeVuData, vu.m_activeVuDataSize, *vu.m_activeGs, vu.m_activeMemory, upper);
    }
    static __attribute__((noinline)) void upperSlow(V &vu, uint32_t upper)
    {
        vu.execUpper(upper);
    }
};

#endif

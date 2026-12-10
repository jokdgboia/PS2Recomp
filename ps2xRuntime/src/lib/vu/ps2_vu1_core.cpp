#include <atomic>
#include <array>
#include <vector>
#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "ps2_vu1_aot_state.h"

double ps2xHostSeconds(); // ps2_pad.cpp

namespace
{
    // PS2X_VU1TRACE=<seconds>: trace the first VU1 program started after that
    // many seconds (start state, input memory, then every instruction pair
    // with the registers it writes). Diagnostic; at most 6000 lines.
    bool s_vuTraceActive = false;
    bool s_vuTraceDone = false;
    uint32_t s_vuTraceLines = 0u;

    double vuTraceStart()
    {
        static const double start = []()
        {
            const char *text = std::getenv("PS2X_VU1TRACE");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        return start;
    }

    void traceQuad(const char *label, uint32_t index, const uint8_t *data)
    {
        uint32_t w[4];
        float f[4];
        std::memcpy(w, data, sizeof(w));
        std::memcpy(f, data, sizeof(f));
        std::fprintf(stderr, "[vu1trace] %s %4u: %08x %08x %08x %08x  (%g %g %g %g)\n", label, index, w[0], w[1], w[2], w[3], f[0], f[1], f[2], f[3]);
    }
}

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <ps2_log.h>

namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }
}

void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (reg == 0u || lanes == 0u)
        return;
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    reset();
}

void VU1Interpreter::resetScheduler()
{
    m_flagPipeline = {};
    m_flagHead = 0u;
    m_flagCount = 0u;
    m_storeHead = 0u;
    m_storeCount = 0u;
    m_vfQueued = 0u;
    m_viQueued = 0u;
    m_accQueued = 0u;
    m_nextCommitCycle = UINT64_MAX;
    m_fdiv = {};
    m_efu = {};
    m_storePipeline = {};
    m_vfWritePipeline = {};
    m_viWritePipeline = {};
    m_accWritePipeline = {};
    {
        // Only the bookkeeping: the 64 KB packet buffer is always written
        // before it is read, and clearing it on every kick cost real time.
        m_xgkick.sourceAddress = 0u;
        m_xgkick.totalBytes = 0u;
        m_xgkick.copiedBytes = 0u;
        m_xgkick.currentTagEnd = 0u;
        m_xgkick.cycleCredit = 0u;
        m_xgkick.issueCycle = 0u;
        m_xgkick.active = false;
        m_xgkick.currentTagEop = false;
    }
    m_vfReady = {};
    m_vfReadyMax = {};
    m_viReady = {};
    m_accReady = {};
    m_accReadyMax = 0;
    m_vfLatestWrite = {};
    m_viLatestWrite = {};
    m_accLatestWrite = {};
    m_nextWriteSequence = 0;
    m_efuResourceReady = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeOperand(float value) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    if (exponent == 0u)
    {
        bits &= 0x80000000u;
    }
    else if (exponent == 0xFFu)
    {
        bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
    }
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        // A normal result below FLT_MAX means the exact value was neither
        // zero, nor beyond FLT_MAX, nor below FLT_MIN (results are rounded
        // toward zero), so only its sign flag applies and it stays as is.
        uint32_t resultBits;
        std::memcpy(&resultBits, &result[component], sizeof(resultBits));
        const uint32_t resultExponent = (resultBits >> 23) & 0xFFu;
        if (resultExponent != 0u && resultExponent != 0xFFu && (resultBits & 0x7FFFFFFFu) != 0x7F7FFFFFu)
        {
            laneFlags[component] = (resultBits & 0x80000000u) != 0u ? 0x2u : 0u;
            continue;
        }

        long double exactResult = 0.0L;
        if (calculateFmacExactResult(component, exactResult))
        {
            laneFlags[component] = normalizeFmacExactResult(result[component], exactResult);
            continue;
        }

        uint32_t flags = 0u;
        result[component] = normalizeResult(result[component], flags);
        laneFlags[component] = static_cast<uint8_t>(flags);
    }
}

bool VU1Interpreter::calculateFmacExactResult(uint32_t component,
                                               long double &result) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu
                                ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu))
                                : 0xFFu;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    const auto operand = [this](float value)
    {
        return static_cast<long double>(normalizeOperand(value));
    };
    const auto vs = [&](uint32_t lane)
    {
        return operand(m_state.vf[fs][lane]);
    };
    const auto vt = [&](uint32_t lane)
    {
        return operand(m_state.vf[ft][lane]);
    };
    const auto acc = [&](uint32_t lane)
    {
        return operand(m_state.acc[lane]);
    };

    const long double q = operand(m_state.q);
    const long double i = operand(m_state.i);

    if (op < 0x3Cu)
    {
        if (op <= 0x03u)
            result = vs(component) + vt(op & 3u);
        else if (op <= 0x07u)
            result = vs(component) - vt(op & 3u);
        else if (op <= 0x0Bu)
            result = acc(component) + vs(component) * vt(op & 3u);
        else if (op <= 0x0Fu)
            result = acc(component) - vs(component) * vt(op & 3u);
        else if (op >= 0x18u && op <= 0x1Bu)
            result = vs(component) * vt(op & 3u);
        else
        {
            switch (op)
            {
            case 0x1Cu:
                result = vs(component) * q;
                break;
            case 0x1Eu:
                result = vs(component) * i;
                break;
            case 0x20u:
                result = vs(component) + q;
                break;
            case 0x21u:
                result = acc(component) + vs(component) * q;
                break;
            case 0x22u:
                result = vs(component) + i;
                break;
            case 0x23u:
                result = acc(component) + vs(component) * i;
                break;
            case 0x24u:
                result = vs(component) - q;
                break;
            case 0x25u:
                result = acc(component) - vs(component) * q;
                break;
            case 0x26u:
                result = vs(component) - i;
                break;
            case 0x27u:
                result = acc(component) - vs(component) * i;
                break;
            case 0x28u:
                result = vs(component) + vt(component);
                break;
            case 0x29u:
                result = acc(component) + vs(component) * vt(component);
                break;
            case 0x2Au:
                result = vs(component) * vt(component);
                break;
            case 0x2Cu:
                result = vs(component) - vt(component);
                break;
            case 0x2Du:
                result = acc(component) - vs(component) * vt(component);
                break;
            case 0x2Eu:
            {
                static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
                static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
                result = component == 3u
                             ? 0.0L
                             : acc(component) - vs(left[component]) * vt(right[component]);
                break;
            }
            default:
                return false;
            }
        }
        return true;
    }

    if (special <= 0x03u)
        result = vs(component) + vt(special & 3u);
    else if (special <= 0x07u)
        result = vs(component) - vt(special & 3u);
    else if (special <= 0x0Bu)
        result = acc(component) + vs(component) * vt(special & 3u);
    else if (special <= 0x0Fu)
        result = acc(component) - vs(component) * vt(special & 3u);
    else if (special >= 0x18u && special <= 0x1Bu)
        result = vs(component) * vt(special & 3u);
    else
    {
        switch (special)
        {
        case 0x1Cu:
            result = vs(component) * q;
            break;
        case 0x1Eu:
            result = vs(component) * i;
            break;
        case 0x20u:
            result = vs(component) + q;
            break;
        case 0x21u:
            result = acc(component) + vs(component) * q;
            break;
        case 0x22u:
            result = vs(component) + i;
            break;
        case 0x23u:
            result = acc(component) + vs(component) * i;
            break;
        case 0x24u:
            result = vs(component) - q;
            break;
        case 0x25u:
            result = acc(component) - vs(component) * q;
            break;
        case 0x26u:
            result = vs(component) - i;
            break;
        case 0x27u:
            result = acc(component) - vs(component) * i;
            break;
        case 0x28u:
            result = vs(component) + vt(component);
            break;
        case 0x29u:
            result = acc(component) + vs(component) * vt(component);
            break;
        case 0x2Au:
            result = vs(component) * vt(component);
            break;
        case 0x2Cu:
            result = vs(component) - vt(component);
            break;
        case 0x2Du:
            result = acc(component) - vs(component) * vt(component);
            break;
        case 0x2Eu:
        {
            static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
            result = component == 3u
                         ? 0.0L
                         : vs(left[component]) * vt(right[component]);
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

uint8_t VU1Interpreter::normalizeFmacExactResult(float &value,
                                                  long double exactResult) const
{
    const bool negative = std::signbit(exactResult);
    const long double magnitude = std::fabs(exactResult);
    const long double maximum = static_cast<long double>(std::numeric_limits<float>::max());
    const long double minimum = static_cast<long double>(std::numeric_limits<float>::min());
    uint8_t flags = negative ? 0x2u : 0u;

    uint32_t bits = negative ? 0x80000000u : 0u;
    if (magnitude == 0.0L)
    {
        flags |= 0x1u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude > maximum)
    {
        flags |= 0x8u;
        bits |= 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude < minimum)
    {
        flags |= 0x5u;
        std::memcpy(&value, &bits, sizeof(value));
    }

    return flags;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    uint32_t extraSticky = 0u;
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : 0xFFu;
    // Product-sum instructions: MADD/MSUB (bc, q, i, full), OPMSUB, and the
    // ACC-destination forms of MADD/MSUB.
    static constexpr auto kProductSum = []()
    {
        std::array<bool, 64 + 128> table{};
        for (uint32_t i = 0x08u; i <= 0x0Fu; ++i)
            table[i] = table[64u + i] = true;
        for (uint32_t i : {0x21u, 0x23u, 0x25u, 0x27u, 0x29u, 0x2Du})
            table[i] = table[64u + i] = true;
        table[0x2Eu] = true; // OPMSUB (OPMULA, special 0x2E, has no sum)
        return table;
    }();
    const bool productSum = op < 0x3Cu ? kProductSum[op] : kProductSum[64u + (special & 0x7Fu)];
    if (!productSum)
        return 0u;

    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const uint8_t leftComponent = op == 0x2Eu ? crossLeft[component] : static_cast<uint8_t>(component);
        const float left = normalizeOperand(m_state.vf[fs][leftComponent]);
        float right = 0.0f;
        if ((op >= 0x08u && op <= 0x0Fu) || (special >= 0x08u && special <= 0x0Fu))
        {
            right = normalizeOperand(m_state.vf[ft][(op >= 0x08u && op <= 0x0Fu ? op : special) & 3u]);
        }
        else if (op == 0x21u || op == 0x25u || special == 0x21u || special == 0x25u)
        {
            right = normalizeOperand(m_state.q);
        }
        else if (op == 0x23u || op == 0x27u || special == 0x23u || special == 0x27u)
        {
            right = normalizeOperand(m_state.i);
        }
        else if (op == 0x2Eu)
        {
            right = normalizeOperand(m_state.vf[ft][crossRight[component]]);
        }
        else
        {
            right = normalizeOperand(m_state.vf[ft][component]);
        }

        // Operands are normalised (no denormals, infinities or NaNs). When
        // the exponents keep the product inside [FLT_MIN, FLT_MAX) its flags
        // are just zero (one operand zero) and sign (XOR of the signs).
        {
            uint32_t leftBits;
            uint32_t rightBits;
            std::memcpy(&leftBits, &left, sizeof(leftBits));
            std::memcpy(&rightBits, &right, sizeof(rightBits));
            const uint32_t signFlag = ((leftBits ^ rightBits) & 0x80000000u) != 0u ? 0x2u : 0u;
            const int leftExponent = static_cast<int>((leftBits >> 23) & 0xFFu);
            const int rightExponent = static_cast<int>((rightBits >> 23) & 0xFFu);
            if (leftExponent == 0 || rightExponent == 0)
            {
                extraSticky |= 0x1u | signFlag;
                continue;
            }
            const int exponentSum = (leftExponent - 127) + (rightExponent - 127);
            if (exponentSum >= -126 && exponentSum <= 125)
            {
                extraSticky |= signFlag;
                continue;
            }
        }
        float product = left * right;
        const long double exactProduct = static_cast<long double>(left) * static_cast<long double>(right);
        const uint8_t productFlags = normalizeFmacExactResult(product, exactProduct);
        // Product-sum instructions report Z/S/U/O from the add/subtract result
        // as current flags, while every product condition accumulates into the
        // corresponding sticky flag.
        extraSticky |= productFlags & 0xFu;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = pushFlagEntry();
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }

    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    noteCommitCycle(entry->readyCycle);
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
}

// Fast path of normalizeFmacResult + updateFmacFlags: when every written lane
// holds an ordinary float below FLT_MAX, its only flag is the sign, so the MAC
// and status flags follow directly from the sign bits. Returns false (nothing
// done) when any lane needs the exact path.
bool VU1Interpreter::queueFmacFlagsFast(const float *result, uint8_t dest)
{
    if (dest == 0u)
        return true; // no lanes: no flags, as updateFmacFlags
    uint32_t bits[4];
    std::memcpy(bits, result, sizeof(bits));
    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint32_t lane = 8u >> component;
        if ((dest & lane) == 0u)
            continue;
        const uint32_t exponent = (bits[component] >> 23) & 0xFFu;
        if (exponent == 0u || exponent == 0xFFu || (bits[component] & 0x7FFFFFFFu) == 0x7F7FFFFFu)
            return false;
        if ((bits[component] & 0x80000000u) != 0u)
        {
            mac |= lane << 4;
            status |= 0x2u;
        }
    }
    const uint32_t extraSticky = calculateFmacProductSticky(dest);
    FlagPipelineEntry *entry = pushFlagEntry();
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return true;
    }
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    noteCommitCycle(entry->readyCycle);
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
    return true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    if (!queueFmacFlagsFast(result, dest))
    {
        uint8_t laneFlags[4]{};
        normalizeFmacResult(result, dest, laneFlags);
        updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    }
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    if (!queueFmacFlagsFast(result, dest))
    {
        uint8_t laneFlags[4]{};
        normalizeFmacResult(result, dest, laneFlags);
        updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    }
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (uint32_t i = 0; i < m_flagCount; ++i)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + i) & (kMaxFlagEntries - 1u)];
        if (entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    FlagPipelineEntry *entry = pushFlagEntry();
    if (!entry)
    {
        reportReservedInstruction(false, 0xFFFFFFFEu);
        return;
    }
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    noteCommitCycle(entry->readyCycle);
    entry->status = static_cast<uint32_t>(immediate) & 0xFC0u;
    entry->writesSticky = true;
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    FlagPipelineEntry *entry = pushFlagEntry();
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFDu);
        return;
    }
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    noteCommitCycle(entry->readyCycle);
    entry->clip = m_workingClip;
    entry->writesClip = true;
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (uint32_t i = 0; i < m_flagCount; ++i)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + i) & (kMaxFlagEntries - 1u)];
        if (entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    FlagPipelineEntry *entry = pushFlagEntry();
    if (!entry)
    {
        reportReservedInstruction(false, 0xFFFFFFFAu);
        return;
    }
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    noteCommitCycle(entry->readyCycle);
    entry->clip = m_workingClip;
    entry->writesClip = true;
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    noteCommitCycle(m_fdiv.readyCycle);
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            noteCommitCycle(entry.readyCycle);
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

void VU1Interpreter::queueStore(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    // Every store becomes visible one cycle after issue, so the queue is a
    // FIFO: entries become ready in the order they were issued.
    if (m_storeCount >= kMaxPendingStores)
    {
        reportReservedInstruction(false, 0xFFFFFFFCu);
        return;
    }
    PendingStore &store = m_storePipeline[(m_storeHead + m_storeCount) & (kMaxPendingStores - 1u)];
    ++m_storeCount;
    store.valid = true;
    store.readyCycle = m_cycle + 1u;
    noteCommitCycle(store.readyCycle);
    store.address = address;
    store.laneMask = laneMask;
    std::copy(words, words + 4, store.words.begin());
}

void VU1Interpreter::queueVfWrite(uint8_t reg, uint8_t laneMask,
                                  const float value[4], uint32_t latency)
{
    if (reg == 0u || laneMask == 0u)
        return;
    for (PendingVfWrite &write : m_vfWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            ++m_vfQueued;
            write.readyCycle = m_cycle + latency;
            noteCommitCycle(write.readyCycle);
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_vfLatestWrite[reg][component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF7u);
}

void VU1Interpreter::queueViWrite(uint8_t reg, int32_t value, uint32_t latency)
{
    if (reg == 0u)
        return;
    for (PendingViWrite &write : m_viWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            ++m_viQueued;
            write.readyCycle = m_cycle + latency;
            noteCommitCycle(write.readyCycle);
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.value = value;
            m_viLatestWrite[reg] = write.sequence;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF6u);
}

void VU1Interpreter::queueAccWrite(uint8_t laneMask, const float value[4], uint32_t latency)
{
    if (laneMask == 0u)
        return;
    for (PendingAccWrite &write : m_accWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            ++m_accQueued;
            write.readyCycle = m_cycle + latency;
            noteCommitCycle(write.readyCycle);
            write.sequence = ++m_nextWriteSequence;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_accLatestWrite[component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFF5u);
}

void VU1Interpreter::commitReadyPipelines()
{
    // Nothing becomes visible before the earliest queued ready cycle.
    if (m_cycle < m_nextCommitCycle)
        return;
    uint64_t next = UINT64_MAX;
    auto pending = [&](uint64_t readyCycle)
    {
        if (readyCycle > m_cycle)
        {
            next = std::min(next, readyCycle);
            return true;
        }
        return false;
    };

    // Flag results all have the FMAC latency, so they become ready in issue
    // order: pop from the front of the ring.
    while (m_flagCount != 0u)
    {
        FlagPipelineEntry &entry = m_flagPipeline[m_flagHead];
        if (pending(entry.readyCycle))
            break;

        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
        {
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        }
        if (entry.writesClip)
            m_state.clip = entry.clip;
        entry = {};
        m_flagHead = (m_flagHead + 1u) & (kMaxFlagEntries - 1u);
        --m_flagCount;
    }

    if (m_fdiv.valid && !pending(m_fdiv.readyCycle))
    {
        m_state.q = m_fdiv.value;
        const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
        m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
        m_fdiv = {};
    }

    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (entry.valid && !pending(entry.readyCycle))
        {
            m_state.p = entry.value;
            entry = {};
        }
    }

    while (m_storeCount != 0u)
    {
        PendingStore &store = m_storePipeline[m_storeHead];
        if (pending(store.readyCycle))
            break;
        if (m_activeVuData && store.address + 16u <= m_activeVuDataSize)
        {
            if (m_aot && m_aot->storeLog)
            {
                AotState::StoreUndo undo;
                undo.address = store.address;
                std::memcpy(undo.old, m_activeVuData + store.address, sizeof(undo.old));
                m_aot->storeLog->push_back(undo);
            }
            uint32_t oldWords[4]{};
            std::memcpy(oldWords, m_activeVuData + store.address, sizeof(oldWords));
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((store.laneMask & laneForComponent(component)) != 0u)
                    oldWords[component] = store.words[component];
            }
            std::memcpy(m_activeVuData + store.address, oldWords, sizeof(oldWords));
        }
        store = {};
        m_storeHead = (m_storeHead + 1u) & (kMaxPendingStores - 1u);
        --m_storeCount;
    }

    if (m_vfQueued != 0u)
    {
        for (PendingVfWrite &write : m_vfWritePipeline)
        {
            if (!write.valid || pending(write.readyCycle))
                continue;
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((write.laneMask & laneForComponent(component)) != 0u &&
                    m_vfLatestWrite[write.reg][component] == write.sequence)
                {
                    m_state.vf[write.reg][component] = write.value[component];
                }
            }
            write = {};
            --m_vfQueued;
        }
    }

    if (m_viQueued != 0u)
    {
        for (PendingViWrite &write : m_viWritePipeline)
        {
            if (!write.valid || pending(write.readyCycle))
                continue;
            if (m_viLatestWrite[write.reg] == write.sequence)
                m_state.vi[write.reg] = static_cast<int16_t>(write.value);
            write = {};
            --m_viQueued;
        }
    }

    if (m_accQueued != 0u)
    {
        for (PendingAccWrite &write : m_accWritePipeline)
        {
            if (!write.valid || pending(write.readyCycle))
                continue;
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((write.laneMask & laneForComponent(component)) != 0u &&
                    m_accLatestWrite[component] == write.sequence)
                {
                    m_state.acc[component] = write.value[component];
                }
            }
            write = {};
            --m_accQueued;
        }
    }
    m_nextCommitCycle = next;
}

void VU1Interpreter::progressXgkick()
{
    progressXgkickCycles(1u);
}

// PATH1 (XGKICK) for `cycles` cycles: one qword every two cycles, exactly the
// copies (and the same final credit) of that many per-cycle calls. Translated
// blocks batch it up to the points where it matters (Vu1Aot::xgCatchUp).
void VU1Interpreter::progressXgkickCycles(uint64_t cycles)
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    for (; cycles != 0u && m_xgkick.active; --cycles)
    {
        ++m_xgkick.cycleCredit;
        while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
        {
            m_xgkick.cycleCredit -= 2u;
            if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }

            const uint32_t qwordOffset = m_xgkick.copiedBytes;
            const uint32_t firstSource = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) % m_activeVuDataSize;
            if (firstSource + 16u <= m_activeVuDataSize)
            {
                std::memcpy(m_xgkick.packet.data() + m_xgkick.copiedBytes, m_activeVuData + firstSource, 16u);
            }
            else
            {
                for (uint32_t i = 0; i < 16u; ++i)
                {
                    const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) % m_activeVuDataSize;
                    m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
                }
            }
            m_xgkick.copiedBytes += 16u;

            if (m_xgkick.currentTagEnd == 0u)
            {
                uint64_t tagLo = 0;
                std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
                const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
                const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
                uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
                if (nreg == 0u)
                    nreg = 16u;

                uint64_t tagBytes = 16u;
                if (format == 0u)
                    tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
                else if (format == 1u)
                    tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
                else if (format == 2u || format == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                    tagBytes += static_cast<uint64_t>(nloop) * 16u;
                else
                {
                    reportReservedInstruction(false, 0xFFFFFFF8u);
                    m_xgkick.active = false;
                    return;
                }

                if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
                {
                    reportReservedInstruction(false, 0xFFFFFFFBu);
                    m_xgkick.active = false;
                    return;
                }
                m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
                m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
                if (m_xgkick.currentTagEop)
                    m_xgkick.totalBytes = m_xgkick.currentTagEnd;
            }

            if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
            {
                if (m_xgkick.currentTagEop)
                    finishXgkick();
                else
                {
                    // The next transferred qword is another GIFtag.
                    m_xgkick.currentTagEnd = 0u;
                    m_xgkick.currentTagEop = false;
                }
            }
        }
    }
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    if (m_aot && m_aot->gifCapture)
    {
        // Check mode: keep a copy of the packet (and drop it when suppressed).
        std::vector<uint8_t> &capture = *m_aot->gifCapture;
        const uint32_t size = m_xgkick.totalBytes;
        const uint8_t *sizeBytes = reinterpret_cast<const uint8_t *>(&size);
        capture.insert(capture.end(), sizeBytes, sizeBytes + sizeof(size));
        capture.insert(capture.end(), m_xgkick.packet.data(), m_xgkick.packet.data() + size);
        if (m_aot->gifSuppress)
        {
            m_xgkick.active = false;
            return;
        }
    }

    if (m_activeMemory)
    {
        {
            // PS2X_DUMPXGKICK=<seconds>: after that many seconds since start,
            // print the first 24 quadwords of the next 3 VU1 output packets.
            static const double s_dumpAfter = []()
            {
                const char *text = std::getenv("PS2X_DUMPXGKICK");
                return text ? std::strtod(text, nullptr) : -1.0;
            }();
            static uint32_t s_dumped = 0u;
            if (s_dumpAfter >= 0.0 && s_dumped < 3u && ps2xHostSeconds() >= s_dumpAfter)
            {
                ++s_dumped;
                const uint32_t quads = std::min<uint32_t>(m_xgkick.totalBytes / 16u, 24u);
                std::fprintf(stderr, "[xgkick] packet %u bytes=%u\n", s_dumped, m_xgkick.totalBytes);
                for (uint32_t q = 0; q < quads; ++q)
                {
                    uint32_t w[4];
                    std::memcpy(w, m_xgkick.packet.data() + q * 16u, sizeof(w));
                    float f[4];
                    std::memcpy(f, w, sizeof(f));
                    std::fprintf(stderr, "[xgkick]  %2u: %08x %08x %08x %08x  (%g %g %g %g)\n", q, w[0], w[1], w[2], w[3], f[0], f[1], f[2], f[3]);
                }
            }
        }
        {
            // PS2X_DUMPPRIM=<hex PRIM>: print (twice) the whole VU1 output
            // packet whose first GIF tag sets PRIM to that value.
            static const long s_dumpPrim = []()
            {
                const char *text = std::getenv("PS2X_DUMPPRIM");
                return text ? std::strtol(text, nullptr, 16) : -1L;
            }();
            static uint32_t s_primDumped = 0u;
            if (s_dumpPrim >= 0 && s_primDumped < 2u && m_xgkick.totalBytes >= 16u)
            {
                uint64_t tagLo = 0;
                std::memcpy(&tagLo, m_xgkick.packet.data(), sizeof(tagLo));
                const bool pre = ((tagLo >> 46) & 1u) != 0u;
                if (pre && static_cast<long>((tagLo >> 47) & 0x7FFu) == s_dumpPrim)
                {
                    ++s_primDumped;
                    const uint32_t quads = std::min<uint32_t>(m_xgkick.totalBytes / 16u, 40u);
                    std::fprintf(stderr, "[primdump] packet bytes=%u pc=0x%x\n", m_xgkick.totalBytes, m_state.pc);
                    for (uint32_t q = 0; q < quads; ++q)
                    {
                        uint32_t w[4];
                        std::memcpy(w, m_xgkick.packet.data() + q * 16u, sizeof(w));
                        float f[4];
                        std::memcpy(f, w, sizeof(f));
                        std::fprintf(stderr, "[primdump]  %2u: %08x %08x %08x %08x  (%g %g %g %g)\n", q, w[0], w[1], w[2], w[3], f[0], f[1], f[2], f[3]);
                    }
                }
            }
        }
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.totalBytes);
    }
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    {
        // Only the bookkeeping: the 64 KB packet buffer is always written
        // before it is read, and clearing it on every kick cost real time.
        m_xgkick.sourceAddress = 0u;
        m_xgkick.totalBytes = 0u;
        m_xgkick.copiedBytes = 0u;
        m_xgkick.currentTagEnd = 0u;
        m_xgkick.cycleCredit = 0u;
        m_xgkick.issueCycle = 0u;
        m_xgkick.active = false;
        m_xgkick.currentTagEop = false;
    }
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
}

void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    m_state.cycles = m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    if (m_cycle >= m_nextCommitCycle)
        commitReadyPipelines();
    if (m_xgkick.active)
        progressXgkick();
}

void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
        advanceOneCycle();
}

bool VU1Interpreter::pipelinesPending() const
{
    if (m_fdiv.valid || m_xgkick.active)
        return true;
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            return true;
    if (m_flagCount != 0u || m_storeCount != 0u)
        return true;
    for (const PendingVfWrite &write : m_vfWritePipeline)
        if (write.valid)
            return true;
    for (const PendingViWrite &write : m_viWritePipeline)
        if (write.valid)
            return true;
    for (const PendingAccWrite &write : m_accWritePipeline)
        if (write.valid)
            return true;
    return false;
}

void VU1Interpreter::flushPipelines()
{
    while (pipelinesPending())
        advanceOneCycle();
}

uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    const InstructionUsage *usages[2] = {
        &decoded.upperUsage,
        &decoded.lowerUsage};
    for (const InstructionUsage *usage : usages)
    {
        if (!usage)
            continue;
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            // The latest ready cycle of any lane bounds the per-lane ones:
            // when it is not later, no lane of this register can stall.
            if (m_vfReadyMax[access.reg] <= ready)
                continue;
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((access.lanes & laneForComponent(component)) != 0u)
                    ready = std::max(ready, m_vfReady[access.reg][component]);
            }
        }
        for (uint32_t viMask = usage->viRead & 0xFFFEu; viMask != 0u; viMask &= viMask - 1u)
            ready = std::max(ready, m_viReady[static_cast<uint32_t>(__builtin_ctz(viMask))]);
        if (usage->accRead != 0u && m_accReadyMax > ready)
        {
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((usage->accRead & laneForComponent(component)) != 0u)
                    ready = std::max(ready, m_accReady[component]);
            }
        }
    }

    if (decoded.lowerUsage.pipeline == PipelineFdiv && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitQ && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerUsage.pipeline == PipelineXgkick && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u &&
        decoded.suppressedLowerVf != lowerWrite.reg)
    {
        const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                     ? decoded.lowerUsage.vfLatency
                                     : decoded.lowerUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((lowerWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[lowerWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[lowerWrite.reg] = std::max(m_vfReadyMax[lowerWrite.reg], m_cycle + latency);
    }

    const VfAccess upperWrite = decoded.upperUsage.vfWrite;
    if (upperWrite.reg != 0u)
    {
        const uint32_t latency = decoded.upperUsage.vfLatency != 0u
                                     ? decoded.upperUsage.vfLatency
                                     : decoded.upperUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((upperWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[upperWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[upperWrite.reg] = std::max(m_vfReadyMax[upperWrite.reg], m_cycle + latency);
    }

    if (const uint32_t viWrites = decoded.lowerUsage.viWrite & 0xFFFEu; viWrites != 0u)
    {
        const uint64_t viReady = m_cycle + (decoded.lowerUsage.viLatency != 0u ? decoded.lowerUsage.viLatency : decoded.lowerUsage.latency);
        for (uint32_t mask = viWrites; mask != 0u; mask &= mask - 1u)
            m_viReady[static_cast<uint32_t>(__builtin_ctz(mask))] = viReady;
    }
    if (decoded.upperUsage.accWrite != 0u)
    {
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((decoded.upperUsage.accWrite & laneForComponent(component)) != 0u)
                m_accReady[component] = m_cycle + kAccForwardLatency;
        }
        m_accReadyMax = std::max(m_accReadyMax, m_cycle + kAccForwardLatency);
    }
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x77:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x77:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7C:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x79:
            usage.latency = 29u;
            break;
        case 0x7D:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    decoded.iBit = (decoded.upper & 0x80000000u) != 0u;
    decoded.eBit = (decoded.upper & 0x40000000u) != 0u;
    decoded.mBit = (decoded.upper & 0x20000000u) != 0u;
    decoded.dBit = (decoded.upper & 0x10000000u) != 0u;
    decoded.tBit = (decoded.upper & 0x08000000u) != 0u;
    decoded.upperUsage = decodeUpperUsage(decoded.upper);
    if (!decoded.iBit)
        decoded.lowerUsage = decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = decoded.upperUsage.vfWrite.reg;
    if (upperWriteReg != 0u && (vfReadLanes(decoded.lowerUsage, upperWriteReg) != 0u || decoded.lowerUsage.vfWrite.reg == upperWriteReg))
    {
        decoded.upperVfShadowReg = upperWriteReg;
        if (decoded.lowerUsage.vfWrite.reg == upperWriteReg)
            decoded.suppressedLowerVf = upperWriteReg;
    }
    return decoded;
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    for (uint32_t i = 0; i < pairCount; ++i)
        m_decodedCodeCache[i] = decodeInstructionPair(vuCode, i * 8u);

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

const VU1Interpreter::DecodedInstructionPair &VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    if ((pc & 7u) != 0u)
        return m_decodedScratch = decodeInstructionPair(vuCode, pc);

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return m_decodedScratch = decodeInstructionPair(vuCode, pc);

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return m_decodedScratch = decodeInstructionPair(vuCode, pc);
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

namespace
{
    // How the current run started: S = execute (MSCAL), R = resume (MSCNT or
    // after a budget stop). Recorded with captured entry points.
    char s_runKind = 'S';

    // PS2X_VU1AOT=0: interpreter only. Translated blocks mirror the fast mode,
    // so exact mode (PS2X_VU1_EXACT=1) and tracing also use the interpreter.
    bool aotEnabledByEnv()
    {
        static const bool enabled = []()
        {
            const char *text = std::getenv("PS2X_VU1AOT");
            return !(text && text[0] == '0');
        }();
        return enabled;
    }

    bool vuFastModeByEnv()
    {
        // Default on; PS2X_VU1_EXACT=1 (or PS2X_VU1_FAST=0) goes back to the
        // delayed-write bookkeeping, e.g. to compare the two.
        static const bool fast = []()
        {
            const char *exact = std::getenv("PS2X_VU1_EXACT");
            const char *fastText = std::getenv("PS2X_VU1_FAST");
            if (exact && exact[0] == '1')
                return false;
            return !(fastText && fastText[0] == '0');
        }();
        return fast;
    }

    // PS2X_VU1AOT_CHECK=N: every Nth translated block also runs in the
    // interpreter from the same state; differences are logged and the
    // interpreter's result is kept. Diagnostic (slow).
    uint32_t aotCheckEvery()
    {
        static const uint32_t every = []()
        {
            const char *text = std::getenv("PS2X_VU1AOT_CHECK");
            return text ? static_cast<uint32_t>(std::max(1L, std::strtol(text, nullptr, 10))) : 0u;
        }();
        return every;
    }
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    // PS2X_VU1TRACE_ITOP=n: only trace a program started with that ITOP.
    static const long s_traceItop = []()
    {
        const char *text = std::getenv("PS2X_VU1TRACE_ITOP");
        return text ? std::strtol(text, nullptr, 10) : -1L;
    }();
    if (!s_vuTraceDone && !s_vuTraceActive && m_unit == Unit::VU1 && vuTraceStart() >= 0.0 &&
        ps2xHostSeconds() >= vuTraceStart() && (s_traceItop < 0 || static_cast<long>(itop) == s_traceItop))
    {
        s_vuTraceActive = true;
        std::fprintf(stderr, "[vu1trace] start pc=0x%x top=0x%x itop=0x%x vi=", startPC, top, itop);
        for (int r = 1; r < 16; ++r)
            std::fprintf(stderr, "%d ", m_state.vi[r]);
        std::fprintf(stderr, "\n");
        for (int r = 1; r < 32; ++r)
            std::fprintf(stderr, "[vu1trace] vf%02d = %g %g %g %g\n", r, m_state.vf[r][0], m_state.vf[r][1], m_state.vf[r][2], m_state.vf[r][3]);
        for (uint32_t q = 0; q < 32u && (q + 1u) * 16u <= dataSize; ++q)
            traceQuad("mem", q, vuData + q * 16u);
        for (uint32_t q = 0; q < 48u && (top + q + 1u) * 16u <= dataSize; ++q)
            traceQuad("top", top + q, vuData + (top + q) * 16u);
    }
    s_runKind = 'S';
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
    if (s_vuTraceActive && m_state.ebit)
    {
        s_vuTraceActive = false;
        s_vuTraceDone = true;
        std::fprintf(stderr, "[vu1trace] end\n");
    }
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    s_runKind = 'R';
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

// VU1 cycles run so far (the frame timeline logs them per DMA job).
std::atomic<uint64_t> g_vu1CyclesRun{0u};

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const int previousRoundingMode = std::fegetround();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    uint64_t budgetEnd = m_cycle + maxCycles;
    const uint64_t statsStartCycle = m_cycle;
    const uint32_t statsStartPc = m_state.pc;

    // The micro memory cannot change while a program runs (MPG uploads come
    // from VIF processing, which waits for the program), so validate the
    // decoded-instruction cache once here instead of on every pair.
    const DecodedInstructionPair *decodedCache = nullptr;
    uint64_t codeGeneration = 0u;
    bool decodedStale = false;
    if (memory != nullptr &&
        ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
         (m_unit == Unit::VU0 && vuCode == memory->getVU0Code())))
    {
        codeGeneration = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
        // Decoded lazily, on the first interpreted pair: with translated
        // blocks most programs never need it, and the game re-uploads
        // microcode hundreds of times a second.
        decodedStale = !m_decodedCodeCacheValid || m_cachedVuCode != vuCode || m_cachedMemory != memory ||
                       m_cachedCodeSize != codeSize || m_cachedCodeGeneration != codeGeneration;
        decodedCache = m_decodedCodeCache.data();
    }
    const uint32_t cachedPairs = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    const bool vuFast = vuFastModeByEnv();

    // Translated blocks (runtime/ps2_vu1_aot.h): VU1 code memory only.
    AotState *aot = nullptr;
    if (m_unit == Unit::VU1 && decodedCache && codeSize == 0x4000u && dataSize == 0x4000u)
    {
        if (g_vu1AotCapture)
        {
            vu1AotCaptureImage(vuCode, codeSize, codeGeneration);
            vu1AotCaptureEntry(m_state.pc, s_runKind);
        }
        if (aotEnabledByEnv() && vuFast && !s_vuTraceActive && vu1AotHaveBlocks())
        {
            if (!m_aot)
                m_aot = std::make_shared<AotState>();
            aot = m_aot.get();
        }
    }

    uint64_t statsPairs = 0u;
    uint64_t statsInterpPairs = 0u;
    bool programEnded = false;

    enum : int
    {
        kStepContinue = 0,
        kStepEnded = 1,
        kStepStop = 2
    };

    // One interpreted instruction pair.
    const auto stepPair = [&]() -> int
    {
        ++statsPairs;
        ++statsInterpPairs;
        if (m_cycle >= m_nextCommitCycle)
            commitReadyPipelines();
        if (m_state.pc + 8u > codeSize)
            return kStepStop;

        if (decodedStale)
        {
            rebuildDecodedCodeCache(vuCode, codeSize, memory, codeGeneration);
            decodedStale = false;
        }
        const uint32_t tracePc = m_state.pc;
        const uint32_t pairIndex = m_state.pc >> 3;
        const DecodedInstructionPair &decoded =
            (decodedCache && (m_state.pc & 7u) == 0u && pairIndex < cachedPairs)
                ? decodedCache[pairIndex]
                : getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
        if (decoded.upperUsage.reserved || decoded.lowerUsage.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            return kStepStop;
        }

        // PS2X_VU1OPSTATS=1: histogram of executed upper/lower opcodes,
        // printed every 10 s (VU1 only).
        {
            static const bool s_opStats = std::getenv("PS2X_VU1OPSTATS") != nullptr;
            if (s_opStats && m_unit == Unit::VU1)
            {
                static std::array<uint64_t, 256> s_upper{};
                static std::array<uint64_t, 512> s_lower{};
                static double s_lastPrint = 0.0;
                const uint32_t up = decoded.upper & 0x3Fu;
                const uint32_t upperKey = up >= 0x3Cu ? (0x40u | ((decoded.upper & 3u) | ((decoded.upper >> 4) & 0x7Cu))) : up;
                ++s_upper[upperKey & 0xFFu];
                uint32_t lowerKey = 0x1FFu;
                if (!decoded.iBit)
                {
                    const uint32_t lop = decoded.lower >> 25;
                    if (lop == 0x40u)
                    {
                        const uint32_t f = decoded.lower & 0x3Fu;
                        lowerKey = f >= 0x3Cu ? (0x100u | ((decoded.lower & 3u) | ((decoded.lower >> 4) & 0x7Cu))) : (0x80u | f);
                    }
                    else
                        lowerKey = lop;
                }
                ++s_lower[lowerKey & 0x1FFu];
                const double now = ps2xHostSeconds();
                if (now - s_lastPrint >= 10.0)
                {
                    s_lastPrint = now;
                    std::vector<std::pair<uint64_t, uint32_t>> ups, lows;
                    for (uint32_t i = 0; i < s_upper.size(); ++i)
                        if (s_upper[i]) ups.emplace_back(s_upper[i], i);
                    for (uint32_t i = 0; i < s_lower.size(); ++i)
                        if (s_lower[i]) lows.emplace_back(s_lower[i], i);
                    std::sort(ups.rbegin(), ups.rend());
                    std::sort(lows.rbegin(), lows.rend());
                    std::fprintf(stderr, "[vu1ops] upper:");
                    for (size_t i = 0; i < ups.size() && i < 24; ++i)
                        std::fprintf(stderr, " %02x=%llu", ups[i].second, (unsigned long long)ups[i].first);
                    std::fprintf(stderr, "\n[vu1ops] lower:");
                    for (size_t i = 0; i < lows.size() && i < 32; ++i)
                        std::fprintf(stderr, " %03x=%llu", lows[i].second, (unsigned long long)lows[i].first);
                    std::fprintf(stderr, "\n");
                    s_upper.fill(0);
                    s_lower.fill(0);
                }
            }
        }

        uint64_t readyCycle = calculatePairReadyCycle(decoded);
        while (readyCycle > m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                advanceTo(budgetEnd);
                break;
            }
            advanceTo(readyCycle);
            readyCycle = calculatePairReadyCycle(decoded);
        }
        if (m_cycle >= budgetEnd)
            return kStepStop;

        // Fast mode (default): commit VF/VI/ACC results at once. The VU stalls on
        // every read of a pending VF/VI/ACC result (calculatePairReadyCycle
        // models those stalls from the same latencies), so no instruction can
        // observe a result early or late; only the bookkeeping is skipped.
        // Flags, Q, P, stores and XGKICK keep their pipelines, so their
        // delayed visibility is unchanged.
        if (vuFast && !s_vuTraceActive)
        {
            uint8_t writtenVi = 0u;
            int32_t oldVi = 0;
            if (const uint32_t viWriteMask = decoded.lowerUsage.viWrite & 0xFFFEu; viWriteMask != 0u)
            {
                writtenVi = static_cast<uint8_t>(__builtin_ctz(viWriteMask));
                oldVi = m_state.vi[writtenVi];
            }
            if (decoded.iBit)
            {
                execUpper(decoded.upper);
                float immediate = 0.0f;
                std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
                m_state.i = normalizeOperand(immediate);
            }
            else if (decoded.upperVfShadowReg != 0u)
            {
                // The lower instruction reads (or also writes) the register the
                // upper one writes: it must see the old value, and the upper
                // result wins.
                float oldVf[4];
                float upperVf[4];
                std::memcpy(oldVf, m_state.vf[decoded.upperVfShadowReg], sizeof(oldVf));
                execUpper(decoded.upper);
                std::memcpy(upperVf, m_state.vf[decoded.upperVfShadowReg], sizeof(upperVf));
                std::memcpy(m_state.vf[decoded.upperVfShadowReg], oldVf, sizeof(oldVf));
                execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
                std::memcpy(m_state.vf[decoded.upperVfShadowReg], upperVf, sizeof(upperVf));
            }
            else
            {
                execUpper(decoded.upper);
                execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
            }
            m_viBranchBackupValid = false;
            markPairWrites(decoded);
            if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
                recordViWriteForBranch(writtenVi, oldVi);
        }
        else
        {
            uint8_t writtenVi = 0u;
            int32_t oldVi = 0;
            if (const uint32_t viWriteMask = decoded.lowerUsage.viWrite & 0xFFFEu; viWriteMask != 0u)
            {
                writtenVi = static_cast<uint8_t>(__builtin_ctz(viWriteMask));
                oldVi = m_state.vi[writtenVi];
            }

            const VfAccess upperWrite = decoded.upperUsage.vfWrite;
            const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
            const bool hasUpperWrite = upperWrite.reg != 0u;
            const bool hasLowerWrite = lowerWrite.reg != 0u && decoded.suppressedLowerVf != lowerWrite.reg;
            const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lowerWrite.reg != upperWrite.reg);
            float oldUpperVf[4]{};
            float newUpperVf[4]{};
            float oldLowerVf[4]{};
            float newLowerVf[4]{};
            float oldAcc[4]{};
            float newAcc[4]{};
            if (hasUpperWrite)
                std::memcpy(oldUpperVf, m_state.vf[upperWrite.reg], sizeof(oldUpperVf));
            if (hasDistinctLowerWrite)
                std::memcpy(oldLowerVf, m_state.vf[lowerWrite.reg], sizeof(oldLowerVf));
            if (decoded.upperUsage.accWrite != 0u)
                std::memcpy(oldAcc, m_state.acc, sizeof(oldAcc));

            if (decoded.iBit)
            {
                execUpper(decoded.upper);
                float immediate = 0.0f;
                std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
                m_state.i = normalizeOperand(immediate);
            }
            else if (decoded.upperVfShadowReg != 0u)
            {
                float oldVf[4]{};
                float upperVf[4]{};
                std::memcpy(oldVf,
                            m_state.vf[decoded.upperVfShadowReg],
                            sizeof(oldVf));
                execUpper(decoded.upper);
                std::memcpy(upperVf,
                            m_state.vf[decoded.upperVfShadowReg],
                            sizeof(upperVf));
                std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                            oldVf,
                            sizeof(oldVf));
                execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
                std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                            upperVf,
                            sizeof(upperVf));
            }
            else
            {
                execUpper(decoded.upper);
                execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
            }

            m_viBranchBackupValid = false;

            // PS2X_VU1_IMMEDIATE: commit VF/VI/ACC results at once instead of after
            // their pipeline latency. Experiment switch for timing-model bugs.
            static const bool s_vuImmediate = std::getenv("PS2X_VU1_IMMEDIATE") != nullptr;
            if (hasUpperWrite)
            {
                std::memcpy(newUpperVf, m_state.vf[upperWrite.reg], sizeof(newUpperVf));
                std::memcpy(m_state.vf[upperWrite.reg], oldUpperVf, sizeof(oldUpperVf));
                const uint32_t latency = s_vuImmediate ? 0u :
                    decoded.upperUsage.vfLatency != 0u
                        ? decoded.upperUsage.vfLatency
                        : decoded.upperUsage.latency;
                queueVfWrite(upperWrite.reg, upperWrite.lanes, newUpperVf, latency);
            }
            if (hasDistinctLowerWrite)
            {
                std::memcpy(newLowerVf, m_state.vf[lowerWrite.reg], sizeof(newLowerVf));
                std::memcpy(m_state.vf[lowerWrite.reg], oldLowerVf, sizeof(oldLowerVf));
                const uint32_t latency = s_vuImmediate ? 0u : decoded.lowerUsage.vfLatency != 0u
                                             ? decoded.lowerUsage.vfLatency
                                             : decoded.lowerUsage.latency;
                queueVfWrite(lowerWrite.reg, lowerWrite.lanes, newLowerVf, latency);
            }
            if (decoded.upperUsage.accWrite != 0u)
            {
                std::memcpy(newAcc, m_state.acc, sizeof(newAcc));
                std::memcpy(m_state.acc, oldAcc, sizeof(oldAcc));
                // ACC is forwarded to the next upper instruction. Its arithmetic
                // flags still use the normal four-cycle FMAC timeline.
                queueAccWrite(decoded.upperUsage.accWrite, newAcc,
                              s_vuImmediate ? 0u : kAccForwardLatency);
            }
            if (writtenVi != 0u)
            {
                const int32_t newVi = m_state.vi[writtenVi];
                m_state.vi[writtenVi] = oldVi;
                const uint32_t latency = s_vuImmediate ? 0u :
                    decoded.lowerUsage.viLatency != 0u
                        ? decoded.lowerUsage.viLatency
                        : decoded.lowerUsage.latency;
                queueViWrite(writtenVi, newVi, latency);
            }

            if (s_vuTraceActive && s_vuTraceLines < 6000u)
            {
                ++s_vuTraceLines;
                std::fprintf(stderr, "[vu1trace] %04x U=%08x L=%08x", tracePc, decoded.upper, decoded.lower);
                if (hasUpperWrite)
                    std::fprintf(stderr, " vf%u.%x=(%g %g %g %g)", upperWrite.reg, upperWrite.lanes,
                                 newUpperVf[0], newUpperVf[1], newUpperVf[2], newUpperVf[3]);
                if (hasDistinctLowerWrite)
                    std::fprintf(stderr, " vf%u.%x=(%g %g %g %g)", lowerWrite.reg, lowerWrite.lanes,
                                 newLowerVf[0], newLowerVf[1], newLowerVf[2], newLowerVf[3]);
                if (decoded.upperUsage.accWrite != 0u)
                    std::fprintf(stderr, " acc=(%g %g %g %g)", newAcc[0], newAcc[1], newAcc[2], newAcc[3]);
                if (writtenVi != 0u)
                    std::fprintf(stderr, " vi%u=%d", writtenVi, m_state.vi[writtenVi]);
                std::fprintf(stderr, "\n");
            }
            markPairWrites(decoded);
            if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
                recordViWriteForBranch(writtenVi, oldVi);
        }

        m_state.vf[0][0] = 0.0f;
        m_state.vf[0][1] = 0.0f;
        m_state.vf[0][2] = 0.0f;
        m_state.vf[0][3] = 1.0f;
        m_state.vi[0] = 0;

        uint32_t nextPc = m_state.pc + 8u;
        if (nextPc >= codeSize)
            nextPc = 0u;
        m_state.pc = nextPc;

        if (m_state.branchPending)
        {
            if (m_state.branchDelay == 0u)
            {
                m_state.pc = m_state.branchTarget & microAddressMask();
                m_state.branchPending = false;
            }
            else
            {
                --m_state.branchDelay;
            }
        }

        const bool dHalt = decoded.dBit && m_state.dBitEnabled;
        const bool tHalt = decoded.tBit && m_state.tBitEnabled;
        const bool haltBit = dHalt || tHalt;
        const bool haltBranch = haltBit && decoded.lowerUsage.pipeline == PipelineBranch;

        bool ended = false;
        if (m_state.haltAfterDelaySlot)
        {
            m_state.stoppedByD = m_pendingHaltD;
            m_state.stoppedByT = m_pendingHaltT;
            ended = true;
        }
        else if (m_state.ebit)
            ended = true;
        else if (haltBit && !haltBranch)
        {
            m_state.stoppedByD = dHalt;
            m_state.stoppedByT = tHalt;
            ended = true;
        }
        else if (decoded.eBit)
            m_state.ebit = true;
        else if (haltBranch)
        {
            m_state.haltAfterDelaySlot = true;
            m_pendingHaltD = dHalt;
            m_pendingHaltT = tHalt;
        }

        advanceOneCycle();
        return ended ? kStepEnded : kStepContinue;
    };

    // Check mode: run the block translated (GIF output held back, stores
    // logged), undo it, run the same pairs in the interpreter, compare, and
    // keep the interpreter's result.
    const auto checkedBlock = [&](Vu1AotFn fn, uint32_t blockPairs, bool flagless) -> uint32_t
    {
        static AotState::Snapshot pre, afterAot, afterInterp;
        static std::vector<AotState::StoreUndo> logAot, logInterp;
        static std::vector<uint8_t> gifAot, gifInterp;
        static std::vector<std::pair<uint32_t, std::array<uint8_t, 16>>> aotMemory;
        static uint64_t s_checked = 0u, s_mismatched = 0u;
        static double s_lastReport = 0.0;
        logAot.clear();
        logInterp.clear();
        gifAot.clear();
        gifInterp.clear();
        aotMemory.clear();

        const uint32_t startPc = m_state.pc;
        AotState::save(*this, pre);
        aot->storeLog = &logAot;
        aot->gifCapture = &gifAot;
        aot->gifSuppress = true;
        const uint32_t aotStatus = fn(*this);
        aot->storeLog = nullptr;
        aot->gifCapture = nullptr;
        aot->gifSuppress = false;
        AotState::save(*this, afterAot);
        for (const AotState::StoreUndo &undo : logAot)
        {
            std::array<uint8_t, 16> now{};
            std::memcpy(now.data(), vuData + undo.address, 16);
            aotMemory.emplace_back(undo.address, now);
        }
        for (auto it = logAot.rbegin(); it != logAot.rend(); ++it)
            std::memcpy(vuData + it->address, it->old, 16);
        AotState::load(*this, pre);

        aot->storeLog = &logInterp;
        aot->gifCapture = &gifInterp;
        const uint64_t savedBudget = budgetEnd;
        budgetEnd = UINT64_MAX;
        int step = kStepContinue;
        for (uint32_t i = 0; i < blockPairs && step == kStepContinue; ++i)
            step = stepPair();
        budgetEnd = savedBudget;
        aot->storeLog = nullptr;
        aot->gifCapture = nullptr;
        const uint32_t interpStatus = step == kStepEnded ? Vu1Aot::kEnded : Vu1Aot::kContinue;
        AotState::save(*this, afterInterp);

        std::string diff;
        AotState::compare(afterAot, afterInterp, diff, flagless);
        if (aotStatus != interpStatus)
            diff += aotStatus == Vu1Aot::kEnded ? " status=ended/continue" : " status=continue/ended";
        if (step == kStepStop)
            diff += " interpreter-stopped";
        for (const auto &[address, bytes] : aotMemory)
            if (std::memcmp(vuData + address, bytes.data(), 16) != 0)
            {
                char text[48];
                std::snprintf(text, sizeof(text), " mem@%04x", address);
                diff += text;
            }
        for (const AotState::StoreUndo &undo : logInterp)
        {
            bool written = false;
            for (const auto &entry : aotMemory)
                written |= entry.first == undo.address;
            if (!written && std::memcmp(vuData + undo.address, undo.old, 16) != 0)
            {
                char text[48];
                std::snprintf(text, sizeof(text), " mem@%04x(interp only)", undo.address);
                diff += text;
            }
        }
        if (gifAot != gifInterp)
        {
            char text[64];
            std::snprintf(text, sizeof(text), " gif=%zu/%zu bytes", gifAot.size(), gifInterp.size());
            diff += text;
        }
        ++s_checked;
        if (!diff.empty())
        {
            ++s_mismatched;
            if (s_mismatched <= 60u)
            {
                uint32_t lower0 = 0u, upper0 = 0u;
                std::memcpy(&lower0, vuCode + startPc, 4);
                std::memcpy(&upper0, vuCode + startPc + 4, 4);
                std::fprintf(stderr, "[vu1aot] MISMATCH pc=0x%04x pairs=%u first=%08x:%08x (translated/interpreter):%s\n",
                             startPc, blockPairs, upper0, lower0, diff.c_str());
            }
        }
        const double now = ps2xHostSeconds();
        if (now - s_lastReport >= 5.0)
        {
            s_lastReport = now;
            std::fprintf(stderr, "[vu1aot] checked %llu blocks, %llu mismatches\n",
                         static_cast<unsigned long long>(s_checked), static_cast<unsigned long long>(s_mismatched));
        }
        return interpStatus;
    };

    static uint32_t s_checkCounter = 0u;
    const uint32_t checkEvery = aotCheckEvery();
    while (m_cycle < budgetEnd && !m_stopRequested)
    {
        if (aot && !m_state.branchPending && !m_state.ebit && !m_state.haltAfterDelaySlot && (m_state.pc & 7u) == 0u)
        {
            uint32_t blockPairs = 0u;
            bool blockFlagless = false;
            if (const Vu1AotFn fn = aot->lookup(vuCode, codeSize, codeGeneration, m_state.pc, blockPairs, blockFlagless))
            {
                if (m_cycle >= m_nextCommitCycle)
                    commitReadyPipelines();
                statsPairs += blockPairs;
                uint32_t status;
                if (checkEvery != 0u && ++s_checkCounter >= checkEvery)
                {
                    s_checkCounter = 0u;
                    status = checkedBlock(fn, blockPairs, blockFlagless);
                }
                else
                    status = fn(*this);
                if (status == Vu1Aot::kEnded)
                {
                    programEnded = true;
                    break;
                }
                continue;
            }
        }
        const int step = stepPair();
        if (step == kStepEnded)
        {
            programEnded = true;
            break;
        }
        if (step == kStepStop)
            break;
    }

    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
    if (m_unit == Unit::VU1)
        g_vu1CyclesRun.fetch_add(m_cycle - statsStartCycle, std::memory_order_relaxed);
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);

    // PS2X_VU1STATS=1: every 2 s of host time, print how much VU1 work ran.
    static const bool s_vuStats = std::getenv("PS2X_VU1STATS") != nullptr;
    if (s_vuStats && m_unit == Unit::VU1)
    {
        static uint64_t s_runs = 0u, s_pairs = 0u, s_cycles = 0u, s_budgetHits = 0u, s_interpPairs = 0u;
        static double s_lastPrint = 0.0;
        ++s_runs;
        s_pairs += statsPairs;
        s_interpPairs += statsInterpPairs;
        // Programs that still run in the interpreter (not captured for translation):
        // report each new start address once, with its code word.
        if (statsInterpPairs != 0u && aot)
        {
            static std::vector<uint64_t> s_interpStarts;
            const uint64_t key = (static_cast<uint64_t>(statsStartPc) << 32) |
                                 (vuCode && statsStartPc + 4u <= codeSize ? *reinterpret_cast<const uint32_t *>(vuCode + statsStartPc + 4u) : 0u);
            if (s_interpStarts.size() < 64u && std::find(s_interpStarts.begin(), s_interpStarts.end(), key) == s_interpStarts.end())
            {
                s_interpStarts.push_back(key);
                std::fprintf(stderr, "[vu1interp] start=0x%x upper=%08x interpreted %llu of %llu pairs t=%.1f\n", statsStartPc,
                             static_cast<uint32_t>(key), static_cast<unsigned long long>(statsInterpPairs),
                             static_cast<unsigned long long>(statsPairs), ps2xHostSeconds());
            }
        }
        s_cycles += m_cycle - statsStartCycle;
        if (!programEnded && m_cycle >= budgetEnd)
        {
            ++s_budgetHits;
            static uint32_t s_budgetLogged = 0u;
            if (s_budgetLogged < 40u)
            {
                ++s_budgetLogged;
                std::fprintf(stderr, "[vu1budget] start=0x%x now=0x%x top=%u itop=%u vi1..15:", statsStartPc, m_state.pc,
                             m_state.top, m_state.itop);
                for (int r = 1; r < 16; ++r)
                    std::fprintf(stderr, " %d", m_state.vi[r]);
                std::fprintf(stderr, "\n");
                if (s_budgetLogged == 3u && vuCode)
                {
                    // Code around the loop (lower, upper words per pair).
                    const uint32_t from = (m_state.pc >= 0x100u ? m_state.pc - 0x100u : 0u) & ~7u;
                    for (uint32_t a = from; a < from + 0x200u && a + 8u <= codeSize; a += 8u)
                    {
                        uint32_t lower, upper;
                        std::memcpy(&lower, vuCode + a, 4);
                        std::memcpy(&upper, vuCode + a + 4, 4);
                        std::fprintf(stderr, "[vu1code] %04x: %08x %08x\n", a, lower, upper);
                    }
                }
            }
        }
        const double now = ps2xHostSeconds();
        if (now - s_lastPrint >= 2.0)
        {
            std::fprintf(stderr, "[vu1stats] t=%.1f runs=%llu pairs=%llu interp=%llu cycles=%llu stall%%=%.1f budget_hits=%llu\n",
                         now, static_cast<unsigned long long>(s_runs), static_cast<unsigned long long>(s_pairs),
                         static_cast<unsigned long long>(s_interpPairs),
                         static_cast<unsigned long long>(s_cycles),
                         s_cycles ? 100.0 * static_cast<double>(s_cycles - std::min(s_cycles, s_pairs)) / static_cast<double>(s_cycles) : 0.0,
                         static_cast<unsigned long long>(s_budgetHits));
            s_lastPrint = now;
            s_runs = s_pairs = s_cycles = s_budgetHits = s_interpPairs = 0u;
        }
    }
}

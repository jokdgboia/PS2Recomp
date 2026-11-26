#include "iop_spu2.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kRamMask = IopSpu2::kRamWords - 1u;
        constexpr size_t kOutputFrames = 48000u;      // ring capacity: 1 s
        constexpr size_t kMaxQueuedFrames = 9600u;    // keep at most 0.2 s queued for the host
        constexpr uint64_t kMaxCatchUpSamples = 48000u;
        // Auto-DMA PCM blocks: 512 bytes (256 samples) of the left channel,
        // then 512 of the right.
        constexpr uint32_t kPcmBlockBytes = 1024u;
        constexpr uint32_t kPcmBlockFrames = 256u;

        // ADPCM prediction filters (coefficients / 64).
        constexpr int32_t kFilterA[5] = {0, 60, 115, 98, 122};
        constexpr int32_t kFilterB[5] = {0, 0, -52, -55, -60};

        // Register offsets within one core (core 1 is at +0x400).
        constexpr uint32_t kPmon = 0x180u;
        constexpr uint32_t kNon = 0x184u;
        constexpr uint32_t kVmixL = 0x188u;
        constexpr uint32_t kVmixEL = 0x18Cu;
        constexpr uint32_t kVmixR = 0x190u;
        constexpr uint32_t kVmixER = 0x194u;
        constexpr uint32_t kMmix = 0x198u;
        constexpr uint32_t kAttr = 0x19Au;
        constexpr uint32_t kIrqaH = 0x19Cu;
        constexpr uint32_t kIrqaL = 0x19Eu;
        constexpr uint32_t kKon = 0x1A0u;
        constexpr uint32_t kKoff = 0x1A4u;
        constexpr uint32_t kTsaH = 0x1A8u;
        constexpr uint32_t kTsaL = 0x1AAu;
        constexpr uint32_t kDataPort = 0x1ACu;
        constexpr uint32_t kAdmas = 0x1B0u;
        constexpr uint32_t kVoiceAddressBase = 0x1C0u;
        constexpr uint32_t kVoiceAddressEnd = 0x1C0u + 24u * 12u;
        constexpr uint32_t kEndx = 0x340u;
        constexpr uint32_t kStatx = 0x344u;
        constexpr uint32_t kVolumeBase = 0x760u; // per core: +0x28
        constexpr uint32_t kIrqInfo = 0x7C2u;

        // Voice and master volume registers: bit 15 clear = fixed volume in
        // bits 14..0 (half scale, signed); set = sweep, not emulated (full).
        int32_t volumeOf(uint16_t value)
        {
            if ((value & 0x8000u) != 0u)
                return 0x7FFF;
            return static_cast<int16_t>(static_cast<uint16_t>(value << 1u));
        }

        void setHigh(uint32_t &target, uint16_t value)
        {
            target = ((static_cast<uint32_t>(value) & 0xFu) << 16u) | (target & 0xFFFFu);
        }

        void setLow(uint32_t &target, uint16_t value)
        {
            target = (target & 0xF0000u) | value;
        }

        void logRegister(const char *kind, uint32_t offset, uint16_t value)
        {
            // Diagnostic: the first access of each register.
            static std::array<uint8_t, IopSpu2::kSize / 2u> s_seen{};
            static uint32_t s_logged = 0u;
            uint8_t &seen = s_seen[(offset / 2u) % s_seen.size()];
            const uint8_t bit = kind[0] == 'r' ? 1u : 2u;
            if ((seen & bit) != 0u || s_logged >= 160u)
                return;
            seen |= bit;
            ++s_logged;
            std::fprintf(stderr, "[spu2:%s] 0x%03x = 0x%04x\n", kind, offset, value);
        }
    }

    // Sound frames the SPU2 made faster than the host plays them, and dropped
    // (reported by the runtime's [perf] line).
    std::atomic<uint64_t> g_spu2DroppedFrames{0};

    IopSpu2::IopSpu2()
        : m_ram(kRamWords, 0u),
          m_output(kOutputFrames * 2u, 0)
    {
        reset();
    }

    void IopSpu2::reset()
    {
        std::fill(m_ram.begin(), m_ram.end(), 0u);
        m_cores = {};
        m_raw = {};
        m_irqInfo = 0u;
        m_irqPending = false;
        m_cycle = 0u;
        m_started = false;
        {
            std::lock_guard<std::mutex> pcmLock(m_pcmMutex);
            m_pcm = {};
        }
        std::lock_guard<std::mutex> lock(m_outputMutex);
        m_outputRead = 0u;
        m_outputCount = 0u;
    }

    uint16_t IopSpu2::read16(uint32_t physical)
    {
        const uint32_t offset = (physical - kBase) & (kSize - 2u);
        const uint16_t value = readRegister(offset);
        logRegister("read", offset, value);
        return value;
    }

    void IopSpu2::write16(uint32_t physical, uint16_t value)
    {
        const uint32_t offset = (physical - kBase) & (kSize - 2u);
        logRegister("write", offset, value);
        m_raw[offset / 2u] = value;
        writeRegister(offset, value);
    }

    uint16_t IopSpu2::readRegister(uint32_t offset)
    {
        if (offset < kVolumeBase)
        {
            const int c = static_cast<int>(offset >> 10u);
            const uint32_t r = offset & 0x3FFu;
            Core &core = m_cores[c];
            if (r < 0x180u)
            {
                const Voice &voice = core.voices[r >> 4u];
                switch (r & 0xFu)
                {
                case 0x0u: return voice.volL;
                case 0x2u: return voice.volR;
                case 0x4u: return voice.pitch;
                case 0x6u: return voice.adsr1;
                case 0x8u: return voice.adsr2;
                case 0xAu: return static_cast<uint16_t>(voice.envelope);
                case 0xCu: return static_cast<uint16_t>(volumeOf(voice.volL));
                default: return static_cast<uint16_t>(volumeOf(voice.volR));
                }
            }
            if (r >= kVoiceAddressBase && r < kVoiceAddressEnd)
            {
                const uint32_t index = r - kVoiceAddressBase;
                const Voice &voice = core.voices[index / 12u];
                switch (index % 12u)
                {
                case 0x0u: return static_cast<uint16_t>(voice.ssa >> 16u);
                case 0x2u: return static_cast<uint16_t>(voice.ssa);
                case 0x4u: return static_cast<uint16_t>(voice.lsax >> 16u);
                case 0x6u: return static_cast<uint16_t>(voice.lsax);
                case 0x8u: return static_cast<uint16_t>(voice.nax >> 16u);
                default: return static_cast<uint16_t>(voice.nax);
                }
            }
            switch (r)
            {
            case kAttr: return core.attr;
            case kIrqaH: return static_cast<uint16_t>(core.irqa >> 16u);
            case kIrqaL: return static_cast<uint16_t>(core.irqa);
            case kTsaH: return static_cast<uint16_t>(core.tsa >> 16u);
            case kTsaL: return static_cast<uint16_t>(core.tsa);
            case kAdmas: return core.admas;
            case kEndx: return static_cast<uint16_t>(core.endx);
            case kEndx + 2u: return static_cast<uint16_t>(core.endx >> 16u);
            case kStatx: return core.statx;
            case kKon:
            case kKon + 2u:
            case kKoff:
            case kKoff + 2u:
                return 0u;
            default:
                break;
            }
            return m_raw[offset / 2u];
        }
        if (offset < kVolumeBase + 2u * 0x28u)
        {
            const uint32_t index = offset - kVolumeBase;
            const Core &core = m_cores[index / 0x28u];
            switch (index % 0x28u)
            {
            case 0x0u: return core.mvolL;
            case 0x2u: return core.mvolR;
            case 0x10u: return static_cast<uint16_t>(volumeOf(core.mvolL));
            case 0x12u: return static_cast<uint16_t>(volumeOf(core.mvolR));
            default: break;
            }
            return m_raw[offset / 2u];
        }
        if (offset == kIrqInfo)
            return m_irqInfo;
        return m_raw[offset / 2u];
    }

    void IopSpu2::writeRegister(uint32_t offset, uint16_t value)
    {
        if (offset < kVolumeBase)
        {
            const int c = static_cast<int>(offset >> 10u);
            const uint32_t r = offset & 0x3FFu;
            Core &core = m_cores[c];
            if (r < 0x180u)
            {
                Voice &voice = core.voices[r >> 4u];
                switch (r & 0xFu)
                {
                case 0x0u: voice.volL = value; break;
                case 0x2u: voice.volR = value; break;
                case 0x4u: voice.pitch = value; break;
                case 0x6u: voice.adsr1 = value; break;
                case 0x8u: voice.adsr2 = value; break;
                case 0xAu: voice.envelope = std::min<int32_t>(value, 0x7FFF); break;
                default: break;
                }
                return;
            }
            if (r >= kVoiceAddressBase && r < kVoiceAddressEnd)
            {
                const uint32_t index = r - kVoiceAddressBase;
                Voice &voice = core.voices[index / 12u];
                switch (index % 12u)
                {
                case 0x0u: setHigh(voice.ssa, value); break;
                case 0x2u: setLow(voice.ssa, value); break;
                case 0x4u: setHigh(voice.lsax, value); break;
                case 0x6u: setLow(voice.lsax, value); break;
                case 0x8u: setHigh(voice.nax, value); break;
                default: setLow(voice.nax, value); break;
                }
                return;
            }
            switch (r)
            {
            case kVmixL: core.vmixl = (core.vmixl & 0xFF0000u) | value; break;
            case kVmixL + 2u: core.vmixl = (core.vmixl & 0xFFFFu) | ((static_cast<uint32_t>(value) & 0xFFu) << 16u); break;
            case kVmixR: core.vmixr = (core.vmixr & 0xFF0000u) | value; break;
            case kVmixR + 2u: core.vmixr = (core.vmixr & 0xFFFFu) | ((static_cast<uint32_t>(value) & 0xFFu) << 16u); break;
            case kAttr:
                core.attr = value;
                if ((value & 0x40u) == 0u)
                    m_irqInfo &= static_cast<uint16_t>(~(4u << c));
                break;
            case kIrqaH: setHigh(core.irqa, value); break;
            case kIrqaL:
            {
                setLow(core.irqa, value);
                static uint32_t s_logged = 0u;
                if (s_logged++ < 60u)
                    std::fprintf(stderr, "[spu2:irqa] core=%d irqa=0x%05x attr=0x%04x\n", c, core.irqa, core.attr);
                break;
            }
            case kKon: keyOn(c, value); break;
            case kKon + 2u: keyOn(c, (static_cast<uint32_t>(value) & 0xFFu) << 16u); break;
            case kKoff: keyOff(c, value); break;
            case kKoff + 2u: keyOff(c, (static_cast<uint32_t>(value) & 0xFFu) << 16u); break;
            case kTsaH: setHigh(core.tsa, value); break;
            case kTsaL: setLow(core.tsa, value); break;
            case kDataPort:
                m_ram[core.tsa & kRamMask] = value;
                checkIrq(core.tsa, 1u);
                core.tsa = (core.tsa + 1u) & kRamMask;
                break;
            case kAdmas: core.admas = value; break;
            case kEndx: core.endx &= 0xFF0000u; break;
            case kEndx + 2u: core.endx &= 0xFFFFu; break;
            case kStatx: core.statx = value; break;
            case kPmon: case kPmon + 2u: case kNon: case kNon + 2u:
            case kVmixEL: case kVmixEL + 2u: case kVmixER: case kVmixER + 2u: case kMmix:
            default:
                break;
            }
            return;
        }
        if (offset < kVolumeBase + 2u * 0x28u)
        {
            const uint32_t index = offset - kVolumeBase;
            Core &core = m_cores[index / 0x28u];
            switch (index % 0x28u)
            {
            case 0x0u: core.mvolL = value; break;
            case 0x2u: core.mvolR = value; break;
            default: break;
            }
            return;
        }
        if (offset == kIrqInfo)
            m_irqInfo &= static_cast<uint16_t>(~value);
    }

    void IopSpu2::keyOn(int c, uint32_t mask)
    {
        Core &core = m_cores[c];
        {
            static uint32_t s_logged = 0u;
            if (mask != 0u && s_logged++ < 120u)
            {
                int first = 0;
                while (first < 24 && (mask & (1u << first)) == 0u)
                    ++first;
                const Voice &voice = core.voices[first < 24 ? first : 0];
                std::fprintf(stderr, "[spu2:kon] core=%d mask=0x%06x v%d ssa=0x%05x pitch=0x%04x adsr=%04x/%04x vol=%04x/%04x vmix=%06x/%06x mvol=%04x/%04x\n",
                             c, mask, first, voice.ssa, voice.pitch, voice.adsr1, voice.adsr2, voice.volL, voice.volR,
                             core.vmixl, core.vmixr, core.mvolL, core.mvolR);
            }
        }
        for (int index = 0; index < 24; ++index)
        {
            if ((mask & (1u << index)) == 0u)
                continue;
            Voice &voice = core.voices[index];
            voice.phase = Phase::Attack;
            voice.envelope = 0;
            voice.envelopeWait = 0u;
            voice.nax = voice.ssa & kRamMask;
            voice.pitchCounter = 0u;
            voice.sampleIndex = 0;
            voice.history1 = 0;
            voice.history2 = 0;
            voice.previous = 0;
            core.endx &= ~(1u << index);
            startBlock(voice);
        }
    }

    void IopSpu2::keyOff(int c, uint32_t mask)
    {
        Core &core = m_cores[c];
        for (int index = 0; index < 24; ++index)
        {
            if ((mask & (1u << index)) == 0u)
                continue;
            Voice &voice = core.voices[index];
            if (voice.phase != Phase::Off)
            {
                voice.phase = Phase::Release;
                voice.envelopeWait = 0u;
            }
        }
    }

    void IopSpu2::startBlock(Voice &voice)
    {
        const uint32_t address = voice.nax & kRamMask;
        const uint16_t header = m_ram[address];
        int shift = header & 0xF;
        if (shift > 12)
            shift = 9;
        int filter = (header >> 4) & 0x7;
        if (filter > 4)
            filter = 4;
        voice.blockFlags = static_cast<uint8_t>(header >> 8u);
        if ((voice.blockFlags & 0x4u) != 0u)
            voice.lsax = address;
        for (int i = 0; i < 28; ++i)
        {
            const uint16_t word = m_ram[(address + 1u + static_cast<uint32_t>(i) / 4u) & kRamMask];
            const int nibble = (word >> ((i & 3) * 4)) & 0xF;
            int32_t sample = static_cast<int16_t>(static_cast<uint16_t>(nibble << 12)) >> shift;
            sample += (voice.history1 * kFilterA[filter] + voice.history2 * kFilterB[filter] + 32) >> 6;
            sample = std::clamp<int32_t>(sample, -0x8000, 0x7FFF);
            voice.history2 = voice.history1;
            voice.history1 = sample;
            voice.decoded[static_cast<size_t>(i)] = static_cast<int16_t>(sample);
        }
        checkIrq(address, 8u);
    }

    void IopSpu2::finishBlock(int c, int index, Voice &voice)
    {
        Core &core = m_cores[c];
        voice.sampleIndex = 0;
        if ((voice.blockFlags & 0x1u) != 0u)
        {
            core.endx |= 1u << index;
            voice.nax = voice.lsax & kRamMask;
            if ((voice.blockFlags & 0x2u) == 0u)
            {
                // End without repeat: the voice falls silent.
                voice.phase = Phase::Off;
                voice.envelope = 0;
                return;
            }
        }
        else
        {
            voice.nax = (voice.nax + 8u) & kRamMask;
        }
        startBlock(voice);
    }

    void IopSpu2::tickEnvelope(Voice &voice)
    {
        bool exponential = false;
        bool decrease = false;
        int shift = 0;
        int step = 0;
        switch (voice.phase)
        {
        case Phase::Attack:
            exponential = (voice.adsr1 & 0x8000u) != 0u;
            shift = (voice.adsr1 >> 10) & 0x1F;
            step = 7 - ((voice.adsr1 >> 8) & 0x3);
            break;
        case Phase::Decay:
            exponential = true;
            decrease = true;
            shift = (voice.adsr1 >> 4) & 0xF;
            step = -8;
            break;
        case Phase::Sustain:
            exponential = (voice.adsr2 & 0x8000u) != 0u;
            decrease = (voice.adsr2 & 0x4000u) != 0u;
            shift = (voice.adsr2 >> 8) & 0x1F;
            step = decrease ? -8 + ((voice.adsr2 >> 6) & 0x3) : 7 - ((voice.adsr2 >> 6) & 0x3);
            break;
        case Phase::Release:
            exponential = (voice.adsr2 & 0x20u) != 0u;
            decrease = true;
            shift = voice.adsr2 & 0x1F;
            step = -8;
            break;
        default:
            return;
        }

        uint32_t wait = 1u << std::max(0, shift - 11);
        int32_t delta = step * (1 << std::max(0, 11 - shift));
        if (exponential && !decrease && voice.envelope > 0x6000)
            wait *= 4u;
        if (exponential && decrease)
            delta = delta * voice.envelope / 0x8000;
        if (decrease && delta == 0)
            delta = -1;
        if (++voice.envelopeWait < wait)
            return;
        voice.envelopeWait = 0u;
        voice.envelope = std::clamp<int32_t>(voice.envelope + delta, 0, 0x7FFF);

        switch (voice.phase)
        {
        case Phase::Attack:
            if (voice.envelope >= 0x7FFF)
                voice.phase = Phase::Decay;
            break;
        case Phase::Decay:
            if (voice.envelope <= (static_cast<int32_t>(voice.adsr1 & 0xFu) + 1) * 0x800)
                voice.phase = Phase::Sustain;
            break;
        case Phase::Release:
            if (voice.envelope == 0)
                voice.phase = Phase::Off;
            break;
        default:
            break;
        }
    }

    void IopSpu2::checkIrq(uint32_t address, uint32_t words)
    {
        for (int c = 0; c < 2; ++c)
        {
            const Core &core = m_cores[c];
            if ((core.attr & 0x40u) == 0u)
                continue;
            const uint32_t distance = (core.irqa - address) & kRamMask;
            if (distance < words)
                raiseIrq(c);
        }
    }

    void IopSpu2::raiseIrq(int c)
    {
        const uint16_t bit = static_cast<uint16_t>(4u << c);
        if ((m_irqInfo & bit) != 0u)
            return; // already latched until the driver acknowledges it
        m_irqInfo |= bit;
        m_irqPending = true;
    }

    void IopSpu2::mixOneSample(int32_t &left, int32_t &right)
    {
        left = 0;
        right = 0;
        for (int c = 0; c < 2; ++c)
        {
            Core &core = m_cores[c];
            int32_t coreLeft = 0;
            int32_t coreRight = 0;
            for (int index = 0; index < 24; ++index)
            {
                Voice &voice = core.voices[index];
                if (voice.phase == Phase::Off)
                    continue;
                voice.pitchCounter += std::min<uint32_t>(voice.pitch, 0x3FFFu);
                while (voice.pitchCounter >= 0x1000u)
                {
                    voice.pitchCounter -= 0x1000u;
                    voice.previous = voice.decoded[static_cast<size_t>(voice.sampleIndex)];
                    if (++voice.sampleIndex >= 28)
                    {
                        finishBlock(c, index, voice);
                        if (voice.phase == Phase::Off)
                            break;
                    }
                }
                if (voice.phase == Phase::Off)
                    continue;
                const int32_t current = voice.decoded[static_cast<size_t>(voice.sampleIndex)];
                int32_t sample = voice.previous + (((current - voice.previous) * static_cast<int32_t>(voice.pitchCounter)) >> 12);
                tickEnvelope(voice);
                sample = (sample * voice.envelope) >> 15;
                const uint32_t bit = 1u << index;
                if ((core.vmixl & bit) != 0u)
                    coreLeft += (sample * volumeOf(voice.volL)) >> 15;
                if ((core.vmixr & bit) != 0u)
                    coreRight += (sample * volumeOf(voice.volR)) >> 15;
            }
            if (m_pcm[c].active)
                mixPcmInput(m_pcm[c], coreLeft, coreRight);
            left += (coreLeft * volumeOf(core.mvolL)) >> 15;
            right += (coreRight * volumeOf(core.mvolR)) >> 15;
        }
        left = std::clamp<int32_t>(left, -0x8000, 0x7FFF);
        right = std::clamp<int32_t>(right, -0x8000, 0x7FFF);
    }

    bool IopSpu2::advanceTo(uint64_t cycle)
    {
        if (!m_started)
        {
            m_started = true;
            m_cycle = cycle;
            return false;
        }
        if (cycle <= m_cycle)
            return false;
        uint64_t samples = (cycle - m_cycle) / kCyclesPerSample;
        if (samples == 0u)
            return false;
        m_cycle += samples * kCyclesPerSample;
        if (samples > kMaxCatchUpSamples)
            samples = kMaxCatchUpSamples;

        m_batch.resize(static_cast<size_t>(samples) * 2u);
        std::unique_lock<std::mutex> pcmLock(m_pcmMutex); // the PCM inputs, for this batch
        for (uint64_t i = 0; i < samples; ++i)
        {
            int32_t left = 0;
            int32_t right = 0;
            mixOneSample(left, right);
            m_batch[static_cast<size_t>(i) * 2u] = static_cast<int16_t>(left);
            m_batch[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(right);
        }
        pcmLock.unlock();
        {
            std::lock_guard<std::mutex> lock(m_outputMutex);
            const size_t frames = m_batch.size() / 2u;
            for (size_t i = 0; i < frames; ++i)
            {
                if (m_outputCount == kOutputFrames)
                {
                    m_outputRead = (m_outputRead + 1u) % kOutputFrames;
                    --m_outputCount;
                }
                const size_t slot = (m_outputRead + m_outputCount) % kOutputFrames;
                m_output[slot * 2u] = m_batch[i * 2u];
                m_output[slot * 2u + 1u] = m_batch[i * 2u + 1u];
                ++m_outputCount;
            }
            // The host plays in real time; drop the oldest sound rather than
            // let latency build up when the game runs ahead of it.
            size_t trimmed = 0u;
            while (m_outputCount > kMaxQueuedFrames)
            {
                m_outputRead = (m_outputRead + 1u) % kOutputFrames;
                --m_outputCount;
                ++trimmed;
            }
            if (trimmed != 0u)
            {
                g_spu2DroppedFrames.fetch_add(trimmed, std::memory_order_relaxed);
                static uint32_t s_reported = 0u;
                if (trimmed >= 2400u && s_reported++ < 20u) // 50 ms or more at once
                    std::fprintf(stderr, "[spu2] dropped %zu ms of sound made ahead of the host\n", trimmed / 48u);
            }
        }
        {
            // Diagnostic: once per second of sound, active voices and loudest sample.
            static uint64_t s_samples = 0u;
            static uint32_t s_reports = 0u;
            static int32_t s_peak = 0;
            for (const int16_t value : m_batch)
                s_peak = std::max<int32_t>(s_peak, value < 0 ? -static_cast<int32_t>(value) : value);
            s_samples += samples;
            if (s_samples >= 48000u && s_reports < 400u)
            {
                s_samples = 0u;
                ++s_reports;
                int active = 0;
                for (const Core &core : m_cores)
                    for (const Voice &voice : core.voices)
                        active += voice.phase != Phase::Off ? 1 : 0;
                std::fprintf(stderr, "[spu2:stats] active=%d peak=%d irqinfo=0x%x attr=%04x/%04x endx=%06x/%06x\n",
                             active, s_peak, m_irqInfo, m_cores[0].attr, m_cores[1].attr, m_cores[0].endx, m_cores[1].endx);
                s_peak = 0;
            }
        }
        const bool irq = m_irqPending;
        m_irqPending = false;
        return irq;
    }

    size_t IopSpu2::takeSamples(int16_t *out, size_t maxFrames)
    {
        std::lock_guard<std::mutex> lock(m_outputMutex);
        const size_t frames = std::min(maxFrames, m_outputCount);
        for (size_t i = 0; i < frames; ++i)
        {
            const size_t slot = (m_outputRead + i) % kOutputFrames;
            out[i * 2u] = m_output[slot * 2u];
            out[i * 2u + 1u] = m_output[slot * 2u + 1u];
        }
        m_outputRead = (m_outputRead + frames) % kOutputFrames;
        m_outputCount -= frames;
        return frames;
    }

    void IopSpu2::attachIopRam(const uint8_t *ram, uint32_t size) noexcept
    {
        std::lock_guard<std::mutex> lock(m_pcmMutex);
        m_iopRam = ram;
        m_iopRamSize = size;
    }

    void IopSpu2::startPcmInput(int core, uint32_t address, uint32_t size, uint32_t startOffset, bool loop)
    {
        std::lock_guard<std::mutex> lock(m_pcmMutex);
        PcmInput &input = m_pcm[core & 1];
        input = {};
        input.address = address;
        input.size = size & ~3u;
        input.loop = loop;
        // A start offset counts in bytes of the block layout.
        const uint32_t start = (startOffset < input.size) ? startOffset : 0u;
        input.frame = (start / kPcmBlockBytes) * kPcmBlockFrames + (start % kPcmBlockBytes) / 2u % kPcmBlockFrames;
        input.active = m_iopRam != nullptr && input.size >= 4u;
        static uint32_t s_logged = 0u;
        if (s_logged++ < 16u)
            std::fprintf(stderr, "[spu2:pcm] start core=%d iop=0x%06x size=0x%x from=0x%x loop=%d\n", core & 1,
                         address, size, start, loop ? 1 : 0);
    }

    uint32_t IopSpu2::pcmStatusOf(const PcmInput &input)
    {
        // The DMA has fetched the block being played: report its start.
        const uint32_t offset = (input.frame / kPcmBlockFrames) * kPcmBlockBytes;
        const uint32_t bank = (input.loop && input.size >= 1024u && offset >= input.size / 2u) ? 1u : 0u;
        return (bank << 24u) | ((input.address + offset) & 0x00FFFFFFu);
    }

    uint32_t IopSpu2::pcmInputStatus(int core)
    {
        std::lock_guard<std::mutex> lock(m_pcmMutex);
        return pcmStatusOf(m_pcm[core & 1]);
    }

    uint32_t IopSpu2::stopPcmInput(int core)
    {
        std::lock_guard<std::mutex> lock(m_pcmMutex);
        PcmInput &input = m_pcm[core & 1];
        const uint32_t status = pcmStatusOf(input);
        if (input.active)
        {
            static uint32_t s_logged = 0u;
            if (s_logged++ < 16u)
                std::fprintf(stderr, "[spu2:pcm] stop core=%d at=0x%06x\n", core & 1, status & 0x00FFFFFFu);
        }
        input = {};
        return status;
    }

    void IopSpu2::mixPcmInput(PcmInput &input, int32_t &left, int32_t &right)
    {
        const uint32_t frames = input.size / 4u; // two bytes left, two right
        const uint32_t block = input.frame / kPcmBlockFrames;
        const uint32_t at = input.address + block * kPcmBlockBytes + (input.frame % kPcmBlockFrames) * 2u;
        if (frames == 0u || !m_iopRam || static_cast<uint64_t>(at) + kPcmBlockBytes / 2u + 2u > m_iopRamSize)
        {
            input.active = false;
            return;
        }
        int16_t sampleLeft = 0;
        int16_t sampleRight = 0;
        std::memcpy(&sampleLeft, m_iopRam + at, sizeof(sampleLeft));
        std::memcpy(&sampleRight, m_iopRam + at + kPcmBlockBytes / 2u, sizeof(sampleRight));
        left += sampleLeft;
        right += sampleRight;
        // Diagnostic: the stream's level every 2 s of sound (peak, RMS and
        // full-scale samples: noise from wrong data has an RMS near 18000).
        static uint32_t s_peak = 0u;
        static uint32_t s_count = 0u;
        static uint32_t s_clipped = 0u;
        static uint32_t s_reports = 0u;
        static double s_squares = 0.0;
        static double s_leftSquares = 0.0;
        static double s_leftLag = 0.0;
        static int32_t s_previousLeft = 0;
        s_leftSquares += static_cast<double>(sampleLeft) * sampleLeft;
        s_leftLag += static_cast<double>(sampleLeft) * s_previousLeft; // ~1 for sound, ~0 for noise
        s_previousLeft = sampleLeft;
        const uint32_t level = static_cast<uint32_t>(std::max(std::abs(int32_t{sampleLeft}), std::abs(int32_t{sampleRight})));
        s_peak = std::max(s_peak, level);
        s_clipped += level >= 32767u ? 1u : 0u;
        s_squares += static_cast<double>(sampleLeft) * sampleLeft + static_cast<double>(sampleRight) * sampleRight;
        if (++s_count >= 96000u)
        {
            if (s_reports == 10u)
            {
                // Diagnostic (PS2X_PCM_DUMP=file): the whole buffer and the frame being played,
                // to compare with the movie file's sound.
                if (const char *path = std::getenv("PS2X_PCM_DUMP"))
                {
                    if (FILE *file = std::fopen(path, "wb"))
                    {
                        std::fwrite(m_iopRam + input.address, 1, input.size, file);
                        std::fclose(file);
                        std::fprintf(stderr, "[spu2:pcm] dumped 0x%x bytes, playing frame %u\n", input.size, input.frame);
                    }
                }
            }
            if (s_reports++ < 60u)
                std::fprintf(stderr, "[spu2:pcm] 2 s played, peak=%u rms=%.0f clipped=%u smooth=%.2f at=0x%06x\n", s_peak,
                             std::sqrt(s_squares / (2.0 * s_count)), s_clipped,
                             s_leftSquares > 0.0 ? s_leftLag / s_leftSquares : 0.0, at);
            s_peak = 0u;
            s_count = 0u;
            s_clipped = 0u;
            s_squares = 0.0;
            s_leftSquares = 0.0;
            s_leftLag = 0.0;
        }
        if (++input.frame >= frames)
        {
            input.frame = 0u;
            input.active = input.loop;
        }
    }

    void IopSpu2::dmaWrite(int core, const uint8_t *data, uint32_t bytes)
    {
        Core &target = m_cores[core & 1];
        target.statx |= 0x80u;
        if ((target.admas & (1u << (core & 1))) != 0u)
        {
            // Auto-DMA feeds the core's PCM input; that path is not emulated.
            static bool s_warned = false;
            if (!s_warned)
            {
                s_warned = true;
                std::fprintf(stderr, "[spu2] auto-DMA PCM input on core %d is not emulated\n", core & 1);
            }
            return;
        }
        const uint32_t words = bytes / 2u;
        const uint32_t start = target.tsa & kRamMask;
        for (uint32_t i = 0; i < words; ++i)
        {
            uint16_t word = 0u;
            std::memcpy(&word, data + static_cast<size_t>(i) * 2u, sizeof(word));
            m_ram[(start + i) & kRamMask] = word;
        }
        checkIrq(start, words);
        target.tsa = (start + words) & kRamMask;
        static uint32_t s_logged = 0u;
        if (s_logged++ < 40u)
            std::fprintf(stderr, "[spu2:dma] core=%d to=0x%05x words=0x%x\n", core & 1, start, words);
    }

    void IopSpu2::dmaRead(int core, uint8_t *data, uint32_t bytes)
    {
        Core &source = m_cores[core & 1];
        source.statx |= 0x80u;
        const uint32_t words = bytes / 2u;
        const uint32_t start = source.tsa & kRamMask;
        for (uint32_t i = 0; i < words; ++i)
        {
            const uint16_t word = m_ram[(start + i) & kRamMask];
            std::memcpy(data + static_cast<size_t>(i) * 2u, &word, sizeof(word));
        }
        source.tsa = (start + words) & kRamMask;
    }
}

namespace ps2x::iop::detail
{
    // Save states: sound RAM, both cores with their voices, the raw register
    // file, the interrupt state, the clock and the PCM inputs. The output ring
    // is emptied on load (the host starts again from silence).
    void IopSpu2::saveState(ps2x::savestate::Writer &w)
    {
        std::lock_guard<std::mutex> pcmLock(m_pcmMutex);
        w.begin("SPU2");
        w.podVector(m_ram);
        w.pod(m_cores);
        w.pod(m_raw);
        w.u32(m_irqInfo);
        w.boolean(m_irqPending);
        w.u64(m_cycle);
        w.boolean(m_started);
        w.pod(m_pcm);
        w.end();
    }

    void IopSpu2::loadState(ps2x::savestate::Reader &r)
    {
        std::lock_guard<std::mutex> pcmLock(m_pcmMutex);
        r.begin("SPU2");
        std::vector<uint16_t> ram;
        r.podVector(ram);
        if (ram.size() != m_ram.size())
            throw ps2x::savestate::Error("savestate: sound RAM size differs");
        m_ram = std::move(ram);
        r.pod(m_cores);
        r.pod(m_raw);
        m_irqInfo = static_cast<uint16_t>(r.u32());
        m_irqPending = r.boolean();
        m_cycle = r.u64();
        m_started = r.boolean();
        r.pod(m_pcm);
        r.end();
        std::lock_guard<std::mutex> lock(m_outputMutex);
        m_outputRead = 0u;
        m_outputCount = 0u;
    }
}

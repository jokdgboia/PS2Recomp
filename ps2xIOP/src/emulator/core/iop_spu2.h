#pragma once

#include "ps2x/iop/savestate.h"
#include <string>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace ps2x::iop::detail
{
    // Sound frames the SPU2 made ahead of the host and dropped (iop_spu2.cpp).
    extern std::atomic<uint64_t> g_spu2DroppedFrames;

    // The PS2 sound processor (SPU2), at register level, so interpreted IOP
    // sound drivers (libsd, Manhunt's MultiStream and sample manager) run as
    // they do on hardware: two cores of 24 ADPCM voices sharing 2 MB of sound
    // RAM, key on/off, ADSR envelopes, loop and end flags, the IRQ address
    // interrupt and DMA transfers into sound RAM. Mixes 48 kHz stereo for the
    // host. Not emulated yet: reverb, noise, pitch modulation, volume sweeps
    // (treated as full volume). Auto-DMA PCM input (movie sound) is started
    // from the EE's sceSdRemote stand-in, not from ADMAS writes.
    class IopSpu2
    {
    public:
        static constexpr uint32_t kBase = 0x1F900000u;
        static constexpr uint32_t kSize = 0x800u;
        static constexpr uint32_t kRamWords = 1u << 20;      // 2 MB as 16-bit words
        static constexpr uint32_t kCyclesPerSample = 768u;   // 36.864 MHz / 48 kHz
        static constexpr int kInterruptLine = 9;             // IOP INTC line of the SPU2

        IopSpu2();

        void reset();

        [[nodiscard]] static bool owns(uint32_t physical) noexcept
        {
            return physical >= kBase && physical < kBase + kSize;
        }

        [[nodiscard]] uint16_t read16(uint32_t physical);
        void write16(uint32_t physical, uint16_t value);

        // IOP DMA channel 4 (core 0) or 7 (core 1).
        void dmaWrite(int core, const uint8_t *data, uint32_t bytes);
        void dmaRead(int core, uint8_t *data, uint32_t bytes);

        // Produces sound up to `cycle` on the IOP clock. Returns true when the
        // SPU2 raised its interrupt since the last call.
        [[nodiscard]] bool advanceTo(uint64_t cycle);

        // Interleaved stereo frames for the host's audio output.
        size_t takeSamples(int16_t *out, size_t maxFrames);

        // Auto-DMA PCM input, as libsd's sceSdBlockTrans sets it up (movie
        // sound): 48 kHz 16-bit stereo read from IOP RAM in 1 KB blocks
        // (512 bytes of left samples, then 512 of right), looping over a
        // buffer the game refills one half at a time. Its position moves with
        // the sound produced, so the game refills on the PS2's schedule.
        void attachIopRam(const uint8_t *ram, uint32_t size) noexcept;
        void startPcmInput(int core, uint32_t address, uint32_t size, uint32_t startOffset, bool loop);
        // The IOP address reached (bits 0..23) and, looping, the half being
        // played (bit 24), as sceSdBlockTransStatus reports them.
        [[nodiscard]] uint32_t pcmInputStatus(int core);
        uint32_t stopPcmInput(int core);

        // Save states (ps2x/iop/savestate.h).
        void saveState(ps2x::savestate::Writer &w);
        void loadState(ps2x::savestate::Reader &r);

    private:
        struct PcmInput
        {
            bool active = false;
            bool loop = false;
            uint32_t address = 0; // IOP address of the buffer
            uint32_t size = 0;    // bytes
            uint32_t frame = 0;   // stereo frames played from the buffer's start
        };
        void mixPcmInput(PcmInput &input, int32_t &left, int32_t &right);
        [[nodiscard]] static uint32_t pcmStatusOf(const PcmInput &input);

        enum class Phase : uint8_t
        {
            Off,
            Attack,
            Decay,
            Sustain,
            Release,
        };

        struct Voice
        {
            uint16_t volL = 0;
            uint16_t volR = 0;
            uint16_t pitch = 0;
            uint16_t adsr1 = 0;
            uint16_t adsr2 = 0;
            int32_t envelope = 0;   // 0..0x7FFF, read back as ENVX
            uint32_t envelopeWait = 0;
            uint32_t ssa = 0;
            uint32_t lsax = 0;
            uint32_t nax = 0;       // address of the block being played
            Phase phase = Phase::Off;
            uint32_t pitchCounter = 0;
            int sampleIndex = 0;
            uint8_t blockFlags = 0;
            std::array<int16_t, 28> decoded{};
            int32_t history1 = 0;
            int32_t history2 = 0;
            int16_t previous = 0;
        };

        struct Core
        {
            std::array<Voice, 24> voices{};
            uint16_t attr = 0;
            uint32_t irqa = 0;
            uint32_t tsa = 0;
            uint32_t endx = 0;
            uint32_t vmixl = 0;
            uint32_t vmixr = 0;
            uint16_t admas = 0;
            uint16_t statx = 0;
            uint16_t mvolL = 0x3FFF;
            uint16_t mvolR = 0x3FFF;
        };

        [[nodiscard]] uint16_t readRegister(uint32_t offset);
        void writeRegister(uint32_t offset, uint16_t value);
        void keyOn(int core, uint32_t mask);
        void keyOff(int core, uint32_t mask);
        void startBlock(Voice &voice);
        void finishBlock(int core, int index, Voice &voice);
        void tickEnvelope(Voice &voice);
        void checkIrq(uint32_t address, uint32_t words);
        void raiseIrq(int core);
        void mixOneSample(int32_t &left, int32_t &right);
        void pushFrame(int16_t left, int16_t right);

        std::vector<uint16_t> m_ram;
        std::array<Core, 2> m_cores{};
        std::array<uint16_t, kSize / 2u> m_raw{};
        uint16_t m_irqInfo = 0;
        bool m_irqPending = false;
        uint64_t m_cycle = 0;
        bool m_started = false;

        // PCM input: started and polled from the EE's sound calls, mixed here.
        std::mutex m_pcmMutex;
        std::array<PcmInput, 2> m_pcm{};
        const uint8_t *m_iopRam = nullptr;
        uint32_t m_iopRamSize = 0;

        std::mutex m_outputMutex;
        std::vector<int16_t> m_output; // ring of interleaved stereo frames
        size_t m_outputRead = 0;
        size_t m_outputCount = 0;
        std::vector<int16_t> m_batch;
    };
}

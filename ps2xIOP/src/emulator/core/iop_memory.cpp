#include "iop_memory.h"
#include <vector>
#include <cstdio>
#include "iop_spu2.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kDmaSpu0Chcr = 0x1F8010C8u;
        constexpr uint32_t kDmaSpu1Chcr = 0x1F801508u;
        constexpr uint32_t kDmaStart = 1u << 24u;
        constexpr int kDmaSpu0Irq = 0x24;
        constexpr int kDmaSpu1Irq = 0x28;

        uint32_t alignUp(uint32_t value, uint32_t alignment)
        {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }
    }

    IopMemory::IopMemory()
        : m_ram(RamSize), m_owned(RamSize), m_scratch(ScratchSize)
    {
        reset();
    }

    void IopMemory::reset()
    {
        std::fill(m_ram.begin(), m_ram.end(), uint8_t{0});
        std::fill(m_owned.begin(), m_owned.end(), uint8_t{0});
        std::fill(m_scratch.begin(), m_scratch.end(), uint8_t{0});
        m_hardware.clear();
        m_allocations.clear();
        m_heapCursor = HeapBase;
        m_moduleArenaEnd = 0x00010000u;
        m_interruptStatus = 0;
        m_interruptMask = 0;
        m_interruptControl = 1;
        m_dmaStart.reset();
    }

    uint32_t IopMemory::physicalAddress(uint32_t address) noexcept
    {
        return address & 0x1FFFFFFFu;
    }

    uint8_t IopMemory::read8(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys < RamSize)
            return m_ram[phys];
        if (phys >= ScratchBase && phys < ScratchBase + ScratchSize)
            return m_scratch[phys - ScratchBase];
        if (m_spu2 && IopSpu2::owns(phys))
        {
            const uint16_t half = m_spu2->read16(phys & ~1u);
            return static_cast<uint8_t>((phys & 1u) ? (half >> 8u) : half);
        }
        const uint32_t value = readHardware32(phys & ~3u);
        return static_cast<uint8_t>(value >> ((phys & 3u) * 8u));
    }

    uint16_t IopMemory::read16(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys + 1u < RamSize)
        {
            uint16_t value;
            std::memcpy(&value, m_ram.data() + phys, sizeof(value));
            return value;
        }
        if (m_spu2 && IopSpu2::owns(phys) && (phys & 1u) == 0u)
            return m_spu2->read16(phys);
        return static_cast<uint16_t>(read8(address) | (static_cast<uint16_t>(read8(address + 1u)) << 8u));
    }

    uint32_t IopMemory::read32(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if ((phys & 3u) == 0u && phys + 3u < RamSize)
        {
            uint32_t value;
            std::memcpy(&value, m_ram.data() + phys, sizeof(value));
            return value;
        }
        if ((phys & 3u) == 0u && phys >= ScratchBase && phys + 3u < ScratchBase + ScratchSize)
        {
            uint32_t value;
            std::memcpy(&value, m_scratch.data() + (phys - ScratchBase), sizeof(value));
            return value;
        }
        if (m_spu2 && IopSpu2::owns(phys) && (phys & 1u) == 0u)
            return static_cast<uint32_t>(m_spu2->read16(phys)) |
                   (static_cast<uint32_t>(m_spu2->read16(phys + 2u)) << 16u);
        if ((phys & 3u) == 0u && isHardwareAddress(phys))
            return readHardware32(phys);

        return static_cast<uint32_t>(read8(address)) |
               (static_cast<uint32_t>(read8(address + 1u)) << 8u) |
               (static_cast<uint32_t>(read8(address + 2u)) << 16u) |
               (static_cast<uint32_t>(read8(address + 3u)) << 24u);
    }

    void IopMemory::write8(uint32_t address, uint8_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys < RamSize)
        {
            m_ram[phys] = value;
            markOwned(phys, sizeof(value));
            return;
        }
        if (phys >= ScratchBase && phys < ScratchBase + ScratchSize)
        {
            m_scratch[phys - ScratchBase] = value;
            return;
        }
        if (m_spu2 && IopSpu2::owns(phys))
        {
            const uint32_t aligned16 = phys & ~1u;
            uint16_t half = m_spu2->read16(aligned16);
            half = (phys & 1u) ? static_cast<uint16_t>((half & 0x00FFu) | (value << 8u))
                               : static_cast<uint16_t>((half & 0xFF00u) | value);
            m_spu2->write16(aligned16, half);
            return;
        }
        const uint32_t aligned = phys & ~3u;
        uint32_t current = readHardware32(aligned);
        const uint32_t shift = (phys & 3u) * 8u;
        current = (current & ~(0xFFu << shift)) | (static_cast<uint32_t>(value) << shift);
        writeHardware32(aligned, current);
    }

    void IopMemory::write16(uint32_t address, uint16_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys + 1u < RamSize)
        {
            std::memcpy(m_ram.data() + phys, &value, sizeof(value));
            markOwned(phys, sizeof(value));
            return;
        }
        if (m_spu2 && IopSpu2::owns(phys) && (phys & 1u) == 0u)
        {
            m_spu2->write16(phys, value);
            return;
        }
        write8(address, static_cast<uint8_t>(value));
        write8(address + 1u, static_cast<uint8_t>(value >> 8u));
    }

    void IopMemory::write32(uint32_t address, uint32_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if ((phys & 3u) == 0u && phys + 3u < RamSize)
        {
            std::memcpy(m_ram.data() + phys, &value, sizeof(value));
            markOwned(phys, sizeof(value));
            return;
        }
        if ((phys & 3u) == 0u && phys >= ScratchBase && phys + 3u < ScratchBase + ScratchSize)
        {
            std::memcpy(m_scratch.data() + (phys - ScratchBase), &value, sizeof(value));
            return;
        }
        if (m_spu2 && IopSpu2::owns(phys) && (phys & 1u) == 0u)
        {
            m_spu2->write16(phys, static_cast<uint16_t>(value));
            m_spu2->write16(phys + 2u, static_cast<uint16_t>(value >> 16u));
            return;
        }
        if ((phys & 3u) == 0u)
        {
            writeHardware32(phys, value);
            return;
        }
        write8(address, static_cast<uint8_t>(value));
        write8(address + 1u, static_cast<uint8_t>(value >> 8u));
        write8(address + 2u, static_cast<uint8_t>(value >> 16u));
        write8(address + 3u, static_cast<uint8_t>(value >> 24u));
    }

    bool IopMemory::readRam(uint32_t address, void *destination, size_t size) const
    {
        const uint32_t phys = physicalAddress(address);
        if ((!destination && size != 0u) || phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
            std::memcpy(destination, m_ram.data() + phys, size);
        return true;
    }

    bool IopMemory::writeRam(uint32_t address, const void *source, size_t size)
    {
        const uint32_t phys = physicalAddress(address);
        if ((!source && size != 0u) || phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
        {
            std::memcpy(m_ram.data() + phys, source, size);
            markOwned(phys, size);
        }
        return true;
    }

    bool IopMemory::zeroRam(uint32_t address, size_t size)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
        {
            std::memset(m_ram.data() + phys, 0, size);
            markOwned(phys, size);
        }
        return true;
    }

    bool IopMemory::ownsRamRange(uint32_t address, size_t size) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys > RamSize || size > RamSize - phys)
            return false;
        return std::all_of(m_owned.begin() + phys, m_owned.begin() + phys + size,
                           [](uint8_t value)
                           { return value != 0u; });
    }

    void IopMemory::markOwned(uint32_t address, size_t size)
    {
        if (address > RamSize || size > RamSize - address)
            return;
        std::fill(m_owned.begin() + address, m_owned.begin() + address + size, uint8_t{1});
    }

    bool IopMemory::isHardwareAddress(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        return (phys >= HardwareBase && phys < HardwareEnd) ||
               (phys >= Spu2Base && phys < Spu2End) ||
               (phys >= SifBase && phys < SifEnd);
    }

    uint32_t IopMemory::readHardware32(uint32_t address) const
    {
        const auto value = m_hardware.find(address);
        if (value != m_hardware.end())
            return value->second;
        switch (address)
        {
        case 0x1F801070u:
            return m_interruptStatus;
        case 0x1F801074u:
            return m_interruptMask;
        case 0x1F801078u:
            return m_interruptControl;
        default:
            return 0u;
        }
    }

    void IopMemory::writeHardware32(uint32_t address, uint32_t value)
    {
        switch (address)
        {
        case 0x1F801070u:
            m_interruptStatus &= value;
            return;
        case 0x1F801074u:
            m_interruptMask = value;
            return;
        case 0x1F801078u:
            m_interruptControl = value & 1u;
            return;
        default:
            break;
        }

        m_hardware[address] = value;
        if ((address != kDmaSpu0Chcr && address != kDmaSpu1Chcr) || (value & kDmaStart) == 0u)
            return;

        const bool secondCore = address == kDmaSpu1Chcr;
        m_hardware[address] = value & ~kDmaStart;

        if (m_spu2)
        {
            // Move the data now (MADR at CHCR-8, BCR at CHCR-4); the completion
            // interrupt still follows after the modelled transfer time below.
            const uint32_t madr = physicalAddress(m_hardware[address - 8u]);
            const uint32_t bcr = m_hardware[address - 4u];
            const uint64_t bytes = static_cast<uint64_t>(std::max<uint32_t>(bcr & 0xFFFFu, 1u)) *
                                   std::max<uint32_t>(bcr >> 16u, 1u) * 4u;
            if (madr < RamSize && bytes <= RamSize - madr)
            {
                if ((value & 1u) != 0u)
                    m_spu2->dmaWrite(secondCore ? 1 : 0, m_ram.data() + madr, static_cast<uint32_t>(bytes));
                else
                {
                    m_spu2->dmaRead(secondCore ? 1 : 0, m_ram.data() + madr, static_cast<uint32_t>(bytes));
                    markOwned(madr, static_cast<size_t>(bytes));
                }
            }
        }

        const uint32_t statusAddress = 0x1F900344u + (secondCore ? 0x400u : 0u);
        const uint32_t alignedStatus = statusAddress & ~3u;
        const uint32_t shift = (statusAddress & 2u) * 8u;
        uint32_t status = 0u;
        if (const auto current = m_hardware.find(alignedStatus); current != m_hardware.end())
            status = current->second;
        status |= 0x80u << shift;
        m_hardware[alignedStatus] = status;

        const uint32_t blockControlAddress = address - sizeof(uint32_t);
        uint32_t blockControl = 0u;
        if (const auto current = m_hardware.find(blockControlAddress); current != m_hardware.end())
            blockControl = current->second;
        const uint32_t wordsPerBlock = std::max<uint32_t>(blockControl & 0xFFFFu, 1u);
        const uint32_t blockCount = std::max<uint32_t>(blockControl >> 16u, 1u);
        const uint64_t transferWords = static_cast<uint64_t>(wordsPerBlock) * blockCount;
        m_dmaStart = DmaStart{
            secondCore ? kDmaSpu1Irq : kDmaSpu0Irq,
            std::max<uint64_t>(transferWords * 2u, 64u),
        };
    }

    std::optional<IopMemory::DmaStart> IopMemory::takeDmaStart() noexcept
    {
        std::optional<DmaStart> result = m_dmaStart;
        m_dmaStart.reset();
        return result;
    }

    uint32_t IopMemory::allocate(uint32_t size, uint32_t alignment, std::optional<uint32_t> fixed)
    {
        size = alignUp(std::max(size, 1u), 16u);
        alignment = std::max<uint32_t>(alignment, 4u);
        if (fixed)
        {
            const uint32_t address = *fixed;
            if (address < HeapBase || address + size > HeapLimit)
                return 0u;
            for (const auto &block : m_allocations)
                if (address < block.address + block.size && block.address < address + size)
                    return 0u;
            m_allocations.push_back({address, size});
            markOwned(address, size);
            return address;
        }

        // First fit from the start of the heap, as the IOP's sysmem does, so
        // blocks the game freed (a movie's sound buffer, a level's data) are
        // used again. Searching up from the highest block ever handed out ran
        // out of heap after a few movies and loads: allocations then returned
        // 0, and Manhunt streamed the reporter movie's sound to address 0.
        uint32_t candidate = alignUp(HeapBase, alignment);
        for (;;)
        {
            bool overlap = false;
            for (const auto &block : m_allocations)
            {
                if (candidate < block.address + block.size && block.address < candidate + size)
                {
                    candidate = alignUp(block.address + block.size, alignment);
                    overlap = true;
                    break;
                }
            }
            if (!overlap)
                break;
        }
        if (candidate > HeapLimit || size > HeapLimit - candidate)
        {
            if (const uint32_t below = allocateBelowHeap(size, alignment))
                return below;
            static uint32_t s_failures = 0u;
            if (s_failures++ < 16u)
                std::fprintf(stderr, "[iop:heap] no room for 0x%x bytes (largest free block 0x%x, %zu blocks)\n",
                             size, maxFreeMemory(), m_allocations.size());
            return 0u;
        }
        m_allocations.push_back({candidate, size});
        markOwned(candidate, size);
        m_heapCursor = std::max(m_heapCursor, candidate + size);
        return candidate;
    }

    bool IopMemory::freeAllocation(uint32_t address)
    {
        const auto block = std::find_if(m_allocations.begin(), m_allocations.end(),
                                        [&](const Allocation &candidate)
                                        { return candidate.address == address; });
        if (block == m_allocations.end())
            return false;
        std::fill(m_owned.begin() + block->address,
                  m_owned.begin() + block->address + block->size,
                  uint8_t{0});
        m_allocations.erase(block);
        return true;
    }

    bool IopMemory::rangeFree(uint32_t address, uint32_t size) const
    {
        for (const auto &block : m_allocations)
            if (address < block.address + block.size && block.address < address + size)
                return false;
        return true;
    }

    uint32_t IopMemory::spillOverFloor() const noexcept
    {
        // Room above the modules for one more (128 KB), should the game load
        // one after the heap filled up.
        constexpr uint32_t kLateModuleRoom = 0x20000u;
        return alignUp(m_moduleArenaEnd, 0x1000u) + kLateModuleRoom;
    }

    uint32_t IopMemory::allocateBelowHeap(uint32_t size, uint32_t alignment)
    {
        // The heap is full: the free RAM between the loaded modules and the
        // heap, filled from the top down. (The IOP's own sysmem shares all of
        // RAM between modules and allocations; here modules get the bottom
        // and the heap the top, and Manhunt's levels filled the 832 KB heap.)
        const uint32_t floor = spillOverFloor();
        if (floor >= HeapBase || size > HeapBase - floor)
            return 0u;
        uint32_t candidate = (HeapBase - size) & ~(alignment - 1u);
        for (;;)
        {
            if (candidate < floor)
                return 0u;
            bool overlap = false;
            for (const auto &block : m_allocations)
            {
                if (candidate < block.address + block.size && block.address < candidate + size)
                {
                    if (block.address < floor + size)
                        return 0u;
                    candidate = (block.address - size) & ~(alignment - 1u);
                    overlap = true;
                    break;
                }
            }
            if (!overlap)
                break;
        }
        m_allocations.push_back({candidate, size});
        markOwned(candidate, size);
        static uint32_t s_logged = 0u;
        if (s_logged++ < 16u)
            std::fprintf(stderr, "[iop:heap] full: 0x%x bytes at 0x%06x, below the heap\n", size, candidate);
        return candidate;
    }

    uint32_t IopMemory::maxFreeMemory() const
    {
        // The largest free block of the heap.
        std::vector<Allocation> blocks;
        for (const auto &block : m_allocations)
            if (block.address < HeapLimit && block.address + block.size > HeapBase)
                blocks.push_back(block);
        std::sort(blocks.begin(), blocks.end(), [](const Allocation &left, const Allocation &right)
                  { return left.address < right.address; });
        uint32_t cursor = HeapBase;
        uint32_t largest = 0u;
        for (const auto &block : blocks)
        {
            if (block.address > cursor)
                largest = std::max(largest, block.address - cursor);
            cursor = std::max(cursor, block.address + block.size);
        }
        if (HeapLimit > cursor)
            largest = std::max(largest, HeapLimit - cursor);
        // The spill-over region below the heap, from its top down.
        const uint32_t floor = spillOverFloor();
        if (floor < HeapBase)
        {
            uint32_t top = HeapBase;
            std::vector<Allocation> low;
            for (const auto &block : m_allocations)
                if (block.address < HeapBase && block.address + block.size > floor)
                    low.push_back(block);
            std::sort(low.begin(), low.end(), [](const Allocation &left, const Allocation &right)
                      { return left.address > right.address; });
            for (const auto &block : low)
            {
                const uint32_t blockEnd = block.address + block.size;
                if (top > blockEnd)
                    largest = std::max(largest, top - std::max(blockEnd, floor));
                top = std::min(top, std::max(block.address, floor));
            }
            if (top > floor)
                largest = std::max(largest, top - floor);
        }
        return largest;
    }

    std::optional<IopMemory::Allocation> IopMemory::allocationContaining(uint32_t address) const
    {
        const auto block = std::find_if(m_allocations.begin(), m_allocations.end(),
                                        [&](const Allocation &candidate)
                                        {
                                            return address >= candidate.address &&
                                                   address < candidate.address + candidate.size;
                                        });
        if (block == m_allocations.end())
            return std::nullopt;
        return *block;
    }

    std::string IopMemory::readString(uint32_t address, size_t limit) const
    {
        std::string result;
        result.reserve(std::min<size_t>(limit, 64u));
        for (size_t i = 0; i < limit; ++i)
        {
            const char ch = static_cast<char>(read8(address + static_cast<uint32_t>(i)));
            if (ch == '\0')
                break;
            result.push_back(ch);
        }
        return result;
    }
}

namespace ps2x::iop::detail
{
    // Save states: RAM, which bytes are owned, scratch, hardware registers,
    // the heap's blocks and cursors, interrupt registers, a pending DMA start.
    void IopMemory::saveState(ps2x::savestate::Writer &w) const
    {
        w.begin("IMEM");
        w.podVector(m_ram);
        w.podVector(m_owned);
        w.podVector(m_scratch);
        ps2x::savestate::writePodMap<uint32_t, uint32_t>(w, m_hardware);
        w.u64(m_allocations.size());
        for (const Allocation &block : m_allocations)
        {
            w.u32(block.address);
            w.u32(block.size);
        }
        w.u32(m_heapCursor);
        w.u32(m_moduleArenaEnd);
        w.u32(m_interruptStatus);
        w.u32(m_interruptMask);
        w.u32(m_interruptControl);
        w.boolean(m_dmaStart.has_value());
        if (m_dmaStart)
        {
            w.i32(m_dmaStart->irq);
            w.u64(m_dmaStart->delayCycles);
        }
        w.end();
    }

    void IopMemory::loadState(ps2x::savestate::Reader &r)
    {
        r.begin("IMEM");
        // Same sizes as at boot, so pointers into RAM (the SPU2's) stay valid.
        std::vector<uint8_t> ram;
        r.podVector(ram);
        if (ram.size() != m_ram.size())
            throw ps2x::savestate::Error("savestate: IOP RAM size differs");
        std::memcpy(m_ram.data(), ram.data(), ram.size());
        r.podVector(m_owned);
        r.podVector(m_scratch);
        ps2x::savestate::readPodMap<uint32_t, uint32_t>(r, m_hardware);
        m_allocations.resize(static_cast<size_t>(r.u64()));
        for (Allocation &block : m_allocations)
        {
            block.address = r.u32();
            block.size = r.u32();
        }
        m_heapCursor = r.u32();
        m_moduleArenaEnd = r.u32();
        m_interruptStatus = r.u32();
        m_interruptMask = r.u32();
        m_interruptControl = r.u32();
        m_dmaStart.reset();
        if (r.boolean())
        {
            DmaStart start{};
            start.irq = r.i32();
            start.delayCycles = r.u64();
            m_dmaStart = start;
        }
        r.end();
    }
}

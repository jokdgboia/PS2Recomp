#pragma once

#include "../core/iop_memory.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>

namespace ps2x::iop::detail
{
    // printf-style formatting for IOP guest code (32-bit MIPS o32 ABI).
    // nextSlot(alignTo64) returns the next 32-bit argument slot; when
    // alignTo64 is set the caller first skips to an even slot (64-bit values).
    // Supports %d %i %u %x %X %o %c %s %p %% with flags, width, precision and
    // h/hh/l/ll/z size modifiers. IOP modules have no FPU, so no %f.
    inline std::string formatIopGuest(const IopMemory &memory, const std::string &format,
                                      const std::function<uint32_t(bool)> &nextSlot)
    {
        std::string out;
        for (size_t i = 0; i < format.size(); ++i)
        {
            const char c = format[i];
            if (c != '%')
            {
                out += c;
                continue;
            }
            if (i + 1 < format.size() && format[i + 1] == '%')
            {
                out += '%';
                ++i;
                continue;
            }
            std::string spec = "%";
            size_t j = i + 1;
            while (j < format.size() && std::string("-+ #0").find(format[j]) != std::string::npos)
                spec += format[j++];
            if (j < format.size() && format[j] == '*')
            {
                spec += std::to_string(static_cast<int32_t>(nextSlot(false)));
                ++j;
            }
            while (j < format.size() && format[j] >= '0' && format[j] <= '9')
                spec += format[j++];
            if (j < format.size() && format[j] == '.')
            {
                spec += format[j++];
                if (j < format.size() && format[j] == '*')
                {
                    spec += std::to_string(static_cast<int32_t>(nextSlot(false)));
                    ++j;
                }
                while (j < format.size() && format[j] >= '0' && format[j] <= '9')
                    spec += format[j++];
            }
            int longs = 0;
            while (j < format.size() && std::string("hlzjtq").find(format[j]) != std::string::npos)
            {
                if (format[j] == 'l' || format[j] == 'q')
                    ++longs;
                ++j;
            }
            if (j >= format.size())
            {
                out += format.substr(i);
                break;
            }
            const char conv = format[j];
            char buffer[512];
            buffer[0] = '\0';
            switch (conv)
            {
            case 'd':
            case 'i':
            case 'u':
            case 'x':
            case 'X':
            case 'o':
            {
                uint64_t value = 0;
                if (longs >= 2)
                {
                    const uint64_t lo = nextSlot(true);
                    const uint64_t hi = nextSlot(false);
                    value = lo | (hi << 32);
                }
                else
                {
                    value = nextSlot(false);
                    if (conv == 'd' || conv == 'i')
                        value = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(value)));
                }
                spec += "ll";
                spec += conv;
                if (conv == 'd' || conv == 'i')
                    std::snprintf(buffer, sizeof(buffer), spec.c_str(), static_cast<long long>(value));
                else
                    std::snprintf(buffer, sizeof(buffer), spec.c_str(), static_cast<unsigned long long>(value));
                break;
            }
            case 'c':
                spec += 'c';
                std::snprintf(buffer, sizeof(buffer), spec.c_str(), static_cast<int>(nextSlot(false) & 0xFFu));
                break;
            case 'p':
                std::snprintf(buffer, sizeof(buffer), "0x%08x", nextSlot(false));
                break;
            case 's':
            {
                const uint32_t address = nextSlot(false);
                const std::string text = address ? memory.readString(address, 1024u) : std::string("(null)");
                spec += 's';
                std::snprintf(buffer, sizeof(buffer), spec.c_str(), text.c_str());
                break;
            }
            default:
                // Unknown conversion: keep it verbatim.
                out += format.substr(i, j - i + 1);
                i = j;
                continue;
            }
            out += buffer;
            i = j;
        }
        return out;
    }

    // Argument slots of a variadic call: registers first (from index
    // firstRegister of a0..a3), then the caller's stack at sp+16.
    inline std::function<uint32_t(bool)> iopVarargSlots(const IopMemory &memory, const uint32_t *gpr, int firstRegister)
    {
        auto index = std::make_shared<int>(firstRegister);
        return [&memory, gpr, index](bool alignTo64) -> uint32_t
        {
            if (alignTo64 && (*index & 1))
                ++*index;
            const int slot = (*index)++;
            if (slot < 4)
                return gpr[4 + slot];
            return memory.read32(gpr[29] + 16u + static_cast<uint32_t>(slot - 4) * 4u);
        };
    }

    // Argument slots of a va_list pointer (vsprintf).
    inline std::function<uint32_t(bool)> iopVaListSlots(const IopMemory &memory, uint32_t vaList)
    {
        auto cursor = std::make_shared<uint32_t>(vaList);
        return [&memory, cursor](bool alignTo64) -> uint32_t
        {
            if (alignTo64)
                *cursor = (*cursor + 7u) & ~7u;
            const uint32_t value = memory.read32(*cursor);
            *cursor += 4u;
            return value;
        };
    }
}

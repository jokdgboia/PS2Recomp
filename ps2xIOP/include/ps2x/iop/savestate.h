#pragma once

// Save states: a binary stream of tagged sections, one per subsystem. Each
// part of the runtime writes what it needs to continue exactly where it was
// (guest memory, registers, threads, the I/O processor, the sound chip, ...)
// and reads it back. Sections carry their size, so a reader can check that it
// consumed exactly what was written and stop at the first mismatch instead of
// continuing with half a state.

#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ps2x::savestate
{
    struct Error : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    class Writer
    {
    public:
        void bytes(const void *data, size_t size)
        {
            const auto *p = static_cast<const uint8_t *>(data);
            m_data.insert(m_data.end(), p, p + size);
        }

        template <typename T>
        void pod(const T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            bytes(&value, sizeof(T));
        }

        void u8(uint8_t v) { pod(v); }
        void u32(uint32_t v) { pod(v); }
        void u64(uint64_t v) { pod(v); }
        void i32(int32_t v) { pod(v); }
        void boolean(bool v) { u8(v ? 1u : 0u); }

        void string(const std::string &s)
        {
            u32(static_cast<uint32_t>(s.size()));
            bytes(s.data(), s.size());
        }

        template <typename T>
        void podVector(const std::vector<T> &v)
        {
            static_assert(std::is_trivially_copyable_v<T>, "podVector() needs a trivially copyable type");
            u64(v.size());
            if (!v.empty())
                bytes(v.data(), v.size() * sizeof(T));
        }

        // A section: 4-character tag, then its size, then its contents.
        void begin(const char (&tag)[5])
        {
            bytes(tag, 4);
            m_open.push_back(m_data.size());
            u64(0u); // size, patched by end()
        }

        void end()
        {
            if (m_open.empty())
                throw Error("savestate: end() without begin()");
            const size_t at = m_open.back();
            m_open.pop_back();
            const uint64_t size = m_data.size() - at - sizeof(uint64_t);
            std::memcpy(m_data.data() + at, &size, sizeof(size));
        }

        [[nodiscard]] const std::vector<uint8_t> &data() const { return m_data; }
        [[nodiscard]] std::vector<uint8_t> take() { return std::move(m_data); }

    private:
        std::vector<uint8_t> m_data;
        std::vector<size_t> m_open;
    };

    class Reader
    {
    public:
        Reader(const uint8_t *data, size_t size) : m_data(data), m_size(size) {}

        void bytes(void *out, size_t size)
        {
            if (size > m_size - m_pos)
                throw Error("savestate: read past the end");
            std::memcpy(out, m_data + m_pos, size);
            m_pos += size;
        }

        template <typename T>
        T pod()
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            T value{};
            bytes(&value, sizeof(T));
            return value;
        }

        template <typename T>
        void pod(T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            bytes(&value, sizeof(T)); // also arrays, which cannot be returned by value
        }

        uint8_t u8() { return pod<uint8_t>(); }
        uint32_t u32() { return pod<uint32_t>(); }
        uint64_t u64() { return pod<uint64_t>(); }
        int32_t i32() { return pod<int32_t>(); }
        bool boolean() { return u8() != 0u; }

        std::string string()
        {
            const uint32_t n = u32();
            std::string s(n, '\0');
            if (n)
                bytes(s.data(), n);
            return s;
        }

        template <typename T>
        void podVector(std::vector<T> &v)
        {
            static_assert(std::is_trivially_copyable_v<T>, "podVector() needs a trivially copyable type");
            const uint64_t n = u64();
            if (n > (m_size - m_pos) / (sizeof(T) ? sizeof(T) : 1u))
                throw Error("savestate: vector larger than the data left");
            v.resize(static_cast<size_t>(n));
            if (n)
                bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
        }

        void begin(const char (&tag)[5])
        {
            char got[4];
            bytes(got, 4);
            if (std::memcmp(got, tag, 4) != 0)
                throw Error(std::string("savestate: expected section ") + tag + ", found " + std::string(got, 4));
            const uint64_t size = u64();
            if (size > m_size - m_pos)
                throw Error(std::string("savestate: section ") + tag + " is cut short");
            m_open.push_back({m_pos + static_cast<size_t>(size), std::string(tag)});
        }

        void end()
        {
            if (m_open.empty())
                throw Error("savestate: end() without begin()");
            const auto [expected, tag] = m_open.back();
            m_open.pop_back();
            if (m_pos != expected)
                throw Error("savestate: section " + tag + " read " + std::to_string(m_pos) + " of " + std::to_string(expected));
        }

        [[nodiscard]] bool atEnd() const { return m_pos == m_size; }

    private:
        const uint8_t *m_data = nullptr;
        size_t m_size = 0;
        size_t m_pos = 0;
        std::vector<std::pair<size_t, std::string>> m_open;
    };

    // Maps of plain keys and values.
    template <typename K, typename V, typename Map>
    void writePodMap(Writer &w, const Map &map)
    {
        w.u64(map.size());
        for (const auto &[key, value] : map)
        {
            w.pod<K>(key);
            w.pod<V>(value);
        }
    }

    template <typename K, typename V, typename Map>
    void readPodMap(Reader &r, Map &map)
    {
        map.clear();
        const uint64_t n = r.u64();
        for (uint64_t i = 0; i < n; ++i)
        {
            const K key = r.pod<K>();
            map[key] = r.pod<V>();
        }
    }
}

#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::human {

// One file of named arrays (Tools/Main/HumanForge/atlas/pack.py writes it): "HUMAN001", the size of a JSON table, the
// table, and the arrays, each on a 16-byte boundary. Little-endian.
class Pack {
public:
    explicit Pack(const std::filesystem::path& file);

    // The array as it lies in the file. Throws when it is missing or of another type.
    template <class T> std::span<const T> get(const std::string& name) const {
        const auto [at, bytes, width] = find(name);
        if (width != scalarSize<T>() || bytes % sizeof(T) != 0) { throw std::runtime_error("Array " + name + " has another type"); }
        return {reinterpret_cast<const T*>(data_.data() + at), bytes / sizeof(T)};
    }
    bool has(const std::string& name) const { return arrays_.contains(name); }
    const nlohmann::json& facts() const { return facts_; }

private:
    struct Place { size_t at, bytes, width; };
    Place find(const std::string& name) const;
    template <class T> static constexpr size_t scalarSize() {
        if constexpr (requires { typename T::value_type; }) { return sizeof(typename T::value_type); } else { return sizeof(T); }
    }

    std::vector<std::byte> data_;
    nlohmann::json arrays_, facts_;
    size_t start_ = 0;
};

} // namespace engine::human

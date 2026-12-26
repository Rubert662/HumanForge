#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace engine::render {

// Results worth keeping for the next run, one file each in a folder, under a hash of what they were made from.
// Failing to keep or find one is never an error: it is made again. Usable from several threads and engines at once.
class DiskCache {
public:
    // Without a folder, nothing is kept. Files keep the given extension, dot included.
    DiskCache(std::filesystem::path folder, std::string extension, uintmax_t largest)
        : folder_(std::move(folder)), extension_(std::move(extension)), largest_(largest) {}

    static uint64_t hash(std::span<const std::byte> data, uint64_t seed);

    std::optional<std::vector<std::byte>> load(uint64_t key) const;
    void store(uint64_t key, std::span<const std::byte> data) const;
    // Drops the files used longest ago until the rest fit.
    void prune() const;

private:
    std::filesystem::path pathOf(uint64_t key) const;

    std::filesystem::path folder_;
    std::string extension_;
    uintmax_t largest_;
};

} // namespace engine::render

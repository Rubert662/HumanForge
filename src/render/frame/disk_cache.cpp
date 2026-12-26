#include "render/frame/disk_cache.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <thread>

namespace engine::render {
namespace {

struct Header {
    uint64_t key = 0;
    uint64_t size = 0;
    uint64_t checksum = 0;
};

} // namespace

uint64_t DiskCache::hash(std::span<const std::byte> data, uint64_t seed) {
    uint64_t value = seed ^ 0x9E3779B97F4A7C15ULL;
    const auto mix = [&](uint64_t word) {
        value = (value ^ word) * 0xFF51AFD7ED558CCDULL;
        value ^= value >> 32U;
    };
    size_t at = 0;
    for (; at + 8 <= data.size(); at += 8) {
        uint64_t word = 0;
        std::memcpy(&word, data.data() + at, 8);
        mix(word);
    }
    for (; at < data.size(); ++at) { mix(static_cast<uint64_t>(data[at])); }
    return value;
}

std::filesystem::path DiskCache::pathOf(uint64_t key) const {
    constexpr const char* digits = "0123456789abcdef";
    std::string name;
    for (int shift = 60; shift >= 0; shift -= 4) { name += digits[(key >> static_cast<unsigned>(shift)) & 15U]; }
    return folder_ / (name + extension_);
}

std::optional<std::vector<std::byte>> DiskCache::load(uint64_t key) const {
    if (folder_.empty()) { return std::nullopt; }
    const auto path = pathOf(key);
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size < sizeof(Header)) { return std::nullopt; }
    std::ifstream input(path, std::ios::binary);
    Header header;
    if (!input.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.key != key || header.size != size - sizeof(header)) {
        return std::nullopt;
    }
    std::vector<std::byte> data(header.size);
    if (!input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()))
        || hash(data, key) != header.checksum) {
        return std::nullopt;
    }
    input.close();
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), error);
    return data;
}

void DiskCache::store(uint64_t key, std::span<const std::byte> data) const {
    if (folder_.empty()) { return; }
    // Written aside and renamed, so that another engine never reads half a file.
    std::error_code error;
    std::filesystem::create_directories(folder_, error);
    const auto path = pathOf(key);
    auto partial = path;
    partial += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()) ^ reinterpret_cast<uintptr_t>(this));
    const Header header{key, data.size(), hash(data, key)};
    std::ofstream output(partial, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    output.close();
    if (output) { std::filesystem::rename(partial, path, error); }
    if (!output || error) { std::filesystem::remove(partial, error); }
}

void DiskCache::prune() const {
    if (folder_.empty()) { return; }
    struct File {
        std::filesystem::file_time_type time;
        uintmax_t size;
        std::filesystem::path path;
    };
    std::error_code error;
    std::vector<File> files;
    uintmax_t total = 0;
    for (auto at = std::filesystem::directory_iterator(folder_, error); !error && at != std::filesystem::directory_iterator(); at.increment(error)) {
        if (at->path().extension() != extension_) { continue; }
        std::error_code failed;
        const File file{at->last_write_time(failed), at->file_size(failed), at->path()};
        if (failed) { continue; }  // Another engine removed it meanwhile.
        files.push_back(file);
        total += file.size;
    }
    std::ranges::sort(files, {}, &File::time);
    for (const auto& file : files) {
        if (total <= largest_) { return; }
        std::filesystem::remove(file.path, error);
        total -= file.size;
    }
}

} // namespace engine::render

#pragma once

#include "assets/texture_compress.hpp"
#include "render/frame/disk_cache.hpp"

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace engine::render {

// Compresses textures on threads of its own, and keeps the results in a folder for the next run. Until one is
// ready its uncompressed version is drawn.
class TextureCompressor {
public:
    using Source = std::shared_ptr<const assets::Image>;
    struct Result {
        Source image;
        assets::TextureUse use = assets::TextureUse::color;
        assets::CompressedImage compressed;  // Without levels where blocks would show, or on failure.
    };

    // Without a folder, nothing is kept.
    explicit TextureCompressor(std::filesystem::path folder) : cache_(std::move(folder), ".tex", uintmax_t{1} << 30U) {}
    ~TextureCompressor();
    TextureCompressor(const TextureCompressor&) = delete;
    TextureCompressor& operator=(const TextureCompressor&) = delete;

    void request(Source image, assets::TextureUse use);
    // Up to `limit` finished textures, or everything requested so far when told to wait.
    std::vector<Result> take(bool wait, size_t limit);

private:
    void work();
    assets::CompressedImage compress(const assets::Image& image, assets::TextureUse use) const;

    DiskCache cache_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Result> waiting_;
    std::vector<Result> done_;
    size_t open_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

} // namespace engine::render

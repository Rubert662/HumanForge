#include "render/frame/texture_compressor.hpp"

#include "core/jobs.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <utility>

namespace engine::render {
namespace {

constexpr size_t threadCount = 3;
constexpr uint64_t encoderVersion = 2;  // Raise it when the encoder's output changes.
// Flat-colored art with hard edges can need more colors in a block than it holds. Those textures stay whole.
constexpr double largestError = 20.0;

std::vector<assets::CompressedImage::Level> layout(uint32_t width, uint32_t height, size_t& size) {
    std::vector<assets::CompressedImage::Level> levels;
    size = 0;
    while (true) {
        levels.push_back({width, height, size});
        size += size_t{(width + 3) / 4} * ((height + 3) / 4) * 16;
        if (width == 1 && height == 1) { return levels; }
        width = std::max(1U, width / 2);
        height = std::max(1U, height / 2);
    }
}

} // namespace

TextureCompressor::~TextureCompressor() {
    {
        const std::scoped_lock lock(mutex_);
        waiting_.clear();
        stop_ = true;
    }
    changed_.notify_all();
    for (auto& thread : threads_) { thread.join(); }
}

void TextureCompressor::request(Source image, assets::TextureUse use) {
    if (threads_.empty()) { cache_.prune(); }
    {
        const std::scoped_lock lock(mutex_);
        waiting_.push_back({std::move(image), use, {}});
        ++open_;
    }
    if (threads_.size() < threadCount) { threads_.emplace_back([this] { work(); }); }
    changed_.notify_all();
}

std::vector<TextureCompressor::Result> TextureCompressor::take(bool wait, size_t limit) {
    std::unique_lock lock(mutex_);
    if (wait) {
        changed_.wait(lock, [this] { return open_ == 0; });
        limit = done_.size();
    }
    const auto end = done_.begin() + static_cast<std::ptrdiff_t>(std::min(limit, done_.size()));
    std::vector<Result> taken(std::make_move_iterator(done_.begin()), std::make_move_iterator(end));
    done_.erase(done_.begin(), end);
    return taken;
}

void TextureCompressor::work() {
    core::lowerThreadPriority();
    std::unique_lock lock(mutex_);
    while (true) {
        changed_.wait(lock, [this] { return stop_ || !waiting_.empty(); });
        if (stop_) { return; }
        Result result = std::move(waiting_.front());
        waiting_.pop_front();
        lock.unlock();
        try {
            result.compressed = compress(*result.image, result.use);
        } catch (const std::exception&) {
            result.compressed = {};
        }
        lock.lock();
        done_.push_back(std::move(result));
        --open_;
        changed_.notify_all();
    }
}

assets::CompressedImage TextureCompressor::compress(const assets::Image& image, assets::TextureUse use) const {
    const std::array<uint64_t, 3> facts{encoderVersion, uint64_t{image.width} << 32U | image.height, static_cast<uint64_t>(use)};
    const uint64_t key = DiskCache::hash(image.rgba, DiskCache::hash(std::as_bytes(std::span(facts)), 0));
    assets::CompressedImage result;
    size_t size = 0;
    const auto levels = layout(image.width, image.height, size);
    // The blocks, if they are worth using, and then the error.
    constexpr size_t errorSize = sizeof(result.meanSquaredError);
    if (auto kept = cache_.load(key); kept && (kept->size() == size + errorSize || kept->size() == errorSize)) {
        std::memcpy(&result.meanSquaredError, kept->data() + kept->size() - errorSize, errorSize);
        kept->resize(kept->size() - errorSize);
        if (!kept->empty()) { result.levels = levels; }
        result.blocks = std::move(*kept);
        return result;
    }
    result = assets::compressTexture(image, use, false);
    if (result.meanSquaredError > largestError) {
        result.levels.clear();
        result.blocks.clear();
    }
    auto data = result.blocks;
    const auto error = std::as_bytes(std::span(&result.meanSquaredError, 1));
    data.insert(data.end(), error.begin(), error.end());
    cache_.store(key, data);
    return result;
}

} // namespace engine::render

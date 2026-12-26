#pragma once

#include "assets/mesh_simplify.hpp"
#include "core/jobs.hpp"
#include "render/frame/disk_cache.hpp"

#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace engine::render {

// Builds levels of detail on threads of its own, and keeps them in a folder for the next run: big scans take
// seconds, and until theirs are ready they simply draw in full.
class LevelBuilder {
public:
    using Source = std::shared_ptr<const assets::Mesh>;
    struct Result {
        Source mesh;
        std::vector<assets::LodLevel> levels;
    };

    // Without a folder, nothing is kept.
    explicit LevelBuilder(std::filesystem::path folder) : cache_(std::move(folder), ".lod", uintmax_t{1} << 29U) {}
    LevelBuilder(const LevelBuilder&) = delete;
    LevelBuilder& operator=(const LevelBuilder&) = delete;
    ~LevelBuilder() {
        {
            const std::scoped_lock lock(mutex_);
            waiting_.clear();
            stop_ = true;
        }
        changed_.notify_all();
        for (auto& thread : threads_) { thread.join(); }
    }

    void request(Source mesh) {
        if (threads_.empty()) { cache_.prune(); }
        {
            const std::scoped_lock lock(mutex_);
            waiting_.push_back(std::move(mesh));
            ++open_;
        }
        if (threads_.size() < threadCount) { threads_.emplace_back([this] { work(); }); }
        changed_.notify_all();
    }

    // Up to `limit` finished meshes, or everything requested so far when told to wait.
    std::vector<Result> take(bool wait, size_t limit) {
        std::unique_lock lock(mutex_);
        if (wait) { changed_.wait(lock, [this] { return open_ == 0; }); }
        if (wait || done_.size() <= limit) { return std::exchange(done_, {}); }
        const auto end = done_.begin() + static_cast<std::ptrdiff_t>(limit);
        std::vector<Result> taken(std::make_move_iterator(done_.begin()), std::make_move_iterator(end));
        done_.erase(done_.begin(), end);
        return taken;
    }

private:
    static constexpr size_t threadCount = 3;
    static constexpr uint64_t simplifierVersion = 3;  // Raise it when buildLods gives other levels.
    static constexpr size_t smallestKept = 2048;      // Triangles. Below that, building takes no longer than reading.

    // A file holds each level's error, number of indices and indices.
    std::vector<assets::LodLevel> build(const assets::Mesh& mesh) const {
        if (mesh.indices.size() / 3 < smallestKept) { return assets::buildLods(mesh); }
        static_assert(sizeof(assets::Vertex) == 100, "Padding would make the hash random");
        const std::array<uint64_t, 3> facts{simplifierVersion, mesh.vertices.size(), mesh.indices.size()};
        const uint64_t key = DiskCache::hash(std::as_bytes(std::span(mesh.indices)),
            DiskCache::hash(std::as_bytes(std::span(mesh.vertices)), DiskCache::hash(std::as_bytes(std::span(facts)), 0)));
        std::vector<assets::LodLevel> levels;
        if (const auto kept = cache_.load(key)) {
            size_t at = 0;
            const auto read = [&](void* target, size_t size) {
                if (size > kept->size() - at) { return false; }
                if (size > 0) { std::memcpy(target, kept->data() + at, size); }
                at += size;
                return true;
            };
            bool whole = true;
            while (whole && at < kept->size()) {
                auto& level = levels.emplace_back();
                uint32_t count = 0;
                whole = read(&level.error, sizeof(level.error)) && read(&count, sizeof(count)) && count <= mesh.indices.size();
                if (whole) {
                    level.indices.resize(count);
                    whole = read(level.indices.data(), count * sizeof(uint32_t));
                }
            }
            if (whole) { return levels; }
        }
        levels = assets::buildLods(mesh);
        std::vector<std::byte> data;
        const auto write = [&](const auto& values) {
            const auto bytes = std::as_bytes(std::span(values));
            data.insert(data.end(), bytes.begin(), bytes.end());
        };
        for (const auto& level : levels) {
            write(std::array{level.error});
            write(std::array{static_cast<uint32_t>(level.indices.size())});
            write(level.indices);
        }
        cache_.store(key, data);
        return levels;
    }

    void work() {
        core::lowerThreadPriority();
        std::unique_lock lock(mutex_);
        while (true) {
            changed_.wait(lock, [this] { return stop_ || !waiting_.empty(); });
            if (stop_) { return; }
            Result result{std::move(waiting_.front()), {}};
            waiting_.pop_front();
            lock.unlock();
            // Levels are optional: a mesh that cannot be simplified stays as it is.
            try {
                result.levels = build(*result.mesh);
            } catch (const std::exception&) {
                result.levels.clear();
            }
            lock.lock();
            done_.push_back(std::move(result));
            --open_;
            changed_.notify_all();
        }
    }

    DiskCache cache_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Source> waiting_;
    std::vector<Result> done_;
    size_t open_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

} // namespace engine::render

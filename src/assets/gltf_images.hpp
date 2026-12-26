#pragma once

#include "assets/assets.hpp"

#include <mutex>

namespace engine::assets {

// One cache per asset store. Paths have already passed the importer's mount check.
// A separate mutex per file lets unrelated prefetch jobs decode in parallel.
class GltfImages {
    struct Entry {
        std::mutex mutex;
        std::weak_ptr<Image> image;
    };
    std::mutex mutex_;
    std::unordered_map<std::filesystem::path, std::shared_ptr<Entry>> entries_;

public:
    std::shared_ptr<Image> load(const std::filesystem::path& file, size_t limit) {
        std::shared_ptr<Entry> entry;
        {
            const std::lock_guard guard(mutex_);
            auto& slot = entries_[file];
            if (!slot) { slot = std::make_shared<Entry>(); }
            entry = slot;
        }
        const std::lock_guard guard(entry->mutex);
        if (auto image = entry->image.lock()) { return image; }
        auto image = decodeImage(readFile(file, limit));
        entry->image = image;
        return image;
    }
};

} // namespace engine::assets

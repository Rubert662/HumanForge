#pragma once

#include "core/frame_log.hpp"
#include "render/vulkan/device.hpp"
#include "render/vulkan/resources.hpp"

#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace engine::render {

// Copies to the GPU that the next frame records ahead of everything else, so nothing waits for them. Large
// batches, as when a scene is first drawn, go out at once instead of piling up memory.
class UploadQueue {
public:
    explicit UploadQueue(const Device& device) : device_(device) {}

    void add(std::unique_ptr<Buffer> staging, std::function<void(VkCommandBuffer)> record) {
        bytes_ += staging->size();
        waiting_.emplace_back(std::move(staging), std::move(record));
        if (bytes_ > largestBatch) { flush(); }
    }
    // Returns the buffers to keep until the commands have run.
    std::vector<std::unique_ptr<Buffer>> record(VkCommandBuffer command) {
        std::vector<std::unique_ptr<Buffer>> used;
        for (auto& [staging, copy] : waiting_) {
            copy(command);
            used.push_back(std::move(staging));
        }
        waiting_.clear();
        bytes_ = 0;
        return used;
    }
    // Submits what is waiting and waits for it.
    void flush() {
        if (waiting_.empty()) { return; }
        const core::FrameSpan taken("flush", std::to_string(bytes_ >> 20U) + " MB");
        std::vector<std::unique_ptr<Buffer>> used;
        device_.submitAndWait([&](VkCommandBuffer command) { used = record(command); });
    }

private:
    static constexpr VkDeviceSize largestBatch = 256ULL * 1024 * 1024;
    const Device& device_;
    std::vector<std::pair<std::unique_ptr<Buffer>, std::function<void(VkCommandBuffer)>>> waiting_;
    VkDeviceSize bytes_ = 0;
};

} // namespace engine::render

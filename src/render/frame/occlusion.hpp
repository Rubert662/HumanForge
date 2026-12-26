#pragma once

#include "render/vulkan/resources.hpp"

#include <glm/mat4x4.hpp>

#include <filesystem>
#include <memory>
#include <vector>

namespace engine::render {

// Skips what the camera cannot see because something stands in front. Two passes on the GPU: the instances
// visible last frame are drawn into the depth buffer first; a pyramid of that depth then tells which of all
// instances can be seen, and those not drawn yet follow. Nothing visible is ever missing, whatever moved.
class Occlusion {
public:
    Occlusion(const Device& device, const std::filesystem::path& shaders, uint32_t frames);
    ~Occlusion();
    Occlusion(const Occlusion&) = delete;
    Occlusion& operator=(const Occlusion&) = delete;

    struct Work {
        VkBuffer instances = VK_NULL_HANDLE;
        VkBuffer visible = VK_NULL_HANDLE;        // Lists of instances, and
        VkBuffer commands = VK_NULL_HANDLE;       // draw commands: the camera's, then a copy for each part.
        VkBuffer entryCommands = VK_NULL_HANDLE;  // Which of the camera's commands each of its entries is in.
        VkBuffer bounds = VK_NULL_HANDLE;         // Per command of the camera: local center and half extents.
        uint32_t firstEntry = 0;
        uint32_t entryCount = 0;
        uint32_t earlyCommands = 0;  // First command of each part's copy.
        uint32_t lateCommands = 0;
    };

    // Readies the frame slot, which must not be in flight. items: how many instances exist.
    void prepare(uint32_t frame, VkExtent2D extent, VkImageView depth, VkSampler sampler, size_t items, const Work& work);
    void recordEarly(VkCommandBuffer command, uint32_t frame) const;
    // The depth image must be readable by compute shaders.
    void recordLate(VkCommandBuffer command, uint32_t frame, const glm::mat4& viewProjection) const;

private:
    struct Slot {
        Work work;
        uint32_t turn = 0;  // Alternates from frame to frame.
        VkDescriptorSet cull = VK_NULL_HANDLE;
        VkDescriptorSet depth = VK_NULL_HANDLE;  // The pyramid's first level reads this frame's depth.
    };
    struct Constants {
        glm::mat4 viewProjection;
        uint32_t firstEntry, entryCount, firstCommand, late;
    };
    void destroyPyramid();
    void dispatch(VkCommandBuffer command, const Slot& slot, const glm::mat4& viewProjection, bool late) const;

    static constexpr uint32_t maxLevels = 14;
    const Device& device_;
    VkDescriptorSetLayout cullLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pyramidLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout cullPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pyramidPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline cullPipeline_ = VK_NULL_HANDLE;
    VkPipeline pyramidPipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<Slot> slots_;
    // Shared by the frames in flight: each frame's use ends before the next one's begins on the queue.
    VkExtent2D extent_{};
    VkExtent2D size_{};
    uint32_t levels_ = 0;
    std::unique_ptr<Image> pyramid_;
    std::vector<VkImageView> views_;
    std::vector<VkDescriptorSet> levelSets_;
    std::unique_ptr<Buffer> seen_;
    uint32_t turn_ = 0;
};

} // namespace engine::render

#pragma once

#include "render/vulkan/resources.hpp"

#include <array>
#include <filesystem>
#include <memory>

namespace engine::render {

// Light in the air: fog lit by the sun, the local lights and the light probes, with their shadows. A grid over the
// view gathers the light (shaders/volume/light.comp), then sums it up from the camera outward (gather.comp).
// shaders/common/volume.glsl reads the result.
class Volumetrics {
public:
    static constexpr VkExtent3D size{192, 104, 64};  // As in shaders/common/volume.glsl.

    Volumetrics(const Device& device, VkDescriptorSetLayout frameLayout, VkSampler linear, const std::filesystem::path& shaders);
    ~Volumetrics();
    Volumetrics(const Volumetrics&) = delete;
    Volumetrics& operator=(const Volumetrics&) = delete;

    // The lit air, in the general layout.
    VkImageView view() const { return air_->view; }
    // accumulate: average with the frame before, if that one did so too; otherwise the result only depends on this one.
    void record(VkCommandBuffer command, VkDescriptorSet frame, bool accumulate);
    // The next frame has nothing to go on with.
    void forget() { accumulated_ = false; }

private:
    const Device& device_;
    std::array<std::unique_ptr<Image>, 2> scattered_;  // This frame's and the last one's, taking turns.
    std::unique_ptr<Image> air_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> sets_{};
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline light_ = VK_NULL_HANDLE;
    VkPipeline gather_ = VK_NULL_HANDLE;
    uint32_t turn_ = 0;
    bool ready_ = false;        // The images are in the general layout.
    bool accumulated_ = false;
};

} // namespace engine::render

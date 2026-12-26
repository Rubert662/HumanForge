#pragma once

#include "render/vulkan/resources.hpp"

#include <array>
#include <filesystem>
#include <memory>

namespace engine::render {

// The half-resolution images of the ambient light passes, one set per view size.
class AmbientTargets {
public:
    AmbientTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler sampler, VkExtent2D extent,
        const AmbientTargets* backing = nullptr);  // Whose memory to reuse.
    ~AmbientTargets();
    AmbientTargets(const AmbientTargets&) = delete;
    AmbientTargets& operator=(const AmbientTargets&) = delete;

    VkImageView depth() const { return images_[0]->view; }
    VkImageView result() const { return images_[3]->view; }

private:
    friend class Ambient;
    const Device& device_;
    VkExtent2D half_;
    std::array<std::unique_ptr<Image>, 5> images_;  // Depth, normal, radiance, gathered, smoothed.
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
};

// Ambient occlusion, and light bounced once between surfaces on screen, at half resolution. The resolve pass
// brings both back to the full one along the edges of surfaces.
class Ambient {
public:
    Ambient(const Device& device, VkDescriptorSetLayout frameLayout, const std::filesystem::path& shaders);
    ~Ambient();
    Ambient(const Ambient&) = delete;
    Ambient& operator=(const Ambient&) = delete;

    VkDescriptorSetLayout layout() const { return layout_; }
    // Expects the scene's color, surface and depth images readable in compute shaders.
    void record(VkCommandBuffer command, VkDescriptorSet frame, const AmbientTargets& targets, bool bounces) const;

private:
    const Device& device_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    std::array<VkPipeline, 4> pipelines_{};  // Prepare, gather, smooth, gather with bounces.
};

} // namespace engine::render

#pragma once

#include "render/vulkan/resources.hpp"

#include <array>
#include <filesystem>
#include <memory>

namespace engine::render {

// What screen-space reflections keep per view size: what smooth surfaces left behind, at full resolution, and at
// half of it pyramids of depth and light and where each ray ended.
class ReflectionTargets {
public:
    static constexpr uint32_t levels = 6;  // As in shaders/reflections/reflections.glsl.

    ReflectionTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler linear, VkSampler point, VkExtent2D extent,
        const ReflectionTargets* backing = nullptr);  // Whose memory to reuse.
    ~ReflectionTargets();
    ReflectionTargets(const ReflectionTargets&) = delete;
    ReflectionTargets& operator=(const ReflectionTargets&) = delete;

    VkImageView gloss() const { return gloss_->view; }
    // Empties the gloss image and readies it for the scene's fragment shaders.
    void begin(VkCommandBuffer command) const;

private:
    friend class Reflections;
    const Device& device_;
    VkExtent2D extent_;
    VkExtent2D half_;
    std::unique_ptr<Image> gloss_;
    std::unique_ptr<Image> nearest_;
    std::unique_ptr<Image> light_;
    std::unique_ptr<Image> hits_;
    std::array<VkImageView, levels * 2> views_{};
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
};

// Reflections of what is on screen, over the ones from captures and the environment.
class Reflections {
public:
    Reflections(const Device& device, VkDescriptorSetLayout frameLayout, VkFormat color, const std::filesystem::path& shaders);
    ~Reflections();
    Reflections(const Reflections&) = delete;
    Reflections& operator=(const Reflections&) = delete;

    VkDescriptorSetLayout layout() const { return layout_; }
    // Expects the scene's color, surface and depth images readable in compute and fragment shaders, and leaves
    // them so, with the reflections added to the color.
    void record(VkCommandBuffer command, VkDescriptorSet frame, const ReflectionTargets& targets, const Image& color) const;

private:
    const Device& device_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    std::array<VkPipeline, ReflectionTargets::levels> prepare_{};
    VkPipeline trace_ = VK_NULL_HANDLE;
    VkPipeline apply_ = VK_NULL_HANDLE;
};

} // namespace engine::render

#pragma once

#include "render/vulkan/resources.hpp"

#include <array>

namespace engine::render {

inline constexpr VkFormat bloomFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

class BloomLayout {
public:
    explicit BloomLayout(const Device& device);
    ~BloomLayout();
    BloomLayout(const BloomLayout&) = delete;
    BloomLayout& operator=(const BloomLayout&) = delete;
    VkDescriptorSetLayout handle = VK_NULL_HANDLE;

private:
    const Device& device_;
};

class BloomTargets {
public:
    BloomTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler sampler, VkExtent2D extent,
        const BloomTargets* backing = nullptr);  // Whose memory to reuse.
    ~BloomTargets();
    BloomTargets(const BloomTargets&) = delete;
    BloomTargets& operator=(const BloomTargets&) = delete;
    const Image& resolved() const { return resolved_; }
    VkImageView sampledPyramid() const { return pyramid_.view; }
    // highlights: keep only what is bright enough to bloom, instead of the whole picture.
    // area: the part of the picture to go through, and whether the rest keeps what it had.
    struct Part {
        VkRect2D area;
        bool keep;
    };
    void downsample(VkCommandBuffer command, VkPipeline pipeline, VkPipelineLayout layout, bool highlights = true,
        const Part* part = nullptr) const;

private:
    void destroyDescriptors();

    static constexpr uint32_t maxLevels = 8;
    const Device& device_;
    VkExtent2D half_;
    uint32_t levels_;
    Image resolved_;
    Image pyramid_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkImageView, maxLevels> views_{};
    std::array<VkDescriptorSet, maxLevels> sets_{};
};

} // namespace engine::render

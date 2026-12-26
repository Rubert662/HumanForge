#pragma once

#include "render/vulkan/resources.hpp"

#include <filesystem>

namespace engine::render {

// Vertex fetch from the two streams of scene_draws.hpp: everything, what cutouts need, or positions alone.
struct VertexInput {
    VkPipelineVertexInputStateCreateInfo full;
    VkPipelineVertexInputStateCreateInfo masked;
    VkPipelineVertexInputStateCreateInfo positions;
    VkPipelineVertexInputStateCreateInfo motion;  // Positions, last frame's in the second binding, the attributes in the third.
    static VertexInput get();
};

class MeshPipeline {
public:
    MeshPipeline(const Device& device, VkFormat color, VkFormat depth,
        VkDescriptorSetLayout textures, const std::filesystem::path& shaderDirectory, uint32_t view,
        bool gloss = false);  // gloss: smooth surfaces also store what screen-space reflections need.
    ~MeshPipeline();
    MeshPipeline(const MeshPipeline&) = delete;
    MeshPipeline& operator=(const MeshPipeline&) = delete;

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline handle = VK_NULL_HANDLE;
    // Depth-only prepass. When present, `handle` tests depth EQUAL without writing it.
    VkPipeline prepass = VK_NULL_HANDLE;
    VkPipeline maskedPrepass = VK_NULL_HANDLE;  // For cutout materials, which sample their texture.
    // Objects and levels of detail fading in or out. Each set first writes the depth of everything fading,
    // then blends the nearest surface of it in. `overlay` runs inside the main pass; `late` over the
    // finished scene, with one color attachment.
    struct Blended {
        VkPipeline depth = VK_NULL_HANDLE;
        VkPipeline maskedDepth = VK_NULL_HANDLE;
        VkPipeline color = VK_NULL_HANDLE;
    };
    Blended overlay;
    Blended late;
    VkPipeline lateLayers = VK_NULL_HANDLE;  // Like late.color without the depth step: every surface blends in.
    VkPipeline motion = VK_NULL_HANDLE;  // Where objects that moved were, over their own depth (View::color only).
    static constexpr VkFormat motionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;  // shaders/common/frame.glsl, swayMotion().
    static constexpr VkFormat surfaceFormat = VK_FORMAT_R32G32_UINT;  // shaders/common/surface_pack.glsl
    VkPipeline overlaySky = VK_NULL_HANDLE;  // The overlay's pixels with only sky behind, over the finished scene.

private:
    explicit MeshPipeline(const Device& device) : device_(device) {}
    const Device& device_;
};

} // namespace engine::render

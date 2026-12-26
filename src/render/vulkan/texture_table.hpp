#pragma once

#include "render/vulkan/device.hpp"

#include <array>
#include <vector>

namespace engine::render {

class TextureTable {
public:
    TextureTable(const Device& device, uint32_t frames, VkDescriptorImageInfo fallback);
    ~TextureTable();
    TextureTable(const TextureTable&) = delete;
    TextureTable& operator=(const TextureTable&) = delete;

    uint32_t add(VkDescriptorImageInfo texture);
    // Gives a slot back. As with replace, its image has to outlive the frames in flight.
    void remove(uint32_t slot);
    // Points an existing slot at a new image. The caller keeps the old image alive until no frame uses it.
    void replace(uint32_t slot, VkDescriptorImageInfo texture);
    void bindChart(uint32_t frame, VkBuffer buffer);
    void bindUniform(uint32_t frame, VkBuffer buffer);
    void bindPost(uint32_t frame, const std::array<VkDescriptorImageInfo, 3>& images, VkBuffer exposure);
    void bindShadows(uint32_t frame, std::span<const VkDescriptorImageInfo> images);
    void bindClouds(uint32_t frame, const std::array<VkDescriptorImageInfo, 3>& clouds);
    void bindParticles(uint32_t frame, VkBuffer particles, VkBuffer indirect);
    // The frame's instances, the visible-instance lists of its passes, and the material table (28 to 30).
    // Instances, visible instances, materials, lights, light cells: bindings 28 on.
    void bindScene(uint32_t frame, const std::array<VkBuffer, 5>& handles);
    void bindOverlay(uint32_t frame, VkDescriptorImageInfo image);
    void bindBackdrop(uint32_t frame, VkDescriptorImageInfo image);  // The blurred scene behind glass.
    void bindCloudNoise(uint32_t frame, VkDescriptorImageInfo image);
    // Simulated cloud extinction volume (atmosphere::Convection).
    void bindCloudField(uint32_t frame, VkDescriptorImageInfo image);
    // Cached water surface around the camera, written by post/water_field.comp and read by the water:
    // heights (storage 24, sampled 25) and breaker data (storage 26, sampled 27).
    void bindWaterField(uint32_t frame, VkImageView heights, VkImageView breakers, VkSampler sampler);
    void bindFilmic(uint32_t frame, VkDescriptorImageInfo image);
    // Temporal anti-aliasing reads last frame's result (history) and this frame's tone-mapped image.
    void bindTemporal(uint32_t frame, VkDescriptorImageInfo history, VkDescriptorImageInfo current,
        VkDescriptorImageInfo motion, VkDescriptorImageInfo previousDepth);
    // The half-resolution ambient light and the view depth it was gathered at.
    void bindGloss(uint32_t frame, VkImageView gloss);  // For mesh/glossy.frag.
    void bindAir(uint32_t frame, VkDescriptorImageInfo air);  // The lit air of volumetrics.hpp.
    void bindAmbient(uint32_t frame, VkDescriptorImageInfo light, VkDescriptorImageInfo depth);
    // Where moved objects were last frame.
    void bindMotions(uint32_t frame, VkBuffer motions);
    void bindSkyOutput(uint32_t frame, VkImageView output);
    void bindSkyInput(uint32_t frame, VkDescriptorImageInfo input);
    void bindColorLut(uint32_t frame, VkDescriptorImageInfo image);
    void bindBloom(uint32_t frame, VkDescriptorImageInfo resolved, VkDescriptorImageInfo pyramid);
    VkDescriptorSet commit(uint32_t frame);
    VkDescriptorSetLayout layout() const { return layout_; }

private:
    explicit TextureTable(const Device& device) : device_(device) {}
    void bindSampledImage(uint32_t frame, uint32_t binding, VkDescriptorImageInfo image);

    const Device& device_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorImageInfo> images_;
    std::vector<VkDescriptorSet> sets_;
    std::vector<uint32_t> applied_;
    std::vector<std::vector<uint32_t>> replaced_; // Slots each frame's set must rewrite on its next commit.
    uint32_t used_ = 1;
    std::vector<uint32_t> free_;
};

} // namespace engine::render

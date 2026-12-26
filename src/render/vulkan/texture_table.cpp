#include "render/vulkan/texture_table.hpp"

#include "render/frame/shadows.hpp"

#include <algorithm>
#include <stdexcept>

namespace engine::render {

TextureTable::TextureTable(const Device& device, uint32_t frames, VkDescriptorImageInfo fallback)
    : TextureTable(device) {
    const auto& limits = device_.properties.limits;
    // Reserve the fixed images in addition to the bindless array. History
    // clouds (8) are compute-only, so the fragment stage sees one fewer.
    constexpr uint32_t fixedImages = 23 + shadowMapCount;
    constexpr uint32_t fragmentImages = fixedImages - 1;
    constexpr uint32_t fragmentBuffers = 7; // frame, exposure, depth chart, materials, lights, light cells; gloss
    const uint32_t capacity = std::min({2048U, limits.maxPerStageDescriptorSamplers - fragmentImages,
        limits.maxPerStageDescriptorSampledImages - fragmentImages,
        limits.maxDescriptorSetSamplers - fixedImages,
        limits.maxDescriptorSetSampledImages - fixedImages,
        limits.maxPerStageResources - (fragmentImages + fragmentBuffers)});
    if (capacity < 32) {
        throw std::runtime_error("GPU descriptor limits are too small for the texture table");
    }

    const std::array<VkDescriptorSetLayoutBinding, 41> bindings{{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, capacity, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT
            | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, shadowMapCount, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {20, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {23, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {24, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {25, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {26, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {27, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {28, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {29, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {31, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {32, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {33, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {34, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {35, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {36, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {37, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {38, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {39, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {40, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    }};
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_.logical, &layoutInfo, nullptr, &layout_),
        "create bindless texture layout");

    const std::array<VkDescriptorPoolSize, 4> poolSizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (capacity + fixedImages) * frames},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frames},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 * frames},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 * frames}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = frames;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    check(vkCreateDescriptorPool(device_.logical, &poolInfo, nullptr, &pool_), "create texture descriptor pool");

    std::vector<VkDescriptorSetLayout> layouts(frames, layout_);
    sets_.resize(frames);
    applied_.resize(frames);
    VkDescriptorSetAllocateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setInfo.descriptorPool = pool_;
    setInfo.descriptorSetCount = frames;
    setInfo.pSetLayouts = layouts.data();
    check(vkAllocateDescriptorSets(device_.logical, &setInfo, sets_.data()), "allocate texture descriptor sets");
    images_.assign(capacity, fallback);
}

void TextureTable::bindTemporal(uint32_t frame, VkDescriptorImageInfo history, VkDescriptorImageInfo current,
    VkDescriptorImageInfo motion, VkDescriptorImageInfo previousDepth) {
    bindSampledImage(frame, 35, previousDepth);
    bindSampledImage(frame, 33, motion);
    bindSampledImage(frame, 20, history);
    bindSampledImage(frame, 21, current);
}

void TextureTable::bindAmbient(uint32_t frame, VkDescriptorImageInfo light, VkDescriptorImageInfo depth) {
    bindSampledImage(frame, 36, light);
    bindSampledImage(frame, 37, depth);
}

void TextureTable::bindAir(uint32_t frame, VkDescriptorImageInfo air) { bindSampledImage(frame, 39, air); }

void TextureTable::bindGloss(uint32_t frame, VkImageView gloss) {
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, gloss, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 38;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindShadows(uint32_t frame, std::span<const VkDescriptorImageInfo> images) {
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 6;
    write.descriptorCount = static_cast<uint32_t>(images.size());
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = images.data();
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindClouds(uint32_t frame, const std::array<VkDescriptorImageInfo, 3>& clouds) {
    const auto set = sets_.at(frame);
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        auto& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = 7 + i;
        write.descriptorCount = 1;
        write.descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &clouds[i];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void TextureTable::bindScene(uint32_t frame, const std::array<VkBuffer, 5>& handles) {
    std::array<VkDescriptorBufferInfo, 5> buffers{};
    std::array<VkWriteDescriptorSet, 5> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        buffers[i] = {handles[i], 0, VK_WHOLE_SIZE};
        auto& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = sets_.at(frame);
        write.dstBinding = 28 + i;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &buffers[i];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void TextureTable::bindParticles(uint32_t frame, VkBuffer particles, VkBuffer indirect) {
    const auto set = sets_.at(frame);
    const std::array<VkDescriptorBufferInfo, 2> buffers{{{particles, 0, VK_WHOLE_SIZE}, {indirect, 0, VK_WHOLE_SIZE}}};
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        auto& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = 10 + i;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &buffers[i];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void TextureTable::bindOverlay(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 12, image);
}

void TextureTable::bindBackdrop(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 40, image);
}

void TextureTable::bindCloudNoise(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 13, image);
}

void TextureTable::bindCloudField(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 23, image);
}

void TextureTable::bindWaterField(uint32_t frame, VkImageView heights, VkImageView breakers, VkSampler sampler) {
    const std::array<VkDescriptorImageInfo, 2> storage{{
        {VK_NULL_HANDLE, heights, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, breakers, VK_IMAGE_LAYOUT_GENERAL}}};
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (size_t index = 0; index < writes.size(); ++index) {
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = sets_.at(frame);
        writes[index].dstBinding = index == 0 ? 24 : 26;
        writes[index].descriptorCount = 1;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[index].pImageInfo = &storage[index];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    bindSampledImage(frame, 25, {sampler, heights, VK_IMAGE_LAYOUT_GENERAL});
    bindSampledImage(frame, 27, {sampler, breakers, VK_IMAGE_LAYOUT_GENERAL});
}

void TextureTable::bindFilmic(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 14, image);
}

void TextureTable::bindColorLut(uint32_t frame, VkDescriptorImageInfo image) {
    bindSampledImage(frame, 17, image);
}

void TextureTable::bindBloom(uint32_t frame, VkDescriptorImageInfo resolved, VkDescriptorImageInfo pyramid) {
    bindSampledImage(frame, 18, resolved);
    bindSampledImage(frame, 19, pyramid);
}

void TextureTable::bindSkyOutput(uint32_t frame, VkImageView output) {
    const VkDescriptorImageInfo storage{VK_NULL_HANDLE, output, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 15;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &storage;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindSkyInput(uint32_t frame, VkDescriptorImageInfo input) {
    bindSampledImage(frame, 16, input);
}

void TextureTable::bindSampledImage(uint32_t frame, uint32_t binding, VkDescriptorImageInfo image) {
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

TextureTable::~TextureTable() {
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, layout_, nullptr);
}

uint32_t TextureTable::add(VkDescriptorImageInfo texture) {
    if (!free_.empty()) {
        const uint32_t slot = free_.back();
        free_.pop_back();
        replace(slot, texture);
        return slot;
    }
    if (used_ == images_.size()) {
        return 0;  // Drawn plain rather than not at all: a crowded street must not end the game.
    }
    const uint32_t slot = used_;
    images_[slot] = texture;
    ++used_;
    return slot;
}

void TextureTable::remove(uint32_t slot) {
    if (slot == 0) { return; }  // It never got a slot of its own.
    replace(slot, images_[0]);
    free_.push_back(slot);
}

void TextureTable::replace(uint32_t slot, VkDescriptorImageInfo texture) {
    if (slot == 0 || slot >= used_) {
        throw std::out_of_range("Texture slot has not been allocated");
    }
    images_[slot] = texture;
    if (replaced_.size() != sets_.size()) { replaced_.resize(sets_.size()); }
    for (auto& pending : replaced_) { pending.push_back(slot); }
}

void TextureTable::bindChart(uint32_t frame, VkBuffer buffer) {
    const VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 22;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindMotions(uint32_t frame, VkBuffer buffer) {
    const VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 34;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindUniform(uint32_t frame, VkBuffer buffer) {
    const VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = sets_.at(frame);
    write.dstBinding = 1;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
}

void TextureTable::bindPost(uint32_t frame, const std::array<VkDescriptorImageInfo, 3>& images,
    VkBuffer exposure) {
    const VkDescriptorSet set = sets_.at(frame);
    std::array<VkWriteDescriptorSet, 4> writes{};
    for (uint32_t index = 0; index < writes.size(); ++index) {
        auto& write = writes[index];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = 2 + index;
        write.descriptorCount = 1;
    }
    for (size_t index = 0; index < images.size(); ++index) {
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[index].pImageInfo = &images[index];
    }
    const VkDescriptorBufferInfo info{exposure, 0, 2 * sizeof(float)};  // The gain, and how it changed since the last frame.
    writes.back().descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes.back().pBufferInfo = &info;
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

VkDescriptorSet TextureTable::commit(uint32_t frame) {
    const VkDescriptorSet set = sets_.at(frame);
    if (applied_[frame] != used_) {
        // Initialize fallback entries once. Bindless slots only ever append.
        const uint32_t first = applied_[frame];
        const auto end = first == 0 ? static_cast<uint32_t>(images_.size()) : used_;
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstArrayElement = first;
        write.descriptorCount = end - first;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = images_.data() + first;
        vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
        applied_[frame] = used_;
    }
    if (frame < replaced_.size()) {
        for (const uint32_t slot : replaced_[frame]) {
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstArrayElement = slot;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &images_[slot];
            vkUpdateDescriptorSets(device_.logical, 1, &write, 0, nullptr);
        }
        replaced_[frame].clear();
    }
    return set;
}

} // namespace engine::render

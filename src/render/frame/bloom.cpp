#include "render/frame/bloom.hpp"

#include <algorithm>
#include <bit>

namespace engine::render {

BloomLayout::BloomLayout(const Device& device) : device_(device) {
    constexpr std::array<VkDescriptorSetLayoutBinding, 2> bindings{{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    }};
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device.logical, &info, nullptr, &handle), "create bloom descriptor layout");
}

BloomLayout::~BloomLayout() {
    vkDestroyDescriptorSetLayout(device_.logical, handle, nullptr);
}

BloomTargets::BloomTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler sampler, VkExtent2D extent,
    const BloomTargets* backing)
    : device_(device), half_{(extent.width + 1) / 2, (extent.height + 1) / 2},
      levels_(std::min(maxLevels, static_cast<uint32_t>(std::bit_width(std::max(half_.width, half_.height))))),
      resolved_(device, extent, bloomFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          VK_IMAGE_ASPECT_COLOR_BIT, 1, backing ? &backing->resolved_ : nullptr),
      pyramid_(device, half_, bloomFormat, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          VK_IMAGE_ASPECT_COLOR_BIT, levels_, backing ? &backing->pyramid_ : nullptr) {
    try {
        const std::array<VkDescriptorPoolSize, 2> sizes{{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, levels_}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, levels_}
        }};
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = levels_;
        poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
        poolInfo.pPoolSizes = sizes.data();
        check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &pool_), "create bloom descriptor pool");

        std::array<VkDescriptorSetLayout, maxLevels> layouts{};
        layouts.fill(layout);
        VkDescriptorSetAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocation.descriptorPool = pool_;
        allocation.descriptorSetCount = levels_;
        allocation.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device.logical, &allocation, sets_.data()), "allocate bloom descriptor sets");

        auto source = resolved_.view;
        for (uint32_t level = 0; level < levels_; ++level) {
            const auto output = createImageView(device, pyramid_.handle, bloomFormat, VK_IMAGE_ASPECT_COLOR_BIT,
                1, VK_IMAGE_VIEW_TYPE_2D, level);
            views_[level] = output;
            const std::array<VkDescriptorImageInfo, 2> images{{
                {sampler, source, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, output, VK_IMAGE_LAYOUT_GENERAL}
            }};
            std::array<VkWriteDescriptorSet, 2> writes{};
            for (uint32_t binding = 0; binding < writes.size(); ++binding) {
                auto& write = writes[binding];
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = sets_[level];
                write.dstBinding = binding;
                write.descriptorCount = 1;
                write.descriptorType = binding == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                    : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                write.pImageInfo = &images[binding];
            }
            vkUpdateDescriptorSets(device.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
            source = output;
        }
    } catch (...) {
        destroyDescriptors();
        throw;
    }
}

BloomTargets::~BloomTargets() { destroyDescriptors(); }

void BloomTargets::destroyDescriptors() {
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    for (auto view : views_) { vkDestroyImageView(device_.logical, view, nullptr); }
}

void BloomTargets::downsample(VkCommandBuffer command, VkPipeline pipeline, VkPipelineLayout layout, bool highlights,
    const Part* part) const {
    std::array<int32_t, 4> box{};
    if (part) {
        const auto& [at, size] = part->area;
        box = {at.x, at.y, at.x + static_cast<int32_t>(size.width), at.y + static_cast<int32_t>(size.height)};
    }
    const bool keep = part && part->keep;
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    for (uint32_t level = 0; level < levels_; ++level) {
        imageBarrier(command, pyramid_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
            keep ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            keep ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, level);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets_[level], 0, nullptr);
        const uint32_t firstLevel = highlights && level == 0 ? 1U : 0U;
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(firstLevel), &firstLevel);
        const auto width = std::max(1U, half_.width >> level);
        const auto height = std::max(1U, half_.height >> level);
        if (part) {  // Each step reaches a little beyond what it is made from.
            box = {std::max(box[0] / 2 - 2, 0), std::max(box[1] / 2 - 2, 0),
                std::min((box[2] + 1) / 2 + 2, static_cast<int32_t>(width)), std::min((box[3] + 1) / 2 + 2, static_cast<int32_t>(height))};
            const auto left = static_cast<uint32_t>(box[0]) / 8, top = static_cast<uint32_t>(box[1]) / 8;
            const auto right = (static_cast<uint32_t>(std::max(box[2], 1)) + 7) / 8, bottom = (static_cast<uint32_t>(std::max(box[3], 1)) + 7) / 8;
            vkCmdDispatchBase(command, left, top, 0, std::max(right, left + 1) - left, std::max(bottom, top + 1) - top, 1);
        } else {
            vkCmdDispatch(command, (width + 7) / 8, (height + 7) / 8, 1);
        }
        imageBarrier(command, pyramid_.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, level);
    }
}

} // namespace engine::render

#include "render/frame/occlusion.hpp"

#include <algorithm>
#include <array>
#include <bit>

namespace engine::render {
namespace {

constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

VkPipeline makePipeline(const Device& device, const std::filesystem::path& path, VkPipelineLayout layout) {
    const ShaderModule module(device, path);
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module.handle;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipeline result = VK_NULL_HANDLE;
    check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &info, nullptr, &result),
        "create occlusion pipeline");
    return result;
}

VkDescriptorSetLayout makeLayout(const Device& device, std::span<const VkDescriptorType> types) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (const auto type : types) {
        bindings.push_back({static_cast<uint32_t>(bindings.size()), type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();
    VkDescriptorSetLayout result = VK_NULL_HANDLE;
    check(vkCreateDescriptorSetLayout(device.logical, &info, nullptr, &result), "create occlusion set layout");
    return result;
}

VkPipelineLayout makePipelineLayout(const Device& device, VkDescriptorSetLayout set, uint32_t constants) {
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, constants};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set;
    info.pushConstantRangeCount = constants != 0 ? 1U : 0U;
    info.pPushConstantRanges = &range;
    VkPipelineLayout result = VK_NULL_HANDLE;
    check(vkCreatePipelineLayout(device.logical, &info, nullptr, &result), "create occlusion pipeline layout");
    return result;
}

void writeImage(const Device& device, VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkDescriptorImageInfo image) {
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device.logical, 1, &write, 0, nullptr);
}

} // namespace

Occlusion::Occlusion(const Device& device, const std::filesystem::path& shaders, uint32_t frames)
    : device_(device), slots_(frames) {
    constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    cullLayout_ = makeLayout(device, std::array{storage, storage, storage, storage, storage, storage, sampled});
    pyramidLayout_ = makeLayout(device, std::array{sampled, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    cullPipelineLayout_ = makePipelineLayout(device, cullLayout_, sizeof(Constants));
    pyramidPipelineLayout_ = makePipelineLayout(device, pyramidLayout_, 0);
    cullPipeline_ = makePipeline(device, shaders / "occlusion/cull.comp.spv", cullPipelineLayout_);
    pyramidPipeline_ = makePipeline(device, shaders / "occlusion/pyramid.comp.spv", pyramidPipelineLayout_);

    const std::array<VkDescriptorPoolSize, 3> sizes{{{storage, 6 * frames}, {sampled, 2 * frames + maxLevels},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, frames + maxLevels}}};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 2 * frames + maxLevels;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &pool_), "create occlusion descriptor pool");
    const auto allocate = [&](VkDescriptorSetLayout layout) {
        VkDescriptorSetAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        info.descriptorPool = pool_;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(device.logical, &info, &set), "allocate occlusion descriptor set");
        return set;
    };
    for (auto& slot : slots_) {
        slot.cull = allocate(cullLayout_);
        slot.depth = allocate(pyramidLayout_);
    }
    for (uint32_t level = 0; level < maxLevels; ++level) { levelSets_.push_back(allocate(pyramidLayout_)); }
}

Occlusion::~Occlusion() {
    destroyPyramid();
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    vkDestroyPipeline(device_.logical, cullPipeline_, nullptr);
    vkDestroyPipeline(device_.logical, pyramidPipeline_, nullptr);
    vkDestroyPipelineLayout(device_.logical, cullPipelineLayout_, nullptr);
    vkDestroyPipelineLayout(device_.logical, pyramidPipelineLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, cullLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, pyramidLayout_, nullptr);
}

void Occlusion::destroyPyramid() {
    for (const auto view : views_) { vkDestroyImageView(device_.logical, view, nullptr); }
    views_.clear();
    pyramid_.reset();
}

void Occlusion::prepare(uint32_t frame, VkExtent2D extent, VkImageView depth, VkSampler sampler, size_t items, const Work& work) {
    auto& slot = slots_[frame];
    slot.work = work;
    slot.turn = turn_ ^= 1U;
    if (!pyramid_ || extent_.width != extent.width || extent_.height != extent.height) {
        check(vkDeviceWaitIdle(device_.logical), "wait before resizing the depth pyramid");
        destroyPyramid();
        extent_ = extent;
        // Powers of two, so every further level halves exactly; about half the depth image's resolution.
        size_ = {std::max(std::bit_floor(extent.width) / 2, 1U), std::max(std::bit_floor(extent.height) / 2, 1U)};
        levels_ = std::min(maxLevels, static_cast<uint32_t>(std::bit_width(std::max(size_.width, size_.height))));
        pyramid_ = std::make_unique<Image>(device_, size_, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, levels_);
        device_.submitAndWait([&](VkCommandBuffer command) {
            imageBarrier(command, pyramid_->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, compute, VK_ACCESS_2_NONE, 0, levels_);
        });
        for (uint32_t level = 0; level < levels_; ++level) {
            views_.push_back(createImageView(device_, pyramid_->handle, VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                VK_IMAGE_VIEW_TYPE_2D, level));
            if (level == 0) { continue; }
            writeImage(device_, levelSets_[level], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                {sampler, views_[level - 1], VK_IMAGE_LAYOUT_GENERAL});
            writeImage(device_, levelSets_[level], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                {VK_NULL_HANDLE, views_[level], VK_IMAGE_LAYOUT_GENERAL});
        }
    }
    if (!seen_ || seen_->size() < items * sizeof(uint32_t)) {
        check(vkDeviceWaitIdle(device_.logical), "wait before growing the visibility buffer");
        seen_ = std::make_unique<Buffer>(device_, (items + items / 2 + 1024) * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        device_.submitAndWait([&](VkCommandBuffer command) {
            vkCmdFillBuffer(command, seen_->handle, 0, VK_WHOLE_SIZE, 0);
            bufferBarrier(command, seen_->handle, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        });
    }
    writeImage(device_, slot.depth, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        {sampler, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL});
    writeImage(device_, slot.depth, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, {VK_NULL_HANDLE, views_[0], VK_IMAGE_LAYOUT_GENERAL});
    const std::array handles{work.instances, work.visible, work.commands, work.entryCommands, work.bounds, seen_->handle};
    std::array<VkDescriptorBufferInfo, handles.size()> buffers{};
    std::array<VkWriteDescriptorSet, handles.size()> writes{};
    for (uint32_t binding = 0; binding < handles.size(); ++binding) {
        buffers[binding] = {handles[binding], 0, VK_WHOLE_SIZE};
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = slot.cull;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[binding].pBufferInfo = &buffers[binding];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    writeImage(device_, slot.cull, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, {sampler, pyramid_->view, VK_IMAGE_LAYOUT_GENERAL});
}

void Occlusion::dispatch(VkCommandBuffer command, const Slot& slot, const glm::mat4& viewProjection, bool late) const {
    const auto& work = slot.work;
    const Constants constants{viewProjection, work.firstEntry, work.entryCount,
        late ? work.lateCommands : work.earlyCommands, (late ? 1U : 0U) | slot.turn << 1U};
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipeline_);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipelineLayout_, 0, 1, &slot.cull, 0, nullptr);
    vkCmdPushConstants(command, cullPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
    vkCmdDispatch(command, (work.entryCount + 63) / 64, 1, 1);
    constexpr auto readWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bufferBarrier(command, work.visible, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | readWrite);
    bufferBarrier(command, work.commands, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | compute, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | readWrite);
    bufferBarrier(command, seen_->handle, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, compute, readWrite);
}

void Occlusion::recordEarly(VkCommandBuffer command, uint32_t frame) const {
    dispatch(command, slots_[frame], glm::mat4(1.0F), false);
}

void Occlusion::recordLate(VkCommandBuffer command, uint32_t frame, const glm::mat4& viewProjection) const {
    const auto& slot = slots_[frame];
    // The frame before may still be reading the pyramid.
    imageBarrier(command, pyramid_->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        compute, VK_ACCESS_2_NONE, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, 0, levels_);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pyramidPipeline_);
    for (uint32_t level = 0; level < levels_; ++level) {
        const auto set = level == 0 ? slot.depth : levelSets_[level];
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pyramidPipelineLayout_, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(command, (std::max(size_.width >> level, 1U) + 7) / 8, (std::max(size_.height >> level, 1U) + 7) / 8, 1);
        imageBarrier(command, pyramid_->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, compute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, level);
    }
    dispatch(command, slot, viewProjection, true);
}

} // namespace engine::render

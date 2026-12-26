#include "render/frame/ambient.hpp"

namespace engine::render {
namespace {

constexpr std::array formats{VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

} // namespace

AmbientTargets::AmbientTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler sampler, VkExtent2D extent,
    const AmbientTargets* backing) : device_(device), half_{(extent.width + 1) / 2, (extent.height + 1) / 2} {
    for (size_t i = 0; i < images_.size(); ++i) {
        images_[i] = std::make_unique<Image>(device, half_, formats[i], VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, backing ? backing->images_[i].get() : nullptr);
    }
    const std::array<VkDescriptorPoolSize, 2> sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &pool_), "create ambient descriptor pool");
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &layout;
    const auto allocated = vkAllocateDescriptorSets(device.logical, &allocation, &set_);
    if (allocated != VK_SUCCESS) { vkDestroyDescriptorPool(device.logical, pool_, nullptr); }
    check(allocated, "allocate ambient descriptor set");
    std::array<VkDescriptorImageInfo, 10> infos{};
    std::array<VkWriteDescriptorSet, 10> writes{};
    for (uint32_t binding = 0; binding < writes.size(); ++binding) {
        infos[binding] = {binding >= 5 ? sampler : VK_NULL_HANDLE, images_[binding % 5]->view, VK_IMAGE_LAYOUT_GENERAL};
        auto& write = writes[binding];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set_;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = binding >= 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.pImageInfo = &infos[binding];
    }
    vkUpdateDescriptorSets(device.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

AmbientTargets::~AmbientTargets() { vkDestroyDescriptorPool(device_.logical, pool_, nullptr); }

Ambient::Ambient(const Device& device, VkDescriptorSetLayout frameLayout, const std::filesystem::path& shaders) : device_(device) {
    std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i] = {i, i >= 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
            VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device.logical, &layoutInfo, nullptr, &layout_), "create ambient set layout");
    const std::array sets{frameLayout, layout_};
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<uint32_t>(sets.size());
    info.pSetLayouts = sets.data();
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device.logical, &info, nullptr, &pipelineLayout_), "create ambient pipeline layout");
    constexpr std::array names{"ambient/prepare.comp.spv", "ambient/gather.comp.spv", "ambient/smooth.comp.spv",
        "ambient/gather.comp.spv"};
    const VkBool32 bounces = VK_TRUE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(bounces)};
    const VkSpecializationInfo withBounces{1, &entry, sizeof(bounces), &bounces};
    for (size_t i = 0; i < names.size(); ++i) {
        const ShaderModule module(device, shaders / names[i]);
        VkComputePipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = module.handle;
        pipeline.stage.pName = "main";
        pipeline.stage.pSpecializationInfo = i == 3 ? &withBounces : nullptr;
        pipeline.layout = pipelineLayout_;
        check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &pipeline, nullptr, &pipelines_[i]),
            "create ambient pipeline");
    }
}

Ambient::~Ambient() {
    for (const auto pipeline : pipelines_) { vkDestroyPipeline(device_.logical, pipeline, nullptr); }
    vkDestroyPipelineLayout(device_.logical, pipelineLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, layout_, nullptr);
}

void Ambient::record(VkCommandBuffer command, VkDescriptorSet frame, const AmbientTargets& targets, bool bounces) const {
    for (const auto& image : targets.images_) {
        imageBarrier(command, image->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            compute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    const std::array sets{frame, targets.set_};
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0,
        static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    const auto pass = [&](VkPipeline pipeline, uint32_t index) {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(command, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(index), &index);
        vkCmdDispatch(command, (targets.half_.width + 7) / 8, (targets.half_.height + 7) / 8, 1);
        VkMemoryBarrier2 barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask = compute;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstStageMask = compute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        VkDependencyInfo dependency{};
        dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(command, &dependency);
    };
    pass(pipelines_[0], 0);
    pass(pipelines_[bounces ? 3 : 1], 0);
    for (uint32_t index = 0; index < (bounces ? 4U : 2U); ++index) { pass(pipelines_[2], index); }
}

} // namespace engine::render

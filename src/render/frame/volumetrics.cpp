#include "render/frame/volumetrics.hpp"

namespace engine::render {
namespace {

constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr auto fragment = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
constexpr auto written = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr auto sampled = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
constexpr float kept = 0.92F;  // The share of the past in each frame's result.

constexpr std::array bindingTypes{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};

} // namespace

Volumetrics::Volumetrics(const Device& device, VkDescriptorSetLayout frameLayout, VkSampler linear,
    const std::filesystem::path& shaders) : device_(device) {
    const auto image = [&] {
        return std::make_unique<Image>(device, VK_IMAGE_TYPE_3D, size, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    };
    for (auto& target : scattered_) { target = image(); }
    air_ = image();

    std::array<VkDescriptorSetLayoutBinding, bindingTypes.size()> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) { bindings[i] = {i, bindingTypes[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device.logical, &layoutInfo, nullptr, &layout_), "create volume set layout");
    const std::array<VkDescriptorPoolSize, 2> sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = static_cast<uint32_t>(sets_.size());
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &pool_), "create volume descriptor pool");
    const std::array layouts{layout_, layout_};
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    allocation.pSetLayouts = layouts.data();
    check(vkAllocateDescriptorSets(device.logical, &allocation, sets_.data()), "allocate volume descriptor sets");
    for (size_t turn = 0; turn < sets_.size(); ++turn) {
        const auto now = scattered_[turn]->view;
        const std::array<VkDescriptorImageInfo, bindingTypes.size()> images{{
            {VK_NULL_HANDLE, now, VK_IMAGE_LAYOUT_GENERAL}, {linear, scattered_[1 - turn]->view, VK_IMAGE_LAYOUT_GENERAL},
            {linear, now, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, air_->view, VK_IMAGE_LAYOUT_GENERAL}
        }};
        std::array<VkWriteDescriptorSet, bindingTypes.size()> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = sets_[turn];
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = bindingTypes[i];
            writes[i].pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(device.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    const std::array setLayouts{frameLayout, layout_};
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float)};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    info.pSetLayouts = setLayouts.data();
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device.logical, &info, nullptr, &pipelineLayout_), "create volume pipeline layout");
    const auto make = [&](const char* path, VkPipeline& target) {
        const ShaderModule module(device, shaders / path);
        VkComputePipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = module.handle;
        pipeline.stage.pName = "main";
        pipeline.layout = pipelineLayout_;
        check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &pipeline, nullptr, &target), "create volume pipeline");
    };
    make("volume/light.comp.spv", light_);
    make("volume/gather.comp.spv", gather_);
}

Volumetrics::~Volumetrics() {
    vkDestroyPipeline(device_.logical, gather_, nullptr);
    vkDestroyPipeline(device_.logical, light_, nullptr);
    vkDestroyPipelineLayout(device_.logical, pipelineLayout_, nullptr);
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, layout_, nullptr);
}

void Volumetrics::record(VkCommandBuffer command, VkDescriptorSet frame, bool accumulate) {
    constexpr auto aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    const auto general = VK_IMAGE_LAYOUT_GENERAL;
    if (!ready_) {
        imageBarrier(command, scattered_[turn_]->handle, aspect, VK_IMAGE_LAYOUT_UNDEFINED, general,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, compute, sampled);
    }
    const float keep = accumulate && accumulated_ ? kept : 0.0F;
    accumulated_ = accumulate;
    turn_ = 1 - turn_;
    const auto target = scattered_[turn_]->handle;
    // Frames in flight share the images: earlier ones finish reading first.
    const auto before = ready_ ? general : VK_IMAGE_LAYOUT_UNDEFINED;
    imageBarrier(command, target, aspect, before, general, compute, VK_ACCESS_2_NONE, compute, written);
    imageBarrier(command, air_->handle, aspect, before, general, compute | fragment, VK_ACCESS_2_NONE, compute, written);
    ready_ = true;
    const std::array sets{frame, sets_[turn_]};
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0,
        static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    vkCmdPushConstants(command, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(keep), &keep);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, light_);
    vkCmdDispatch(command, size.width / 4, size.height / 4, size.depth / 4);
    imageBarrier(command, target, aspect, general, general, compute, written, compute, sampled);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, gather_);
    vkCmdDispatch(command, size.width / 8, size.height / 8, 1);
    imageBarrier(command, air_->handle, aspect, general, general, compute, written, compute | fragment, sampled);
}

} // namespace engine::render

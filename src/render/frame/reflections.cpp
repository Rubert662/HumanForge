#include "render/frame/reflections.hpp"

#include <algorithm>

namespace engine::render {
namespace {

constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr auto fragment = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
constexpr auto colorOutput = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkFormat glossFormat = VK_FORMAT_R32G32_UINT;  // shaders/common/gloss.glsl
constexpr VkFormat nearestFormat = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat lightFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat hitFormat = VK_FORMAT_R16G16B16A16_UNORM;
constexpr uint32_t storageBindings = 3;  // Then come the sampled ones.
constexpr uint32_t bindingCount = 7;

VkPipelineShaderStageCreateInfo stage(VkShaderStageFlagBits type, VkShaderModule module) {
    VkPipelineShaderStageCreateInfo result{};
    result.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    result.stage = type;
    result.module = module;
    result.pName = "main";
    return result;
}

} // namespace

ReflectionTargets::ReflectionTargets(const Device& device, VkDescriptorSetLayout layout, VkSampler linear,
    VkSampler point, VkExtent2D extent, const ReflectionTargets* backing)
    : device_(device), extent_(extent), half_{std::max(1U, (extent.width + 1) / 2), std::max(1U, (extent.height + 1) / 2)} {
    constexpr auto both = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    constexpr auto aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    // Small views have fewer levels; the last one then stands for the rest.
    uint32_t count = 1;
    while (count < levels && (std::max(half_.width, half_.height) >> count) != 0) { ++count; }
    gloss_ = std::make_unique<Image>(device, extent, glossFormat, both | VK_IMAGE_USAGE_TRANSFER_DST_BIT, aspect, 1,
        backing ? backing->gloss_.get() : nullptr);
    nearest_ = std::make_unique<Image>(device, half_, nearestFormat, both, aspect, count, backing ? backing->nearest_.get() : nullptr);
    light_ = std::make_unique<Image>(device, half_, lightFormat, both, aspect, count, backing ? backing->light_.get() : nullptr);
    hits_ = std::make_unique<Image>(device, half_, hitFormat, both, aspect, 1, backing ? backing->hits_.get() : nullptr);

    std::array<VkDescriptorImageInfo, levels * 2 + 5> images{};
    for (uint32_t level = 0; level < levels; ++level) {
        const uint32_t mip = std::min(level, count - 1);
        views_[level] = createImageView(device, nearest_->handle, nearestFormat, aspect, 1, VK_IMAGE_VIEW_TYPE_2D, mip);
        views_[levels + level] = createImageView(device, light_->handle, lightFormat, aspect, 1, VK_IMAGE_VIEW_TYPE_2D, mip);
    }
    for (size_t i = 0; i < views_.size(); ++i) { images[i] = {VK_NULL_HANDLE, views_[i], VK_IMAGE_LAYOUT_GENERAL}; }
    auto* rest = images.data() + views_.size();
    rest[0] = {VK_NULL_HANDLE, hits_->view, VK_IMAGE_LAYOUT_GENERAL};
    rest[1] = {point, nearest_->view, VK_IMAGE_LAYOUT_GENERAL};
    rest[2] = {linear, light_->view, VK_IMAGE_LAYOUT_GENERAL};
    rest[3] = {point, hits_->view, VK_IMAGE_LAYOUT_GENERAL};
    rest[4] = {point, gloss_->view, VK_IMAGE_LAYOUT_GENERAL};

    const std::array<VkDescriptorPoolSize, 2> sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, levels * 2 + 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &pool_), "create reflection descriptor pool");
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &layout;
    check(vkAllocateDescriptorSets(device.logical, &allocation, &set_), "allocate reflection descriptor set");
    std::array<VkWriteDescriptorSet, bindingCount> writes{};
    uint32_t next = 0;
    for (uint32_t binding = 0; binding < writes.size(); ++binding) {
        auto& write = writes[binding];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set_;
        write.dstBinding = binding;
        write.descriptorCount = binding < 2 ? levels : 1;
        write.descriptorType = binding < storageBindings ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &images[next];
        next += write.descriptorCount;
    }
    vkUpdateDescriptorSets(device.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

ReflectionTargets::~ReflectionTargets() {
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    for (const auto view : views_) { vkDestroyImageView(device_.logical, view, nullptr); }
}

void ReflectionTargets::begin(VkCommandBuffer command) const {
    imageBarrier(command, gloss_->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        compute | fragment, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkClearColorValue nothing{};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(command, gloss_->handle, VK_IMAGE_LAYOUT_GENERAL, &nothing, 1, &range);
    imageBarrier(command, gloss_->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, fragment, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

Reflections::Reflections(const Device& device, VkDescriptorSetLayout frameLayout, VkFormat color,
    const std::filesystem::path& shaders) : device_(device) {
    std::array<VkDescriptorSetLayoutBinding, bindingCount> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i] = {i, i < storageBindings ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            i < 2 ? ReflectionTargets::levels : 1U, VK_SHADER_STAGE_COMPUTE_BIT
                | (i < storageBindings ? VkShaderStageFlags{0} : VkShaderStageFlags{VK_SHADER_STAGE_FRAGMENT_BIT}), nullptr};
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device.logical, &layoutInfo, nullptr, &layout_), "create reflection set layout");
    const std::array sets{frameLayout, layout_};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<uint32_t>(sets.size());
    info.pSetLayouts = sets.data();
    check(vkCreatePipelineLayout(device.logical, &info, nullptr, &pipelineLayout_), "create reflection pipeline layout");

    const ShaderModule prepare(device, shaders / "reflections/prepare.comp.spv");
    const ShaderModule trace(device, shaders / "reflections/trace.comp.spv");
    const auto make = [&](VkShaderModule module, const VkSpecializationInfo* constants, VkPipeline& target) {
        VkComputePipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline.stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, module);
        pipeline.stage.pSpecializationInfo = constants;
        pipeline.layout = pipelineLayout_;
        check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &pipeline, nullptr, &target),
            "create reflection pipeline");
    };
    for (uint32_t level = 0; level < ReflectionTargets::levels; ++level) {
        const VkSpecializationMapEntry entry{0, 0, sizeof(level)};
        const VkSpecializationInfo constants{1, &entry, sizeof(level), &level};
        make(prepare.handle, &constants, prepare_[level]);
    }
    make(trace.handle, nullptr, trace_);

    const ShaderModule vertex(device, shaders / "post/fullscreen.vert.spv");
    const ShaderModule apply(device, shaders / "reflections/apply.frag.spv");
    const std::array stages{stage(VK_SHADER_STAGE_VERTEX_BIT, vertex.handle), stage(VK_SHADER_STAGE_FRAGMENT_BIT, apply.handle)};
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo samples{};
    samples.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    // Alpha keeps the sun's share of the pixel.
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = VK_TRUE;
    attachment.srcColorBlendFactor = attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    constexpr std::array dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamic.pDynamicStates = dynamicStates.data();
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &color;
    VkGraphicsPipelineCreateInfo graphics{};
    graphics.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    graphics.pNext = &rendering;
    graphics.stageCount = static_cast<uint32_t>(stages.size());
    graphics.pStages = stages.data();
    graphics.pVertexInputState = &vertexInput;
    graphics.pInputAssemblyState = &assembly;
    graphics.pViewportState = &viewport;
    graphics.pRasterizationState = &raster;
    graphics.pMultisampleState = &samples;
    graphics.pColorBlendState = &blend;
    graphics.pDynamicState = &dynamic;
    graphics.layout = pipelineLayout_;
    check(vkCreateGraphicsPipelines(device.logical, device.pipelineCache, 1, &graphics, nullptr, &apply_),
        "create reflection blend pipeline");
}

Reflections::~Reflections() {
    vkDestroyPipeline(device_.logical, apply_, nullptr);
    vkDestroyPipeline(device_.logical, trace_, nullptr);
    for (const auto pipeline : prepare_) { vkDestroyPipeline(device_.logical, pipeline, nullptr); }
    vkDestroyPipelineLayout(device_.logical, pipelineLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, layout_, nullptr);
}

void Reflections::record(VkCommandBuffer command, VkDescriptorSet frame, const ReflectionTargets& targets, const Image& color) const {
    constexpr auto aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    imageBarrier(command, targets.gloss_->handle, aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, fragment,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, compute | fragment, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    for (const auto* image : {targets.nearest_.get(), targets.light_.get(), targets.hits_.get()}) {
        imageBarrier(command, image->handle, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, compute | fragment,
            VK_ACCESS_2_NONE, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, 0, VK_REMAINING_MIP_LEVELS);
    }
    const std::array sets{frame, targets.set_};
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0,
        static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    const auto pass = [&](VkPipeline pipeline, uint32_t width, uint32_t height) {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(command, (width + 7) / 8, (height + 7) / 8, 1);
        VkMemoryBarrier2 barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask = compute;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstStageMask = compute | fragment;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dependency{};
        dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(command, &dependency);
    };
    for (uint32_t level = 0; level < ReflectionTargets::levels; ++level) {
        const uint32_t width = targets.half_.width >> level;
        const uint32_t height = targets.half_.height >> level;
        if (width == 0 && height == 0) { break; }
        pass(prepare_[level], std::max(width, 1U), std::max(height, 1U));
    }
    pass(trace_, targets.half_.width, targets.half_.height);

    imageBarrier(command, color.handle, aspect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        compute, VK_ACCESS_2_NONE, colorOutput,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo attachment{};
    attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    attachment.imageView = color.view;
    attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, targets.extent_};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
    vkCmdBeginRendering(command, &rendering);
    const VkViewport viewport{0.0F, 0.0F, static_cast<float>(targets.extent_.width), static_cast<float>(targets.extent_.height), 0.0F, 1.0F};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &rendering.renderArea);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, apply_);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0,
        static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    vkCmdDraw(command, 3, 1, 0, 0);
    vkCmdEndRendering(command);
    imageBarrier(command, color.handle, aspect, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        colorOutput, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, compute | fragment, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

} // namespace engine::render

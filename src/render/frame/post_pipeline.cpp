#include "render/frame/post_pipeline.hpp"
#include "render/frame/bloom.hpp"
#include "core/jobs.hpp"
#include "render/vulkan/resources.hpp"
#include "ui/draw_list.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <functional>
#include <vector>

namespace engine::render {
namespace {

VkPipelineShaderStageCreateInfo stage(VkShaderStageFlagBits type, VkShaderModule module) {
    VkPipelineShaderStageCreateInfo result{};
    result.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    result.stage = type;
    result.module = module;
    result.pName = "main";
    return result;
}

// What differs between the passes that draw without depth writes: fullscreen triangles, billboards and the HUD.
struct RasterPass {
    const char* vertex = "post/fullscreen.vert.spv";
    const char* fragment = nullptr;
    VkFormat color = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat depth = VK_FORMAT_UNDEFINED;
    const VkSpecializationInfo* specialization = nullptr;
    VkPipelineColorBlendAttachmentState blend{};
    bool overlay = false;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
};

VkPipeline makeRaster(const Device& device, const std::filesystem::path& shaders, VkPipelineLayout layout, const RasterPass& pass) {
    const ShaderModule vertex(device, shaders / pass.vertex);
    const ShaderModule fragment(device, shaders / pass.fragment);
    std::array stages{stage(VK_SHADER_STAGE_VERTEX_BIT, vertex.handle), stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment.handle)};
    stages[1].pSpecializationInfo = pass.specialization;
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    constexpr VkVertexInputBindingDescription binding{0, sizeof(ui::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    constexpr std::array<VkVertexInputAttributeDescription, 3> attributes{{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ui::Vertex, position)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ui::Vertex, uv)},
        {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ui::Vertex, color)}
    }};
    if (pass.overlay) {
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
        vertexInput.pVertexAttributeDescriptions = attributes.data();
    }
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
    samples.rasterizationSamples = pass.samples;
    auto attachment = pass.blend;
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
        | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    constexpr std::array dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamic.pDynamicStates = dynamicStates.data();
    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &pass.color;
    rendering.depthAttachmentFormat = pass.depth;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = pass.depth != VK_FORMAT_UNDEFINED ? &depth : nullptr;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    VkPipeline result = VK_NULL_HANDLE;
    check(vkCreateGraphicsPipelines(device.logical, device.pipelineCache, 1, &info, nullptr, &result), pass.fragment);
    return result;
}

VkPipeline makeCompute(const Device& device, const std::filesystem::path& shaders, VkPipelineLayout layout, const char* path,
    VkPipelineCreateFlags flags = 0) {
    const ShaderModule module(device, shaders / path);
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.flags = flags;
    info.layout = layout;
    info.stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, module.handle);
    VkPipeline result = VK_NULL_HANDLE;
    check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &info, nullptr, &result), path);
    return result;
}

void compile(std::span<const std::function<void()>> tasks) {
    core::JobSystem::shared().parallelFor(tasks.size(), [&](size_t index) { tasks[index](); });
}

} // namespace

PostPipeline::PostPipeline(const Device& device, VkFormat target, VkDescriptorSetLayout frameLayout,
    VkDescriptorSetLayout bloomDescriptors, const std::filesystem::path& shaders) : PostPipeline(device) {
    shaders_ = shaders;
    constexpr std::array ranges{
        VkPushConstantRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostConstants)},
        VkPushConstantRange{VK_SHADER_STAGE_COMPUTE_BIT, meteringPushOffset, sizeof(MeteringConstants)}
    };
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &frameLayout;
    layoutInfo.pushConstantRangeCount = static_cast<uint32_t>(ranges.size());
    layoutInfo.pPushConstantRanges = ranges.data();
    check(vkCreatePipelineLayout(device.logical, &layoutInfo, nullptr, &layout), "create post-process layout");
    const VkPushConstantRange uiRange{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(UiConstants)};
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &uiRange;
    check(vkCreatePipelineLayout(device.logical, &layoutInfo, nullptr, &overlayLayout), "create overlay pipeline layout");
    const VkPushConstantRange bloomRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    layoutInfo.pSetLayouts = &bloomDescriptors;
    layoutInfo.pPushConstantRanges = &bloomRange;
    check(vkCreatePipelineLayout(device.logical, &layoutInfo, nullptr, &bloomLayout), "create bloom pipeline layout");

    const VkBool32 encode = target == VK_FORMAT_R8G8B8A8_UNORM || target == VK_FORMAT_B8G8R8A8_UNORM;
    const VkSpecializationMapEntry entry{0, 0, sizeof(encode)};
    const VkSpecializationInfo specialization{1, &entry, sizeof(encode), &encode};
    RasterPass resolvePass{.fragment = "post/resolve_hdr.frag.spv", .color = bloomFormat};
    // Half float keeps dim gradients intact until the dithered 8-bit output.
    RasterPass filmicPass{.fragment = "post/filmic.frag.spv"};
    RasterPass temporalPass{.fragment = "post/temporal.frag.spv"};
    RasterPass composePass{.fragment = "post/compose.frag.spv", .color = target, .specialization = &specialization};
    RasterPass particlePass{.vertex = "particles/billboard.vert.spv", .fragment = "particles/billboard.frag.spv",
        .depth = device.depthFormat()};
    particlePass.blend.blendEnable = VK_TRUE;
    particlePass.blend.srcColorBlendFactor = particlePass.blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    particlePass.blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    particlePass.blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    RasterPass overlayPass{.vertex = "ui/overlay.vert.spv", .fragment = "ui/overlay.frag.spv",
        .color = overlayFormat, .overlay = true};
    overlayPass.blend.blendEnable = VK_TRUE;
    overlayPass.blend.srcColorBlendFactor = overlayPass.blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    overlayPass.blend.dstColorBlendFactor = overlayPass.blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;

    auto smoothPass = overlayPass;
    smoothPass.samples = overlaySamples;
    auto glassPass = smoothPass;
    glassPass.blend.srcColorBlendFactor = glassPass.blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    glassPass.blend.dstColorBlendFactor = glassPass.blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    const RasterPass backdropPass{.fragment = "post/compose.frag.spv", .color = bloomFormat};

    const std::array<std::function<void()>, 13> tasks{
        [&] { resolveHdr = makeRaster(device, shaders, layout, resolvePass); },
        [&] { graphics = makeRaster(device, shaders, layout, filmicPass); },
        [&] { temporal = makeRaster(device, shaders, layout, temporalPass); },
        [&] { compose = makeRaster(device, shaders, layout, composePass); },
        [&] { drawParticles = makeRaster(device, shaders, layout, particlePass); },
        [&] { overlay = makeRaster(device, shaders, overlayLayout, overlayPass); },
        [&] { smoothOverlay = makeRaster(device, shaders, overlayLayout, smoothPass); },
        [&] { glassOverlay = makeRaster(device, shaders, overlayLayout, glassPass); },
        [&] { composeBackdrop = makeRaster(device, shaders, layout, backdropPass); },
        [&] { compute = makeCompute(device, shaders, layout, "post/exposure.comp.spv"); },
        [&] { bloom = makeCompute(device, shaders, bloomLayout, "post/bloom.comp.spv", VK_PIPELINE_CREATE_DISPATCH_BASE_BIT); },
        [&] { sky = makeCompute(device, shaders, layout, "atmosphere/sky.comp.spv"); },
        [&] { simulateParticles = makeCompute(device, shaders, layout, "particles/update.comp.spv"); },
    };
    compile(tasks);
}

void PostPipeline::prepare(bool withClouds, Water water, bool wait) {
    const auto start = [&](VkPipeline& target, auto make) {
        const bool started = std::ranges::find(compiling_, &target, &Compiling::target) != compiling_.end();
        if (target == VK_NULL_HANDLE && !started) { compiling_.push_back({&target, std::async(std::launch::async, make)}); }
    };
    if (withClouds) {
        start(clouds, [this] { return makeCompute(device_, shaders_, layout, "atmosphere/clouds.comp.spv"); });
    }
    const auto startResolve = [&](VkPipeline& target, VkBool32 regional) {
        start(target, [this, regional] {
            const VkSpecializationMapEntry entry{1, 0, sizeof(regional)};  // waterRegional in post/water_field.glsl.
            const VkSpecializationInfo specialization{1, &entry, sizeof(regional), &regional};
            return makeRaster(device_, shaders_, layout, {.fragment = "post/resolve_hdr_water.frag.spv",
                .color = bloomFormat, .specialization = &specialization});
        });
    };
    if (water == Water::basin) { startResolve(resolveHdrBasin, VK_FALSE); }
    if (water == Water::regional) {
        startResolve(resolveHdrRegional, VK_TRUE);
        start(waterField, [this] { return makeCompute(device_, shaders_, layout, "post/water_field.comp.spv"); });
    }
    if (compiling_.empty()) { return; }
    std::erase_if(compiling_, [wait](Compiling& entry) {
        if (!wait && entry.pipeline.wait_for(std::chrono::seconds(0)) != std::future_status::ready) { return false; }
        *entry.target = entry.pipeline.get();
        return true;
    });
    if (compiling_.empty()) { device_.savePipelineCache(); }
}

PostPipeline::~PostPipeline() {
    for (auto& entry : compiling_) {
        entry.pipeline.wait();
        try {
            *entry.target = entry.pipeline.get();
        } catch (const std::exception&) {}  // It failed to compile, and nobody needs it any more.
    }
    for (const auto pipeline : {overlay, smoothOverlay, glassOverlay, composeBackdrop, drawParticles, bloom, simulateParticles, clouds, sky, compute, compose, temporal,
             graphics, resolveHdr, resolveHdrBasin, resolveHdrRegional, waterField}) {
        vkDestroyPipeline(device_.logical, pipeline, nullptr);
    }
    for (const auto pipelineLayout : {overlayLayout, bloomLayout, layout}) {
        vkDestroyPipelineLayout(device_.logical, pipelineLayout, nullptr);
    }
}

} // namespace engine::render

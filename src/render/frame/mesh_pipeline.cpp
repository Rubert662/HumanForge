#include "render/frame/mesh_pipeline.hpp"

#include "render/frame/scene_draws.hpp"

#include <array>
#include <cstddef>
#include <tuple>

namespace engine::render {

VertexInput VertexInput::get() {
    static constexpr std::array<VkVertexInputBindingDescription, 2> bindings{{
        {0, 3 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX}, {1, sizeof(VertexAttributes), VK_VERTEX_INPUT_RATE_VERTEX}}};
    static constexpr std::array<VkVertexInputAttributeDescription, 6> full{{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 1, VK_FORMAT_R32G32_SFLOAT, offsetof(VertexAttributes, uv)},
        {2, 1, VK_FORMAT_R16G16_SNORM, offsetof(VertexAttributes, normal)},
        {3, 1, VK_FORMAT_R16G16_SNORM, offsetof(VertexAttributes, tangent)},
        {4, 1, VK_FORMAT_R16G16B16A16_UNORM, offsetof(VertexAttributes, color)},
        {5, 1, VK_FORMAT_R32_UINT, offsetof(VertexAttributes, material)},
    }};
    static constexpr std::array<VkVertexInputAttributeDescription, 5> masked{full[0], full[1], full[2], full[4], full[5]};
    const auto describe = [](uint32_t bindingCount, std::span<const VkVertexInputAttributeDescription> attributes) {
        VkPipelineVertexInputStateCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        info.vertexBindingDescriptionCount = bindingCount;
        info.pVertexBindingDescriptions = bindings.data();
        info.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
        info.pVertexAttributeDescriptions = attributes.data();
        return info;
    };
    auto result = VertexInput{describe(2, full), describe(2, masked), describe(1, std::span(full).first(1)), {}};
    static constexpr std::array<VkVertexInputBindingDescription, 3> both{{
        {0, 3 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX}, {1, 3 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX},
        {2, sizeof(VertexAttributes), VK_VERTEX_INPUT_RATE_VERTEX}}};
    static constexpr std::array<VkVertexInputAttributeDescription, 4> moved{{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0}, {1, 1, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {2, 2, VK_FORMAT_R16G16_SNORM, offsetof(VertexAttributes, normal)}, {5, 2, VK_FORMAT_R32_UINT, offsetof(VertexAttributes, material)}}};
    result.motion = describe(3, moved);
    result.motion.pVertexBindingDescriptions = both.data();
    return result;
}

MeshPipeline::MeshPipeline(const Device& device, VkFormat color, VkFormat depth,
    VkDescriptorSetLayout textures, const std::filesystem::path& shaderDirectory, uint32_t view, bool gloss)
    : MeshPipeline(device) {
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &textures;
    check(vkCreatePipelineLayout(device_.logical, &layoutInfo, nullptr, &layout), "create mesh pipeline layout");

    const ShaderModule vertex(device_, shaderDirectory / "mesh/basic.vert.spv");
    const ShaderModule fragment(device_, shaderDirectory / (gloss ? "mesh/glossy.frag.spv" : "mesh/basic.frag.spv"));
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].module = vertex.handle;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[1].module = fragment.handle;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    std::array<uint32_t, 3> options{color == VK_FORMAT_R8G8B8A8_UNORM
        || color == VK_FORMAT_B8G8R8A8_UNORM, view, 0};
    constexpr std::array<VkSpecializationMapEntry, 3> entries{{
        {0, 0, sizeof(uint32_t)}, {1, sizeof(uint32_t), sizeof(uint32_t)}, {2, 2 * sizeof(uint32_t), sizeof(uint32_t)}
    }};
    const VkSpecializationInfo specialization{static_cast<uint32_t>(entries.size()), entries.data(),
        sizeof(options), options.data()};
    stages[1].pSpecializationInfo = &specialization;

    const auto vertexInput = VertexInput::get();
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = view == 5 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthState{};
    depthState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthState.depthTestEnable = VK_TRUE;
    // Wireframe lines cannot match filled-triangle depth, so that view keeps a single pass.
    const bool usesPrepass = view != 5;
    depthState.depthWriteEnable = usesPrepass ? VK_FALSE : VK_TRUE;
    depthState.depthCompareOp = usesPrepass ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
        | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    std::array attachments{attachment, attachment, attachment};
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = static_cast<uint32_t>(attachments.size());
    blend.pAttachments = attachments.data();
    constexpr std::array states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(states.size());
    dynamic.pDynamicStates = states.data();

    const std::array formats{color, surfaceFormat, motionFormat};
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = static_cast<uint32_t>(formats.size());
    rendering.pColorAttachmentFormats = formats.data();
    rendering.depthAttachmentFormat = depth;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertexInput.full;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthState;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &handle),
        "create indexed mesh pipeline");
    if (usesPrepass) {
        const ShaderModule maskedVertex(device_, shaderDirectory / "mesh/depth_masked.vert.spv");
        const ShaderModule depthVertex(device_, shaderDirectory / "mesh/depth.vert.spv");
        const ShaderModule prepassFragment(device_, shaderDirectory / "mesh/prepass.frag.spv");
        stages[0].module = maskedVertex.handle;
        stages[1].module = prepassFragment.handle;
        info.pVertexInputState = &vertexInput.masked;
        stages[1].pSpecializationInfo = nullptr;
        depthState.depthWriteEnable = VK_TRUE;
        depthState.depthCompareOp = VK_COMPARE_OP_LESS;
        rendering.colorAttachmentCount = 0;
        rendering.pColorAttachmentFormats = nullptr;
        blend.attachmentCount = 0;
        blend.pAttachments = nullptr;
        check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &maskedPrepass),
            "create cutout depth prepass pipeline");
        stages[0].module = depthVertex.handle;
        info.stageCount = 1;
        info.pVertexInputState = &vertexInput.positions;
        check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &prepass),
            "create depth prepass pipeline");
        const auto create = [&](VkPipeline& target) {
            check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &target),
                "create blended mesh pipeline");
        };
        rendering.pColorAttachmentFormats = formats.data();
        blend.pAttachments = attachments.data();
        const ShaderModule lateFragment(device_, shaderDirectory / "mesh/late.frag.spv");
        for (const auto& [set, mode, colors] : {std::tuple{&overlay, 1U, 3U}, std::tuple{&late, 2U, 1U}}) {
            rendering.colorAttachmentCount = blend.attachmentCount = colors;
            for (auto& target : attachments) { target = {}; }
            depthState.depthWriteEnable = VK_TRUE;
            depthState.depthCompareOp = VK_COMPARE_OP_LESS;
            stages[0].module = depthVertex.handle;
            info.stageCount = 1;
            info.pVertexInputState = &vertexInput.positions;
            create(set->depth);
            stages[0].module = maskedVertex.handle;
            stages[1].module = prepassFragment.handle;
            stages[1].pSpecializationInfo = nullptr;
            info.stageCount = 2;
            info.pVertexInputState = &vertexInput.masked;
            create(set->maskedDepth);
            stages[0].module = vertex.handle;
            stages[1].module = mode == 2U ? lateFragment.handle : fragment.handle;
            stages[1].pSpecializationInfo = &specialization;
            options[2] = mode;
            info.pVertexInputState = &vertexInput.full;
            depthState.depthWriteEnable = VK_FALSE;
            depthState.depthCompareOp = VK_COMPARE_OP_EQUAL;
            // Alpha stays what the surface behind wrote: the sun's share, which later passes read.
            attachments[0].blendEnable = VK_TRUE;
            attachments[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            attachments[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            attachments[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            attachments[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
            create(set->color);
            if (mode == 2U) {
                options[2] = 3;
                create(overlaySky);
                options[2] = mode;
                depthState.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
                create(lateLayers);
            }
        }
        if (view == 0) {
            const ShaderModule motionVertex(device_, shaderDirectory / "mesh/motion.vert.spv");
            const ShaderModule motionFragment(device_, shaderDirectory / "mesh/motion.frag.spv");
            stages[0].module = motionVertex.handle;
            stages[1].module = motionFragment.handle;
            stages[1].pSpecializationInfo = nullptr;
            info.pVertexInputState = &vertexInput.motion;
            constexpr auto format = motionFormat;
            rendering.colorAttachmentCount = blend.attachmentCount = 1;
            rendering.pColorAttachmentFormats = &format;
            attachments[0] = {};
            attachments[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            create(motion);
        }
    }
}

MeshPipeline::~MeshPipeline() {
    vkDestroyPipeline(device_.logical, handle, nullptr);
    vkDestroyPipeline(device_.logical, prepass, nullptr);
    vkDestroyPipeline(device_.logical, maskedPrepass, nullptr);
    vkDestroyPipeline(device_.logical, overlaySky, nullptr);
    vkDestroyPipeline(device_.logical, lateLayers, nullptr);
    vkDestroyPipeline(device_.logical, motion, nullptr);
    for (const auto& set : {overlay, late}) {
        vkDestroyPipeline(device_.logical, set.depth, nullptr);
        vkDestroyPipeline(device_.logical, set.maskedDepth, nullptr);
        vkDestroyPipeline(device_.logical, set.color, nullptr);
    }
    vkDestroyPipelineLayout(device_.logical, layout, nullptr);
}

} // namespace engine::render

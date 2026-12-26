#include "render/frame/shadows.hpp"

#include "render/frame/mesh_pipeline.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace engine::render {

ShadowPlan::ShadowPlan(const CameraView& camera, glm::vec3 toLight, float aspect, uint32_t shadowResolution,
    float farReach, SunGrid& grid, const LiveVolume* probes) {
    const auto forward = glm::normalize(camera.target - camera.position);
    const auto right = glm::normalize(glm::cross(forward, camera.up));
    const auto up = glm::cross(right, forward);
    const glm::vec3 lightUp = std::abs(toLight.y) > 0.98F ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    const auto lightRight = glm::normalize(glm::cross(-toLight, lightUp));
    const auto lightVertical = glm::cross(lightRight, -toLight);
    axes_ = glm::transpose(glm::mat3(lightRight, lightVertical, toLight));
    const float frustumSlope = std::tan(glm::radians(camera.fovYDegrees * 0.5F));
    // The lens opens and closes while running. The maps are sized in steps of it, so that their texels keep their size.
    const float fittedSlope = std::tan(glm::radians(std::ceil(camera.fovYDegrees / 8.0F) * 4.0F));
    // Moves a map's middle in whole steps of its grid from where it was, and pins the grid there.
    const auto settle = [&](size_t map, glm::vec3 center, float texel, float step) {
        auto& pin = grid.pins[map];
        if (grid.texels[map] != texel || glm::distance(pin, glm::dvec3(center)) > 4000.0) { pin = glm::dvec3(center); }
        grid.texels[map] = texel;
        for (const auto& axis : {lightRight, lightVertical, toLight}) {
            const double apart = glm::dot(glm::dvec3(center) - pin, glm::dvec3(axis));
            pin += glm::dvec3(axis) * (std::round(apart / step) * step);
        }
        return glm::vec3(glm::dot(pin, glm::dvec3(lightRight)), glm::dot(pin, glm::dvec3(lightVertical)), glm::dot(pin, glm::dvec3(toLight)));
    };
    const float maximum = std::min(camera.farPlane, std::max(camera.nearPlane + 0.25F, cascadeReach));
    float start = camera.nearPlane;
    for (size_t layer = 0; layer < cascadeCount; ++layer) {
        const float fraction = static_cast<float>(layer + 1) / static_cast<float>(cascadeCount);
        const float geometric = camera.nearPlane * std::pow(maximum / camera.nearPlane, fraction);
        const float linear = std::lerp(camera.nearPlane, maximum, fraction);
        const float end = std::lerp(linear, geometric, 0.70F);
        const float paddedStart = layer == 0 ? start : start * 0.84F;
        const auto center = camera.position + forward * ((paddedStart + end) * 0.5F);
        // The far corners bound this sphere. Derive the radius in camera space
        // so large world coordinates cannot toggle the quantized projection.
        const float halfDepth = (end - paddedStart) * 0.5F;
        const float halfHeight = fittedSlope * end;
        float radius = std::sqrt(halfDepth * halfDepth + halfHeight * halfHeight * (1.0F + aspect * aspect));
        std::array<glm::vec3, 8> corners{};
        size_t corner = 0;
        for (const float distance : {paddedStart, end}) {
            const auto face = camera.position + forward * distance;
            const auto horizontal = right * (aspect * frustumSlope * distance);
            const auto vertical = up * (frustumSlope * distance);
            for (float x : {-1.0F, 1.0F}) {
                for (float y : {-1.0F, 1.0F}) {
                    const auto point = face + x * horizontal + y * vertical;
                    corners[corner++] = axes_ * point;
                }
            }
        }
        radius *= static_cast<float>(shadowResolution) / static_cast<float>(shadowResolution - 16);
        radius = std::ceil(radius * 16.0F) / 16.0F;
        const float texel = 2.0F * radius / static_cast<float>(shadowResolution);
        const auto middle = settle(layer, center, texel, texel);
        fits_[layer] = {middle.x, middle.y, middle.z, radius, texel, radius + std::max(12.0F, radius), std::max(0.10F, texel), end};
        // The filter reaches five texels, and receivers are raised by a little more than half a texel.
        slices_[layer] = outline(corners, 8.0F * texel + 0.005F * end);
        start = end;
    }
    if (probes) {
        const auto half = probes->spacing * glm::vec3(probes->counts - 1U) * 0.5F;
        const auto center = axes_ * (probes->minimum + half);
        // What the probes see may lie a little outside their box.
        const float radius = std::ceil(glm::length(half) + 2.0F);
        const float texel = 2.0F * radius / static_cast<float>(probeShadowResolution);
        fits_[cascadeCount + farShadowCount] = {center.x, center.y, center.z, radius, texel, radius * 1.5F, texel, 0.0F};
    }
    if (farReach <= cascadeReach || camera.farPlane <= cascadeReach) { return; }
    // The far maps are centred on the camera and move in wide steps, so a frame can usually keep them.
    for (size_t map = 0; map < farShadowCount; ++map) {
        const float reach = map + 1 == farShadowCount ? farReach : std::sqrt(cascadeReach * farReach);
        const float radius = std::ceil(reach * 1.2F);
        const float texel = 2.0F * radius / static_cast<float>(farShadowResolution);
        const auto middle = settle(cascadeCount + map, camera.position, texel, texel * 128.0F);
        fits_[cascadeCount + map] = {middle.x, middle.y, middle.z, radius, texel, radius * 1.5F, texel, reach};
    }
}

ShadowPlan::Slice ShadowPlan::outline(std::array<glm::vec3, 8> corners, float margin) {
    Slice result;
    result.lowest = std::ranges::min(corners, {}, &glm::vec3::z).z - margin;
    // Andrew's monotone chain: the lower half of the hull, then the upper.
    std::ranges::sort(corners, [](const auto& a, const auto& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
    std::array<glm::vec2, 17> hull{};
    size_t count = 0;
    const auto add = [&](glm::vec2 point, size_t first) {
        while (count >= first + 2) {
            const auto a = hull[count - 1] - hull[count - 2];
            const auto b = point - hull[count - 1];
            if (a.x * b.y - a.y * b.x > 0.0F) { break; }
            --count;
        }
        hull[count++] = point;
    };
    for (const auto& corner : corners) { add(corner, 0); }
    const size_t turn = count - 1;
    for (size_t i = corners.size() - 1; i-- > 0;) { add(corners[i], turn); }
    for (size_t i = 0; i + 1 < count && result.edgeCount < result.edges.size(); ++i) {
        const auto along = hull[i + 1] - hull[i];
        const float length = glm::length(along);
        if (length < 1e-6F) { continue; }
        const glm::vec2 normal(along.y / length, -along.x / length);
        result.edges[result.edgeCount++] = {normal, glm::dot(normal, hull[i]) + margin};
    }
    return result;
}

uint64_t ShadowPlan::mapsTouched(const glm::mat4& model, glm::vec3 localCenter, glm::vec3 half, bool bounded,
    bool animated, Fronts& front) const {
    if (!bounded) { return (1U << cascadeCount) - 1U; }
    const auto transform = axes_ * glm::mat3(model);
    const auto center = transform * localCenter + axes_ * glm::vec3(model[3]);
    const auto extent = glm::abs(transform[0]) * half.x + glm::abs(transform[1]) * half.y + glm::abs(transform[2]) * half.z;
    const auto minimum = center - extent;
    const auto maximum = center + extent;
    uint64_t touched = 0;
    for (size_t layer = 0; layer < mapCount; ++layer) {
        const auto& fit = fits_[layer];
        if (fit.radius == 0.0F) { continue; }
        // The wide maps leave out what would not fill a texel or changes all the time.
        if (layer >= cascadeCount && (animated || std::max(extent.x, extent.y) < fit.texel * 0.75F)) { continue; }
        const float reach = fit.radius + fit.texel;
        if (maximum.x < fit.x - reach || minimum.x > fit.x + reach || maximum.y < fit.y - reach || minimum.y > fit.y + reach
            || maximum.z < fit.depth - fit.baseDepth - fit.padding) {
            continue;
        }
        // The box around a cascade is far larger than what is seen of it. A shadow falls straight down from its caster's
        // outline, so those beside that part cannot reach it.
        if (layer < cascadeCount) {
            const auto& slice = slices_[layer];
            if (maximum.z < slice.lowest || std::any_of(slice.edges.begin(), slice.edges.begin() + slice.edgeCount, [&](glm::vec3 edge) {
                    return edge.x * center.x + edge.y * center.y - std::abs(edge.x) * extent.x - std::abs(edge.y) * extent.y > edge.z;
                })) {
                continue;
            }
        }
        front[layer] = std::max(front[layer], maximum.z - fit.depth + fit.padding);
        touched |= uint64_t{1} << (layer < cascadeCount ? layer : firstFarShadow + layer - cascadeCount);
    }
    return touched;
}

void ShadowPlan::finish(const Fronts& front, ShadowFrame& result) const {
    for (size_t layer = 0; layer < mapCount; ++layer) {
        const auto& fit = fits_[layer];
        if (fit.radius == 0.0F) { continue; }
        // Extend toward the sun for casters projecting into this receiver volume.
        const float step = layer < cascadeCount ? 1.0F : 64.0F;
        const float eyeDepth = fit.baseDepth + std::ceil((std::max(front[layer], fit.baseDepth) - fit.baseDepth) / step) * step;
        const glm::mat4 lightView{glm::vec4(axes_[0], 0.0F), glm::vec4(axes_[1], 0.0F),
            glm::vec4(axes_[2], 0.0F), glm::vec4(-fit.x, -fit.y, -(fit.depth + eyeDepth), 1.0F)};
        auto projection = glm::orthoRH_ZO(-fit.radius, fit.radius, -fit.radius, fit.radius, 0.05F, eyeDepth + fit.baseDepth);
        projection[1][1] *= -1.0F;
        if (layer == cascadeCount + farShadowCount) {
            result.probeMatrix = projection * lightView;
            result.probeTexel = fit.texel;
            continue;
        }
        if (layer >= cascadeCount) {
            result.farMatrices[layer - cascadeCount] = projection * lightView;
            result.farTexels[layer - cascadeCount] = fit.texel;
            continue;
        }
        result.cascades.matrix[layer] = projection * lightView;
        result.cascades.ends[static_cast<glm::length_t>(layer)] = fit.end;
        result.cascades.worldTexel[static_cast<glm::length_t>(layer)] = fit.texel;
    }
}

void addShadowMatrices(ShadowFrame& frame, uint32_t slot, uint32_t index, const LocalLight& light) {
    const auto assign = [&](const glm::mat4& matrix) {
        frame.spotMatrices[slot] = matrix;
        frame.spotLights[slot++] = index + 1;
    };
    const glm::vec3 eye = light.positionRange;
    const float farPlane = light.positionRange.w;
    const float nearPlane = std::clamp(light.shadow.z, 0.001F, farPlane * 0.5F);
    if (light.cone.y > 0.5F) {
        const glm::vec3 forward = light.directionOuter;
        const auto up = std::abs(forward.y) > 0.98F ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
        const float angle = std::clamp(2.0F * std::acos(light.directionOuter.w), 0.002F, 3.139F);
        auto projection = glm::perspectiveRH_ZO(angle, 1.0F, nearPlane, farPlane);
        projection[1][1] *= -1.0F;
        assign(projection * glm::lookAtRH(eye, eye + forward, up));
        return;
    }
    // Faces in +X, -X, +Y, -Y, +Z, -Z order, matching the dominant-axis choice in the mesh shader.
    constexpr std::array<glm::vec3, 6> forwards{glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0),
        glm::vec3(0, -1, 0), glm::vec3(0, 0, 1), glm::vec3(0, 0, -1)};
    constexpr std::array<glm::vec3, 6> ups{glm::vec3(0, 1, 0), glm::vec3(0, 1, 0), glm::vec3(0, 0, 1),
        glm::vec3(0, 0, 1), glm::vec3(0, 1, 0), glm::vec3(0, 1, 0)};
    auto projection = glm::perspectiveRH_ZO(2.0F * std::atan(pointFaceTangent), 1.0F, nearPlane, farPlane);
    projection[1][1] *= -1.0F;
    for (size_t face = 0; face < forwards.size(); ++face) {
        assign(projection * glm::lookAtRH(eye, eye + forwards[face], ups[face]));
    }
}

ShadowPipeline::ShadowPipeline(const Device& device, VkFormat depth, VkDescriptorSetLayout textures,
    const std::filesystem::path& shaders)
    : ShadowPipeline(device) {
    constexpr VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &textures;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device.logical, &layoutInfo, nullptr, &layout), "create cascade pipeline layout");

    const ShaderModule shader(device, shaders / "lighting/shadow.vert.spv");
    const ShaderModule maskedShader(device, shaders / "lighting/shadow_masked.vert.spv");
    const ShaderModule cutout(device, shaders / "lighting/shadow.frag.spv");
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = shader.handle;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = cutout.handle;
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
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.depthBiasEnable = VK_TRUE;
    raster.depthBiasConstantFactor = 0.75F;
    raster.depthBiasSlopeFactor = 0.75F;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthInfo{};
    depthInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthInfo.depthTestEnable = VK_TRUE;
    depthInfo.depthWriteEnable = VK_TRUE;
    depthInfo.depthCompareOp = VK_COMPARE_OP_LESS;
    constexpr std::array states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(states.size());
    dynamic.pDynamicStates = states.data();
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.depthAttachmentFormat = depth;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertexInput.masked;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthInfo;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    stages[0].module = maskedShader.handle;
    check(vkCreateGraphicsPipelines(device.logical, device.pipelineCache, 1, &info, nullptr, &masked),
        "create cutout shadow pipeline");
    stages[0].module = shader.handle;
    info.stageCount = 1;
    info.pVertexInputState = &vertexInput.positions;
    check(vkCreateGraphicsPipelines(device.logical, device.pipelineCache, 1, &info, nullptr, &handle),
        "create cascade shadow pipeline");
}

ShadowPipeline::~ShadowPipeline() {
    vkDestroyPipeline(device_.logical, handle, nullptr);
    vkDestroyPipeline(device_.logical, masked, nullptr);
    vkDestroyPipelineLayout(device_.logical, layout, nullptr);
}

} // namespace engine::render

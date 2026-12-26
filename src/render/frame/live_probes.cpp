#include "render/frame/live_probes.hpp"

#include "render/frame/mesh_pipeline.hpp"
#include "render/vulkan/upload_queue.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>

namespace engine::render {
namespace {

constexpr uint32_t cellsPerProbe = 6 * 8 * 8;  // shaders/probes/live.glsl
constexpr VkDeviceSize cellBytes = 16;
constexpr VkFormat texelFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr std::array captureFormats{VK_FORMAT_R8G8B8A8_UNORM, texelFormat, texelFormat};
constexpr uint32_t lightCapacity = 256;
constexpr uint32_t settledBounces = 8;
constexpr float settleSeconds = 6.0F;
constexpr float nearPlane = 0.02F;
constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr auto readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
constexpr auto storageUse = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr VmaAllocationCreateFlags uploadMapping = VMA_ALLOCATION_CREATE_MAPPED_BIT
    | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

struct FaceConstants {
    glm::mat4 viewProjection;
    glm::vec4 eye;
};

struct StoreConstants {
    std::array<uint32_t, LiveProbes::drawnPerFrame> probes{};
    float skyDistance = 0.0F;
    uint32_t perRow = probesPerRow;
};

struct RelightConstants {
    glm::mat4 sunMatrix;
    uint32_t first;
    uint32_t total;
    uint32_t lightCount;
    uint32_t skySlot;
    float blend;
    float bounces;
    float skyLight;
    float sunTexel;
};

void memoryBarrier(VkCommandBuffer command, VkPipelineStageFlags2 from, VkAccessFlags2 wrote, VkPipelineStageFlags2 to,
    VkAccessFlags2 reads) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = from;
    barrier.srcAccessMask = wrote;
    barrier.dstStageMask = to;
    barrier.dstAccessMask = reads;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(command, &dependency);
}

glm::vec3 probePosition(const LiveVolume& volume, uint32_t probe) {
    const auto& counts = volume.counts;
    return volume.minimum + glm::vec3(probe % counts.x, probe / counts.x % counts.y, probe / (counts.x * counts.y)) * volume.spacing;
}

VkBufferImageCopy whole(VkExtent2D extent) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {extent.width, extent.height, 1};
    return region;
}

uint64_t hashOf(std::span<const std::byte> data) {
    return std::hash<std::string_view>{}({reinterpret_cast<const char*>(data.data()), data.size()});
}

} // namespace

LiveProbes::LiveProbes(const Device& device, UploadQueue& uploads, VkDescriptorSetLayout frameLayout, VkFormat depth,
    VkSampler sampler, const std::filesystem::path& shaders, uint32_t frames, const LiveVolume& volume, const Texels& start)
    : device_(device), volume_(volume), count_(volume.counts.x * volume.counts.y * volume.counts.z),
      rows_((count_ + probesPerRow - 1) / probesPerRow), irradianceExtent_{probeTexels * probesPerRow, rows_ + 1},
      visibilityExtent_{8 * probesPerRow, 8 * rows_}, drawn_(count_, 0) {
    constexpr VkImageUsageFlags texture = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    irradiance_ = std::make_unique<Image>(device, irradianceExtent_, texelFormat, texture, VK_IMAGE_ASPECT_COLOR_BIT);
    visibility_ = std::make_unique<Image>(device, visibilityExtent_, texelFormat, texture, VK_IMAGE_ASPECT_COLOR_BIT);
    constexpr VkExtent2D atlas{faceSize * 6, faceSize * drawnPerFrame};
    for (size_t i = 0; i < captures_.size(); ++i) {
        captures_[i] = std::make_unique<Image>(device, atlas, captureFormats[i],
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    depth_ = std::make_unique<Image>(device, atlas, depth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    constexpr VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkDeviceSize irradianceBytes = VkDeviceSize{irradianceExtent_.width} * irradianceExtent_.height * 8;
    const VkDeviceSize visibilityBytes = VkDeviceSize{visibilityExtent_.width} * visibilityExtent_.height * 8;
    const VkDeviceSize stateBytes = VkDeviceSize{count_} * sizeof(uint32_t);
    cells_ = std::make_unique<Buffer>(device, VkDeviceSize{count_} * cellsPerProbe * cellBytes, storage);
    irradianceTexels_ = std::make_unique<Buffer>(device, irradianceBytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    visibilityTexels_ = std::make_unique<Buffer>(device, visibilityBytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    states_ = std::make_unique<Buffer>(device, stateBytes, storage);
    for (uint32_t frame = 0; frame < frames; ++frame) {
        lights_.push_back(std::make_unique<Buffer>(device, lightCapacity * sizeof(LocalLight),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uploadMapping));
    }
    // What the probes know at first: the bake, or nothing. States say whose light to blend from.
    auto staging = std::make_unique<Buffer>(device, irradianceBytes + visibilityBytes + stateBytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, uploadMapping);
    std::vector<std::byte> initial(staging->size());
    if (!start.irradiance.empty()) {
        std::memcpy(initial.data(), start.irradiance.data(), std::as_bytes(std::span(start.irradiance)).size());
        std::memcpy(initial.data() + irradianceBytes, start.visibility.data(), visibilityBytes);
        for (uint32_t probe = 0; probe < count_; ++probe) {
            const uint32_t state = start.irradiance[(size_t{probe} + 1) * probeTexels * 4 - 1] != 0 ? 4U : 0U;
            std::memcpy(initial.data() + irradianceBytes + visibilityBytes + probe * sizeof(state), &state, sizeof(state));
        }
    }
    staging->write(initial);
    const VkBuffer from = staging->handle;
    const std::array targets{std::pair{irradianceTexels_->handle, irradianceBytes},
        std::pair{visibilityTexels_->handle, visibilityBytes}, std::pair{states_->handle, stateBytes}};
    try {
        createDescriptors(sampler, frames);
        createPipelines(frameLayout, depth, shaders);
    } catch (...) {
        destroy();
        throw;
    }
    uploads.add(std::move(staging), [from, targets](VkCommandBuffer command) {
        VkDeviceSize offset = 0;
        for (const auto& [target, size] : targets) {
            const VkBufferCopy copy{offset, 0, size};
            vkCmdCopyBuffer(command, from, target, 1, &copy);
            offset += size;
        }
        memoryBarrier(command, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute | VK_PIPELINE_STAGE_2_COPY_BIT,
            storageUse | VK_ACCESS_2_TRANSFER_READ_BIT);
    });
}

void LiveProbes::createDescriptors(VkSampler sampler, uint32_t frames) {
    std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i] = {i, i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
            VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_.logical, &layoutInfo, nullptr, &layout_), "create live probe set layout");
    const std::array<VkDescriptorPoolSize, 2> sizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * frames}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * frames}}};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = frames;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(device_.logical, &poolInfo, nullptr, &pool_), "create live probe descriptor pool");
    const std::vector<VkDescriptorSetLayout> layouts(frames, layout_);
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = frames;
    allocation.pSetLayouts = layouts.data();
    sets_.resize(frames);
    check(vkAllocateDescriptorSets(device_.logical, &allocation, sets_.data()), "allocate live probe descriptor sets");
    for (uint32_t frame = 0; frame < frames; ++frame) {
        std::array<VkDescriptorImageInfo, 3> images{};
        const std::array<VkDescriptorBufferInfo, 5> buffers{{{cells_->handle, 0, VK_WHOLE_SIZE},
            {irradianceTexels_->handle, 0, VK_WHOLE_SIZE}, {visibilityTexels_->handle, 0, VK_WHOLE_SIZE},
            {states_->handle, 0, VK_WHOLE_SIZE}, {lights_[frame]->handle, 0, VK_WHOLE_SIZE}}};
        std::array<VkWriteDescriptorSet, 8> writes{};
        for (uint32_t binding = 0; binding < writes.size(); ++binding) {
            auto& write = writes[binding];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = sets_[frame];
            write.dstBinding = binding;
            write.descriptorCount = 1;
            write.descriptorType = bindings[binding].descriptorType;
            if (binding < images.size()) {
                images[binding] = {sampler, captures_[binding]->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                write.pImageInfo = &images[binding];
            } else {
                write.pBufferInfo = &buffers[binding - images.size()];
            }
        }
        vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void LiveProbes::createPipelines(VkDescriptorSetLayout frameLayout, VkFormat depth, const std::filesystem::path& shaders) {
    constexpr VkPushConstantRange faceRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(FaceConstants)};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &frameLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &faceRange;
    check(vkCreatePipelineLayout(device_.logical, &layoutInfo, nullptr, &captureLayout_), "create probe capture layout");
    const std::array layouts{frameLayout, layout_};
    constexpr VkPushConstantRange computeRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RelightConstants)};
    layoutInfo.setLayoutCount = static_cast<uint32_t>(layouts.size());
    layoutInfo.pSetLayouts = layouts.data();
    layoutInfo.pPushConstantRanges = &computeRange;
    check(vkCreatePipelineLayout(device_.logical, &layoutInfo, nullptr, &computeLayout_), "create probe lighting layout");
    for (const auto& [name, pipeline] : {std::pair{"probes/store.comp.spv", &store_}, std::pair{"probes/relight.comp.spv", &relight_},
             std::pair{"probes/captures.comp.spv", &capturesChange_}}) {
        const ShaderModule module(device_, shaders / name);
        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module.handle;
        info.stage.pName = "main";
        info.layout = computeLayout_;
        check(vkCreateComputePipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, pipeline), "create live probe pipeline");
    }

    const ShaderModule vertex(device_, shaders / "probes/capture.vert.spv");
    const ShaderModule fragment(device_, shaders / "probes/capture.frag.spv");
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex.handle;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment.handle;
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
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthInfo{};
    depthInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthInfo.depthTestEnable = VK_TRUE;
    depthInfo.depthWriteEnable = VK_TRUE;
    depthInfo.depthCompareOp = VK_COMPARE_OP_LESS;
    std::array<VkPipelineColorBlendAttachmentState, captureFormats.size()> targets{};
    for (auto& target : targets) {
        target.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = static_cast<uint32_t>(targets.size());
    blend.pAttachments = targets.data();
    constexpr std::array states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(states.size());
    dynamic.pDynamicStates = states.data();
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = static_cast<uint32_t>(captureFormats.size());
    rendering.pColorAttachmentFormats = captureFormats.data();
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
    info.pDepthStencilState = &depthInfo;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = captureLayout_;
    check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &capture_), "create probe capture pipeline");
}

void LiveProbes::destroy() {
    for (const auto pipeline : {capture_, store_, relight_, capturesChange_}) { vkDestroyPipeline(device_.logical, pipeline, nullptr); }
    vkDestroyPipelineLayout(device_.logical, captureLayout_, nullptr);
    vkDestroyPipelineLayout(device_.logical, computeLayout_, nullptr);
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, layout_, nullptr);
}

LiveProbes::~LiveProbes() { destroy(); }

void LiveProbes::plan(uint64_t surroundings, glm::vec3 eye, std::vector<glm::mat4>& faces,
    std::vector<glm::vec3>& points) {
    if (version_ == 0 || surroundings != surroundings_) {
        surroundings_ = surroundings;
        ++version_;
        remaining_ = count_;
    }
    drawing_.clear();
    faces_.clear();
    faces.clear();
    points.clear();
    if (remaining_ == 0) { return; }
    std::vector<std::pair<std::pair<uint32_t, float>, uint32_t>> waiting;
    for (uint32_t probe = 0; probe < count_; ++probe) {
        if (drawn_[probe] == version_) { continue; }
        const auto offset = probePosition(volume_, probe) - eye;
        // While things keep moving every probe gets its turn: the longest waiting first.
        waiting.push_back({{drawn_[probe], glm::dot(offset, offset)}, probe});
    }
    const size_t taken = std::min<size_t>(waiting.size(), drawnPerFrame);
    std::partial_sort(waiting.begin(), waiting.begin() + static_cast<std::ptrdiff_t>(taken), waiting.end());
    remaining_ = static_cast<uint32_t>(waiting.size() - taken);
    // As in shaders/probes/live.glsl.
    constexpr std::array<glm::vec3, 6> forwards{glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0),
        glm::vec3(0, -1, 0), glm::vec3(0, 0, 1), glm::vec3(0, 0, -1)};
    auto projection = glm::perspectiveRH_ZO(glm::radians(90.0F), 1.0F, nearPlane, reach);
    projection[1][1] *= -1.0F;
    for (size_t i = 0; i < taken; ++i) {
        const uint32_t probe = waiting[i].second;
        drawing_.push_back(probe);
        drawn_[probe] = version_;
        const auto position = probePosition(volume_, probe);
        points.push_back(position);
        for (const auto& forward : forwards) {
            const auto up = forward.y != 0.0F ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
            faces_.push_back(projection * glm::lookAtRH(position, position + forward, up));
        }
    }
    faces = faces_;
}

void LiveProbes::light(uint32_t frame, const Lighting& lighting) {
    lighting_ = lighting;
    lightCount_ = static_cast<uint32_t>(std::min<size_t>(lighting.lights.size(), lightCapacity));
    const auto bytes = std::as_bytes(lighting.lights.first(lightCount_));
    if (!bytes.empty()) { lights_[frame]->write(bytes); }
    lighting_.lights = {};
    const auto now = std::chrono::steady_clock::now();
    elapsed_ = std::clamp(std::chrono::duration<float>(now - last_).count(), 0.001F, 0.1F);
    last_ = now;
    const std::array<float, 8> sky{lighting.sunDirection.x, lighting.sunDirection.y, lighting.sunDirection.z,
        lighting.sunRadiance.x, lighting.sunRadiance.y, lighting.sunRadiance.z, static_cast<float>(lighting.skySlot), lighting.skyLight};
    const uint64_t key = (hashOf(bytes) * 31 + hashOf(std::as_bytes(std::span(sky)))) * 31 + lighting.captures;
    // Light that stays the same needs no more work once it has gone back and forth between the probes a while.
    if (key != lightHash_ || !drawing_.empty()) {
        lightHash_ = key;
        unsettled_ = settleSeconds;
    } else {
        unsettled_ -= elapsed_;
    }
    if (lighting.settle) { unsettled_ = 0.0F; }
}

void LiveProbes::drawSurroundings(VkCommandBuffer command, VkDescriptorSet frameSet, const DrawFace& draw) const {
    std::array<VkRenderingAttachmentInfo, captureFormats.size()> colors{};
    for (size_t i = 0; i < colors.size(); ++i) {
        imageBarrier(command, captures_[i]->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, compute, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colors[i].imageView = captures_[i]->view;
        colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    imageBarrier(command, depth_->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth.imageView = depth_->view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.clearValue.depthStencil = {1.0F, 0};
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, {faceSize * 6, faceSize * drawnPerFrame}};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(command, &rendering);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, captureLayout_, 0, 1, &frameSet, 0, nullptr);
    for (size_t face = 0; face < faces_.size(); ++face) {
        const VkRect2D area{{static_cast<int32_t>(face % 6 * faceSize), static_cast<int32_t>(face / 6 * faceSize)}, {faceSize, faceSize}};
        const VkViewport viewport{static_cast<float>(area.offset.x), static_cast<float>(area.offset.y),
            static_cast<float>(faceSize), static_cast<float>(faceSize), 0.0F, 1.0F};
        vkCmdSetViewport(command, 0, 1, &viewport);
        vkCmdSetScissor(command, 0, 1, &area);
        const FaceConstants constants{faces_[face], glm::vec4(probePosition(volume_, drawing_[face / 6]), 0.0F)};
        vkCmdPushConstants(command, captureLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(constants), &constants);
        draw(face, capture_);
    }
    vkCmdEndRendering(command);
    for (const auto& image : captures_) {
        imageBarrier(command, image->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, compute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
}

void LiveProbes::record(VkCommandBuffer command, VkDescriptorSet frameSet, uint32_t frame, const DrawFace& draw) {
    const std::array sets{frameSet, sets_[frame]};
    const auto toTexture = [&](const Image& image, VkBuffer texels, std::span<const VkBufferImageCopy> regions, bool first) {
        imageBarrier(command, image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
            first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            first ? VK_PIPELINE_STAGE_2_NONE : readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(command, texels, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(regions.size()), regions.data());
        imageBarrier(command, image.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, readers,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    };
    if (fresh_) {
        fresh_ = false;
        toTexture(*irradiance_, irradianceTexels_->handle, std::array{whole(irradianceExtent_)}, true);
        toTexture(*visibility_, visibilityTexels_->handle, std::array{whole(visibilityExtent_)}, true);
    }
    const auto dispatch = [&](VkPipeline pipeline, const auto& constants, uint32_t groups) {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout_, 0, static_cast<uint32_t>(sets.size()),
            sets.data(), 0, nullptr);
        vkCmdPushConstants(command, computeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdDispatch(command, groups, 1, 1);
        memoryBarrier(command, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, compute | VK_PIPELINE_STAGE_2_COPY_BIT,
            storageUse | VK_ACCESS_2_TRANSFER_READ_BIT);
    };
    // The frame before may still work on the buffers, or copy from them.
    memoryBarrier(command, compute | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, compute, storageUse);
    if (!drawing_.empty()) {
        drawSurroundings(command, frameSet, draw);
        StoreConstants constants;
        std::ranges::copy(drawing_, constants.probes.begin());
        constants.skyDistance = std::min(2.0F * glm::length(volume_.spacing * glm::vec3(volume_.counts - 1U)), 60.0F);
        dispatch(store_, constants, static_cast<uint32_t>(drawing_.size()));
        std::vector<VkBufferImageCopy> tiles;
        for (const auto probe : drawing_) {
            auto tile = whole({8, 8});
            const uint32_t x = probe % probesPerRow * 8;
            const uint32_t y = probe / probesPerRow * 8;
            tile.imageOffset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
            tile.bufferRowLength = visibilityExtent_.width;
            tile.bufferOffset = (VkDeviceSize{y} * visibilityExtent_.width + x) * 8;
            tiles.push_back(tile);
        }
        toTexture(*visibility_, visibilityTexels_->handle, tiles, false);
    }
    const auto relight = [&](uint32_t first, uint32_t amount, float blend, float bounces) {
        dispatch(relight_, RelightConstants{lighting_.sunMatrix, first, count_, lightCount_, lighting_.skySlot, blend, bounces,
            lighting_.skyLight, lighting_.sunTexel}, amount);
        dispatch(capturesChange_, rows_ * irradianceExtent_.width, 1);
        toTexture(*irradiance_, irradianceTexels_->handle, std::array{whole(irradianceExtent_)}, false);
    };
    if (lighting_.settle) {
        for (uint32_t bounce = 0; bounce < settledBounces; ++bounce) { relight(0, count_, 1.0F, bounce == 0 ? 0.0F : 1.0F); }
    } else if (unsettled_ > 0.0F) {
        const uint32_t amount = std::min(count_, litPerFrame);
        // Each probe's turn comes once a round. The light follows its lamps within about half a second.
        const float round = static_cast<float>(count_) / static_cast<float>(amount) * elapsed_;
        relight(next_, amount, 1.0F - std::exp(-round / 0.1F), 1.0F);
        next_ = (next_ + amount) % count_;
    }
}

} // namespace engine::render

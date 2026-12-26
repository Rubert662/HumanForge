#include "render/frame/grass.hpp"

#include "render/frame/frustum.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace engine::render {
namespace {

// Blades to the square metre at a distance, as in shaders/mesh/grass_grow.comp.
constexpr float thickest = 7000.0F;
constexpr float thickReach = 2.6F;
float densityAt(float distance) { return thickest * std::min(1.0F, std::pow(thickReach / std::max(distance, 0.01F), 1.55F)); }

constexpr float blockSide = 8.0F;
constexpr float squareSide = 2.0F;
constexpr float splitDistance = 11.0F;  // Blocks nearer than this are drawn square by square.
constexpr float levelDistance[2] = {9.0F, 24.0F};  // Give or take a twelfth, blade by blade.
constexpr uint32_t batch = 256;         // Blades to an instance.
constexpr VkDeviceSize bladeBytes = 36;
constexpr VkShaderStageFlags pushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
constexpr size_t mostPatches = 1024;
constexpr size_t mostPresses = 1024;
constexpr auto mapping = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

struct FieldHeader {
    glm::ivec4 cells;  // Cells along x and z, and where the kinds and the edges start.
    glm::vec4 place;   // Origin, step and lowest height.
    glm::vec4 scale;
};

} // namespace

GrassPass::GrassPass(const Device& device, VkFormat color, VkFormat surface, VkFormat motion, VkFormat depth, VkDescriptorSetLayout scene,
    const std::filesystem::path& shaders, uint32_t frames) : device_(device), slots_(frames) {
    std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    setInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_.logical, &setInfo, nullptr, &own_), "create grass descriptor layout");
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * frames};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = frames;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device_.logical, &poolInfo, nullptr, &pool_), "create grass descriptor pool");
    for (auto& slot : slots_) {
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &own_;
        check(vkAllocateDescriptorSets(device_.logical, &allocate, &slot.set), "allocate grass descriptors");
        slot.patches = std::make_unique<Buffer>(device_, mostPatches * sizeof(Patch), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, mapping);
        slot.presses = std::make_unique<Buffer>(device_, mostPresses * sizeof(world::Press), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, mapping);
    }
    const std::array sets{scene, own_};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = static_cast<uint32_t>(sets.size());
    layoutInfo.pSetLayouts = sets.data();
    constexpr VkPushConstantRange range{pushStages, 0, 2 * sizeof(uint32_t)};
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device_.logical, &layoutInfo, nullptr, &layout_), "create grass pipeline layout");

    const ShaderModule grower(device_, shaders / "mesh/grass_grow.comp.spv");
    VkComputePipelineCreateInfo growing{};
    growing.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    growing.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    growing.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    growing.stage.module = grower.handle;
    growing.stage.pName = "main";
    growing.layout = layout_;
    check(vkCreateComputePipelines(device_.logical, device_.pipelineCache, 1, &growing, nullptr, &grow_), "create grass growing pipeline");
    lists_ = std::make_unique<Buffer>(device_, sizeof(Lists), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    const ShaderModule depthVertex(device_, shaders / "mesh/grass_depth.vert.spv");
    const ShaderModule vertex(device_, shaders / "mesh/grass.vert.spv");
    const ShaderModule fragment(device_, shaders / "mesh/grass.frag.spv");
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    for (auto& stage : stages) { stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stage.pName = "main"; }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = depthVertex.handle;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment.handle;
    VkPipelineVertexInputStateCreateInfo input{};
    input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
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
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthState{};
    depthState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthState.depthTestEnable = VK_TRUE;
    depthState.depthWriteEnable = VK_TRUE;
    depthState.depthCompareOp = VK_COMPARE_OP_LESS;
    std::array<VkPipelineColorBlendAttachmentState, 3> attachments{};
    for (auto& each : attachments) {
        each.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    constexpr std::array states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(states.size());
    dynamic.pDynamicStates = states.data();
    const std::array formats{color, surface, motion};
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.depthAttachmentFormat = depth;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 1;
    info.pStages = stages.data();
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthState;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout_;
    check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &depth_), "create grass depth pipeline");
    stages[0].module = vertex.handle;
    info.stageCount = 2;
    depthState.depthWriteEnable = VK_FALSE;
    depthState.depthCompareOp = VK_COMPARE_OP_EQUAL;
    rendering.colorAttachmentCount = blend.attachmentCount = 3;
    rendering.pColorAttachmentFormats = formats.data();
    blend.pAttachments = attachments.data();
    check(vkCreateGraphicsPipelines(device_.logical, device_.pipelineCache, 1, &info, nullptr, &color_), "create grass pipeline");
    makeIndices();
}

GrassPass::~GrassPass() {
    vkDestroyPipeline(device_.logical, grow_, nullptr);
    vkDestroyPipeline(device_.logical, depth_, nullptr);
    vkDestroyPipeline(device_.logical, color_, nullptr);
    vkDestroyPipelineLayout(device_.logical, layout_, nullptr);
    vkDestroyDescriptorPool(device_.logical, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_.logical, own_, nullptr);
}

// Eight vertex numbers to a blade: two at the root, two at each joint, one at the tip.
void GrassPass::makeIndices() {
    const std::array<std::vector<uint32_t>, 3> shapes{{{0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6}, {0, 1, 2, 2, 1, 3, 2, 3, 4}, {0, 1, 2}}};
    std::vector<uint32_t> all;
    for (size_t level = 0; level < shapes.size(); ++level) {
        levels_[level] = {static_cast<uint32_t>(all.size()), static_cast<uint32_t>(shapes[level].size())};
        for (uint32_t blade = 0; blade < batch; ++blade) {
            for (const auto corner : shapes[level]) { all.push_back(blade * 8 + corner); }
        }
    }
    indices_ = std::make_unique<Buffer>(device_, all.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mapping);
    indices_->write(std::as_bytes(std::span(all)));
}

void GrassPass::adopt(const world::Grass& grass) {
    if (source_ == grass.field) { return; }
    check(vkDeviceWaitIdle(device_.logical), "wait before changing the grass field");
    source_ = grass.field;
    const auto& field = *source_;
    const FieldHeader header{{field.cells, field.kindsAt, field.edgesAt}, {field.origin, field.step, field.low}, {field.scale, 0, 0, 0}};
    for (auto& each : slots_) { each.boundField = nullptr; }
    field_ = std::make_unique<Buffer>(device_, sizeof(header) + field.words.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, mapping);
    field_->write(std::as_bytes(std::span(&header, 1)));
    field_->write(std::as_bytes(std::span(field.words)), sizeof(header));
}

void GrassPass::bind(Slot& slot) {
    if (slot.boundField == field_.get() && slot.boundPatches == slot.patches.get() && slot.boundPresses == slot.presses.get() && slot.boundBlades == blades_.get()) { return; }
    const std::array buffers{field_.get(), slot.patches.get(), slot.presses.get(), blades_.get(), lists_.get()};
    std::array<VkDescriptorBufferInfo, 5> infos{};
    std::array<VkWriteDescriptorSet, 5> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        infos[i] = {buffers[i]->handle, 0, VK_WHOLE_SIZE};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = slot.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    slot.boundField = field_.get();
    slot.boundPatches = slot.patches.get();
    slot.boundPresses = slot.presses.get();
    slot.boundBlades = blades_.get();
}

bool GrassPass::prepare(uint32_t frame, const world::Grass& grass, glm::vec3 camera, const glm::mat4& viewProjection) {
    auto& slot = slots_.at(frame);
    slot.blades.clear();
    slot.lists = {};
    patches_.clear();
    presses_.clear();
    triangles_ = 0;
    if (!grass.field || grass.distance <= 0.0F || grass.density <= 0.0F) { return false; }
    adopt(grass);
    const auto& field = *source_;
    const Frustum frustum(viewProjection);
    const float side = field.step * world::GrassField::blockCells;
    const auto first = glm::max(glm::ivec2(glm::floor((glm::vec2(camera.x, camera.z) - grass.distance - field.origin) / side)), glm::ivec2(0));
    const auto last = glm::min(glm::ivec2(glm::floor((glm::vec2(camera.x, camera.z) + grass.distance - field.origin) / side)), field.blocks - 1);
    const auto add = [&](glm::vec2 corner, float width, const world::GrassField::Block& block) {
        const glm::vec3 low{corner.x, block.low - 0.1F, corner.y}, high{corner.x + width, block.high + 0.7F, corner.y + width};
        const float distance = glm::distance(camera, glm::clamp(camera, low, high));
        if (distance > grass.distance || patches_.size() == mostPatches) { return; }
        // Room for blades that lean out of their square.
        if (!frustum.intersects(glm::mat4(1.0F), (low + high) * 0.5F, (high - low) * 0.5F + 0.3F)) { return; }
        const uint32_t level = distance < levelDistance[0] && width < side ? 0U : distance < levelDistance[1] ? 1U : 2U;
        const auto blades = static_cast<uint32_t>(densityAt(distance) * grass.density * width * width);
        // Any of them may turn out to have any shape that its patch reaches out to.
        const float farthest = distance + 1.75F * width;
        if (distance < levelDistance[0] * 1.1F) { slot.lists.rooms[0] += blades; }
        if (distance < levelDistance[1] * 1.1F && farthest > levelDistance[0] * 0.9F) { slot.lists.rooms[1] += std::min(blades, static_cast<uint32_t>(densityAt(std::max(distance, levelDistance[0] * 0.8F)) * 1.05F * grass.density * width * width)); }
        if (farthest > levelDistance[1] * 0.9F) { slot.lists.rooms[2] += std::min(blades, static_cast<uint32_t>(densityAt(std::max(distance, levelDistance[1] * 0.8F)) * 1.05F * grass.density * width * width)); }
        Patch patch{corner, static_cast<uint32_t>(std::lround(width / squareSide)), level, static_cast<uint32_t>(presses_.size()), 0,
            grass.distance, grass.density};
        if (distance < 30.0F) {
            for (const auto& press : grass.pressed) {
                const glm::vec2 at{press.place.x, press.place.z};
                if (glm::distance(at, glm::clamp(at, corner, corner + width)) < press.place.w + 0.1F && presses_.size() < mostPresses && patch.presses < 24) {
                    presses_.push_back(press);
                    ++patch.presses;
                }
            }
        }
        patches_.push_back(patch);
        slot.blades.push_back(blades);
        triangles_ += uint64_t{blades} * levels_[level].indicesPerBlade / 3;
    };
    // Near blocks first, so that they hide what lies behind.
    std::vector<std::pair<float, glm::ivec2>> order;
    for (int z = first.y; z <= last.y; ++z) {
        for (int x = first.x; x <= last.x; ++x) {
            if (!field.summary[size_t(z) * size_t(field.blocks.x) + size_t(x)].grows) { continue; }
            const auto corner = field.origin + glm::vec2(x, z) * side;
            const glm::vec2 at{camera.x, camera.z};
            order.emplace_back(glm::distance(at, glm::clamp(at, corner, corner + side)), glm::ivec2(x, z));
        }
    }
    std::ranges::sort(order, {}, [](const auto& each) { return each.first; });
    for (const auto& [distance, at] : order) {
        const auto& block = field.summary[size_t(at.y) * size_t(field.blocks.x) + size_t(at.x)];
        const auto corner = field.origin + glm::vec2(at) * side;
        if (distance < splitDistance) {
            for (int i = 0; i < 16; ++i) { add(corner + glm::vec2(i % 4, i / 4) * squareSide, squareSide, block); }
        } else {
            add(corner, side, block);
        }
    }
    if (patches_.empty()) { return false; }
    std::memcpy(slot.patches->mapped().data(), patches_.data(), patches_.size() * sizeof(Patch));
    slot.patches->flush();
    if (!presses_.empty()) {
        std::memcpy(slot.presses->mapped().data(), presses_.data(), presses_.size() * sizeof(world::Press));
        slot.presses->flush();
    }
    uint32_t all = 0;
    for (size_t level = 0; level < levels_.size(); ++level) {
        slot.lists.draws[level] = {batch * levels_[level].indicesPerBlade, 0, levels_[level].firstIndex, 0, 0};
        slot.lists.starts[level] = all;
        all += slot.lists.rooms[level];
    }
    if (!blades_ || blades_->size() < all * bladeBytes) {
        if (blades_) { check(vkDeviceWaitIdle(device_.logical), "wait before making room for more grass"); }
        for (auto& each : slots_) { each.boundBlades = nullptr; }  // New memory may come at an old address.
        blades_ = std::make_unique<Buffer>(device_, std::max<VkDeviceSize>(all + all / 4, 1U << 20U) * bladeBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
    bind(slot);
    return true;
}

void GrassPass::grow(VkCommandBuffer command, VkDescriptorSet scene, uint32_t frame) const {
    const auto& slot = slots_.at(frame);
    const auto wait = [&](VkPipelineStageFlags2 from, VkAccessFlags2 wrote, VkPipelineStageFlags2 to, VkAccessFlags2 reads) {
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
    };
    constexpr auto drawing = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // The last frame may still be drawing from these lists.
    wait(drawing | compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT | compute, VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdUpdateBuffer(command, lists_->handle, 0, sizeof(Lists), &slot.lists);
    wait(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, grow_);
    const std::array sets{scene, slot.set};
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    for (uint32_t i = 0; i < slot.blades.size(); ++i) {
        const std::array push{i, slot.blades[i]};
        vkCmdPushConstants(command, layout_, pushStages, 0, sizeof(push), push.data());
        vkCmdDispatch(command, (slot.blades[i] + 63) / 64, 1, 1);
    }
    wait(compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, drawing, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void GrassPass::record(VkCommandBuffer command, VkDescriptorSet scene, uint32_t frame, bool depthOnly) const {
    const auto& slot = slots_.at(frame);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, depthOnly ? depth_ : color_);
    const std::array sets{scene, slot.set};
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
    vkCmdBindIndexBuffer(command, indices_->handle, 0, VK_INDEX_TYPE_UINT32);
    for (uint32_t level = 0; level < levels_.size(); ++level) {
        const std::array push{level, 0U};
        vkCmdPushConstants(command, layout_, pushStages, 0, sizeof(push), push.data());
        vkCmdDrawIndexedIndirect(command, lists_->handle, level * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
    }
}

} // namespace engine::render

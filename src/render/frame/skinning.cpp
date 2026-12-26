#include "render/frame/skinning.hpp"

#include "render/frame/scene_draws.hpp"
#include "render/vulkan/device.hpp"
#include "render/vulkan/resources.hpp"

#include <array>
#include <deque>
#include <map>
#include <stdexcept>
#include <vector>

namespace engine::render {
namespace {

constexpr uint32_t vertexBytes = sizeof(glm::vec3) + sizeof(VertexAttributes);
constexpr uint32_t maxInstances = 1024;

} // namespace

struct Skinner::State {
    const Device& device;
    uint32_t framesInFlight;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    uint64_t frame = 0;
    uint32_t slot = 0;

    struct Slot {
        std::unique_ptr<Buffer> palette;
        size_t paletteCapacity = 0;
        std::unique_ptr<Buffer> output;
        std::unique_ptr<Buffer> offsets;
        size_t offsetCapacity = 0;
        std::unique_ptr<Buffer> morphs;
        size_t morphCapacity = 0;
        VkBuffer boundMorphs = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkBuffer boundPalette = VK_NULL_HANDLE;
        VkBuffer boundOffsets = VK_NULL_HANDLE;
    };
    struct Instance {
        uint32_t vertexCount = 0;
        std::vector<Slot> slots;
        uint64_t lastFrame = 0;
        uint64_t frameBefore = 0;  // The one before that in which it was skinned.
    };
    std::map<std::pair<uint64_t, const void*>, Instance> instances;

    struct Queued {
        VkDescriptorSet set;
        ComputeOutput output;
        std::array<uint32_t, 2> range;  // First bind-pose vertex, vertex count.
    };
    std::deque<Queued> queued;
    std::vector<ComputeDispatch> built;

    explicit State(const Device& owner, uint32_t frames) : device(owner), framesInFlight(frames) {}

    void release(Instance& instance) {
        for (auto& slotResources : instance.slots) {
            if (slotResources.set != VK_NULL_HANDLE) {
                vkFreeDescriptorSets(device.logical, pool, 1, &slotResources.set);
            }
        }
    }

    ~State() {
        for (auto& [key, instance] : instances) { release(instance); }
        instances.clear();
        if (pool) { vkDestroyDescriptorPool(device.logical, pool, nullptr); }
        if (pipeline) { vkDestroyPipeline(device.logical, pipeline, nullptr); }
        if (layout) { vkDestroyPipelineLayout(device.logical, layout, nullptr); }
        if (setLayout) { vkDestroyDescriptorSetLayout(device.logical, setLayout, nullptr); }
    }
};

Skinner::Skinner(const Device& device, const std::filesystem::path& shaders, uint32_t framesInFlight)
    : state_(std::make_unique<State>(device, framesInFlight)) {
    auto& state = *state_;
    std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
    for (uint32_t index = 0; index < bindings.size(); ++index) {
        bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    setInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device.logical, &setInfo, nullptr, &state.setLayout), "create skinning set layout");
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &state.setLayout;
    constexpr VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(uint32_t)};
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device.logical, &layoutInfo, nullptr, &state.layout), "create skinning layout");
    const ShaderModule module(device, shaders / "mesh/skin.comp.spv");
    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.layout = state.layout;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = module.handle;
    pipelineInfo.stage.pName = "main";
    check(vkCreateComputePipelines(device.logical, device.pipelineCache, 1, &pipelineInfo, nullptr, &state.pipeline),
        "create skinning pipeline");
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 * maxInstances * framesInFlight};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = maxInstances * framesInFlight;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device.logical, &poolInfo, nullptr, &state.pool), "create skinning descriptor pool");
}

Skinner::~Skinner() = default;

void Skinner::beginFrame(uint32_t slot) {
    auto& state = *state_;
    ++state.frame;
    state.slot = slot;
    state.queued.clear();
    state.built.clear();
    // An instance idle for longer than the frames in flight is no longer referenced by any submission.
    std::erase_if(state.instances, [&](auto& entry) {
        if (state.frame - entry.second.lastFrame <= state.framesInFlight + 1) { return false; }
        state.release(entry.second);
        return true;
    });
}

VkBuffer Skinner::skin(uint64_t instanceId, const void* geometry, VkBuffer bindPositions, VkBuffer bindAttributes,
    uint32_t firstVertex, VkBuffer skinWeights, uint32_t vertexCount, std::span<const glm::mat4> palette, std::span<const glm::vec4> offsets, uint32_t firstOffset,
    std::span<const glm::vec4> morphOffsets) {
    auto& state = *state_;
    auto& instance = state.instances[{instanceId, geometry}];
    if (instance.slots.empty()) {
        if (state.instances.size() > maxInstances) { throw std::runtime_error("Too many skinned instances"); }
        instance.vertexCount = vertexCount;
        instance.slots.resize(state.framesInFlight);
    }
    instance.frameBefore = instance.lastFrame;
    instance.lastFrame = state.frame;
    auto& slot = instance.slots[state.slot];
    const size_t paletteBytes = std::max<size_t>(palette.size(), 1) * sizeof(glm::mat4);
    if (!slot.palette || slot.paletteCapacity < paletteBytes) {
        slot.palette = std::make_unique<Buffer>(state.device, paletteBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        slot.paletteCapacity = paletteBytes;
    }
    slot.palette->write(std::as_bytes(palette));
    // The first entry holds the first displaced vertex in x; the offsets follow. Without cloth the header
    // alone stands in, which the shader ignores.
    if (offsets.size() > vertexCount - std::min(firstOffset, vertexCount)) { offsets = offsets.first(vertexCount - firstOffset); }
    const glm::vec4 header(static_cast<float>(firstOffset), 0.0F, 0.0F, 0.0F);
    const size_t offsetBytes = (offsets.size() + 1) * sizeof(glm::vec4);
    if (!slot.offsets || slot.offsetCapacity != offsetBytes) {
        slot.offsets = std::make_unique<Buffer>(state.device, offsetBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        slot.offsetCapacity = offsetBytes;
    }
    slot.offsets->write(std::as_bytes(std::span(&header, 1)));
    if (!offsets.empty()) { slot.offsets->write(std::as_bytes(offsets), sizeof(glm::vec4)); }
    // Morph rows; one zero row stands in when the mesh has no blend shapes (the shader checks the length).
    const glm::vec4 still(0.0F);
    if (morphOffsets.empty()) { morphOffsets = std::span(&still, 1); }
    if (!slot.morphs || slot.morphCapacity != morphOffsets.size_bytes()) {
        slot.morphs = std::make_unique<Buffer>(state.device, morphOffsets.size_bytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        slot.morphCapacity = morphOffsets.size_bytes();
    }
    slot.morphs->write(std::as_bytes(morphOffsets));
    if (!slot.output) {
        slot.output = std::make_unique<Buffer>(state.device, static_cast<VkDeviceSize>(vertexCount) * vertexBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    }
    if (slot.set == VK_NULL_HANDLE || slot.boundPalette != slot.palette->handle || slot.boundOffsets != slot.offsets->handle
        || slot.boundMorphs != slot.morphs->handle) {
        if (slot.set == VK_NULL_HANDLE) {
            VkDescriptorSetAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocate.descriptorPool = state.pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &state.setLayout;
            check(vkAllocateDescriptorSets(state.device.logical, &allocate, &slot.set), "allocate skinning set");
        }
        const std::array buffers{
            VkDescriptorBufferInfo{bindPositions, 0, VK_WHOLE_SIZE}, VkDescriptorBufferInfo{skinWeights, 0, VK_WHOLE_SIZE},
            VkDescriptorBufferInfo{slot.palette->handle, 0, VK_WHOLE_SIZE},
            VkDescriptorBufferInfo{slot.output->handle, 0, VK_WHOLE_SIZE},
            VkDescriptorBufferInfo{slot.offsets->handle, 0, VK_WHOLE_SIZE},
            VkDescriptorBufferInfo{slot.morphs->handle, 0, VK_WHOLE_SIZE},
            VkDescriptorBufferInfo{bindAttributes, 0, VK_WHOLE_SIZE}};
        std::array<VkWriteDescriptorSet, 7> writes{};
        for (uint32_t index = 0; index < writes.size(); ++index) {
            writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[index].dstSet = slot.set;
            writes[index].dstBinding = index;
            writes[index].descriptorCount = 1;
            writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[index].pBufferInfo = &buffers[index];
        }
        vkUpdateDescriptorSets(state.device.logical, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        slot.boundPalette = slot.palette->handle;
        slot.boundOffsets = slot.offsets->handle;
        slot.boundMorphs = slot.morphs->handle;
    }
    state.queued.push_back({slot.set,
        ComputeOutput{{slot.output->handle}, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT},
        {firstVertex, vertexCount}});
    return slot.output->handle;
}

VkBuffer Skinner::previous(uint64_t instanceId, const void* geometry) const {
    const auto& state = *state_;
    const auto found = state.instances.find({instanceId, geometry});
    if (found == state.instances.end() || found->second.frameBefore + 1 != state.frame) { return VK_NULL_HANDLE; }
    const auto& slot = found->second.slots[(state.slot + state.framesInFlight - 1) % state.framesInFlight];
    return slot.output ? slot.output->handle : VK_NULL_HANDLE;
}

std::span<const ComputeDispatch> Skinner::dispatches() {
    auto& state = *state_;
    state.built.clear();
    for (const auto& item : state.queued) {
        state.built.push_back({state.pipeline, state.layout, std::span(&item.set, 1),
            {(item.range[1] + 63) / 64, 1, 1}, std::span(&item.output, 1), std::as_bytes(std::span(item.range))});
    }
    return state.built;
}

} // namespace engine::render

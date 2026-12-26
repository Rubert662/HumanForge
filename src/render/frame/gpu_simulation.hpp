#pragma once

#include <volk.h>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstddef>
#include <optional>
#include <span>

namespace engine::render {

class Device;

struct GpuBufferRange {
    VkBuffer buffer;
    VkDeviceSize offset = 0;
    VkDeviceSize size = VK_WHOLE_SIZE;
};

struct ComputeOutput {
    GpuBufferRange destination;
    VkPipelineStageFlags2 readStages;
    VkAccessFlags2 readAccess;
};

struct ComputeDispatch {
    VkPipeline pipeline;
    VkPipelineLayout layout;
    std::span<const VkDescriptorSet> descriptors;
    VkExtent3D groups;
    std::span<const ComputeOutput> outputs;
    std::span<const std::byte> constants{};  // Compute push constants, from offset zero.
};

struct MeshBounds {
    glm::vec3 minimum;
    glm::vec3 maximum;
};

struct GpuMeshDraw {
    GpuBufferRange positions;   // Three floats per vertex.
    GpuBufferRange attributes;  // One render::VertexAttributes (scene_draws.hpp) per vertex.
    GpuBufferRange indices;
    uint32_t indexCount;
    VkIndexType indexType;
    glm::mat4 model{1.0F};
    glm::vec4 tintAndEmission{1.0F, 1.0F, 1.0F, 0.0F};
    std::optional<MeshBounds> bounds{}; // Local-space bounds of the vertices written for this draw.
    bool castsShadow = true;
};

struct GpuSimulationFrame {
    std::span<const ComputeDispatch> dispatches;
    std::span<const GpuMeshDraw> meshes;
};

class GpuSimulation {
public:
    virtual ~GpuSimulation() = default;

    // The renderer waits for the frame slot before calling this. Keep the returned
    // CPU views valid until the commands are recorded and the GPU resources alive
    // until the slot is reused. A tick may be rendered more than once.
    virtual GpuSimulationFrame prepare(uint32_t frameSlot, float simulationSeconds) = 0;
};

void dispatchCompute(VkCommandBuffer command, const ComputeDispatch& dispatch);

} // namespace engine::render

#pragma once

#include "render/frame/gpu_simulation.hpp"

#include <volk.h>

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace engine::render {

class Device;

// GPU skinning. Each animated instance owns, per frame slot, a palette buffer and a skinned copy of its
// mesh's vertices that a compute pass rewrites before the frame's draws. Instances that stop being drawn
// are released once no frame in flight can still use them.
class Skinner {
public:
    Skinner(const Device& device, const std::filesystem::path& shaders, uint32_t framesInFlight);
    ~Skinner();
    Skinner(const Skinner&) = delete;
    Skinner& operator=(const Skinner&) = delete;

    // Call once per frame after the slot's previous submission has finished.
    void beginFrame(uint32_t slot);
    // Queues skinning for one instance this frame and returns the vertex buffer to draw: every position, then
    // every vertex's attributes. The bind pose sits in the shared geometry buffers from firstVertex on.
    // offsets: cloth displacements of vertices firstOffset onward, or empty.
    VkBuffer skin(uint64_t instance, const void* geometry, VkBuffer bindPositions, VkBuffer bindAttributes,
        uint32_t firstVertex, VkBuffer skinWeights, uint32_t vertexCount, std::span<const glm::mat4> palette, std::span<const glm::vec4> offsets = {},
        uint32_t firstOffset = 0, std::span<const glm::vec4> morphOffsets = {});
    // The buffer skin() returned for the instance last frame, or null.
    VkBuffer previous(uint64_t instance, const void* geometry) const;
    // The compute work queued since beginFrame; valid until the next beginFrame.
    std::span<const ComputeDispatch> dispatches();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace engine::render

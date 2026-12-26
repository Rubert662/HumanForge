#include "render/frame/gpu_simulation.hpp"

#include "render/vulkan/resources.hpp"

namespace engine::render {

void dispatchCompute(VkCommandBuffer command, const ComputeDispatch& dispatch) {
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch.pipeline);
    if (!dispatch.descriptors.empty()) {
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch.layout, 0,
            static_cast<uint32_t>(dispatch.descriptors.size()), dispatch.descriptors.data(), 0, nullptr);
    }
    if (!dispatch.constants.empty()) {
        vkCmdPushConstants(command, dispatch.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
            static_cast<uint32_t>(dispatch.constants.size()), dispatch.constants.data());
    }
    vkCmdDispatch(command, dispatch.groups.width, dispatch.groups.height, dispatch.groups.depth);
    for (const auto& output : dispatch.outputs) {
        bufferBarrier(command, output.destination.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, output.readStages, output.readAccess,
            output.destination.offset, output.destination.size);
    }
}

} // namespace engine::render

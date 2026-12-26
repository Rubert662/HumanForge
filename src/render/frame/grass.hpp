#pragma once

#include "render/vulkan/resources.hpp"
#include "world/grass.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <filesystem>
#include <memory>
#include <vector>

namespace engine::render {

// Blades of grass, grown on the GPU (shaders/mesh/grass_grow.comp, drawn by grass.glsl) from a field of heights and kinds: thick by the
// camera, fewer and wider further off, none where the ground's own picture serves as well. Only the list of blocks in
// view is made here.
class GrassPass {
public:
    GrassPass(const Device& device, VkFormat color, VkFormat surface, VkFormat motion, VkFormat depth, VkDescriptorSetLayout scene,
        const std::filesystem::path& shaders, uint32_t frames);
    ~GrassPass();
    GrassPass(const GrassPass&) = delete;
    GrassPass& operator=(const GrassPass&) = delete;

    // Before recording, with the frame no longer in flight. False when no grass is in view.
    bool prepare(uint32_t frame, const world::Grass& grass, glm::vec3 camera, const glm::mat4& viewProjection);
    // Outside a rendering pass, ahead of both draws: works the blades out and lists those in view.
    void grow(VkCommandBuffer command, VkDescriptorSet scene, uint32_t frame) const;
    // Inside a rendering pass with viewport and scissor set. Depth first, then colour where that depth still shows.
    void record(VkCommandBuffer command, VkDescriptorSet scene, uint32_t frame, bool depthOnly) const;
    uint64_t triangles() const { return triangles_; }  // At most.

private:
    struct Patch {
        glm::vec2 origin;
        uint32_t across;       // Two-metre squares along its side.
        uint32_t level;
        uint32_t firstPress;
        uint32_t presses;
        float reach;           // The field's distance and density, for the shader.
        float density;
    };
    struct Level { uint32_t firstIndex, indicesPerBlade; };
    // As the shaders read it: an indirect draw for each shape of blade, then how many stand and where their list lies.
    struct Lists {
        std::array<VkDrawIndexedIndirectCommand, 3> draws{};
        std::array<uint32_t, 3> counts{};
        std::array<uint32_t, 3> starts{};
        std::array<uint32_t, 3> rooms{};
    };
    struct Slot {
        std::unique_ptr<Buffer> patches;
        std::unique_ptr<Buffer> presses;
        VkDescriptorSet set = VK_NULL_HANDLE;
        std::vector<uint32_t> blades;  // Of each patch, at most.
        Lists lists;
        const Buffer* boundBlades = nullptr;
        const Buffer* boundField = nullptr;
        const Buffer* boundPatches = nullptr;
        const Buffer* boundPresses = nullptr;
    };
    void adopt(const world::Grass& grass);
    void makeIndices();
    void bind(Slot& slot);

    const Device& device_;
    VkDescriptorSetLayout own_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline grow_ = VK_NULL_HANDLE;
    VkPipeline depth_ = VK_NULL_HANDLE;
    VkPipeline color_ = VK_NULL_HANDLE;
    std::unique_ptr<Buffer> indices_;
    std::unique_ptr<Buffer> blades_;
    std::unique_ptr<Buffer> lists_;
    std::array<Level, 3> levels_{};
    std::shared_ptr<const world::GrassField> source_;
    std::unique_ptr<Buffer> field_;
    std::vector<Slot> slots_;
    std::vector<Patch> patches_;
    std::vector<world::Press> presses_;
    uint64_t triangles_ = 0;
};

} // namespace engine::render

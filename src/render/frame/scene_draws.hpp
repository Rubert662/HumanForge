#pragma once

#include "render/frame/gpu_simulation.hpp"
#include "render/frame/shadows.hpp"
#include "render/vulkan/resources.hpp"
#include "render/vulkan/upload_queue.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/gtc/type_precision.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace engine::render {

// Vertices live in two streams, so depth-only passes fetch twelve bytes each: positions as tight
// glm::vec3, and this for everything else.
struct VertexAttributes {
    glm::vec2 uv{0.0F};
    uint32_t normal = 0;   // Octahedral, two signed 16-bit fractions.
    uint32_t tangent = 0;
    glm::u16vec4 color{65535};
    uint32_t material = 0; // Index into the material table; bit 31: the bitangent is flipped.
};
static_assert(sizeof(VertexAttributes) == 28);

uint32_t packDirection(glm::vec3 direction);
VertexAttributes packAttributes(glm::vec3 normal, glm::vec2 uv, glm::vec4 color, glm::vec4 tangent, uint32_t material);

// One entry of the material table; shaders/common/scene_data.glsl declares the same layout.
struct GpuMaterial {
    glm::vec4 baseColor{1.0F};
    glm::vec4 scales{1.0F, 1.0F, 0.0F, 1.0F};  // Normal scale, occlusion strength, alpha cutoff (below 0: hair), alpha.
    glm::vec2 parameters{0.8F, 0.0F};          // Roughness, metalness.
    uint32_t albedo = 0;
    uint32_t unused = 0;
    glm::uvec4 maps{0};
    glm::uvec4 detail{0};
    // Half-float pairs: emissive rg, emissive b + sheen roughness, sheen rg, sheen b + clearcoat roughness.
    glm::uvec4 surface{0};
};
static_assert(sizeof(GpuMaterial) == 96);

// One drawn object as the shaders read it (shaders/common/scene_data.glsl).
struct GpuInstance {
    std::array<glm::vec4, 3> rows;  // The model matrix's first three rows.
    glm::vec4 tintAndEmission;
};

// Where a mesh's vertices and indices are. Draws that share all of it go out in one indirect call.
struct DrawSource {
    VkBuffer positions = VK_NULL_HANDLE;
    VkBuffer attributes = VK_NULL_HANDLE;
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize positionOffset = 0;
    VkDeviceSize attributeOffset = 0;
    VkDeviceSize indexOffset = 0;
    VkIndexType indexType = VK_INDEX_TYPE_UINT32;
    VkBuffer previous = VK_NULL_HANDLE;  // Last frame's positions of an animated mesh, at offset zero.
    bool masked = false;  // Some material cuts pixels out, so depth passes need a fragment shader.
    bool operator==(const DrawSource&) const = default;
};

inline constexpr size_t maximumLevels = 8;

struct DrawMesh {
    // A coarser version: other triangles over the same vertices.
    struct Level {
        VkBuffer indices = VK_NULL_HANDLE;
        uint32_t firstIndex = 0;
        uint32_t indexCount = 0;
        float error = 0.0F;  // In the mesh's units.
    };
    DrawSource source;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int32_t vertexOffset = 0;
    glm::vec3 center{0.0F};
    glm::vec3 half{-1.0F};  // Negative: unknown bounds, never culled.
    glm::vec3 shape{0.0F};  // Half its size at rest, without the room the bounds leave for animation.
    uint64_t serial = 0;    // Unique per upload, so cached shadow maps notice a change.
    std::array<Level, maximumLevels> levels{};
    uint32_t levelCount = 0;
};

// Static geometry, packed into a few large buffers so thousands of objects need no rebinding.
class GeometryPool {
public:
    // Where a mesh or a level sits, to give the space back.
    struct Place {
        size_t block = 0;
        VmaVirtualAllocation vertices = VK_NULL_HANDLE;
        VmaVirtualAllocation indices = VK_NULL_HANDLE;
    };

    GeometryPool(const Device& device, UploadQueue& uploads) : device_(device), uploads_(uploads) {}
    ~GeometryPool();
    GeometryPool(const GeometryPool&) = delete;
    GeometryPool& operator=(const GeometryPool&) = delete;

    // Queues the upload. The result lacks bounds, serial and source.masked.
    DrawMesh add(std::span<const glm::vec3> positions, std::span<const VertexAttributes> attributes,
        std::span<const uint32_t> indices, Place& place);
    // Uploads one more index list for vertices already in the pool. Fills all but the error.
    DrawMesh::Level addLevel(std::span<const uint32_t> indices, Place& place);
    // Only once no frame in flight draws it.
    void free(const Place& place);

private:
    struct Block {
        std::unique_ptr<Buffer> positions;
        std::unique_ptr<Buffer> attributes;
        std::unique_ptr<Buffer> indices;
        VmaVirtualBlock vertexSpace = VK_NULL_HANDLE;
        VmaVirtualBlock indexSpace = VK_NULL_HANDLE;
    };
    const Device& device_;
    UploadQueue& uploads_;
    std::vector<Block> blocks_;
};

// Tells one mesh in one place from another.
uint64_t placementKey(uint64_t serial, const glm::mat4& model);

// How the camera pass picks levels of detail.
struct DetailView {
    glm::vec3 eye{0.0F};
    float distancePerError = 0.0F;  // How far away an error of one metre stops mattering; zero: full detail.
    float fade = 0.0F;              // The share of a switch distance over which the two levels blend.
};

// Turns a frame's objects into culled, instanced, indirect draws. All per-object work is split across the
// job system; the result does not depend on how it was split.
class SceneDraws {
public:
    struct Item {
        glm::mat4 model{1.0F};
        uint32_t mesh = 0;
        bool visible = false;
        bool castsShadow = true;
        bool animated = false;  // Its vertices change every frame.
        bool solid = true;      // Drawn opaque. Otherwise it only appears in one of the blended passes below.
        uint8_t overlay = 0;    // Strength in the pass blended over the opaque scene, before fog.
        uint8_t late = 0;       // Strength in the pass blended over the finished scene.
        uint32_t motion = 0;    // One-based entry in the list of moved objects.
    };
    struct Group {
        DrawSource source;
        uint32_t firstCommand = 0;
        uint32_t commandCount = 0;
    };
    // The draws of one pass over the scene.
    struct Pass {
        std::vector<Group> groups;
        std::vector<VkDrawIndexedIndirectCommand> commands;
        std::vector<uint32_t> visible;
        std::vector<uint32_t> meshes;  // The mesh of each command.
        uint64_t triangles = 0;
    };
    enum class Casters { all, still, animated };
    struct Layer {
        uint64_t stillKey = 0;  // Identifies the still casters of one shadow map and their placement.
        uint32_t stillCount = 0;
        uint32_t animatedCount = 0;
        bool operator==(const Layer&) const = default;
    };

    // Meshes and items of the frame. Fill items (any thread, one slot each), then call cull().
    std::vector<DrawMesh> meshes;
    std::vector<Item> items;
    // Points that see the still opaque objects around them through the six faces of a cube (+X, -X, +Y and so on):
    // the live probes. They leave out what looks smaller than `least`, its radius over its distance.
    struct Surround {
        glm::vec3 eye{0.0F};
        float least = 0.0F;
        float reach = 0.0F;
    };
    std::vector<Surround> surrounds;
    std::vector<glm::mat4> faces;

    // Tests every item against the camera and every shadow map, and finishes the cascades' depth ranges.
    void cull(const glm::mat4& viewProjection, const DetailView& detail, const ShadowPlan& plan, ShadowFrame& shadows);
    const Layer& layer(uint32_t shadowMap) const { return layers_[shadowMap]; }

    // Passes are requested, built together, then read back by the returned index.
    void beginPasses() { requests_.clear(); }
    size_t requestCamera() { return request(cameraBit, Casters::all); }
    size_t requestOverlay() { return request(overlayBit, Casters::all); }
    size_t requestLate() { return request(lateBit, Casters::all); }
    // Opaque objects that moved; its instances are numbers of moved objects, not of items.
    size_t requestMotion() { return request(motionBit, Casters::all); }
    // The map's size decides how coarse its casters may be: their error stays under half a texel,
    // or a whole one in the far maps.
    size_t requestShadow(uint32_t shadowMap, Casters casters, const glm::mat4& projection, uint32_t resolution) {
        requests_.push_back({uint64_t{1} << shadowMap, casters, glm::row(projection, 3),
            (shadowMap < firstFarShadow ? 1.0F : 2.0F)
                / (glm::length(glm::vec3(glm::row(projection, 0))) * static_cast<float>(resolution))});
        return requests_.size() - 1;
    }
    size_t requestFace(size_t face, uint32_t resolution) {
        requests_.push_back({uint64_t{1} << (shadowMapCount + face), Casters::all, glm::row(faces[face], 3),
            1.0F / (glm::length(glm::vec3(glm::row(faces[face], 0))) * static_cast<float>(resolution))});
        return requests_.size() - 1;
    }
    void buildPasses();
    const Pass& pass(size_t index) const { return passes_[index]; }
    // Where a pass whose instances the GPU tests for occlusion keeps its data: its own part of the buffers,
    // then room at their end for the commands and instances of the early and the late draw.
    struct Tested {
        uint32_t firstEntry = 0;
        uint32_t entryCount = 0;
        uint32_t commandCount = 0;
        uint32_t early = 0;  // How far each draw's commands are behind the pass's own.
        uint32_t late = 0;
    };
    // Bounds of a command's mesh, as shaders/occlusion/cull.comp reads them.
    struct TestedBounds {
        glm::vec4 center;  // w below zero: never hidden.
        glm::vec4 extent;
    };
    // After buildPasses(); at most one pass.
    const Tested& test(size_t pass);
    void writeTested(std::span<uint32_t> entryCommands, std::span<TestedBounds> bounds) const;
    size_t visibleCount() const { return visibleCount_; }
    size_t commandCount() const { return commandCount_; }
    void write(std::span<std::byte> visible, std::span<std::byte> commands) const;

private:
    static constexpr uint64_t cameraBit = uint64_t{1} << 63U;
    static constexpr uint64_t overlayBit = uint64_t{1} << 62U;
    static constexpr uint64_t lateBit = uint64_t{1} << 61U;
    static constexpr uint64_t motionBit = uint64_t{1} << 60U;
    struct Request {
        uint64_t bit;
        Casters casters;
        glm::vec4 depthRow{0.0F};    // Shadow maps: gives clip w, by which the allowed error grows.
        float errorPerDepth = 0.0F;  // Half a texel at w = 1.
    };
    size_t request(uint64_t bit, Casters casters) {
        requests_.push_back({bit, casters, glm::vec4(0.0F), 0.0F});
        return requests_.size() - 1;
    }
    void rankMeshes();
    void sort(size_t chunks);
    void pickLevels(size_t index, const Item& item, const DrawMesh& mesh, const DetailView& detail);
    uint32_t levelFor(const Request& request, uint32_t item, const DrawMesh& mesh) const;

    std::vector<uint64_t> masks_;
    // What the camera sees of each item: its level, and the level blended over it.
    struct Detail {
        uint8_t level = 0;
        uint8_t overlayLevel = 0;
        uint8_t overlay = 0;
        uint8_t late = 0;
    };
    std::vector<Detail> details_;
    std::vector<uint32_t> itemMeshes_;   // Item::mesh, packed for the passes over every item.
    std::vector<uint32_t> order_;        // Drawn items grouped by mesh, meshes grouped by source.
    std::vector<uint32_t> sortedMeshes_;
    std::vector<DrawSource> sortedFor_;  // The sources sortedMeshes_ and ranks_ were built for.
    std::vector<uint32_t> ranks_;
    std::vector<uint32_t> starts_;
    std::vector<uint32_t> counts_;       // Per chunk of items and mesh rank: drawn items, then where they go.
    std::array<Layer, shadowMapCount> layers_{};
    std::vector<Request> requests_;
    std::vector<Pass> passes_;
    Tested tested_;
    size_t testedPass_ = 0;
    size_t visibleCount_ = 0;
    size_t commandCount_ = 0;
};

} // namespace engine::render

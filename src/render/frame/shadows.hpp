#pragma once

#include "render/frame/renderer.hpp"
#include "render/vulkan/device.hpp"

#include <array>
#include <span>

namespace engine::render {

inline constexpr uint32_t cascadeCount = 4;
// Local shadow slots: a spotlight takes one, a point light takes six (one per cube face).
inline constexpr uint32_t spotShadowCount = 24;
// Sun maps around the camera for everything beyond the cascades, the second four times as wide or more.
inline constexpr uint32_t farShadowCount = 2;
inline constexpr uint32_t firstFarShadow = cascadeCount + spotShadowCount;
// A sun map over the box of the live probes, whatever the camera sees.
inline constexpr uint32_t probeShadow = firstFarShadow + farShadowCount;
inline constexpr uint32_t shadowMapCount = probeShadow + 1;
inline constexpr uint32_t probeShadowResolution = 1024;
inline constexpr uint32_t farShadowResolution = 2048;
inline constexpr float cascadeReach = 88.0F;
inline constexpr uint32_t idleShadowResolution = 16;
// Cube faces are slightly wider than 90 degrees so filter taps at a face edge stay on valid texels.
inline constexpr float pointFaceTangent = 1.06F;

struct Cascades {
    std::array<glm::mat4, cascadeCount> matrix;
    glm::vec4 ends;
    glm::vec4 worldTexel;
};

struct ShadowFrame {
    Cascades cascades;
    std::array<glm::mat4, spotShadowCount> spotMatrices = [] {
        std::array<glm::mat4, spotShadowCount> identity;
        identity.fill(glm::mat4(1.0F));
        return identity;
    }();
    // One-based local light index per slot, or zero. A point light fills six consecutive slots.
    std::array<uint32_t, spotShadowCount> spotLights{};
    std::array<glm::mat4, farShadowCount> farMatrices{glm::mat4(1.0F), glm::mat4(1.0F)};
    std::array<float, farShadowCount> farTexels{};
    bool farShadows = false;  // Something in view lies beyond the cascades.
    glm::mat4 probeMatrix{1.0F};
    float probeTexel = 0.0F;

    const glm::mat4& matrix(uint32_t map) const {
        return map < cascadeCount ? cascades.matrix[map] : map < firstFarShadow ? spotMatrices[map - cascadeCount]
            : map < probeShadow ? farMatrices[map - firstFarShadow] : probeMatrix;
    }
};

// Where each sun map's grid of texels was last pinned to the world. The sun turns a little every frame. A grid measured from
// the world's origin would then slide under a scene hundreds of metres away by whole texels at a time, and every edge of every
// shadow would be drawn anew each frame. Pinned to a point in its own middle, it only turns, by less than a tenth of a texel.
struct SunGrid {
    std::array<glm::dvec3, cascadeCount + farShadowCount> pins{};
    std::array<float, cascadeCount + farShadowCount> texels{};  // Zero: not pinned yet.
};

// The sun cascades fitted to a camera and the wide maps around it. Casters between a map and the sun stretch
// its depth range, so the matrices are finished after every caster was tested.
class ShadowPlan {
public:
    // probes: the box of the live probes, if there are any.
    ShadowPlan(const CameraView& camera, glm::vec3 toLight, float aspect, uint32_t resolution, float farReach,
        SunGrid& grid, const LiveVolume* probes = nullptr);

    static constexpr size_t mapCount = cascadeCount + farShadowCount + 1;
    using Fronts = std::array<float, mapCount>;

    // Returns a bit per sun map the placed box casts into, and raises front to the depth each then needs.
    uint64_t mapsTouched(const glm::mat4& model, glm::vec3 center, glm::vec3 half, bool bounded, bool animated,
        Fronts& front) const;
    void finish(const Fronts& front, ShadowFrame& result) const;
    bool hasFar() const { return fits_[cascadeCount].radius > 0.0F; }

private:
    struct Fit {
        float x, y, depth, radius, texel, baseDepth, padding, end;
    };
    // The part of the view that reads one cascade, as the light sees it: the outline of its corners, and their lowest
    // point. Each edge is an outward normal and its distance.
    struct Slice {
        std::array<glm::vec3, 8> edges{};
        uint32_t edgeCount = 0;
        float lowest = 0.0F;
    };
    static Slice outline(std::array<glm::vec3, 8> corners, float margin);

    glm::mat3 axes_;
    std::array<Fit, mapCount> fits_{};  // Radius zero: not in use.
    std::array<Slice, cascadeCount> slices_;
};

// Fills the matrices and slots of one light's shadow maps, from the given slot on.
void addShadowMatrices(ShadowFrame& frame, uint32_t slot, uint32_t index, const LocalLight& light);

class ShadowPipeline {
public:
    ShadowPipeline(const Device& device, VkFormat depth, VkDescriptorSetLayout textures,
        const std::filesystem::path& shaders);
    ~ShadowPipeline();
    ShadowPipeline(const ShadowPipeline&) = delete;
    ShadowPipeline& operator=(const ShadowPipeline&) = delete;

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline handle = VK_NULL_HANDLE;  // Opaque casters: positions alone, no fragment stage.
    VkPipeline masked = VK_NULL_HANDLE;  // Cutout casters, which sample their texture.

private:
    explicit ShadowPipeline(const Device& device) : device_(device) {}
    const Device& device_;
};

} // namespace engine::render

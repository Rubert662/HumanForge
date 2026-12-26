#pragma once

#include "render/frame/renderer.hpp"
#include "render/frame/shadows.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace engine::render {

// How well a light deserves shadow maps and, past the limit, to be drawn at all: its reach over its distance.
float lightImportance(const LocalLight& light, glm::vec3 eye);

// Gives the lights that cast shadows the frame's slots. When they need more than there are, the most
// important ones get them, and their shadows fade out toward the importance at which the next light would
// take over, so moving the camera never switches a shadow on or off.
class ShadowSlots {
public:
    // ids name each light across frames (empty: their order does). strengths receives each light's shadow strength.
    void assign(ShadowFrame& frame, std::span<const LocalLight> lights, std::span<const uint64_t> ids, glm::vec3 eye,
        std::vector<float>& strengths);

private:
    struct Holder {
        uint64_t id = 0;  // One-based; zero: free.
        bool operator==(const Holder&) const = default;
    };
    std::array<Holder, spotShadowCount> holders_{};  // Lights keep their slots, so cached maps stay valid.
};

// The lights a camera can see the effect of, listed for each cell of a grid over its view: screen tiles times
// depth slices that grow with distance. A pixel then only visits the lights near it.
// shaders/common/lights.glsl reads the result.
class LightClusters {
public:
    static constexpr uint32_t columns = 24;
    static constexpr uint32_t rows = 14;
    static constexpr uint32_t slices = 32;

    struct Camera {
        glm::mat4 view;        // World to view, looking down -Z.
        glm::vec2 scale;       // The projection's first two diagonal entries.
        float nearPlane = 0.1F;
        float farPlane = 1000.0F;
        glm::vec2 margin;      // One pixel in clip units, for sub-pixel jitter.
    };

    // strengths: shadow strengths from ShadowSlots. visible receives, per light, whether it was kept.
    void build(std::span<const LocalLight> all, std::span<const float> strengths, const Camera& camera, glm::vec3 eye,
        std::vector<uint8_t>& visible);

    std::vector<LocalLight> lights;
    std::vector<uint32_t> sources;  // Where each light was in the full list.
    std::vector<uint32_t> cells;    // Per cell: first entry << 8 | count; then the entries, indices into lights.
    glm::vec2 depthSlices{1.0F, 0.0F};  // slice = log2(depth / x) * y.

private:
    std::array<std::vector<uint32_t>, slices> found_;
};

} // namespace engine::render

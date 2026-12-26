#pragma once

#include "assets/assets.hpp"

#include <glm/vec4.hpp>

#include <array>

namespace engine::ui {

struct Vertex {
    glm::vec2 position;
    glm::vec2 uv;
    std::array<uint8_t, 4> color;
};

// How a draw is filled. A gradient's texture is its color ramp, 'shape' says how the ramp lies over the texture
// coordinates. Glass shows the scene behind the interface, blurred; it goes beneath what is already drawn.
enum class Fill : uint32_t {
    texture,
    linear,  // shape: start, then direction over squared length
    radial,  // shape: center, then one over the radii
    glass,   // shape.x: standard deviation of the blur in pixels
    liquid   // Thick glass over everything drawn so far. The texture coordinates are pixels from its middle.
};

// What a sheet of liquid glass is like. Lengths are in pixels.
struct Liquid {
    glm::vec4 body{0.0F};   // Half its width and height, corner radius, blur.
    glm::vec4 light{0.0F};  // How far its edge bends light, brightness of the rim, darkness of the shadow, size of the shadow.
    glm::vec4 tint{0.0F};   // Straight color, and how much of it.
};

struct Draw {
    uint32_t start = 0;
    uint32_t count = 0;
    std::array<int, 4> bounds{};
    std::array<int, 4> box{};  // The pixels it can touch: left, top, right, bottom.
    std::shared_ptr<assets::Image> texture;
    Fill fill = Fill::texture;
    glm::vec4 shape{0.0F};
    Liquid liquid{};
    bool look = false;  // Liquid glass that needs a new picture of what lies beneath it.
};

struct DrawList {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Draw> draws;
    bool glass = false;   // Any draw is glass, of either kind.
    bool smooth = false;  // Has curved edges worth multisampling.
};

} // namespace engine::ui

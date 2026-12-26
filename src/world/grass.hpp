#pragma once

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace engine::world {

// Where grass grows: cells with a height at every corner and what grows in each. A game makes the file (the format is
// in docs/ENGINE-GUIDE.md, "Living grass"), and the renderer grows the blades on the GPU as the camera moves.
struct GrassField {
    static constexpr int blockCells = 16;  // The blades are drawn in square blocks of this many cells.
    struct Block { float low = 0.0F, high = 0.0F; bool grows = false; };

    glm::ivec2 cells{0};
    glm::ivec2 blocks{0};
    glm::vec2 origin{0.0F};
    float step = 0.5F;       // Metres across a cell.
    float low = 0.0F;        // Heights are 16-bit steps of `scale` above this.
    float scale = 0.0F;
    uint32_t kindsAt = 0;    // Where, in 32-bit words, the cells start behind the heights,
    uint32_t edgesAt = 0;    // and the finer pictures of cells that are only partly grown.
    std::vector<uint32_t> words;
    std::vector<Block> summary;

    static std::shared_ptr<const GrassField> load(const std::filesystem::path& file);
};

// Something standing or rolling on the grass: blades within the radius lie down, away from it or along `way`.
struct Press {
    glm::vec4 place{0.0F};  // xyz and radius, metres.
    glm::vec4 way{0.0F};    // xz: the direction it pushes in (zero: outward); z: how flat, 0 to 1.
};

struct Grass {
    std::shared_ptr<const GrassField> field;
    std::vector<Press> pressed;
    float distance = 70.0F;  // How far from the camera blades grow; the last fifth thins out.
    float density = 1.0F;
};

} // namespace engine::world

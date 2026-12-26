#pragma once

#include "human/body.hpp"

#include <glm/vec4.hpp>

#include <span>
#include <vector>

namespace engine::human {

// A body that changes while it is being watched. Its meshes were made for one shape; any other is that one with every
// vertex moved, which the GPU does with the same rows that flex its muscles. Nothing is built anew until the change is kept.
class Live {
public:
    Live(const Atlas& atlas, const Body& made) : atlas_(&atlas), made_(&made) {}
    void become(const Body& now);
    bool changed() const { return !moved_.empty(); }
    void settle() { moved_.clear(); tilt_.clear(); joint_.clear(); }
    // Adds the change to a mesh's rows, which hold its flexed muscles already. `rowVertex`: the body vertex of each row (addShapes).
    void add(std::span<const uint32_t> rowVertex, std::span<glm::vec4> rows) const;
    // Where the rig's joints stand now.
    std::span<const glm::vec3> joints() const { return joint_; }

private:
    const Atlas* atlas_;
    const Body* made_;
    std::vector<glm::vec3> moved_, tilt_, joint_;
};

} // namespace engine::human

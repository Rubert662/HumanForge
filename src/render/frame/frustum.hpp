#pragma once

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/mat4x4.hpp>
#include <glm/matrix.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>

namespace engine::render {

class Frustum {
public:
    explicit Frustum(const glm::mat4& projection) {
        const auto rows = glm::transpose(projection);
        // Vulkan clips X and Y to [-w, w], and Z to [0, w].
        planes_ = {rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1],
            rows[3] - rows[1], rows[2], rows[3] - rows[2]};
    }

    // Tests a box given by its local center and half extents, placed by model.
    bool intersects(const glm::mat4& model, glm::vec3 center, glm::vec3 half) const {
        const auto local = glm::transpose(model);
        for (const auto& worldPlane : planes_) {
            const auto plane = local * worldPlane;
            const glm::vec3 normal = plane;
            const float distance = glm::dot(normal, center);
            const float radius = glm::dot(glm::abs(normal), half);
            // Keep touching bounds and leave room for floating-point projection error.
            const float margin = 1e-5F * (1.0F + glm::abs(distance) + glm::abs(plane.w) + radius);
            if (distance + plane.w + radius < -margin) { return false; }
        }
        return true;
    }

private:
    std::array<glm::vec4, 6> planes_;
};

} // namespace engine::render

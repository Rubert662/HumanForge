#include "human/live.hpp"

#include "core/jobs.hpp"

#include <glm/common.hpp>
#include <glm/gtc/integer.hpp>

#include <algorithm>
#include <cstring>

namespace engine::human {

void Live::become(const Body& now) {
    const size_t n = made_->fine.size();
    moved_.resize(n);
    tilt_.resize(n);
    joint_ = now.joint;
    std::vector<glm::vec3> step(joint_.size());
    for (size_t j = 0; j < step.size(); ++j) { step[j] = now.joint[j] - made_->joint[j]; }
    constexpr size_t grain = 8192;
    core::JobSystem::shared().parallelFor((n + grain - 1) / grain, [&](size_t run) {
        for (size_t v = run * grain; v < std::min(n, (run + 1) * grain); ++v) {
            // The joints carry it part of the way already.
            glm::vec3 carried(0.0F);
            for (size_t k = 0; k < 4; ++k) { carried += step[atlas_->skinJoint[4 * v + k]] * atlas_->skinWeight[4 * v + k]; }
            moved_[v] = now.fine[v] - made_->fine[v] - carried;
            tilt_[v] = now.normal[v] - made_->normal[v];
        }
    });
}

void Live::add(std::span<const uint32_t> rowVertex, std::span<glm::vec4> rows) const {
    if (moved_.empty()) { return; }
    for (size_t row = 0; row < std::min(rowVertex.size(), rows.size()); ++row) {
        const uint32_t v = rowVertex[row];
        if (v >= moved_.size()) { continue; }  // Long hair past the head.
        auto& out = rows[row];
        int32_t packed = 0;
        std::memcpy(&packed, &out.w, sizeof packed);
        const auto part = [&](int at) { return float(int32_t(uint32_t(packed) << (22 - at)) >> 22) / 511.0F; };
        const glm::ivec3 tilt(glm::round(glm::clamp(glm::vec3(part(0), part(10), part(20)) + tilt_[v], -1.0F, 1.0F) * 511.0F));
        const uint32_t bits = (uint32_t(tilt.x) & 1023U) | (uint32_t(tilt.y) & 1023U) << 10U | (uint32_t(tilt.z) & 1023U) << 20U;
        out.x += moved_[v].x;
        out.y += moved_[v].y;
        out.z += moved_[v].z;
        std::memcpy(&out.w, &bits, sizeof bits);
    }
}

} // namespace engine::human

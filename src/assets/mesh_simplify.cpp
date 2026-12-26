// Automatic levels of detail: quadric edge collapse (Garland and Heckbert 1997) onto existing vertices, so
// every level is just another index list. Works in passes: each picks the cheapest collapse per vertex, then
// applies as many as do not touch each other.

#include "assets/mesh_simplify.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>

namespace engine::assets {
namespace {

constexpr size_t minimumTriangles = 48;  // Meshes below this are drawn as they are.
constexpr size_t smallestLevel = 12;
constexpr size_t maximumLevels = 8;
// A metre of surface whose normals (or colors) are off by one counts as a bump this many metres high.
constexpr float normalWeight = 1.5F;
constexpr float colorWeight = 2.0F;
constexpr uint32_t none = std::numeric_limits<uint32_t>::max();

// The summed squared distance to a set of planes, weighted by area.
struct Quadric {
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0, x = 0, y = 0, z = 0, c = 0, weight = 0;

    void add(glm::dvec3 n, double d, double w) {
        xx += w * n.x * n.x;
        yy += w * n.y * n.y;
        zz += w * n.z * n.z;
        xy += w * n.x * n.y;
        xz += w * n.x * n.z;
        yz += w * n.y * n.z;
        x += w * n.x * d;
        y += w * n.y * d;
        z += w * n.z * d;
        c += w * d * d;
        weight += w;
    }
    void add(const Quadric& q) {
        xx += q.xx; yy += q.yy; zz += q.zz; xy += q.xy; xz += q.xz; yz += q.yz;
        x += q.x; y += q.y; z += q.z; c += q.c; weight += q.weight;
    }
    double squaredDistance(glm::dvec3 p) const {
        const double sum = xx * p.x * p.x + yy * p.y * p.y + zz * p.z * p.z
            + 2.0 * (xy * p.x * p.y + xz * p.x * p.z + yz * p.y * p.z + x * p.x + y * p.y + z * p.z) + c;
        return weight > 0.0 ? std::max(sum, 0.0) / weight : 0.0;
    }
};

struct Collapse {
    uint32_t from = none;  // Positions, not vertices.
    uint32_t to = none;
    float error = 0.0F;
    float shading = 0.0F;
};

class Simplifier {
public:
    explicit Simplifier(const Mesh& mesh) : mesh_(mesh) {
        weldPositions();
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const std::array corner{mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]};
            if (!degenerate(corner.data())) { indices_.insert(indices_.end(), corner.begin(), corner.end()); }
        }
        strayed_.assign(points_.size(), 0.0F);
        choices_.resize(points_.size());
        stale_.assign(points_.size(), 1);
        home_.resize(points_.size());
        std::iota(home_.begin(), home_.end(), 0U);
        connect();
        measure();
    }

    size_t triangles() const { return indices_.size() / 3; }
    const std::vector<uint32_t>& indices() const { return indices_; }

    // The quadrics average over the surface they stand for, so look how far the worst spot really strayed:
    // every original position against the triangles around the one it was merged into.
    float error() {
        std::vector<Neighbor> ring;
        std::vector<uint32_t> nearby;
        std::vector<std::vector<uint32_t>> guests(points_.size());
        for (uint32_t p = 0; p < points_.size(); ++p) {
            auto& home = home_[p];
            while (home_[home] != home) { home = home_[home]; }
            if (home != p) { guests[home].push_back(p); }
        }
        float worst = worst_;
        for (uint32_t home = 0; home < points_.size(); ++home) {
            if (guests[home].empty() || starts_[home] == starts_[home + 1]) { continue; }
            neighbors(home, ring);
            nearby.assign(around_.begin() + starts_[home], around_.begin() + starts_[home + 1]);
            for (const auto& neighbor : ring) {
                nearby.insert(nearby.end(), around_.begin() + starts_[neighbor.position], around_.begin() + starts_[neighbor.position + 1]);
            }
            std::ranges::sort(nearby);
            nearby.erase(std::unique(nearby.begin(), nearby.end()), nearby.end());
            for (const auto guest : guests[home]) {
                float nearest = std::numeric_limits<float>::max();
                for (const auto t : nearby) {
                    const auto corner = [&](size_t c) { return points_[position_[indices_[size_t{t} * 3 + c]]]; };
                    const auto offset = closestPoint(points_[guest], corner(0), corner(1), corner(2)) - points_[guest];
                    nearest = std::min(nearest, glm::dot(offset, offset));
                }
                worst = std::max(worst, std::sqrt(nearest));
            }
        }
        return worst;
    }

    // Returns false when nothing more can be collapsed.
    bool reduceTo(size_t target) {
        bool any = false;
        while (triangles() > target) {
            if (!pass(target)) { return any; }
            any = true;
        }
        return any;
    }

private:
    void weldPositions() {
        const auto& vertices = mesh_.vertices;
        size_t capacity = 16;
        while (capacity < vertices.size() * 2) { capacity *= 2; }
        std::vector<uint32_t> table(capacity, none);
        position_.resize(vertices.size());
        for (size_t v = 0; v < vertices.size(); ++v) {
            const auto p = vertices[v].position + 0.0F;  // Turns -0 into 0.
            uint64_t hash = 1469598103934665603ULL;
            for (int axis = 0; axis < 3; ++axis) { hash = (hash ^ std::bit_cast<uint32_t>(p[axis])) * 1099511628211ULL; }
            auto slot = static_cast<size_t>(hash ^ (hash >> 29U)) & (capacity - 1);
            while (table[slot] != none && points_[table[slot]] != p) { slot = (slot + 1) & (capacity - 1); }
            if (table[slot] == none) {
                table[slot] = static_cast<uint32_t>(points_.size());
                points_.push_back(p);
            }
            position_[v] = table[slot];
        }
    }

    bool degenerate(const uint32_t* corner) const {
        const auto a = position_[corner[0]];
        const auto b = position_[corner[1]];
        const auto c = position_[corner[2]];
        return a == b || b == c || a == c;
    }

    // Lists the triangles around every position.
    void connect() {
        starts_.assign(points_.size() + 1, 0);
        for (const auto v : indices_) { ++starts_[position_[v] + 1]; }
        std::partial_sum(starts_.begin(), starts_.end(), starts_.begin());
        around_.resize(indices_.size());
        auto next = starts_;
        for (uint32_t i = 0; i < indices_.size(); ++i) { around_[next[position_[indices_[i]]]++] = i / 3; }
    }

    void measure() {
        quadrics_.assign(points_.size(), {});
        for (size_t t = 0; t < indices_.size(); t += 3) {
            const std::array p{position_[indices_[t]], position_[indices_[t + 1]], position_[indices_[t + 2]]};
            const glm::dvec3 a(points_[p[0]]);
            auto normal = glm::cross(glm::dvec3(points_[p[1]]) - a, glm::dvec3(points_[p[2]]) - a);
            const double length = glm::length(normal);
            if (!(length > 0.0)) { continue; }
            normal /= length;
            for (const auto corner : p) { quadrics_[corner].add(normal, -glm::dot(normal, a), length); }
            for (size_t e = 0; e < 3; ++e) {
                // An open edge, or one between two materials, gets a wall along it, so borders keep their outline.
                const auto from = p[e];
                const auto to = p[(e + 1) % 3];
                if (edgeTriangles(from, to) != 1 && !materialEdge(from, to)) { continue; }
                const glm::dvec3 start(points_[from]);
                const auto along = glm::dvec3(points_[to]) - start;
                const auto wall = glm::cross(along, normal);
                const double wallLength = glm::length(wall);
                if (!(wallLength > 0.0)) { continue; }
                const auto side = wall / wallLength;
                const double weight = 4.0 * glm::dot(along, along);
                quadrics_[from].add(side, -glm::dot(side, start), weight);
                quadrics_[to].add(side, -glm::dot(side, start), weight);
            }
        }
    }

    size_t edgeTriangles(uint32_t from, uint32_t to) const {
        size_t count = 0;
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            const auto* corner = &indices_[size_t{around_[at]} * 3];
            count += position_[corner[0]] == to || position_[corner[1]] == to || position_[corner[2]] == to ? 1U : 0U;
        }
        return count;
    }

    bool materialEdge(uint32_t from, uint32_t to) const {
        uint32_t first = none;
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            const auto* corner = &indices_[size_t{around_[at]} * 3];
            if (position_[corner[0]] != to && position_[corner[1]] != to && position_[corner[2]] != to) { continue; }
            const auto material = static_cast<uint32_t>(mesh_.vertices[corner[0]].material);
            if (first == none) { first = material; } else if (material != first) { return true; }
        }
        return false;
    }

    struct Neighbor { uint32_t position; uint32_t shared; };

    void neighbors(uint32_t from, std::vector<Neighbor>& result) const {
        result.clear();
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            for (size_t c = 0; c < 3; ++c) {
                const auto p = position_[indices_[size_t{around_[at]} * 3 + c]];
                if (p == from) { continue; }
                const auto found = std::ranges::find(result, p, &Neighbor::position);
                if (found == result.end()) { result.push_back({p, 1}); } else { ++found->shared; }
            }
        }
    }

    // Every vertex at `from` must have one counterpart at `to`: the one it shares a triangle with.
    bool counterparts(uint32_t from, uint32_t to, std::vector<std::pair<uint32_t, uint32_t>>& result) const {
        result.clear();
        const auto pairOf = [&](uint32_t v) { return std::ranges::find(result, v, &std::pair<uint32_t, uint32_t>::first); };
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            uint32_t source = none;
            uint32_t target = none;
            for (size_t c = 0; c < 3; ++c) {
                const auto v = indices_[size_t{around_[at]} * 3 + c];
                if (position_[v] == from) { source = v; }
                if (position_[v] == to) { target = v; }
            }
            if (target == none) { continue; }
            if (const auto found = pairOf(source); found == result.end()) {
                result.emplace_back(source, target);
            } else if (found->second != target) {
                return false;
            }
        }
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            for (size_t c = 0; c < 3; ++c) {
                const auto v = indices_[size_t{around_[at]} * 3 + c];
                if (position_[v] == from && pairOf(v) == result.end()) { return false; }
            }
        }
        return true;
    }

    bool keepsShape(uint32_t from, uint32_t to) const {
        const auto target = points_[to];
        for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
            const auto* corner = &indices_[size_t{around_[at]} * 3];
            std::array<uint32_t, 3> p{position_[corner[0]], position_[corner[1]], position_[corner[2]]};
            if (p[0] == to || p[1] == to || p[2] == to) { continue; }
            while (p[0] != from) { std::rotate(p.begin(), p.begin() + 1, p.end()); }
            const auto side = points_[p[2]] - points_[p[1]];
            const auto before = glm::cross(side, points_[from] - points_[p[1]]);
            const auto after = glm::cross(side, target - points_[p[1]]);
            if (glm::dot(before, after) <= 0.25F * glm::length(before) * glm::length(after)) { return false; }
        }
        return true;
    }

    // Shading counts too: how far normals and colors at the removed vertex stray from what the triangles
    // that then cover it interpolate there, as if that were a bump in proportion to the edge's length. The vertex
    // that takes its place may face elsewhere, like one on the rim of a table top: that then spreads over whole
    // triangles however short the edge was, so their middles count in proportion to their own size.
    float shadingError(uint32_t from, uint32_t to, const std::vector<std::pair<uint32_t, uint32_t>>& pairs, float length) const {
        const auto point = points_[from];
        float worst = 0.0F;
        for (const auto& [a, b] : pairs) {
            const auto& original = mesh_.vertices[a];
            float nearest = std::numeric_limits<float>::max();
            float strayed = 0.0F;
            float spread = 0.0F;
            for (auto at = starts_[from]; at < starts_[from + 1]; ++at) {
                std::array<uint32_t, 3> corner{};
                std::copy_n(&indices_[size_t{around_[at]} * 3], 3, corner.begin());
                const auto self = std::ranges::find(corner, a);
                if (self == corner.end() || std::ranges::any_of(corner, [&](uint32_t v) { return position_[v] == to; })) { continue; }
                const std::array<uint32_t, 3> whole = corner;
                *self = b;
                const auto& p = mesh_.vertices[corner[0]];
                const auto& q = mesh_.vertices[corner[1]];
                const auto& t = mesh_.vertices[corner[2]];
                {
                    const auto& i = mesh_.vertices[whole[0]];
                    const auto& j = mesh_.vertices[whole[1]];
                    const auto& k = mesh_.vertices[whole[2]];
                    const auto middle = barycentric((i.position + j.position + k.position) / 3.0F, p.position, q.position, t.position);
                    const auto unit = [](glm::vec3 n) { const float size = glm::length(n); return size > 1e-6F ? n / size : n; };
                    const auto was = unit(i.normal + j.normal + k.normal);
                    const auto is = unit(p.normal * middle.x + q.normal * middle.y + t.normal * middle.z);
                    const auto wasColor = (glm::vec3(i.color) + glm::vec3(j.color) + glm::vec3(k.color)) / 3.0F;
                    const auto isColor = glm::vec3(p.color) * middle.x + glm::vec3(q.color) * middle.y + glm::vec3(t.color) * middle.z;
                    const float size = std::sqrt(glm::length(glm::cross(q.position - p.position, t.position - p.position)));
                    spread = std::max(spread, size * (normalWeight * glm::length(is - was) + colorWeight * glm::length(isColor - wasColor)));
                }
                const auto share = barycentric(point, p.position, q.position, t.position);
                const auto offset = p.position * share.x + q.position * share.y + t.position * share.z - point;
                if (const float distance = glm::dot(offset, offset); distance < nearest) {
                    nearest = distance;
                    auto normal = p.normal * share.x + q.normal * share.y + t.normal * share.z;
                    if (const float size = glm::length(normal); size > 1e-6F) { normal /= size; }
                    const auto color = p.color * share.x + q.color * share.y + t.color * share.z;
                    strayed = normalWeight * glm::length(normal - original.normal)
                        + colorWeight * glm::length(glm::vec3(color) - glm::vec3(original.color));
                }
            }
            worst = std::max({worst, strayed * length, spread});
        }
        return worst;
    }

    // Ericson, Real-Time Collision Detection, 5.1.5.
    static glm::vec3 closestPoint(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c) {
        const auto ab = b - a;
        const auto ac = c - a;
        const float d1 = glm::dot(ab, p - a);
        const float d2 = glm::dot(ac, p - a);
        if (d1 <= 0.0F && d2 <= 0.0F) { return a; }
        const float d3 = glm::dot(ab, p - b);
        const float d4 = glm::dot(ac, p - b);
        if (d3 >= 0.0F && d4 <= d3) { return b; }
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0F && d1 >= 0.0F && d3 <= 0.0F) { return a + ab * (d1 / (d1 - d3)); }
        const float d5 = glm::dot(ab, p - c);
        const float d6 = glm::dot(ac, p - c);
        if (d6 >= 0.0F && d5 <= d6) { return c; }
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0F && d2 >= 0.0F && d6 <= 0.0F) { return a + ac * (d2 / (d2 - d6)); }
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.0F && d4 >= d3 && d5 >= d6) { return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); }
        const float total = va + vb + vc;
        return total != 0.0F ? a + ab * (vb / total) + ac * (vc / total) : a;
    }

    // Weights of a triangle's corners at the point of it nearest to p, roughly: outside it they are clamped.
    static glm::vec3 barycentric(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c) {
        const auto v0 = b - a;
        const auto v1 = c - a;
        const auto v2 = p - a;
        const float d00 = glm::dot(v0, v0);
        const float d01 = glm::dot(v0, v1);
        const float d11 = glm::dot(v1, v1);
        const float d20 = glm::dot(v2, v0);
        const float d21 = glm::dot(v2, v1);
        const float area = d00 * d11 - d01 * d01;
        if (!(area > 1e-20F)) { return {1.0F, 0.0F, 0.0F}; }
        glm::vec3 share{0.0F, (d11 * d20 - d01 * d21) / area, (d00 * d21 - d01 * d20) / area};
        share.x = 1.0F - share.y - share.z;
        share = glm::max(share, glm::vec3(0.0F));
        return share / (share.x + share.y + share.z);
    }

    bool pass(size_t target) {
        struct Scratch {
            std::vector<Neighbor> ring;
            std::vector<Neighbor> other;
            std::vector<std::pair<uint32_t, uint32_t>> pairs;
        } scratch;
        // Only what lies near the last pass's collapses has a new answer.
        for (uint32_t from = 0; from < points_.size(); ++from) {
            if (!stale_[from]) { continue; }
            stale_[from] = 0;
            choices_[from] = {};
            if (starts_[from] == starts_[from + 1]) { continue; }
            neighbors(from, scratch.ring);
            size_t open = 0;
            bool tangled = false;
            for (const auto& neighbor : scratch.ring) {
                open += neighbor.shared == 1 ? 1U : 0U;
                tangled = tangled || neighbor.shared > 2;
            }
            if (tangled || (open != 0 && open != 2)) { continue; }
            Collapse choice;
            choice.error = std::numeric_limits<float>::max();
            for (const auto& [to, shared] : scratch.ring) {
                if (open != 0 && shared != 1) { continue; }  // Borders collapse along themselves.
                const float length = glm::length(points_[from] - points_[to]);
                const auto geometric = static_cast<float>(std::sqrt(quadrics_[from].squaredDistance(glm::dvec3(points_[to]))));
                if (geometric >= choice.error) { continue; }
                if (!counterparts(from, to, scratch.pairs)) { continue; }
                // What earlier collapses into this vertex already lost adds up.
                const float shading = strayed_[from] + shadingError(from, to, scratch.pairs, length);
                const float error = std::max(geometric, shading);
                if (error >= choice.error || !keepsShape(from, to)) { continue; }
                // Sharing more neighbors than the edge's triangles would fold the surface onto itself.
                neighbors(to, scratch.other);
                const auto common = std::ranges::count_if(scratch.ring, [&](const Neighbor& neighbor) {
                    return std::ranges::find(scratch.other, neighbor.position, &Neighbor::position) != scratch.other.end();
                });
                if (common != static_cast<std::ptrdiff_t>(shared)) { continue; }
                choice = {from, to, error, shading};
            }
            choices_[from] = choice;
        }
        std::vector<Collapse> best;
        for (const auto& choice : choices_) {
            if (choice.from != none) { best.push_back(choice); }
        }
        if (best.empty()) { return false; }
        std::ranges::sort(best, [](const Collapse& a, const Collapse& b) {
            return a.error != b.error ? a.error < b.error : a.from < b.from;
        });
        // Each collapse removes about two triangles. Going far past the cheapest ones in one pass would spend
        // error that a later pass, with the neighborhood updated, could avoid.
        const size_t wanted = std::max<size_t>((triangles() - target + 1) / 2, 1);
        const float limit = best[std::min(wanted, best.size() - 1)].error * 1.5F + 1e-12F;
        std::vector<uint8_t> locked(points_.size(), 0);
        std::vector<uint32_t> replaced(mesh_.vertices.size(), none);
        size_t done = 0;
        for (const auto& collapse : best) {
            if (done >= wanted || (done > 0 && collapse.error > limit)) { break; }
            if (locked[collapse.from] || locked[collapse.to]) { continue; }
            neighbors(collapse.from, scratch.ring);
            counterparts(collapse.from, collapse.to, scratch.pairs);
            for (const auto& [a, b] : scratch.pairs) { replaced[a] = b; }
            for (const auto& neighbor : scratch.ring) { locked[neighbor.position] = 1; }
            locked[collapse.from] = 1;
            home_[collapse.from] = collapse.to;
            quadrics_[collapse.to].add(quadrics_[collapse.from]);
            strayed_[collapse.to] = std::max(strayed_[collapse.to], collapse.shading);
            worst_ = std::max(worst_, collapse.error);
            ++done;
        }
        size_t kept = 0;
        for (size_t t = 0; t < indices_.size(); t += 3) {
            std::array<uint32_t, 3> corner{};
            for (size_t c = 0; c < 3; ++c) {
                const auto v = indices_[t + c];
                corner[c] = replaced[v] == none ? v : replaced[v];
            }
            if (degenerate(corner.data())) { continue; }
            std::ranges::copy(corner, indices_.begin() + static_cast<std::ptrdiff_t>(kept));
            kept += 3;
        }
        indices_.resize(kept);
        connect();
        for (uint32_t position = 0; position < points_.size(); ++position) {
            if (!locked[position]) { continue; }
            stale_[position] = 1;
            for (auto at = starts_[position]; at < starts_[position + 1]; ++at) {
                for (size_t c = 0; c < 3; ++c) { stale_[position_[indices_[size_t{around_[at]} * 3 + c]]] = 1; }
            }
        }
        return done > 0;
    }

    const Mesh& mesh_;
    std::vector<uint32_t> position_;  // Per vertex: its position's index.
    std::vector<glm::vec3> points_;
    std::vector<uint32_t> indices_;
    std::vector<uint32_t> starts_;
    std::vector<uint32_t> around_;
    std::vector<Quadric> quadrics_;
    std::vector<float> strayed_;  // Per position: the shading error collapses into it have caused.
    std::vector<uint32_t> home_;  // Per position: the one it was merged into, or itself.
    std::vector<Collapse> choices_;  // Per position: its cheapest collapse.
    std::vector<uint8_t> stale_;     // Whether that has to be worked out again.
    float worst_ = 0.0F;
};

} // namespace

std::vector<LodLevel> buildLods(const Mesh& mesh) {
    std::vector<LodLevel> levels;
    if (mesh.indices.size() / 3 < minimumTriangles) { return levels; }
    Simplifier simplifier(mesh);
    size_t previous = mesh.indices.size() / 3;
    while (levels.size() < maximumLevels && previous / 2 >= smallestLevel) {
        simplifier.reduceTo(previous / 2);
        // A level that saves little is not worth a switch.
        if (simplifier.triangles() > previous * 3 / 4) { break; }
        previous = simplifier.triangles();
        LodLevel level{simplifier.indices(), simplifier.error()};
        reorderForVertexCache(level.indices, mesh.vertices.size());
        // Levels with about the same error would switch at about the same distance: the coarser one will do.
        if (!levels.empty() && level.error < 1.5F * levels.back().error) { levels.pop_back(); }
        levels.push_back(std::move(level));
    }
    return levels;
}

} // namespace engine::assets

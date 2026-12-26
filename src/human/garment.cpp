#include "human/garment.hpp"

#include "core/jobs.hpp"
#include "human/marks.hpp"

#include <cstdio>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace engine::human {
namespace {

using glm::vec2;
using glm::vec3;
using marks::ease;
using marks::noise;

// A tape measure round a tube of the body, slice by slice: its girth, and how far round it a direction lies.
struct Tube {
    vec3 from{0}, axis{0, 1, 0}, ahead{0, 0, 1}, side{1, 0, 0};
    float low = 0, step = 0.02F;
    struct Slice { vec2 middle{0}; float girth = 0; std::array<float, 73> share{}; };   // Share of the girth passed, from behind, through one side, ahead, the other.
    std::vector<Slice> slices;

    void measure(const std::vector<vec3>& points, const std::vector<uint32_t>& of) {
        float high = -9;
        low = 9;
        for (const auto i : of) { const float t = glm::dot(points[i] - from, axis); low = std::min(low, t); high = std::max(high, t); }
        slices.assign(size_t((high - low) / step) + 1, {});
        for (size_t s = 0; s < slices.size(); ++s) {
            std::vector<vec2> p;
            const float at = low + (float(s) + 0.5F) * step;
            for (const auto i : of) { const vec3 d = points[i] - from; if (std::abs(glm::dot(d, axis) - at) < step * 0.9F) { p.emplace_back(glm::dot(d, side), glm::dot(d, ahead)); } }
            if (p.size() < 6) { if (s > 0) { slices[s] = slices[s - 1]; } continue; }
            std::ranges::sort(p, [](vec2 a, vec2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
            std::vector<vec2> hull;
            const auto turn = [](vec2 a, vec2 b, vec2 c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); };
            for (int way = 0; way < 2; ++way) {
                const size_t start = hull.size();
                for (const auto& q : p) { while (hull.size() >= start + 2 && turn(hull[hull.size() - 2], hull.back(), q) <= 0) { hull.pop_back(); } hull.push_back(q); }
                hull.pop_back();
                std::ranges::reverse(p);
            }
            auto& out = slices[s];
            vec2 lo(9), hi(-9);
            for (const auto& q : hull) { lo = glm::min(lo, q); hi = glm::max(hi, q); }
            out.middle = (lo + hi) * 0.5F;
            std::array<vec2, 73> ring{};
            for (int k = 0; k <= 72; ++k) {
                const float a = glm::radians(float(k) * 5 - 180);
                const vec2 d(std::sin(a), std::cos(a));
                float best = 0.01F;
                for (size_t e = 0; e < hull.size(); ++e) {
                    const vec2 u = hull[e] - out.middle, v = hull[(e + 1) % hull.size()] - hull[e];
                    const float den = d.x * v.y - d.y * v.x;
                    if (std::abs(den) < 1e-9F) { continue; }
                    const float r = (u.x * v.y - u.y * v.x) / den, w = (u.x * d.y - u.y * d.x) / den;
                    if (r > 0 && w >= -1e-4F && w <= 1.0001F) { best = std::max(best, r); }
                }
                ring[size_t(k)] = d * best;
            }
            for (size_t k = 1; k <= 72; ++k) { out.share[k] = out.share[k - 1] + glm::length(ring[k] - ring[k - 1]); }
            out.girth = out.share[72];
            for (auto& x : out.share) { x /= out.girth; }
        }
        for (int pass = 0; pass < 2; ++pass) { auto was = slices; for (size_t s = 1; s + 1 < slices.size(); ++s) { slices[s].girth = (was[s - 1].girth + was[s].girth * 2 + was[s + 1].girth) / 4; slices[s].middle = (was[s - 1].middle + was[s].middle * 2.0F + was[s + 1].middle) / 4.0F; } }
    }
    template <class F> auto between(vec3 p, F&& of) const {
        const float t = std::clamp((glm::dot(p - from, axis) - low) / step - 0.5F, 0.0F, float(slices.size()) - 1.001F);
        const size_t s = size_t(t);
        return of(slices[s]) * (1 - (t - float(s))) + of(slices[std::min(s + 1, slices.size() - 1)]) * (t - float(s));
    }
    float girth(vec3 p) const { return between(p, [](const Slice& s) { return s.girth; }); }
    // From -0.5 behind, over 0 ahead, to 0.5 behind again.
    float share(vec3 p) const {
        const vec2 m = between(p, [](const Slice& s) { return s.middle; });
        const vec3 d = p - from;
        const float a = (glm::degrees(std::atan2(glm::dot(d, side) - m.x, glm::dot(d, ahead) - m.y)) + 180) / 5;
        const size_t k = std::min(size_t(std::max(a, 0.0F)), size_t(71));
        return between(p, [&](const Slice& s) { return glm::mix(s.share[k], s.share[k + 1], a - float(k)); }) - 0.5F;
    }
};

glm::quat turnOf(const glm::mat4& m) { return glm::quat_cast(glm::mat3(m)); }

inline uint64_t name2(uint32_t a, uint32_t b) { return (uint64_t(a) << 32U) | b; }
struct Point { std::array<uint32_t, 2> of{}; float share = 0; };   // On an edge of the body's own mesh.
struct Triangle { std::array<uint32_t, 3> v; };

// Cloth wants triangles of one size: the body's own are tiny here and there, and cuts leave slivers. Short edges go.
template <class At> void even(std::vector<Point>& points, std::vector<Triangle>& triangles, At&& at) {
    const auto name = [](uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32U) | std::max(a, b); };
    for (int round = 0; round < 14; ++round) {
        const float least = 0.0036F + 0.0032F * std::min(1.0F, float(round) / 8);
        std::unordered_map<uint64_t, int> sides;
        std::vector<std::vector<uint32_t>> next(points.size()), faces(points.size());
        for (uint32_t t = 0; t < triangles.size(); ++t) { for (size_t k = 0; k < 3; ++k) { ++sides[name(triangles[t].v[k], triangles[t].v[(k + 1) % 3])]; faces[triangles[t].v[k]].push_back(t); } }
        std::vector<uint8_t> rim(points.size(), 0);
        struct Edge { float length; uint32_t a, b; int many; };
        std::vector<Edge> edges;
        for (const auto& [key, many] : sides) {
            const auto a = uint32_t(key >> 32U), b = uint32_t(key & 0xFFFFFFFFU);
            next[a].push_back(b);
            next[b].push_back(a);
            if (many == 1) { rim[a] = rim[b] = 1; }
            const float l = glm::distance(at(a), at(b));
            if (l < least) { edges.push_back({l, a, b, many}); }
        }
        std::ranges::sort(edges, [](const Edge& x, const Edge& y) { return x.length < y.length || (x.length == y.length && name2(x.a, x.b) < name2(y.a, y.b)); });
        std::vector<uint8_t> busy(points.size(), 0);
        std::vector<uint32_t> into(points.size());
        std::iota(into.begin(), into.end(), 0U);
        size_t gone = 0;
        for (auto e : edges) {
            if (busy[e.a] || busy[e.b] || (rim[e.a] && rim[e.b] && e.many != 1)) { continue; }
            if (rim[e.b] && !rim[e.a]) { std::swap(e.a, e.b); }                          // `a` stays: the one on the rim.
            size_t shared = 0;
            for (const auto x : next[e.a]) { shared += size_t(std::ranges::find(next[e.b], x) != next[e.b].end()); }
            if (shared != size_t(e.many)) { continue; }
            bool folds = false;
            for (const auto t : faces[e.b]) {
                const auto& v = triangles[t].v;
                if (v[0] == e.a || v[1] == e.a || v[2] == e.a) { continue; }
                std::array<vec3, 3> p{at(v[0]), at(v[1]), at(v[2])};
                const vec3 was = glm::cross(p[1] - p[0], p[2] - p[0]);
                for (size_t k = 0; k < 3; ++k) { if (v[k] == e.b) { p[k] = at(e.a); } }
                const vec3 is = glm::cross(p[1] - p[0], p[2] - p[0]);
                folds = folds || glm::dot(was, is) < 0.3F * glm::length(was) * glm::length(is);
            }
            if (folds) { continue; }
            into[e.b] = e.a;
            ++gone;
            busy[e.a] = busy[e.b] = 1;
            for (const auto x : next[e.a]) { busy[x] = 1; }
            for (const auto x : next[e.b]) { busy[x] = 1; }
        }
        if (gone == 0 && round > 8) { break; }
        std::vector<Triangle> kept;
        for (auto t : triangles) { for (auto& v : t.v) { v = into[v]; } if (t.v[0] != t.v[1] && t.v[1] != t.v[2] && t.v[2] != t.v[0]) { kept.push_back(t); } }
        triangles = std::move(kept);
    }
    // Spurs on an edge, held by one side only or by a single corner, would stand up like torn threads.
    for (int round = 0; round < 4; ++round) {
        std::unordered_map<uint64_t, int> sides;
        for (const auto& t : triangles) { for (size_t k = 0; k < 3; ++k) { ++sides[name(t.v[k], t.v[(k + 1) % 3])]; } }
        std::vector<uint8_t> open(points.size(), 0);
        for (const auto& [key, many] : sides) { if (many == 1) { for (const auto v : {uint32_t(key >> 32U), uint32_t(key & 0xFFFFFFFFU)}) { open[v] = uint8_t(std::min(open[v] + 1, 9)); } } }
        const size_t was = triangles.size();
        std::erase_if(triangles, [&](const Triangle& t) {
            int bare = 0, pinched = 0;
            for (size_t k = 0; k < 3; ++k) { bare += sides.at(name(t.v[k], t.v[(k + 1) % 3])) == 1; pinched += open[t.v[k]] > 2; }
            return bare >= 2 || (bare == 1 && pinched > 0);
        });
        if (triangles.size() == was) { break; }
    }
    std::vector<uint32_t> order(points.size(), UINT32_MAX);
    std::vector<Point> used;
    for (auto& t : triangles) { for (auto& v : t.v) { if (order[v] == UINT32_MAX) { order[v] = uint32_t(used.size()); used.push_back(points[v]); } v = order[v]; } }
    points = std::move(used);
}

// How far inside a garment a place of the plain body is, along the cloth: below zero outside.
struct Inside { float neck = 9, sleeve = 9, hem = 9, waist = 9; float all() const { return std::min({neck, sleeve, hem, waist}); } };
struct Cutter {
    const Garment& g;
    vec3 shoulder, arm, foot;
    float seat, crotch = 0.84F, side = 0.175F;
    bool top, bottoms;
    Cutter(const Atlas& atlas, const Garment& garment) : g(garment) {
        const auto spot = [&](const char* name) { return atlas.plain().joint[size_t(atlas.joint(name))]; };
        shoulder = spot("larm"); arm = glm::normalize(spot("lfore") - shoulder); foot = spot("lfoot");
        seat = shoulder.z - 0.010F;
        top = g.kind == Garment::Kind::top; bottoms = g.kind == Garment::Kind::bottoms;
        if (g.brief > 0) {                                                       // Where the legs part, and how wide the hips are.
            const auto& plain = atlas.plain();
            crotch = 1; side = 0;
            for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
                if (atlas.quadPart[q] != Atlas::skin) { continue; }
                const vec3 p = plain.fine[atlas.fineQuads[4 * q]];
                if (std::abs(p.x) < 0.006F && p.y > 0.70F && p.y < 1.0F) { crotch = std::min(crotch, p.y); }
                if (p.y > 0.88F && p.y < 0.92F && std::abs(p.x) < 0.24F) { side = std::max(side, std::abs(p.x)); }
            }
        }
    }
    // How far above the line round the leg, from between the legs over the crease of the hip to the side; behind it runs lower, over the seat.
    float legLine(vec3 p) const {
        constexpr float gusset = 0.030F;
        const float x = std::abs(p.x), behind = ease(seat + 0.010F, seat - 0.050F, p.z), s = std::clamp((x - gusset) / (side - gusset), 0.0F, 1.0F), bow = glm::mix(0.85F, 0.85F + 2.4F * g.seat, behind);
        const float rise = g.brief - crotch, line = crotch + rise * std::pow(s, bow) - 0.012F * behind * g.seat * std::sin(s * 3.14F), slope = s <= 0 || s >= 1 ? 0.0F : rise * bow * std::pow(std::max(s, 0.03F), bow - 1) / (side - gusset);
        const float over = (p.y - line) / std::hypot(1.0F, slope);
        return p.y > crotch - 0.03F ? std::max(over, gusset - x) : over;
    }
    Inside operator()(vec3 p, float armed, float legged) const {
        Inside in;
        const float x = std::abs(p.x);
        (void)legged;
        if (top) {
            const float fore = ease(seat - 0.030F, seat + 0.030F, p.z), deep = glm::mix(g.neckBack, g.neckFront, fore), high = g.sleeve >= 0 ? 1.548F : 1.502F, w = x / g.neckHalf, bow = glm::mix(3.2F, g.scoop, fore);
            const float over = (p.y - deep) / (high - deep) - std::pow(w, bow), steep = std::hypot(1 / (high - deep), bow * std::pow(std::max(w, 0.02F), bow - 1) / g.neckHalf);
            in.neck = -over / steep;
            if (in.neck > 0 && in.neck < 0.05F) {                                // A binding is as wide in the middle as at its sides: measured once more from the edge it points at.
                const float gx = -bow * std::pow(std::max(w, 0.02F), bow - 1) / g.neckHalf / steep, gy = 1 / (high - deep) / steep, y2 = p.y + gy * in.neck, w2 = std::max(x + gx * in.neck, 0.0F) / g.neckHalf;
                in.neck -= ((y2 - deep) / (high - deep) - std::pow(w2, bow)) / std::hypot(1 / (high - deep), bow * std::pow(std::max(w2, 0.02F), bow - 1) / g.neckHalf);
            }
            if (p.y > 1.575F) { in.neck = std::min(in.neck, -0.03F); }     // Above the slope of the shoulders, or it would cut across them.
            if (g.sleeve >= 0) { if (armed > 0.35F) { in.sleeve = g.sleeve - glm::dot(vec3(x, p.y, p.z) - shoulder, arm); } }
            else {
                const float t = std::max((1.470F - p.y) / (1.470F - g.armhole), 0.0F), curve = glm::mix(3.6F, 2.8F, ease(seat - 0.03F, seat + 0.03F, p.z)), reach = 0.185F - g.strap;
                const float past = (x - g.strap) / reach - std::pow(std::min(t, 1.6F), curve), slope = std::hypot(1 / reach, curve * std::pow(std::clamp(t, 0.02F, 1.6F), curve - 1) / (1.470F - g.armhole));
                in.sleeve = -past / slope;
                if (g.racer > 0) {
                    const float behind = ease(seat + 0.012F, seat - 0.018F, p.z) * g.racer, low = g.armhole;
                    const auto wide = [&](float y) { return marks::along(y, {{low, 0.190F}, {low + 0.035F, 0.115F}, {low + 0.085F, 0.052F}, {low + 0.130F, 0.050F}, {1.440F, 0.090F}, {1.500F, g.strap}}); };
                    const float half = wide(p.y), tilt = (wide(p.y + 0.002F) - wide(p.y - 0.002F)) / 0.004F;
                    in.sleeve = glm::mix(in.sleeve, (half - x) / std::hypot(1.0F, tilt), behind);
                }
                if (armed > 0.5F && p.y < 1.40F) { in.sleeve = std::min(in.sleeve, -0.02F); }
            }
            in.hem = g.whole ? (p.y < 1.02F ? legLine(p) : 0.12F) : p.y - g.hem - 0.030F * ease(0.99F, 0.90F, g.hem) * std::exp(-std::pow(x / 0.045F, 2.0F));     // Between the legs the skin turns under: cut level there, a hem would hang in a point.
        } else if (bottoms) {
            if (armed > 0.2F) { in.waist = -0.05F; }
            in.waist = std::min(in.waist, g.waist + 0.020F * ease(0.05F, -0.08F, p.z) - g.dip * ease(0.02F, 0.10F, p.z) * ease(0.15F, 0.0F, x) - p.y);
            in.hem = g.brief > 0 ? legLine(p) : p.y - g.leg - g.slant * ease(0.02F, 0.175F, x);
        } else {
            if (p.y > 0.75F) { in.hem = -0.05F; }
            in.hem = std::min(in.hem, foot.y + g.leg - p.y);
        }
        return in;
    }
};

} // namespace

struct Tailor::Data {
    const Atlas& atlas;
    const Body& body;
    const Rig& rig;
    std::vector<uint8_t> hidden;
    std::vector<float> armed, legged;       // How much each fine vertex belongs to an arm or a leg.
    std::vector<uint8_t> flesh;             // Fine vertices of the skin.
    std::vector<vec3> plain;                // Where each lies on the plain body, told evenly: no muscle of this one's own bends a hem.
    std::vector<uint8_t> kind;              // Of each joint: 1 an arm's, 2 a leg's.
    std::vector<uint8_t> limb;              // Of what cloth lies on: 0 the trunk, then each arm and leg.
    size_t skins = 0;
    // What cloth lies on: the skin, and the clothes already on it.
    std::vector<vec3> at, normal, centre;
    std::vector<std::array<uint8_t, 4>> joint;
    std::vector<std::array<float, 4>> weight;

    std::optional<std::array<glm::quat, driverCount>> stance;
    struct Bones { std::vector<glm::mat4> at; std::vector<glm::quat> turn; };
    Bones palette(float part) const {
        std::array<glm::quat, driverCount> drivers{};
        drivers.fill(glm::quat(1, 0, 0, 0));
        if (stance) { for (size_t j = 0; j < driverCount; ++j) { drivers[j] = glm::slerp(drivers[j], (*stance)[j], part); } }
        for (int s = 0; s < 2 && !stance; ++s) {
            const float way = s == 0 ? 1.0F : -1.0F;
            drivers[size_t(s == 0 ? Driver::larm : Driver::rarm)] = glm::angleAxis(-0.55F * way * part, vec3(0, 0, 1)) * glm::angleAxis(0.12F * part, vec3(1, 0, 0));
            drivers[size_t(s == 0 ? Driver::lthigh : Driver::rthigh)] = glm::angleAxis(-0.03F * way * part, vec3(0, 0, 1));
        }
        const auto& nodes = rig.skeleton->nodes;
        std::vector<glm::quat> turns(nodes.size());
        rig.pose(drivers, Touch{}, turns);
        std::vector<glm::mat4> world(nodes.size());
        Bones out{std::vector<glm::mat4>(nodes.size()), std::vector<glm::quat>(nodes.size())};
        for (size_t j = 0; j < nodes.size(); ++j) {
            const glm::mat4 own = glm::translate(glm::mat4(1.0F), nodes[j].translation) * glm::mat4_cast(turns[j]);
            world[j] = nodes[j].parent < 0 ? own : world[size_t(nodes[j].parent)] * own;
            out.at[j] = world[j] * rig.skeleton->inverseBind[j];
            out.turn[j] = turnOf(out.at[j]);
        }
        return out;
    }
    // As shaders/mesh/skin.comp does it.
    struct Frame { glm::quat turn; vec3 centre, placed; };
    static Frame frame(const Bones& bones, const std::array<uint8_t, 4>& j, const std::array<float, 4>& w, vec3 centre) {
        glm::mat4 m(0.0F);
        const glm::quat first = bones.turn[j[0]];
        glm::quat q = first * w[0];
        m = bones.at[j[0]] * w[0];
        for (size_t k = 1; k < 4; ++k) { if (w[k] <= 0) { continue; } const glm::quat& n = bones.turn[j[k]]; q = q + n * (glm::dot(first, n) < 0 ? -w[k] : w[k]); m += bones.at[j[k]] * w[k]; }
        return {glm::normalize(q), centre, vec3(m * glm::vec4(centre, 1))};
    }
};

Tailor::Tailor(const Atlas& atlas, const Body& body, const Rig& rig, const std::array<glm::quat, driverCount>* stance) : data_(std::make_unique<Data>(Data{atlas, body, rig, {}, {}, {}, {}, {}, {}, {}, 0, {}, {}, {}, {}, {}, {}})) {
    auto& d = *data_;
    if (stance) { d.stance = *stance; }
    const size_t n = body.fine.size();
    d.hidden.assign(n, 0);
    d.armed.assign(n, 0.0F);
    d.legged.assign(n, 0.0F);
    d.flesh.assign(n, 0);
    const auto names = atlas.joints();
    std::vector<uint8_t> kind(names.size(), 0);
    for (size_t j = 0; j < names.size(); ++j) {
        const auto s = names[j].substr(1);
        kind[j] = names[j] == "root" ? 0 : s.starts_with("arm") || s.starts_with("fore") || s.starts_with("hand") || (s.size() > 1 && s[0] == 'f' && s[1] >= '1' && s[1] <= '5') ? 1 : s.starts_with("thigh") || s.starts_with("calf") || s.starts_with("foot") || s.starts_with("ball") ? 2 : 0;
    }
    d.kind = kind;
    for (size_t v = 0; v < n; ++v) { for (size_t k = 0; k < 4; ++k) { const auto t = kind[atlas.skinJoint[4 * v + k]]; if (t == 1) { d.armed[v] += atlas.skinWeight[4 * v + k]; } if (t == 2) { d.legged[v] += atlas.skinWeight[4 * v + k]; } } }
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin) { for (size_t k = 0; k < 4; ++k) { d.flesh[atlas.fineQuads[4 * q + k]] = 1; } } }
    for (size_t v = 0; v < n; ++v) {
        if (!d.flesh[v]) { continue; }
        d.at.push_back(body.fine[v]);
        d.normal.push_back(body.normal[v]);
        d.centre.push_back(body.centre[v]);
        d.joint.push_back({atlas.skinJoint[4 * v], atlas.skinJoint[4 * v + 1], atlas.skinJoint[4 * v + 2], atlas.skinJoint[4 * v + 3]});
        d.weight.push_back({atlas.skinWeight[4 * v], atlas.skinWeight[4 * v + 1], atlas.skinWeight[4 * v + 2], atlas.skinWeight[4 * v + 3]});
    }
    d.skins = d.at.size();
    {                                                                            // Cloth bridges the small shapes of a chest.
        std::vector<uint32_t> place(n, UINT32_MAX);
        for (size_t v = 0, i = 0; v < n; ++v) { if (d.flesh[v]) { place[v] = uint32_t(i++); } }
        std::vector<std::array<uint32_t, 2>> ties;
        const auto here = [&](uint32_t v) { const vec3 p = atlas.plain().fine[v]; return p.z > 0.02F && p.y > 1.22F && p.y < 1.37F && std::abs(p.x) < 0.17F && d.armed[v] < 0.2F; };
        for (size_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin) { for (size_t k = 0; k < 4; ++k) { const uint32_t a = atlas.fineQuads[4 * q + k], b = atlas.fineQuads[4 * q + (k + 1) % 4]; if (here(a) && here(b)) { ties.push_back({place[a], place[b]}); } } } }
        std::vector<vec3> sum(d.at.size());
        std::vector<float> many(d.at.size(), 0.0F);
        for (const auto& [a, b] : ties) { many[a] += 1; many[b] += 1; }
        const std::vector<vec3> bare = d.at;
        for (int pass = 0; pass < (body.female > 0.5F ? 300 : 40); ++pass) {
            std::ranges::fill(sum, vec3(0));
            for (const auto& [a, b] : ties) { sum[a] += d.at[b]; sum[b] += d.at[a]; }
            for (size_t i = 0; i < d.at.size(); ++i) { if (many[i] > 3) { const vec3 move = (sum[i] / many[i] - d.at[i]) * (pass % 2 == 0 ? 0.6F : -0.52F); d.at[i] += move; } }   // There and back, so that it does not shrink.
        }
        if (body.female > 0.5F) {                                                // It faces where it now lies.
            std::vector<vec3> facing(d.at.size(), vec3(0));
            for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
                if (atlas.quadPart[q] != Atlas::skin) { continue; }
                const uint32_t* c = &atlas.fineQuads[4 * q];
                if (!here(c[0]) && !here(c[1]) && !here(c[2]) && !here(c[3])) { continue; }
                const vec3 flat = glm::cross(d.at[place[c[2]]] - d.at[place[c[0]]], d.at[place[c[3]]] - d.at[place[c[1]]]);
                for (size_t k = 0; k < 4; ++k) { facing[place[c[k]]] += flat; }
            }
            for (size_t i = 0; i < d.at.size(); ++i) { if (many[i] > 3 && glm::length(facing[i]) > 1e-12F) { const vec3 to = glm::normalize(facing[i]); d.normal[i] = glm::dot(to, d.normal[i]) < 0 ? -to : to; } }
            // It spans the hollows and never cuts through what stands out: raised, softly, to clear the skin everywhere.
            std::vector<float> under(d.at.size(), 0.0F);
            for (size_t i = 0; i < d.at.size(); ++i) { if (many[i] > 0) { under[i] = std::max(0.0F, glm::dot(bare[i] - d.at[i], d.normal[i])); } }
            const auto least3 = under;
            for (int pass = 0; pass < 5; ++pass) { const auto was = under; for (const auto& [a, b] : ties) { under[a] = std::max(under[a], was[b] * 0.93F); under[b] = std::max(under[b], was[a] * 0.93F); } }
            for (int pass = 0; pass < 12; ++pass) { std::vector<float> sum3(under.size(), 0.0F); for (const auto& [a, b] : ties) { sum3[a] += under[b]; sum3[b] += under[a]; } for (size_t i = 0; i < under.size(); ++i) { if (many[i] > 3) { under[i] = std::max(least3[i], glm::mix(under[i], sum3[i] / many[i], 0.6F)); } else { under[i] = least3[i]; } } }
            for (size_t i = 0; i < d.at.size(); ++i) { d.at[i] += d.normal[i] * under[i]; }
        }
    }
    std::vector<std::array<uint32_t, 2>> pairs;
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin) { for (size_t k = 0; k < 4; ++k) { pairs.push_back({atlas.fineQuads[4 * q + k], atlas.fineQuads[4 * q + (k + 1) % 4]}); } } }
    std::vector<vec3> shift(n), sum(n);
    std::vector<float> many(n, 0.0F);
    for (size_t v = 0; v < n; ++v) { shift[v] = body.fine[v] / body.scale - atlas.plain().fine[v]; }
    for (const auto& [a, b] : pairs) { many[a] += 1; many[b] += 1; }
    for (int pass = 0; pass < 120; ++pass) {
        std::ranges::fill(sum, vec3(0));
        for (const auto& [a, b] : pairs) { sum[a] += shift[b]; sum[b] += shift[a]; }
        for (size_t v = 0; v < n; ++v) { if (many[v] > 0) { shift[v] = glm::mix(shift[v], sum[v] / many[v], 0.7F); } }
    }
    d.plain.resize(n);
    for (size_t v = 0; v < n; ++v) { d.plain[v] = body.fine[v] / body.scale - shift[v]; }
    for (size_t v = 0; v < n; ++v) { if (d.flesh[v]) { d.limb.push_back(uint8_t((d.armed[v] > 0.5F ? 1 : d.legged[v] > 0.5F ? 3 : 0) + (std::max(d.armed[v], d.legged[v]) > 0.5F && body.fine[v].x < 0 ? 1 : 0))); } }
}
Tailor::~Tailor() = default;
std::vector<uint8_t>& Tailor::hidden() { return data_->hidden; }

void Tailor::lay(const assets::Mesh& mesh, size_t first, bool cloth) {
    auto& d = *data_;
    for (size_t i = first; i < mesh.vertices.size(); ++i) {
        const auto& v = mesh.vertices[i];
        if (cloth && v.color.x < 0.995F) { continue; }                           // Linings and hems hold nothing.
        float arm = 0, leg = 0;
        for (int k = 0; k < 4; ++k) { const auto t = d.kind[v.joints[k]]; if (t == 1) { arm += v.weights[k]; } if (t == 2) { leg += v.weights[k]; } }
        d.at.push_back(v.position);
        d.normal.push_back(v.normal);
        d.centre.push_back(i < mesh.centres.size() ? mesh.centres[i] : v.position);
        d.joint.push_back({uint8_t(v.joints[0]), uint8_t(v.joints[1]), uint8_t(v.joints[2]), uint8_t(v.joints[3])});
        d.weight.push_back({v.weights[0], v.weights[1], v.weights[2], v.weights[3]});
        d.limb.push_back(uint8_t((arm > 0.5F ? 1 : leg > 0.5F ? 3 : 0) + (std::max(arm, leg) > 0.5F && v.position.x < 0 ? 1 : 0)));
    }
}

void Tailor::wear(const assets::Mesh& mesh, const std::vector<uint8_t>& hidden) {
    auto& d = *data_;
    size_t v = 0;
    for (size_t i = 0; i < d.skins; ++i, ++v) { while (!d.flesh[v]) { ++v; } if (hidden[v] & 2) { d.at[i] = d.centre[i] = vec3(0, -50, 0); } }
    for (size_t k = 0; k < hidden.size(); ++k) { d.hidden[k] |= hidden[k]; }
    lay(mesh, 0, true);
}

void Tailor::add(const Garment& g, assets::Mesh& mesh, uint32_t textureSize) {
    Cloth cloth;
    if (sew(g, mesh, cloth)) { mesh.materials.back() = paintCloth(data_->atlas, g, cloth, textureSize); }
}

bool Tailor::sew(const Garment& g, assets::Mesh& mesh, Cloth& cloth, const std::function<void(float)>& progress) {
    auto& d = *data_;
    const auto& atlas = d.atlas;
    const auto& body = d.body;
    const auto& plain = atlas.plain();
    const size_t bodyCount = body.fine.size();
    const bool top = g.kind == Garment::Kind::top, bottoms = g.kind == Garment::Kind::bottoms;

    // ---- Cutting: how far inside the garment each place of the skin is, along the cloth, below zero outside. ----
    const Cutter inside(atlas, g);
    const vec3 shoulder = inside.shoulder, arm = inside.arm;
    std::vector<float> depth(bodyCount, -1.0F);
    std::vector<uint8_t> near(bodyCount, 0);
    for (size_t v = 0; v < bodyCount; ++v) {
        if (!d.flesh[v]) { continue; }
        depth[v] = std::clamp(inside(d.plain[v], d.armed[v], d.legged[v]).all(), -0.05F, 1.0F);
        if (std::abs(depth[v]) < 0.0022F) { depth[v] = 0; }                      // No slivers.
    }

    std::vector<Point> points;
    std::vector<Triangle> triangles;
    std::unordered_map<uint64_t, uint32_t> known;
    const auto point = [&](uint32_t a, uint32_t b, float t) {
        if (t <= 0 || a == b) { b = a; t = 0; }
        if (a > b) { std::swap(a, b); t = 1 - t; }
        const uint64_t key = (uint64_t(a) << 32U) | b;
        const auto [f, fresh] = known.try_emplace(key, uint32_t(points.size()));
        if (fresh) { points.push_back({{a, b}, t}); }
        return f->second;
    };
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
        if (atlas.quadPart[q] != Atlas::skin) { continue; }
        const uint32_t* c = &atlas.fineQuads[4 * q];
        std::vector<uint32_t> ring;
        for (int k = 0; k < 4; ++k) {
            const uint32_t a = c[k], b = c[(k + 1) % 4];
            if (depth[a] >= 0) { ring.push_back(point(a, a, 0)); }
            if ((depth[a] > 0 && depth[b] < 0) || (depth[a] < 0 && depth[b] > 0)) { ring.push_back(point(a, b, depth[a] / (depth[a] - depth[b]))); }
        }
        bool full = false;
        for (int k = 0; k < 4; ++k) { full = full || depth[c[k]] > 0; }
        if (!full || ring.size() < 3) { continue; }
        if (ring.size() == 4 && glm::distance(body.fine[c[0]], body.fine[c[2]]) > glm::distance(body.fine[c[1]], body.fine[c[3]])) { std::ranges::rotate(ring, ring.begin() + 1); }
        for (size_t k = 2; k < ring.size(); ++k) { triangles.push_back({{ring[0], ring[k - 1], ring[k]}}); }
    }
    if (triangles.empty()) { return false; }
    const auto mixed = [&](const Point& p, const auto& of) { return of[p.of[0]] + (of[p.of[1]] - of[p.of[0]]) * p.share; };
    even(points, triangles, [&](uint32_t i) { return mixed(points[i], body.fine); });
    size_t n = points.size();

    // ---- Measuring. ----
    Tube torso, sleeves[2], legs[2];
    std::vector<uint32_t> trunk, arms[2], lower[2];
    const auto own = [&](const char* name) { return body.joint[size_t(atlas.joint(name))]; };
    for (uint32_t v = 0; v < bodyCount; ++v) {
        if (!d.flesh[v]) { continue; }
        const size_t side = body.fine[v].x >= 0 ? 0 : 1;
        if (d.armed[v] < 0.5F && plain.fine[v].y > 0.80F && plain.fine[v].y < 1.50F) { trunk.push_back(v); }
        if (d.armed[v] > 0.5F) { arms[side].push_back(v); }
        if (d.armed[v] < 0.2F && plain.fine[v].y < 1.12F) { lower[side].push_back(v); }
    }
    torso.measure(body.fine, trunk);
    for (size_t s = 0; s < 2; ++s) {
        const vec3 a = own(s == 0 ? "larm" : "rarm"), b = own(s == 0 ? "lfore" : "rfore");
        sleeves[s].from = a;
        sleeves[s].axis = glm::normalize(b - a);
        sleeves[s].side = glm::normalize(glm::cross(vec3(0, 0, 1), sleeves[s].axis)) * (s == 0 ? -1.0F : 1.0F);
        sleeves[s].ahead = glm::normalize(glm::cross(sleeves[s].side, sleeves[s].axis)) * 1.0F;
        // The seam lies underneath: "ahead" is up and out.
        const vec3 out = glm::normalize(vec3(s == 0 ? 0.7F : -0.7F, 0.7F, 0)), flat = glm::normalize(out - sleeves[s].axis * glm::dot(out, sleeves[s].axis));
        sleeves[s].ahead = flat;
        sleeves[s].side = glm::normalize(glm::cross(sleeves[s].axis, flat));
        sleeves[s].measure(body.fine, arms[s]);
        legs[s].measure(body.fine, lower[s]);
    }
    float chest = 0, belly = 0, thigh = 0, hips = 0, upperArm = 0;
    for (const auto v : trunk) { const float y = plain.fine[v].y, girth = torso.girth(body.fine[v]); if (y > 1.20F && y < 1.36F) { chest = std::max(chest, girth); } if (y > 1.00F && y < 1.14F) { belly = std::max(belly, girth); } if (y > 0.84F && y < 0.98F) { hips = std::max(hips, girth); } }
    // The size they would buy: loose clothes go by the widest place, so a top that has to close over a belly hangs wider at the chest as well.
    if (top && !g.whole && g.ease > 0.04F) { chest = std::max(chest, glm::mix(chest, belly, 0.7F)); }
    for (const auto v : lower[0]) { const float y = plain.fine[v].y; if (y > 0.74F && y < 0.80F) { thigh = std::max(thigh, legs[0].girth(body.fine[v])); } }
    for (const auto v : arms[0]) { const float t = glm::dot(plain.fine[v] - shoulder, arm); if (t > 0.08F && t < 0.2F) { upperArm = std::max(upperArm, sleeves[0].girth(body.fine[v])); } }

    // ---- The pattern: the body smoothed over, with room let in. Only its lengths matter. ----
    std::vector<std::vector<uint32_t>> next(n);
    std::unordered_map<uint64_t, std::array<uint32_t, 2>> edges;
    const auto name = [](uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32U) | std::max(a, b); };
    for (const auto& t : triangles) {
        for (size_t k = 0; k < 3; ++k) {
            const uint32_t a = t.v[k], b = t.v[(k + 1) % 3], c = t.v[(k + 2) % 3];
            const auto [f, fresh] = edges.try_emplace(name(a, b), std::array<uint32_t, 2>{c, UINT32_MAX});
            if (fresh) { next[a].push_back(b); next[b].push_back(a); } else { f->second[1] = c; }
        }
    }
    std::vector<uint8_t> rim(n, 0);
    for (const auto& [key, side] : edges) { if (side[1] == UINT32_MAX) { rim[size_t(key >> 32U)] = rim[size_t(key & 0xFFFFFFFFU)] = 1; } }
    std::vector<vec3> skinAt(n), skinNormal(n), where(n), centre(n), pattern(n);
    std::vector<float> armed(n), legged(n), room(n), held(n, 0.0F);
    std::vector<Inside> in(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& p = points[i];
        skinAt[i] = mixed(p, body.fine);
        skinNormal[i] = glm::normalize(mixed(p, body.normal));
        where[i] = mixed(p, d.plain);
        centre[i] = mixed(p, body.centre);
        armed[i] = mixed(p, d.armed);
        legged[i] = mixed(p, d.legged);
        if (rim[i]) {                                                            // Exactly on the line it is cut along.
            const vec3 up = glm::normalize(mixed(p, plain.normal));
            for (int pass = 0; pass < 4; ++pass) {
                const auto f = [&](vec3 q) { return inside(q, armed[i], legged[i]).all(); };
                const float here = f(where[i]);
                vec3 slope(0);
                for (int k = 0; k < 3; ++k) { vec3 o(0); o[k] = 0.0008F; slope[k] = (f(where[i] + o) - f(where[i] - o)) / 0.0016F; }
                slope -= up * glm::dot(slope, up);
                const float steep = glm::dot(slope, slope);
                if (steep < 0.05F || std::abs(here) > 0.012F) { break; }
                vec3 move = -slope * (here / steep);
                if (const float l = glm::length(move); l > 0.004F) { move *= 0.004F / l; }
                where[i] += move;
                skinAt[i] += move * body.scale;
            }
        }
        in[i] = inside(where[i], armed[i], legged[i]);
    }
    const auto smooth = [&](auto& values, int passes, float share, bool rims) {
        auto was = values;
        for (int pass = 0; pass < passes; ++pass) {
            for (size_t i = 0; i < n; ++i) {
                if (next[i].empty() || (rim[i] && !rims)) { continue; }
                auto sum = was[next[i][0]];
                float all = 1;
                for (size_t k = 1; k < next[i].size(); ++k) { if (rim[i] && !rim[next[i][k]]) { continue; } sum += was[next[i][k]]; all += 1; }
                values[i] = was[i] + (sum * (1.0F / all) - was[i]) * share;
            }
            was = values;
        }
    };
    pattern = skinAt;
    auto outward = skinNormal;
    smooth(outward, 12, 0.6F, true);
    smooth(pattern, 14 + int(900 * std::max(0.0F, g.ease)), 0.5F, false);
    for (size_t i = 0; i < n; ++i) {
        const size_t s = skinAt[i].x >= 0 ? 0 : 1;
        outward[i] = glm::normalize(outward[i] + vec3(0, 1e-5F, 0));
        float a = ease(0.35F, 0.65F, armed[i]);
        if (top) {
            vec3 round2 = skinAt[i]; if (!g.whole && g.hem < 0.885F) { round2.y = std::max(round2.y, 0.925F * body.scale / plain.scale); }      // Below the hips a shirt hangs; it does not go round the legs.
            const float bodyGirth = torso.girth(round2), fall = ease(1.30F, 1.20F, where[i].y);
            const float want = std::max(bodyGirth + g.ease, glm::mix(bodyGirth, std::max(chest, bodyGirth), g.hang * fall) + g.ease) + g.flare * ease(1.15F, g.hem, where[i].y);
            const float trunkRoom = (want - bodyGirth) * ease(1.47F, 1.36F, where[i].y), armGirth = sleeves[s].girth(skinAt[i]);
            const float armRoom = std::max({g.limbEase, -0.10F * armGirth, glm::mix(0.0F, upperArm - armGirth, g.hang) + g.limbEase});
            // A long sleeve narrows down the forearm and is gathered at the wrist.
            const float cuffed = g.sleeve > 0.42F && g.limbEase > 0 ? glm::mix(0.30F, 1.0F, ease(0.004F, 0.24F, in[i].sleeve)) : 1.0F;
            // The head of a sleeve is cut to the shoulder: the room begins below it, or the cloth stands up there like a ball.
            const float cap = g.sleeve > 0 && armRoom > 0 ? glm::mix(0.25F, 1.0F, ease(0.02F, 0.15F, g.sleeve - in[i].sleeve)) : 1.0F;
            room[i] = glm::mix(trunkRoom, armRoom * cuffed * cap, a);
        } else if (bottoms) {
            const float girth = legs[s].girth(skinAt[i]), leg = ease(0.88F, 0.78F, where[i].y);
            const float legRoom = std::max({g.limbEase, -0.10F * girth, glm::mix(0.0F, thigh - girth, g.hang) + g.limbEase}) + g.flare * ease(0.8F, std::min(g.leg, 0.79F), where[i].y);
            float seatRoom = std::max(g.ease, glm::mix(0.0F, hips - torso.girth(skinAt[i]), g.hang * 0.8F) + g.ease);
            const float below = in[i].waist; held[i] = ease(0.045F, 0.028F, below); seatRoom *= ease(0.02F, 0.10F, below);
            room[i] = glm::mix(seatRoom, legRoom, leg);
        } else { room[i] = g.limbEase; held[i] = 1; }
        room[i] /= glm::two_pi<float>();
    }
    // The elastic of a tight edge stays where it was put.
    if (g.ease < 0) {
        for (size_t i = 0; i < n; ++i) {
            if (top) { held[i] = std::max(held[i], 0.55F * ease(0.016F, 0.004F, std::min(in[i].neck, in[i].sleeve))); }
            if (top && g.ease < 0) { held[i] = std::max(held[i], 0.80F * ease(1.42F, 1.45F, where[i].y)); }     // Straps lie on the shoulder.
            if (g.brief > 0) { held[i] = std::max(held[i], 0.75F * ease(0.016F, 0.004F, in[i].hem)); }
            else if (top || bottoms) { held[i] = std::max(held[i], 0.55F * ease(0.020F, 0.005F, in[i].hem)); }
        }
    }
    // A collar sits at the neck, and straps stay on the shoulders, however loose the rest is.
    if (top) { for (size_t i = 0; i < n; ++i) { const float edge = g.sleeve >= 0 ? in[i].neck : std::min(in[i].neck, in[i].sleeve); held[i] = std::max(held[i], 0.45F * ease(0.016F, 0.004F, edge) * ease(1.455F, 1.485F, where[i].y)); } }
    smooth(room, 6, 0.5F, true);
    // Only outward: were it to slide along itself, the cloth would come out crooked.
    // Smoothing drew the middle of every tube in and left its ends where they were: hems and cuffs came out as bells.
    std::vector<float> drawn(n);
    for (size_t i = 0; i < n; ++i) { drawn[i] = glm::dot(pattern[i] - skinAt[i], outward[i]); }
    for (int pass = 0; pass < 6; ++pass) {
        const auto was = drawn;
        for (size_t i = 0; i < n; ++i) {
            const float close = rim[i] ? 1.0F : 0.6F * ease(0.040F, 0.010F, std::min({in[i].hem, top ? std::max(in[i].sleeve, 0.0F) : 1.0F, 1.0F}));
            if (close <= 0 || next[i].empty()) { continue; }
            float sum = 0, all = 0;
            for (const auto k : next[i]) { const float w = rim[k] ? 0.05F : 1.0F; sum += was[k] * w; all += w; }
            drawn[i] = glm::mix(was[i], sum / all, close);
        }
    }
    for (size_t i = 0; i < n; ++i) { pattern[i] = skinAt[i] + outward[i] * (drawn[i] + room[i] + 0.002F); }

    // ---- Links. ----
    struct Link { uint32_t a, b; float rest, skin, stiff; };
    std::vector<Link> links;
    const auto link = [&](uint32_t a, uint32_t b, float stiff, float rest, float slack) { links.push_back({a, b, rest, glm::distance(skinAt[a], skinAt[b]) * slack, stiff}); };
    for (const auto& [key, side] : edges) {
        const auto a = uint32_t(key >> 32U), b = uint32_t(key & 0xFFFFFFFFU);
        float rest = glm::distance(pattern[a], pattern[b]);
        if (rim[a] && rim[b] && side[1] == UINT32_MAX && ((top && (g.whole || where[a].y > g.hem + 0.05F)) || g.brief > 0)) { rest *= 0.93F; } else if (rim[a] && rim[b] && side[1] == UINT32_MAX && g.ease > 0) { rest *= 0.965F; }      // Turned over and sewn twice, a hem draws in a little.
        // Stretch cloth is cut narrower than the body, not shorter: pulled round it, it lies smooth over every hollow.
        if (g.ease < 0) { const vec3 way = pattern[b] - pattern[a]; const float level = 1 - std::abs(way.y) / std::max(glm::length(way), 1e-6F); rest = std::min(rest, glm::distance(skinAt[a], skinAt[b])) * (1 - 0.12F * ease(0.25F, 0.8F, level) * (top ? ease(1.42F, 1.36F, where[a].y) * ease(0.5F, 0.2F, armed[a]) : 1.0F)); }
        link(a, b, 1.0F, rest, 1.0F);
        if (side[1] != UINT32_MAX) { link(side[0], side[1], 0.45F, glm::distance(pattern[side[0]], pattern[side[1]]), 1.0F); }
    }
    const float bendStiff = g.bend;
    for (uint32_t i = 0; i < n; ++i) {
        if (rim[i] && next[i].size() < 3) { continue; }
        for (const auto a : next[i]) {
            uint32_t best = a;
            float most = -0.80F;
            for (const auto b : next[i]) { const float c = glm::dot(glm::normalize(pattern[a] - pattern[i]), glm::normalize(pattern[b] - pattern[i])); if (c < most) { most = c; best = b; } }
            if (best > a) { link(a, best, bendStiff, (glm::distance(pattern[a], pattern[i]) + glm::distance(pattern[i], pattern[best])) * 0.995F, 1.0F); }
        }
    }
    // The order of the work decides how well it settles: scattered, the errors even out.
    for (size_t i = links.size(); i > 1; --i) { std::swap(links[i - 1], links[marks::mixed(uint32_t(i) + g.seed * 77U) % i]); }

    // ---- What each point of cloth moves with. ----
    const size_t jointCount = atlas.joints().size();
    std::vector<std::array<uint8_t, 4>> joints(n);
    std::vector<std::array<float, 4>> weights(n);
    {
        std::vector<float> all(n * jointCount, 0.0F), was;
        for (size_t i = 0; i < n; ++i) { for (size_t e = 0; e < 2; ++e) { const size_t v = points[i].of[e]; const float w = e == 0 ? 1 - points[i].share : points[i].share; for (size_t k = 0; k < 4; ++k) { all[i * jointCount + atlas.skinJoint[4 * v + k]] += atlas.skinWeight[4 * v + k] * w; } } }
        const int passes = std::clamp(int(3 + 160 * std::max(g.ease, g.limbEase)), 2, 24);
        for (int pass = 0; pass < passes; ++pass) {
            was = all;
            core::JobSystem::shared().parallelFor((n + 511) / 512, [&](size_t run) {
                for (size_t i = run * 512; i < std::min(n, (run + 1) * 512); ++i) {
                    if (next[i].empty()) { continue; }
                    for (size_t j = 0; j < jointCount; ++j) { float sum = 0; for (const auto k : next[i]) { sum += was[k * jointCount + j]; } all[i * jointCount + j] = 0.5F * was[i * jointCount + j] + 0.5F * sum / float(next[i].size()); }
                }
            });
        }
        smooth(centre, passes / 2, 0.5F, true);
        for (size_t i = 0; i < n; ++i) {
            float total = 0;
            for (size_t k = 0; k < 4; ++k) { const auto first = all.begin() + std::ptrdiff_t(i * jointCount), best = std::max_element(first, first + std::ptrdiff_t(jointCount)); joints[i][k] = uint8_t(best - first); weights[i][k] = *best; total += *best; *best = 0; }
            for (auto& w : weights[i]) { w /= total; }
        }
    }

    // ---- Draping: arms sink from the rest pose to the sides while the cloth finds its size and falls. ----
    auto& jobs = core::JobSystem::shared();
    const float gap = g.ease < 0 ? 0.0012F : 0.0022F;
    std::vector<vec3> now(n), before(n);
    for (size_t i = 0; i < n; ++i) { now[i] = before[i] = skinAt[i] + skinNormal[i] * (gap + 0.0006F * noise(where[i] * 60.0F, g.seed)); }
    const size_t under = d.at.size();
    std::vector<vec3> solid(under), solidNormal(under);
    constexpr float cell = 0.022F;
    constexpr size_t buckets = 1U << 15U;
    std::vector<uint32_t> bucketStart(buckets + 1), bucketItem(under), bucketOf(under);
    const auto bucket = [](int x, int y, int z) { return (uint32_t(x) * 73856093U ^ uint32_t(y) * 19349663U ^ uint32_t(z) * 83492791U) & uint32_t(buckets - 1); };
    // Only what can touch it takes part.
    vec3 lowest(9), highest(-9);
    for (size_t i = 0; i < n; ++i) { lowest = glm::min(lowest, skinAt[i]); highest = glm::max(highest, skinAt[i]); }
    std::vector<uint32_t> use;
    for (uint32_t v = 0; v < under; ++v) { const vec3 p = d.at[v]; if (p.y > lowest.y - 0.10F && p.y < highest.y + 0.10F && (top || bottoms || d.limb[v] >= 3)) { use.push_back(v); } }
    const auto place = [&](float part) {
        const auto bones = d.palette(part);
        jobs.parallelFor((use.size() + 1023) / 1024, [&](size_t run) { for (size_t e = run * 1024; e < std::min(use.size(), (run + 1) * 1024); ++e) { const uint32_t v = use[e]; const auto f = Data::frame(bones, d.joint[v], d.weight[v], d.centre[v]); solid[v] = f.placed + f.turn * (d.at[v] - f.centre); solidNormal[v] = f.turn * d.normal[v]; const vec3 c = glm::floor(solid[v] / cell); bucketOf[e] = bucket(int(c.x), int(c.y), int(c.z)); } });
        std::ranges::fill(bucketStart, 0U);
        for (size_t e = 0; e < use.size(); ++e) { ++bucketStart[bucketOf[e] + 1]; }
        std::partial_sum(bucketStart.begin(), bucketStart.end(), bucketStart.begin());
        auto fill = bucketStart;
        for (size_t e = 0; e < use.size(); ++e) { bucketItem[fill[bucketOf[e]]++] = use[e]; }
    };
    // The nearest of each limb and of the trunk: in the pit of an arm, cloth lies on both.
    const auto nearest = [&](vec3 p) {
        const vec3 c = glm::floor(p / cell - 0.5F);
        std::array<uint32_t, 5> best;
        best.fill(UINT32_MAX);
        std::array<float, 5> least;
        least.fill(cell * cell * 2.0F);
        for (int k = 0; k < 8; ++k) {
            const auto b = bucket(int(c.x) + (k & 1), int(c.y) + ((k >> 1) & 1), int(c.z) + (k >> 2));
            for (uint32_t e = bucketStart[b]; e < bucketStart[b + 1]; ++e) { const vec3 o = p - solid[bucketItem[e]]; const float r = glm::dot(o, o); const auto m = d.limb[bucketItem[e]]; if (r < least[m]) { least[m] = r; best[m] = bucketItem[e]; } }
        }
        return best;
    };
    std::vector<std::array<uint32_t, 5>> beside;
    const auto collide = [&](float grip, bool look = true) {
        beside.resize(n);
        jobs.parallelFor((n + 255) / 256, [&](size_t run) {
            for (size_t i = run * 256; i < std::min(n, (run + 1) * 256); ++i) {
                if (look) { beside[i] = nearest(now[i]); if (top && armed[i] > 0.3F && g.sleeve - in[i].sleeve > 0.15F) { const size_t own = skinAt[i].x >= 0 ? 1 : 2; for (size_t m = 0; m < 5; ++m) { if (m != own) { beside[i][m] = UINT32_MAX; } } } }   // A sleeve knows only its own arm: pressed by the hip, it would slip through.
                const auto& found = beside[i];
                uint32_t first = UINT32_MAX;
                for (const auto v : found) { if (v != UINT32_MAX && (first == UINT32_MAX || glm::distance(now[i], solid[v]) < glm::distance(now[i], solid[first]))) { first = v; } }
                for (const size_t m : {1U, 2U, 0U, 3U, 4U}) {                          // The body last: an arm may press cloth on it, not into it.
                const auto v = found[m];
                if (v == UINT32_MAX) { continue; }
                const vec3 off = now[i] - solid[v];
                const float out = glm::dot(off, solidNormal[v]);
                if (v != first && glm::length(off - solidNormal[v] * out) > 0.011F) { continue; }
                const float room2 = v < d.skins ? gap : gap + 0.0018F;             // Over other cloth, clear of its hems.
                if (out >= room2) { continue; }
                now[i] += solidNormal[v] * (room2 - out);
                const vec3 slide = now[i] - before[i];
                before[i] += (slide - solidNormal[v] * glm::dot(slide, solidNormal[v])) * grip;
                }
            }
        });
    };
    // Lighter than on earth: what matters is where the cloth comes to rest, and a light pull gets there without stretching it.
    const int lowering = d.stance ? 70 : 50, settling = 80;
    constexpr float weightStep = 0.00035F;
    Data::Bones bones;
    std::vector<uint32_t> heldPoints;
    std::vector<__m128> wide(n);
    for (uint32_t i = 0; i < n; ++i) { if (held[i] > 0.01F) { heldPoints.push_back(i); } }
    for (int step = 0; step < lowering + settling; ++step) {
        if (progress && step % 5 == 0) { progress(0.12F + 0.83F * float(step) / float(lowering + settling)); }
        const float part = std::min(1.0F, float(step + 1) / lowering), grown = ease(0.0F, 0.8F, part);
        if (step < lowering) {
            // The cloth goes along with the limb it is on, then finds its own way: left behind, it would slip through.
            const auto was = step == 0 ? d.palette(0) : bones;
            place(part);
            bones = d.palette(part);
            jobs.parallelFor((n + 511) / 512, [&](size_t run) {
                for (size_t i = run * 512; i < std::min(n, (run + 1) * 512); ++i) {
                    const auto a = Data::frame(was, joints[i], weights[i], centre[i]), b = Data::frame(bones, joints[i], weights[i], centre[i]);
                    const glm::quat turned = glm::normalize(b.turn * glm::inverse(a.turn));
                    now[i] = b.placed + turned * (now[i] - a.placed);
                    before[i] = b.placed + turned * (before[i] - a.placed);
                }
            });
        }
        const float keep = step < lowering ? 0.90F : 0.96F;
        for (size_t i = 0; i < n; ++i) { vec3 move = (now[i] - before[i]) * keep; const float l = glm::length(move); if (l > 0.012F) { move *= 0.012F / l; } before[i] = now[i]; now[i] += move + vec3(0, -weightStep, 0); }
        for (int pass = 0; pass < 14; ++pass) {
            for (size_t i = 0; i < n; ++i) { wide[i] = _mm_setr_ps(now[i].x, now[i].y, now[i].z, 0); }
            for (const auto& l : links) {
                const __m128 a = wide[l.a], b = wide[l.b], o = _mm_sub_ps(b, a), square = _mm_max_ps(_mm_dp_ps(o, o, 0x7F), _mm_set1_ps(1e-14F)), guess = _mm_rsqrt_ps(square);
                const __m128 over = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5F), guess), _mm_sub_ps(_mm_set1_ps(3), _mm_mul_ps(square, _mm_mul_ps(guess, guess))));   // One over its length.
                const __m128 fix = _mm_mul_ps(o, _mm_mul_ps(_mm_set1_ps(l.stiff * 0.5F), _mm_sub_ps(_mm_set1_ps(1), _mm_mul_ps(_mm_set1_ps(l.skin + (l.rest - l.skin) * grown), over))));
                wide[l.a] = _mm_add_ps(a, fix);
                wide[l.b] = _mm_sub_ps(b, fix);
            }
            for (size_t i = 0; i < n; ++i) { alignas(16) float q[4]; _mm_store_ps(q, wide[i]); now[i] = {q[0], q[1], q[2]}; }
            // And it never strays further from its place on the arm than there is room for.
            if (top && g.sleeve > 0) { for (uint32_t i = 0; i < n; ++i) { const float along2 = g.sleeve - in[i].sleeve; if (armed[i] < 0.3F || along2 < 0.10F) { continue; } const auto f = Data::frame(bones, joints[i], weights[i], centre[i]); const vec3 goal = f.placed + f.turn * (skinAt[i] + skinNormal[i] * (gap + 0.5F * room[i]) - f.centre), astray = now[i] - goal; const float far = glm::length(astray), most = 0.016F + 1.6F * std::max(room[i], 0.0F) + 0.05F * ease(0.20F, 0.11F, along2); if (far > most) { now[i] -= astray * (0.6F * (1 - most / far)); } if (along2 > 0.13F) { const vec3 out3 = f.turn * skinNormal[i]; const float clear3 = glm::dot(now[i] - f.placed - f.turn * (skinAt[i] - f.centre), out3); if (clear3 < gap * 0.6F) { now[i] += out3 * (gap * 0.6F - clear3); } } } }      // Nor through the arm to its other side.
            for (const auto i : heldPoints) { const auto f = Data::frame(bones, joints[i], weights[i], centre[i]); const vec3 goal = f.placed + f.turn * (skinAt[i] + skinNormal[i] * (gap + 0.0008F + (top && g.ease < 0 ? 0.0020F * ease(1.38F, 1.42F, where[i].y) : 0.0F)) - f.centre); now[i] += (goal - now[i]) * (0.8F * held[i]); }
            if (pass % 7 == 6) { collide(pass == 13 ? 0.45F : 0.0F, pass == 6); }
        }
        // Come to rest: no need to go on.
        if (step > lowering + 15) { float most = 0; for (size_t i = 0; i < n; ++i) { const vec3 o = now[i] - before[i]; most += glm::dot(o, o); } if (most < float(n) * 0.00009F * 0.00009F) { break; } }
    }

    // Whatever slid off the chest is put back: nobody loses their clothes.
    if (top) {
        float worst = 0;
        for (size_t i = 0; i < n; ++i) { if (where[i].y > 1.18F && where[i].z > 0 && armed[i] < 0.3F) { const auto f = Data::frame(bones, joints[i], weights[i], centre[i]); worst = std::max(worst, (f.placed + f.turn * (skinAt[i] - f.centre)).y - now[i].y); } }
        if (worst > 0.065F) {
            for (size_t i = 0; i < n; ++i) { const auto f = Data::frame(bones, joints[i], weights[i], centre[i]); now[i] = f.placed + f.turn * (skinAt[i] + skinNormal[i] * (gap + 0.003F) - f.centre); }
            for (int pass = 0; pass < 6; ++pass) { smooth(now, 2, 0.35F, true); collide(0.0F); }
        }
    }

    // ---- Finer: every triangle in four, rounded. ----
    std::vector<vec3> stretchOf;
    {
        std::unordered_map<uint64_t, uint32_t> middle;
        std::vector<Triangle> finer;
        const auto half = [&](uint32_t a, uint32_t b) {
            const auto [f, fresh] = middle.try_emplace(name(a, b), uint32_t(now.size()));
            if (fresh) {
                const auto avg = [&](auto& list) { list.push_back((list[a] + list[b]) * 0.5F); };
                avg(now); avg(skinAt); avg(skinNormal); avg(where); avg(centre); avg(pattern); avg(armed); avg(legged); avg(room); avg(held);
                const auto& e = edges.at(name(a, b));
                rim.push_back(e[1] == UINT32_MAX ? 1 : 0);
                if (e[1] != UINT32_MAX) { now.back() = (now[a] + now[b]) * 0.375F + (now[e[0]] + now[e[1]]) * 0.125F; }
                std::array<float, 8> w{};
                std::array<uint8_t, 8> j{};
                size_t many = 0;
                for (const auto s : {a, b}) { for (size_t k = 0; k < 4; ++k) { size_t f2 = 0; while (f2 < many && j[f2] != joints[s][k]) { ++f2; } if (f2 == many) { j[many++] = joints[s][k]; } w[f2] += weights[s][k] * 0.5F; } }
                std::array<uint8_t, 4> bj{};
                std::array<float, 4> bw{};
                float total = 0;
                for (size_t k = 0; k < 4; ++k) { const auto best = size_t(std::max_element(w.begin(), w.end()) - w.begin()); bj[k] = j[best]; bw[k] = w[best]; total += w[best]; w[best] = 0; }
                for (auto& x : bw) { x /= total; }
                joints.push_back(bj);
                weights.push_back(bw);
                in.push_back(inside(where.back(), armed.back(), legged.back()));
            }
            return f->second;
        };
        const auto coarse = now;
        auto rounded = now;
        for (size_t i = 0; i < n; ++i) { if (rim[i] || next[i].empty()) { continue; } vec3 sum(0); for (const auto k : next[i]) { sum += coarse[k]; } rounded[i] = coarse[i] * 0.625F + sum * (0.375F / float(next[i].size())); }
        for (const auto& t : triangles) {
            const uint32_t a = half(t.v[0], t.v[1]), b = half(t.v[1], t.v[2]), c = half(t.v[2], t.v[0]);
            finer.push_back({{t.v[0], a, c}}); finer.push_back({{a, t.v[1], b}}); finer.push_back({{c, b, t.v[2]}}); finer.push_back({{a, b, c}});
        }
        std::ranges::copy(rounded, now.begin());
        triangles = std::move(finer);
        n = now.size();
        before.resize(n);
        next.assign(n, {});
        edges.clear();
        for (const auto& t : triangles) { for (size_t k = 0; k < 3; ++k) { const uint32_t a = t.v[k], b = t.v[(k + 1) % 3]; const auto [f, fresh] = edges.try_emplace(name(a, b), std::array<uint32_t, 2>{t.v[(k + 2) % 3], UINT32_MAX}); if (fresh) { next[a].push_back(b); next[b].push_back(a); } else { f->second[1] = t.v[(k + 2) % 3]; } } }
        // Bindings run in clean curves.
        for (int pass = 0; pass < 14; ++pass) {
            const auto was = now;
            for (uint32_t i = 0; i < n; ++i) {
                if (!rim[i]) { continue; }
                vec3 sum(0);
                float many = 0;
                for (const auto k : next[i]) { if (rim[k] && edges.at(name(i, k))[1] == UINT32_MAX) { sum += was[k]; many += 1; } }
                if (many == 2) { now[i] = was[i] + (sum / many - was[i]) * 0.5F; }
            }
            if (pass % 3 == 2) { smooth(now, 1, 0.25F, false); }
        }
        for (int pass = 0; pass < 2; ++pass) { collide(0.0F); smooth(now, 1, 0.35F, false); }
        collide(0.0F);
        // Straight across hollows: mostly outward, never far in.
        const auto bridge = [&](const std::vector<float>& level, int passes, float to = 1.0F) {
            for (int pass = 0; pass < passes; ++pass) {
                const auto was = now;
                for (uint32_t i = 0; i < n; ++i) {
                    if (level[i] <= 0 || next[i].empty()) { continue; }
                    vec3 sum(0);
                    for (const auto k : next[i]) { sum += was[k]; }
                    vec3 way = sum / float(next[i].size()) - was[i]; if (rim[i]) { way.y = 0; }      // An end keeps its height.
                    now[i] = was[i] + way * ((way.z * to > 0 ? 0.8F : 0.25F) * level[i]);
                }
            }
        };
        // Lined and pulled tight, the front of shorts runs straight across from thigh to thigh.
        if (g.ease < 0 && (bottoms || g.brief > 0)) {
            std::vector<float> level(n, 0.0F);
            for (uint32_t i = 0; i < n; ++i) { if (!rim[i] && where[i].z > 0.0F) { level[i] = ease(0.075F, 0.040F, std::abs(where[i].x)) * ease(0.945F, 0.905F, where[i].y) * ease(0.76F, 0.82F, where[i].y); } }      // Not lower: shins stand as close.
            bridge(level, 60);
            for (uint32_t i = 0; i < n; ++i) { level[i] = !rim[i] && where[i].z < 0.0F ? 0.85F * ease(0.062F, 0.026F, std::abs(where[i].x)) * ease(1.000F, 0.960F, where[i].y) * ease(0.780F, 0.830F, where[i].y) : 0.0F; }      // Behind as well: a seam spans the crease, it is not drawn into it.
            bridge(level, 60, -1.0F);
            collide(0.0F);
            for (int pass = 0; pass < 16; ++pass) {                              // The two sides pushed it to and fro: the seam itself runs evenly.
                const auto was = now;
                for (uint32_t i = 0; i < n; ++i) {
                    const float seam = level[i] * ease(0.032F, 0.014F, std::abs(where[i].x)); if (seam <= 0 || next[i].empty()) { continue; }
                    vec3 sum(0);
                    for (const auto k : next[i]) { sum += was[k]; }
                    now[i] = was[i] + (sum / float(next[i].size()) - was[i]) * (0.6F * seam);
                }
            }
        }
        // Trousers run across between the thighs, in front and behind: cloth there is not drawn up into the body.
        if (bottoms && g.ease >= 0) {
            std::vector<float> level(n, 0.0F);
            for (const float to : {1.0F, -1.0F}) {
                for (uint32_t i = 0; i < n; ++i) { level[i] = !rim[i] && where[i].z * to > 0.01F ? ease(0.060F, 0.025F, std::abs(where[i].x)) * ease(0.970F, 0.930F, where[i].y) * ease(0.780F, 0.830F, where[i].y) * (to > 0 ? 1.0F : 0.75F) : 0.0F; }
                bridge(level, 40, to);
            }
            collide(0.0F);
        }
        // Behind, it falls straight from the shoulder blades over the hollow of the back: no crease runs down the spine.
        if (top && !g.whole && g.ease > 0.02F) {
            std::vector<float> level(n, 0.0F);
            for (uint32_t i = 0; i < n; ++i) { if (where[i].z < 0.0F && armed[i] < 0.3F) { level[i] = (rim[i] ? 0.5F : 1.0F) * ease(0.085F, 0.030F, std::abs(where[i].x)) * ease(1.42F, 1.36F, where[i].y); } }
            bridge(level, 44, -1.0F);
            collide(0.0F);
            // The end of a shirt hangs across from thigh to thigh, in front as behind: it does not dip in between the legs.
            for (const float to : {1.0F, -1.0F}) {
                for (uint32_t i = 0; i < n; ++i) { level[i] = where[i].z * to > 0.0F && armed[i] < 0.3F ? ease(0.105F, 0.060F, std::abs(where[i].x)) * ease(1.00F, 0.94F, where[i].y) : 0.0F; }
                bridge(level, 60, to);
            }
            collide(0.0F);
        }
        // A shirt spans the hollow between the halves of a chest; pressed into it, it would fold through itself.
        if (top && body.female <= 0.5F && g.sleeve >= 0) {
            std::vector<float> level(n, 0.0F);
            for (uint32_t i = 0; i < n; ++i) { if (!rim[i] && where[i].z > 0.02F) { level[i] = ease(0.070F, 0.030F, std::abs(where[i].x)) * ease(1.10F, 1.16F, where[i].y) * ease(1.41F, 1.36F, where[i].y); } }
            bridge(level, 40);
            collide(0.0F);
        }
        if (top && body.female > 0.5F) {
            std::vector<float> level(n, 0.0F);
            for (uint32_t i = 0; i < n; ++i) { if (!rim[i] && where[i].z > 0.05F) { level[i] = ease(1.13F, 1.18F, where[i].y) * ease(1.35F, 1.31F, where[i].y); } }
            bridge(level, 34);
            collide(0.0F);
            for (int pass = 0; pass < 2; ++pass) { bridge(level, 3); collide(0.0F); }
        }
    }
    // Resting on an arm, cloth takes on the facets of the skin below: smoothed out, the skin there lies sunk under it anyway.
    if (top) {                                                                   // And over a chest it lies in one even curve, with nothing small showing through.
        const float onArms = g.sleeve > 0 && g.ease >= 0 ? 1.0F : 0.0F;
        for (int pass = 0; pass < 36; ++pass) {
            const auto was = now;
            for (uint32_t i = 0; i < n; ++i) {
                const float level = std::max(onArms * ease(0.15F, 0.60F, armed[i]), ease(0.03F, 0.06F, where[i].z) * ease(1.16F, 1.21F, where[i].y) * ease(1.39F, 1.34F, where[i].y)) * ease(0.012F, 0.030F, std::min({in[i].sleeve, in[i].neck, in[i].hem}));
                if (rim[i] || level <= 0 || next[i].empty()) { continue; }
                vec3 sum(0);
                for (const auto k : next[i]) { sum += was[k]; }
                now[i] = was[i] + (sum / float(next[i].size()) - was[i]) * ((pass % 2 == 0 ? 0.60F : -0.52F) * level);      // In and out again: a sleeve must not grow thin.
            }
        }
        for (int pass = 0; pass < 84; ++pass) {                                   // In and out in turn: the round of a chest stays, whatever is pointed on it goes.
            const auto was = now;
            for (uint32_t i = 0; i < n; ++i) {
                const float level = where[i].z < 0.03F ? 0.0F : ease(0.075F, 0.045F, std::hypot(std::abs(where[i].x) - 0.106F, where[i].y - 1.300F));
                if (rim[i] || level <= 0 || next[i].empty()) { continue; }
                vec3 sum(0);
                for (const auto k : next[i]) { sum += was[k]; }
                now[i] = was[i] + (sum / float(next[i].size()) - was[i]) * ((pass % 2 == 0 ? 0.50F : -0.53F) * level);
            }
        }
        for (const float side : {-1.0F, 1.0F}) {                                  // Evened out, it would sink in: that whole part comes forward again, clear of the skin.
            float lack = 0;
            vec3 ahead(0);
            std::vector<std::pair<uint32_t, float>> part;
            for (uint32_t i = 0; i < n; ++i) {
                const float off = std::hypot(where[i].x * side - 0.106F, where[i].y - 1.300F), level = where[i].z < 0.03F || rim[i] ? 0.0F : ease(0.105F, 0.020F, off);
                if (level <= 0) { continue; }
                const auto f = Data::frame(bones, joints[i], weights[i], centre[i]);
                const vec3 away = f.turn * skinNormal[i];
                part.emplace_back(i, level);
                ahead += away * level;
                if (off > 0.022F && level > 0.4F) { lack = std::max(lack, std::min(gap, 0.0025F) - glm::dot(now[i] - f.placed - f.turn * (skinAt[i] - f.centre), away)); }
            }
            if (lack <= 0 || part.empty()) { continue; }
            ahead = glm::normalize(ahead) * std::min(lack, 0.006F);
            for (const auto& [i, level] : part) { now[i] += ahead * level; }
        }
    }
    // Told evenly, so that stitching and stripes run straight. And collars and straps end in one clean curve, just clear of the skin.
    smooth(where, 6, 0.5F, true);
    auto laid = skinAt;
    smooth(laid, 10, 0.5F, true);
    if (top) {
        std::vector<vec3> lift(n, vec3(0));
        for (uint32_t i = 0; i < n; ++i) { if (rim[i]) { lift[i] = skinNormal[i]; } }
        smooth(lift, 10, 0.5F, true);
        std::vector<uint8_t> collar(n, 0);                                       // However deep the neck is cut: its edge counts all the way down.
        for (uint32_t i = 0; i < n; ++i) { collar[i] = rim[i] && (where[i].y >= 1.40F || (std::abs(in[i].neck) < 0.012F && in[i].hem > 0.10F)); }
        for (int pass = 0; pass < 16; ++pass) {
            const auto was = now;
            for (uint32_t i = 0; i < n; ++i) {
                if (!collar[i]) { continue; }
                vec3 sum(0);
                float many = 0;
                for (const auto k : next[i]) { if (rim[k] && edges.at(name(i, k))[1] == UINT32_MAX) { sum += was[k]; many += 1; } }
                if (many == 2) { now[i] = was[i] + (sum / many - was[i]) * 0.5F; }
            }
        }
        for (uint32_t i = 0; i < n; ++i) { if (collar[i]) { const auto f = Data::frame(bones, joints[i], weights[i], centre[i]); now[i] += f.turn * glm::normalize(lift[i] + vec3(0, 1e-6F, 0)) * 0.0012F; } }
        std::vector<float> beside2(n, 0.0F);
        for (uint32_t i = 0; i < n; ++i) { if (!rim[i]) { for (const auto k : next[i]) { if (collar[k]) { beside2[i] = 1; } } } }
        for (int ring = 0; ring < 2; ++ring) { const auto was = beside2; for (uint32_t i = 0; i < n; ++i) { if (!rim[i] && was[i] <= 0 && where[i].y > 1.42F) { for (const auto k : next[i]) { if (was[k] > 0) { beside2[i] = 1; } } } } }      // Over the shoulder three rows, or a collar keeps a kink there.
        for (int pass = 0; pass < 10; ++pass) {                                  // Where front meets back the edge must not double over itself.
            const auto was = now;
            for (uint32_t i = 0; i < n; ++i) {
                if (!collar[i] || where[i].y < 1.43F) { continue; }
                vec3 sum(0);
                float many = 0;
                for (const auto k : next[i]) { if (rim[k]) { sum += was[k]; many += 1; } }
                if (many >= 2) { now[i] = was[i] + (sum / many - was[i]) * 0.6F; }
            }
        }
        for (int pass = 0; pass < 6; ++pass) { const auto was = now; for (uint32_t i = 0; i < n; ++i) { if (beside2[i] > 0) { vec3 sum(0); for (const auto k : next[i]) { sum += was[k]; } now[i] = was[i] + (sum / float(next[i].size()) - was[i]) * 0.5F; } } }
        // Smoothed, it must still lie on the skin and not in it.
        for (uint32_t i = 0; i < n; ++i) {
            if (!collar[i] && beside2[i] <= 0 && (g.ease >= 0 || std::hypot(std::abs(where[i].x) - 0.106F, where[i].y - 1.300F) < 0.022F)) { continue; }      // What is tight, everywhere.
            const auto f = Data::frame(bones, joints[i], weights[i], centre[i]);
            const vec3 away = f.turn * skinNormal[i];
            const float over = glm::dot(now[i] - f.placed - f.turn * (skinAt[i] - f.centre), away), least = std::min(gap, 0.0030F);
            if (over < least) { now[i] += away * (least - over); }
        }
    }
    // Pulled tight round a thin limb, cloth could slip through it: whatever still lies inside comes back out.
    if (g.ease < 0 && !top) {
        std::vector<vec3> back(n, vec3(0));
        std::vector<float> lost(n, 0.0F);
        for (uint32_t i = 0; i < n; ++i) {
            const auto f = Data::frame(bones, joints[i], weights[i], centre[i]);
            const vec3 away = f.turn * skinNormal[i], on = f.placed + f.turn * (skinAt[i] - f.centre);
            if (glm::dot(now[i] - on, away) < -0.004F) { lost[i] = 1; }
            back[i] = on + away * gap;
        }
        for (int pass = 0; pass < 6; ++pass) { const auto was = lost; for (uint32_t i = 0; i < n; ++i) { for (const auto k : next[i]) { lost[i] = std::max(lost[i], was[k] - 0.2F); } } }
        for (uint32_t i = 0; i < n; ++i) {                                       // Behind, a seam spans the crease: it has nothing to come back to.
            const float seam = where[i].z < 0 ? ease(0.045F, 0.028F, std::abs(where[i].x)) * ease(1.000F, 0.970F, where[i].y) * ease(0.775F, 0.805F, where[i].y) : 0.0F;
            now[i] = glm::mix(now[i], back[i], lost[i] * (1 - seam));
        }
    }
    // Where the four seams of trousers meet, cloth spans every hollow: it moves away from the body only, so nothing under it shows through.
    if (bottoms && g.ease >= 0) {
        auto away = skinNormal; smooth(away, 14, 0.5F, true);
        for (uint32_t i = 0; i < n; ++i) { away[i] = Data::frame(bones, joints[i], weights[i], centre[i]).turn * glm::normalize(away[i] + vec3(0, 1e-6F, 0)); }
        std::vector<std::pair<uint32_t, float>> part;
        for (uint32_t i = 0; i < n; ++i) { const float level = rim[i] || next[i].empty() ? 0.0F : ease(0.095F, 0.060F, std::abs(where[i].x)) * ease(0.965F, 0.925F, where[i].y) * ease(0.822F, 0.848F, where[i].y); if (level > 0) { part.emplace_back(i, level); } }
        auto was = now;
        for (int pass = 0; pass < 400; ++pass) {
            for (const auto& [i, level] : part) { was[i] = now[i]; }
            for (const auto& [i, level] : part) {
                vec3 way(0);
                for (const auto k : next[i]) { way += was[k]; }
                way = way / float(next[i].size()) - was[i]; way -= away[i] * std::min(0.0F, glm::dot(way, away[i]));
                now[i] = was[i] + way * (0.7F * level);
            }
        }
    }
    std::vector<vec3> normal(n, vec3(0));
    for (const auto& t : triangles) { const vec3 c = glm::cross(now[t.v[1]] - now[t.v[0]], now[t.v[2]] - now[t.v[0]]); for (const auto v : t.v) { normal[v] += c; } }
    for (auto& v : normal) { v = glm::normalize(v + vec3(0, 1e-12F, 0)); }
    // Between the thighs cloth hangs straight down: it takes the light from ahead, not from the floor.
    if (bottoms || g.brief > 0) {
        std::vector<float> level(n, 0.0F);
        for (uint32_t i = 0; i < n; ++i) { level[i] = ease(-0.02F, 0.03F, where[i].z) * ease(0.080F, 0.035F, std::abs(where[i].x)) * ease(0.965F, 0.920F, where[i].y) * ease(0.770F, 0.800F, where[i].y); }
        for (int pass = 0; pass < 24; ++pass) {
            const auto was = normal;
            for (uint32_t i = 0; i < n; ++i) { if (level[i] <= 0 || next[i].empty()) { continue; } vec3 sum(0); for (const auto k : next[i]) { sum += was[k]; } normal[i] = glm::normalize(glm::mix(was[i], sum / float(next[i].size()), 0.7F * level[i]) + vec3(0, 1e-9F, 0)); }
        }
        for (uint32_t i = 0; i < n; ++i) { if (level[i] > 0) { const vec3 ahead = Data::frame(bones, joints[i], weights[i], centre[i]).turn * vec3(0, 0, 1); normal[i] = glm::normalize(glm::mix(normal[i], ahead, 0.70F * level[i])); } }
    }
    if (char tell[8]{}; top && [&] { size_t got = 0; return getenv_s(&got, tell, sizeof tell, "HUMAN_TELL") == 0 && got > 1; }()) {
        size_t open = 0, bent = 0, sharp = 0, all = 0; float least = 1, longest = 0;
        for (const auto& t : triangles) {
            if (armed[t.v[0]] < 0.6F) { continue; }
            all += 1;
            const vec3 c = glm::normalize(glm::cross(now[t.v[1]] - now[t.v[0]], now[t.v[2]] - now[t.v[0]]) + vec3(1e-14F));
            float turn = 1;
            for (const auto v : t.v) { const auto f = Data::frame(bones, joints[v], weights[v], centre[v]); turn = std::min(turn, glm::dot(c, glm::normalize(f.turn * skinNormal[v]))); }
            least = std::min(least, turn); bent += turn < 0.3F; sharp += turn < 0.8F;
            for (int k = 0; k < 3; ++k) { const auto a = t.v[size_t(k)], b = t.v[size_t(k + 1) % 3]; longest = std::max(longest, glm::distance(now[a], now[b])); const auto e = edges.find(name(a, b)); if (e == edges.end() || (e->second[1] == UINT32_MAX && !(rim[a] && rim[b]))) { open += 1; } }
        }
        std::fprintf(stderr, "sleeves: %zu triangles, %zu open edges, %zu steep, %zu turned over, least %.2f, longest edge %.4f\n", all, open, sharp, bent, double(least), double(longest));
    }

    // ---- Panels, and their places on the texture. ----
    std::vector<uint8_t> panel(triangles.size());
    const size_t panels = top ? 4 : bottoms ? 4 : 2;
    struct Sheet { vec2 low{9}, high{-9}, at{0}; };
    std::vector<Sheet> sheets(panels);
    // A tube is cut open along one line. A piece across that line would reach from one end of the sheet to the other and be painted over
    // all of it: `cutLine` marks such a piece, and its far corners go on past the edge instead.
    constexpr size_t cutLine = 16;
    const auto lay = [&](uint32_t i, size_t marked) -> vec2 {
        const vec3 q = laid[i];
        const size_t p = marked & (cutLine - 1);
        const bool past = marked != p;
        if (top && p >= 2) { const auto& t = sleeves[p - 2]; const float s = t.share(q); return {(past && s < 0 ? s + 1 : s) * (t.girth(q) + g.limbEase), -glm::dot(q - t.from, t.axis)}; }
        const auto& t = top ? torso : legs[bottoms ? p / 2 : p];
        float s = t.share(q);
        const bool behind = (top || bottoms) && p % 2 == 1;
        if (behind) { s = s > 0 ? s - 0.5F : s + 0.5F; } else if (past && s < 0) { s += 1; }
        return {s * (t.girth(q) + room[i] * glm::two_pi<float>()), q.y};
    };
    const auto acrossCut = [&](size_t t, size_t p) -> size_t {
        if (bottoms || (top && p < 2)) { return p; }
        const auto& tube = top ? sleeves[p - 2] : legs[p];
        float low = 9, high = -9;
        for (const auto v : triangles[t].v) { const float s = tube.share(laid[v]); low = std::min(low, s); high = std::max(high, s); }
        return high - low > 0.5F ? p | cutLine : p;
    };
    for (size_t t = 0; t < triangles.size(); ++t) {
        vec3 middle(0);
        float a = 0;
        for (const auto v : triangles[t].v) { middle += skinAt[v] / 3.0F; a += armed[v] / 3.0F; }
        const size_t s = middle.x >= 0 ? 0 : 1;
        if (top) { panel[t] = g.sleeve >= 0 && a > 0.5F ? uint8_t(2 + s) : std::abs(torso.share(middle)) < 0.25F ? uint8_t(0) : uint8_t(1); }
        else if (bottoms) { panel[t] = uint8_t(s * 2 + (std::abs(legs[s].share(middle)) < 0.25F ? 0 : 1)); }
        else { panel[t] = uint8_t(s); }
        for (const auto v : triangles[t].v) { const vec2 at = lay(v, acrossCut(t, panel[t])); auto& h = sheets[panel[t]]; h.low = glm::min(h.low, at); h.high = glm::max(h.high, at); }
    }
    float metres = 0;                                                             // What the whole texture spans.
    {
        std::vector<size_t> order(panels);
        std::iota(order.begin(), order.end(), size_t(0));
        std::ranges::sort(order, [&](size_t a, size_t b) { return sheets[a].high.y - sheets[a].low.y > sheets[b].high.y - sheets[b].low.y; });
        for (metres = 0.2F; metres < 4; metres *= 1.03F) {
            const float edge = metres * 0.006F;
            float x = edge, y = edge, row = 0;
            bool fits = true;
            for (const auto p : order) {
                auto& h = sheets[p];
                if (h.high.x < h.low.x) { continue; }
                const vec2 size = h.high - h.low;
                if (x + size.x + edge > metres) { x = edge; y += row + edge; row = 0; }
                h.at = {x, y};
                x += size.x + edge;
                row = std::max(row, size.y);
                fits = fits && x <= metres + 1e-4F && y + row + edge <= metres;
            }
            if (fits) { break; }
        }
    }
    const auto uvOf = [&](uint32_t v, size_t marked) { const vec2 at = lay(v, marked); const size_t p = marked & (cutLine - 1); return vec2(sheets[p].at.x + at.x - sheets[p].low.x, sheets[p].at.y + sheets[p].high.y - at.y) / metres; };

    // ---- The mesh, back in the rest pose. ----
    const auto materialAt = uint32_t(mesh.materials.size());
    // Cloth that lies on other cloth goes where that goes: a hem over shorts rides on them and not on the belly. Told from
    // where both came to hang, for loose cloth drops from where it was cut.
    if (d.at.size() > d.skins) {
        constexpr float boxSide = 0.035F;
        const auto key = [](glm::ivec3 c) { return (uint64_t(uint32_t(c.x + 512)) << 40U) | (uint64_t(uint32_t(c.y + 512)) << 20U) | uint64_t(uint32_t(c.z + 512)); };
        std::unordered_map<uint64_t, std::vector<uint32_t>> near2;
        std::vector<vec3> hangs(d.at.size());
        for (size_t v = d.skins; v < d.at.size(); ++v) { const auto f = Data::frame(bones, d.joint[v], d.weight[v], d.centre[v]); hangs[v] = f.placed + f.turn * (d.at[v] - f.centre); near2[key(glm::ivec3(glm::floor(hangs[v] / boxSide)))].push_back(uint32_t(v)); }
        std::vector<uint32_t> on(n, UINT32_MAX);
        std::vector<float> rides(n, 0.0F), last;
        for (size_t i = 0; i < n; ++i) {
            const glm::ivec3 at(glm::floor(now[i] / boxSide));
            float best = boxSide * boxSide;
            const uint8_t mine = armed[i] > 0.4F ? 1 : 0;                          // A sleeve beside the hip hangs from its own arm, not from the trousers.
            for (int c = 0; c < 27; ++c) { const auto found = near2.find(key(at + glm::ivec3(c % 3 - 1, c / 3 % 3 - 1, c / 9 - 1))); if (found == near2.end()) { continue; } for (const auto v : found->second) { if ((d.limb[v] == 1 || d.limb[v] == 2 ? 1 : 0) != mine) { continue; } const vec3 o = hangs[v] - now[i]; if (const float far = glm::dot(o, o); far < best) { best = far; on[i] = v; } } }
            rides[i] = on[i] == UINT32_MAX ? 0.0F : 1.0F;
        }
        for (int pass = 0; pass < 6; ++pass) { last = rides; for (size_t i = 0; i < n; ++i) { if (!next[i].empty()) { float sum = 0; for (const auto k : next[i]) { sum += last[k]; } rides[i] = 0.5F * last[i] + 0.5F * sum / float(next[i].size()); } } }
        std::vector<float> all(d.kind.size());
        for (size_t i = 0; i < n; ++i) {
            if (on[i] == UINT32_MAX) { continue; }
            const float share = ease(0.35F, 0.95F, rides[i]);
            std::ranges::fill(all, 0.0F);
            for (size_t k = 0; k < 4; ++k) { all[joints[i][k]] += (1 - share) * weights[i][k]; all[d.joint[on[i]][k]] += share * d.weight[on[i]][k]; }
            float total = 0;
            for (size_t k = 0; k < 4; ++k) { const auto most = std::ranges::max_element(all); joints[i][k] = uint8_t(most - all.begin()); weights[i][k] = *most; total += *most; *most = 0; }
            for (auto& w : weights[i]) { w /= total; }
            centre[i] = glm::mix(centre[i], d.centre[on[i]], share);
        }
    }
    std::vector<assets::Vertex> shaped(n);
    std::vector<vec3> home(n), homeNormal(n);
    for (size_t i = 0; i < n; ++i) {
        const auto f = Data::frame(bones, joints[i], weights[i], centre[i]);
        const auto back = glm::conjugate(f.turn);
        home[i] = f.centre + back * (now[i] - f.placed);
        homeNormal[i] = back * normal[i];
    }
    std::unordered_map<uint64_t, uint32_t> made;
    const auto emit = [&](uint32_t v, size_t p, vec3 at, vec3 facing, vec2 uv, float shade) {
        assets::Vertex out{};
        out.position = at;
        out.normal = facing;
        out.uv = uv;
        out.color = glm::vec4(vec3(shade), 1);
        const vec3 t = top && p >= 2 ? sleeves[p - 2].side : vec3(top && p == 1 ? -1 : 1, 0, 0);
        out.tangent = glm::vec4(t, 1);
        out.material = materialAt;
        for (int k = 0; k < 4; ++k) { out.joints[k] = joints[v][size_t(k)]; out.weights[k] = weights[v][size_t(k)]; }
        out.cloth = g.sway * std::min(room[v], 0.05F) * (1 - held[v]);
        mesh.vertices.push_back(out);
        mesh.centres.push_back(centre[v]);
        return uint32_t(mesh.vertices.size() - 1);
    };
    const size_t firstVertex = mesh.vertices.size(), firstIndex = mesh.indices.size();
    const auto corner = [&](uint32_t v, size_t p, bool inner) {
        const auto [f, fresh] = made.try_emplace((uint64_t(v) << 8U) | (p << 1U) | (inner ? 1U : 0U), 0U);
        if (fresh) { f->second = emit(v, p & (cutLine - 1), inner ? home[v] - homeNormal[v] * g.thick : home[v], inner ? -homeNormal[v] : homeNormal[v], uvOf(v, p), inner ? 0.7F : 1.0F); }
        return f->second;
    };
    for (size_t t = 0; t < triangles.size(); ++t) { for (const auto v : triangles[t].v) { mesh.indices.push_back(corner(v, acrossCut(t, panel[t]), false)); } }
    // Tangents along u, from the surface itself.
    {
        std::vector<vec3> along(mesh.vertices.size() - firstVertex, vec3(0));
        for (size_t i = firstIndex; i < mesh.indices.size(); i += 3) {
            const auto &a = mesh.vertices[mesh.indices[i]], &b = mesh.vertices[mesh.indices[i + 1]], &c = mesh.vertices[mesh.indices[i + 2]];
            const vec2 s = b.uv - a.uv, t = c.uv - a.uv;
            const float area = s.x * t.y - s.y * t.x;
            if (std::abs(area) < 1e-12F) { continue; }
            const vec3 u = ((b.position - a.position) * t.y - (c.position - a.position) * s.y) * (area < 0 ? -1.0F : 1.0F);
            for (size_t k = 0; k < 3; ++k) { along[mesh.indices[i + k] - firstVertex] += u; }
        }
        for (size_t i = 0; i < along.size(); ++i) { auto& v = mesh.vertices[firstVertex + i]; const vec3 t = along[i] - v.normal * glm::dot(along[i], v.normal); if (glm::length(t) > 1e-9F) { v.tangent = glm::vec4(glm::normalize(t), 1); } }
    }
    // The inside, where one can look in, and the turned hems.
    for (size_t t = 0; t < triangles.size(); ++t) {
        float least = 9;
        for (const auto v : triangles[t].v) { least = std::min(least, in[v].all()); }
        if (least > (g.ease < 0 ? 0.02F : 0.16F)) { continue; }
        for (const size_t k : {0U, 2U, 1U}) { mesh.indices.push_back(corner(triangles[t].v[k], acrossCut(t, panel[t]), true)); }
    }
    for (size_t t = 0; t < triangles.size(); ++t) {
        for (size_t k = 0; k < 3; ++k) {
            const uint32_t a = triangles[t].v[k], b = triangles[t].v[(k + 1) % 3], c = triangles[t].v[(k + 2) % 3];
            if (edges.at(name(a, b))[1] != UINT32_MAX) { continue; }
            const vec3 line = glm::normalize(home[b] - home[a]);
            std::array<std::array<uint32_t, 2>, 4> ring{};
            for (size_t e = 0; e < 2; ++e) {
                const uint32_t v = e == 0 ? a : b;
                const vec3 up = homeNormal[v], away = glm::normalize(home[v] - home[c]), out = glm::normalize(away - line * glm::dot(away, line) - up * glm::dot(away, up));
                const vec2 uv = uvOf(v, acrossCut(t, panel[t]));
                const float h = g.hemThick;
                ring[0][e] = emit(v, panel[t], home[v], glm::normalize(up + out * 0.5F), uv, 0.99F);
                ring[1][e] = emit(v, panel[t], home[v] + out * (h * 0.45F) - up * (h * 0.5F), out, uv, 0.95F);
                ring[2][e] = emit(v, panel[t], home[v] - up * (h + 0.0006F), glm::normalize(out * 0.4F - up), uv, 0.8F);
                ring[3][e] = emit(v, panel[t], home[v] - up * (h + (where[v].y > 1.40F ? 0.0042F : 0.0032F)) - out * (where[v].y > 1.40F ? 0.006F : 0.011F), -up, uv, 0.65F);
            }
            for (size_t r = 0; r < 3; ++r) { for (const auto i : {ring[r][0], ring[r + 1][0], ring[r + 1][1], ring[r][0], ring[r + 1][1], ring[r][1]}) { mesh.indices.push_back(i); } }
        }
    }

    // ---- A collar: it stands up round the neck, turns over and falls on the shoulders, its points apart in front. ----
    if (top && g.collar > 0) {
        std::unordered_map<uint32_t, std::array<uint32_t, 3>> after;               // From each place on the neck's edge the next one, and the panel and the inner corner there.
        for (size_t t = 0; t < triangles.size(); ++t) {
            for (size_t k = 0; k < 3; ++k) {
                const uint32_t a = triangles[t].v[k], b = triangles[t].v[(k + 1) % 3];
                if (edges.at(name(a, b))[1] == UINT32_MAX && in[a].neck < 0.03F && in[b].neck < 0.03F && where[a].y > 1.30F && std::abs(where[a].x) < 0.13F) { after[a] = {b, uint32_t(panel[t]), triangles[t].v[(k + 2) % 3]}; }
            }
        }
        uint32_t start = UINT32_MAX;
        for (const auto& [v, to] : after) { if (home[v].z > shoulder.z && (start == UINT32_MAX || std::abs(home[v].x) < std::abs(home[start].x))) { start = v; } }
        std::vector<uint32_t> loop;
        for (uint32_t v = start; v != UINT32_MAX && loop.size() <= after.size();) { loop.push_back(v); const auto f = after.find(v); v = f == after.end() || f->second[0] == start ? UINT32_MAX : f->second[0]; }
        if (loop.size() > 24) {
            const size_t many = loop.size();
            std::vector<vec3> foot(many + 1), up2(many + 1), off(many + 1);
            std::vector<uint32_t> of(many + 1), sheet2(many + 1);
            vec3 mid(0);
            for (size_t i = 0; i <= many; ++i) { const uint32_t v = loop[i % many]; of[i] = v; foot[i] = home[v]; sheet2[i] = after.contains(v) ? after[v][1] : 0U; if (i < many) { mid += home[v] / float(many); } }
            for (int pass = 0; pass < 24; ++pass) { const auto was = foot; for (size_t i = 1; i < many; ++i) { foot[i] = was[i] * 0.5F + (was[i - 1] + was[i + 1]) * 0.25F; } }
            std::vector<float> run(many + 1, 0.0F);
            for (size_t i = 1; i <= many; ++i) { run[i] = run[i - 1] + glm::distance(foot[i], foot[i - 1]); }
            for (size_t i = 0; i <= many; ++i) {
                const vec3 from(foot[i].x - mid.x, 0, foot[i].z - mid.z);
                off[i] = glm::normalize(from + vec3(0, 0, 1e-5F));
                up2[i] = glm::normalize(vec3(0, 1, 0) - off[i] * (from.z > 0 ? 0.34F : 0.12F));      // It leans to the neck, more so in front.
            }
            const float size = body.scale / atlas.plain().scale, stand = (0.62F * g.collar + 0.004F) * size;
            constexpr size_t rows = 13;
            const auto clear2 = [&](vec3 q, float least) { float best = 0.0016F; uint32_t at = UINT32_MAX; for (uint32_t v = 0; v < n; ++v) { if (where[v].y < 1.30F || armed[v] > 0.6F) { continue; } const vec3 o = home[v] - q; if (const float r = glm::dot(o, o); r < best) { best = r; at = v; } } if (at == UINT32_MAX) { return q; } const float out = glm::dot(q - home[at], homeNormal[at]); return out < least ? q + homeNormal[at] * (least - out) : q; };
            std::vector<std::array<vec3, rows>> line(many + 1);
            for (size_t i = 0; i <= many; ++i) {
                const float side = std::min(run[i], run[many] - run[i]), front = std::exp(-std::pow(side / (0.045F * size), 2.0F)), high = stand * (1 - 0.30F * front), fall = g.collar * size * (1 + 0.55F * front);
                const vec3 ahead = glm::normalize(foot[std::min(i + 1, many)] - foot[i == 0 ? 0 : i - 1]) * (run[i] < run[many] * 0.5F ? 1.0F : -1.0F);
                const vec3 p = foot[i] - off[i] * (0.0015F * size), crest = p + up2[i] * high;
                auto& l = line[i];
                l[0] = p - up2[i] * (0.004F * size); l[1] = p + up2[i] * (high * 0.5F) - off[i] * 0.0004F; l[2] = crest - up2[i] * 0.0012F;
                l[3] = crest + up2[i] * 0.0008F + off[i] * 0.0016F;                  // The fold.
                l[4] = crest - up2[i] * 0.0010F + off[i] * 0.0040F;
                for (size_t k = 5; k <= 8; ++k) {
                    const float t = float(k - 4) / 4.0F;
                    vec3 q = crest + off[i] * (0.0040F + (0.30F + 0.50F * t) * fall * t) - vec3(0, 1, 0) * (fall * t * (0.92F - 0.25F * t)) + ahead * (front * 0.020F * size * t);
                    // It lies on the shirt, not in it.
                    l[k] = clear2(q, 0.0050F + 0.0015F * (1 - t));
                }
            }
            for (int pass = 0; pass < 3; ++pass) { const auto was = line; for (size_t i = 1; i < many; ++i) { for (size_t k = 5; k <= 8; ++k) { line[i][k] = was[i][k] * 0.5F + (was[i - 1][k] + was[i + 1][k]) * 0.25F; } } }
            for (auto& l : line) { for (size_t k = 5; k <= 8; ++k) { l[k] = clear2(l[k], 0.0046F); } }
            // Cut from plain cloth of the back, straight along the thread.
            uint32_t plainAt = 0; { float best = 9; for (uint32_t v = 0; v < n; ++v) { if (homeNormal[v].z > -0.3F) { continue; } const vec3 o = where[v] - vec3(0, 1.33F, where[v].z); if (const float r = glm::dot(o, o); r < best) { best = r; plainAt = v; } } }
            const vec2 cloth0 = uvOf(plainAt, 1);
            for (size_t i = 0; i <= many; ++i) {                                     // Round the lower edge and back up on the inside.
                auto& l = line[i]; const vec3 leaf = glm::normalize(l[8] - l[7]), along2 = glm::normalize(line[std::min(i + 1, many)][8] - line[i == 0 ? 0 : i - 1][8]); vec3 face = glm::normalize(glm::cross(along2, leaf)); if (glm::dot(face, off[i] + vec3(0, 0.6F, 0)) < 0) { face = -face; }
                l[9] = l[8] + leaf * 0.0008F - face * 0.0008F; l[10] = l[8] - face * 0.0018F; l[11] = l[7] - face * 0.0030F; l[12] = l[6] - face * 0.0044F;      // Only the turned edge has an inside; further in nobody sees one.
            }
            const size_t base = mesh.vertices.size();
            std::array<float, rows> deep{}; for (size_t k = 1; k < rows; ++k) { deep[k] = deep[k - 1] + glm::distance(line[many / 4][k], line[many / 4][k - 1]); }
            for (size_t i = 0; i <= many; ++i) {
                for (size_t k = 0; k < rows; ++k) {
                    const vec3 a = line[i == 0 ? 0 : i - 1][k], b = line[std::min(i + 1, many)][k], c = line[i][k == 0 ? 0 : k - 1], e = line[i][std::min(k + 1, rows - 1)];
                    vec3 facing = glm::cross(b - a, e - c); facing = glm::length(facing) > 1e-12F ? glm::normalize(facing) : off[i];
                    const vec2 at = cloth0 + vec2((run[i] - 0.5F * run[many]) * 0.7F, deep[k]) / (metres * size);
                    const float shade = k < 2 ? 0.72F : k >= 10 ? 0.55F : k == 8 || k == 9 ? 0.86F : 1.0F;
                    emit(of[i], sheet2[i], line[i][k], facing, at, shade);
                }
            }
            // Which way round: the leaf looks outward.
            const vec3 leafOut = mesh.vertices[base + (many / 4) * rows + 6].normal; const bool turned = glm::dot(leafOut, off[many / 4] + vec3(0, 0.4F, 0)) < 0;
            if (turned) { for (size_t v = base; v < mesh.vertices.size(); ++v) { mesh.vertices[v].normal = -mesh.vertices[v].normal; } }
            for (size_t i = 0; i < many; ++i) { for (size_t k = 0; k + 1 < rows; ++k) {
                const auto a = uint32_t(base + i * rows + k), b = uint32_t(a + rows), c = a + 1, e = b + 1;
                if (turned) { for (const auto v : {a, c, b, b, c, e}) { mesh.indices.push_back(v); } } else { for (const auto v : {a, b, c, b, e, c}) { mesh.indices.push_back(v); } }
            } }
        }
    }

    // ---- What a painter needs to know of it. ----
    cloth.metres = metres;
    cloth.panel = panel;
    cloth.corners.resize(triangles.size() * 3);
    auto shoulderSeam = armed;                                                    // A seam is a drawn curve, the weights of a skeleton are not.
    for (int pass = 0; pass < 14; ++pass) { const auto was = shoulderSeam; for (size_t i = 0; i < n; ++i) { if (next[i].empty()) { continue; } float sum = 0; for (const auto k : next[i]) { sum += was[k]; } shoulderSeam[i] = was[i] + (sum / float(next[i].size()) - was[i]) * 0.6F; } }
    for (size_t t = 0; t < triangles.size(); ++t) {
        const size_t part = panel[t];
        const auto& c3 = triangles[t].v;
        size_t past = part;                                                       // Across the seam of a sleeve lies another panel: the painter changes over on the seam itself.
        if (top && g.sleeve >= 0 && std::min({shoulderSeam[c3[0]], shoulderSeam[c3[1]], shoulderSeam[c3[2]]}) < 0.75F && std::max({shoulderSeam[c3[0]], shoulderSeam[c3[1]], shoulderSeam[c3[2]]}) > 0.25F) {
            const vec3 middle = (skinAt[c3[0]] + skinAt[c3[1]] + skinAt[c3[2]]) / 3.0F;
            past = part >= 2 ? (std::abs(torso.share(middle)) < 0.25F ? 0U : 1U) : (middle.x >= 0 ? 2U : 3U);
        }
        for (size_t k = 0; k < 3; ++k) {
            const auto v = triangles[t].v[k];
            const auto& tube = top ? (part >= 2 ? sleeves[part - 2] : torso) : legs[bottoms ? part / 2 : part];
            const float share = tube.share(skinAt[v]);
            cloth.corners[t * 3 + k] = {uvOf(v, acrossCut(t, part)), lay(v, acrossCut(t, part)), where[v], (top && part >= 2 ? 0.5F - std::abs(share) : bottoms || top ? std::abs(share) - 0.25F : 9.0F) * tube.girth(skinAt[v]), top && g.sleeve >= 0 ? shoulderSeam[v] : armed[v], legged[v], lay(v, acrossCut(t, past))};
        }
    }
    mesh.materials.emplace_back();

    // ---- For what comes next: this cloth is there now, and the skin well under it is not seen. ----
    std::vector<vec3> edge;                                                       // Where the cloth's edges really came to lie.
    for (size_t i = 0; i < n; ++i) { if (rim[i]) { edge.push_back(home[i]); } }
    jobs.parallelFor((bodyCount + 1023) / 1024, [&](size_t run) {
        for (size_t v = run * 1024; v < std::min(bodyCount, (run + 1) * 1024); ++v) {
            const float far = g.ease < 0 || g.limbEase < 0 ? 0.014F : top && d.armed[v] > 0.4F ? 0.028F : d.legged[v] > 0.5F ? 0.050F : 0.075F;
            if (!d.flesh[v] || depth[v] <= 0.0015F) { continue; }
            float near = 1;
            for (const auto& e : edge) { const vec3 o = e - body.fine[v]; near = std::min(near, glm::dot(o, o)); }
            near = std::sqrt(near);
            if (depth[v] > far && near >= far + 0.008F) { d.hidden[v] |= 1; }
            if (top && depth[v] > 0.02F && d.plain[v].z > 0.04F && std::hypot(std::abs(d.plain[v].x) - 0.106F, d.plain[v].y - 1.300F) < 0.024F) { d.hidden[v] |= 1; }     // Well covered: nothing of a chest may show through thin cloth.
            if (std::min(depth[v], near) > 0.013F + 0.025F * ease(0.03F, 0.10F, g.ease)) { d.hidden[v] |= clothGone; }
            d.hidden[v] |= uint8_t(uint32_t(std::lround(7 * ease(0.0015F, 0.0110F, std::min(depth[v], near)))) << 2U);
        }
    });
    {
        size_t v = 0;                                                             // Skin well under it no longer pushes: the cloth over it does.
        for (size_t i = 0; i < d.skins; ++i, ++v) { while (!d.flesh[v]) { ++v; } if (depth[v] > 0.012F) { d.at[i] = d.centre[i] = vec3(0, -50, 0); d.hidden[v] |= 2; } }
    }
    if (progress) { progress(1); }
    for (size_t i = 0; i < n; ++i) { d.at.push_back(home[i]); d.normal.push_back(homeNormal[i]); d.centre.push_back(centre[i]); d.joint.push_back(joints[i]); d.weight.push_back(weights[i]); d.limb.push_back(uint8_t((armed[i] > 0.5F ? 1 : legged[i] > 0.5F ? 3 : 0) + (std::max(armed[i], legged[i]) > 0.5F && home[i].x < 0 ? 1 : 0))); }
    return true;
}

// ---- The cloth itself. ----
assets::Material paintCloth(const Atlas& atlas, const Garment& g, const Cloth& of, uint32_t textureSize) {
    const Cutter inside(atlas, g);
    const bool top = inside.top, bottoms = inside.bottoms;
    auto& jobs = core::JobSystem::shared();
    assets::Material made;
    made.roughness = 1.0F;
    made.metallic = 0.0F;
    made.gltfMetalRough = true;
    made.sheenColor = vec3(g.sheen);
    made.sheenRoughness = 0.5F;
    using Weave = assets::Material::Weave;
    static const std::unordered_map<std::string_view, Weave> weaves{{"jersey", Weave::jersey}, {"rib", Weave::rib}, {"interlock", Weave::interlock}, {"fleece", Weave::fleece}, {"twill", Weave::twill}, {"plain", Weave::plain}, {"leather", Weave::leather}, {"none", Weave::none}};
    if (const auto w = weaves.find(g.weave); w != weaves.end()) { made.weave = w->second; }
    made.weaveTile = g.weaveTile;
    made.weaveDetail = g.weaveDetail;
    const auto picture = [&] { auto i = std::make_shared<assets::Image>(); i->width = i->height = textureSize; i->rgba.assign(size_t(textureSize) * textureSize * 4, std::byte{128}); return i; };
    auto colour = picture(), bump = picture(), surface = picture();
    std::vector<float> height(size_t(textureSize) * textureSize, 0.0F);
    std::vector<uint8_t> filled(height.size(), 0);
    const auto byte = [](float v) { return uint8_t(std::clamp(v, 0.0F, 1.0F) * 255 + 0.5F); };
    using marks::srgb;
    const float texel = of.metres / float(textureSize);
    // Rows of stitches: raised thread every few millimetres, in a groove.
    const auto stitches = [&](float off, float run, float pitch) { const float line = std::exp(-std::pow(off / 0.0008F, 2.0F)); return line * (0.35F + 0.65F * ease(-0.2F, 0.5F, std::sin(run / pitch * glm::two_pi<float>()))); };
    struct Look { vec3 colour; float height, rough; };
    const auto paint = [&](vec3 p, vec2 lie, const Inside& e, size_t part, float seam) {
        Look o{g.colour[0], 0, g.rough};
        const vec3 q(lie * 1.0F, float(part) * 3.0F + float(g.seed));
        const float big = marks::cloud(q * 9.0F, 3, g.seed), small = marks::cloud(q * 160.0F, 3, g.seed + 5), yarn = noise(vec3(lie.x * 900, lie.y * 60, q.z), g.seed + 9);
        if (g.pattern == "camo") {
            const float a = marks::cloud(vec3(lie.x * 9, lie.y * 15, q.z), 3, g.seed + 20), b = marks::cloud(vec3(lie.x * 11, lie.y * 18, q.z + 5), 3, g.seed + 30), c = marks::cloud(vec3(lie.x * 16, lie.y * 26, q.z + 9), 3, g.seed + 40);
            const float w = 0.010F;
            o.colour = glm::mix(o.colour, g.colour[1], ease(-w, w, a - 0.04F));
            o.colour = glm::mix(o.colour, g.colour[2], ease(-w, w, b - 0.12F));
            o.colour = glm::mix(o.colour, g.colour[3], ease(-w, w, c - 0.20F));
        } else if (g.pattern == "stripe") { o.colour = glm::mix(o.colour, g.colour[1], ease(-0.0015F, 0.0015F, 0.018F - std::abs(std::abs(seam) - 0.0F))); }
        else if (g.pattern == "heather") {                                       // Fibres of two colours spun together.
            const float fibre = 0.55F * noise(vec3(lie.x * 1300, lie.y * 170, q.z), g.seed + 71) + 0.45F * noise(vec3(lie.x * 260, lie.y * 900, q.z), g.seed + 72) + 0.35F * small;
            o.colour = glm::mix(o.colour, g.colour[1], std::clamp(0.36F + 0.95F * fibre, 0.0F, 1.0F));
        } else if (g.pattern == "hoops") { o.colour = glm::mix(o.colour, g.colour[1], ease(-0.0006F, 0.0006F, std::abs(glm::fract(lie.y / 0.034F) - 0.5F) * 0.034F - 0.0105F)); }
        else if (g.pattern == "pinstripe") { o.colour = glm::mix(o.colour, g.colour[1], ease(0.0013F, 0.0006F, std::abs(glm::fract(lie.x / 0.026F) - 0.5F) * 0.026F)); }
        else if (g.pattern == "check") {
            const float a = ease(-0.0004F, 0.0004F, std::abs(glm::fract(lie.x / 0.016F) - 0.5F) * 0.016F - 0.004F), b = ease(-0.0004F, 0.0004F, std::abs(glm::fract(lie.y / 0.016F) - 0.5F) * 0.016F - 0.004F);
            o.colour = glm::mix(o.colour, g.colour[1], 0.5F * (a + b));
        } else if (g.pattern == "plaid") {
            const auto bands = [&](float t, vec3 c) {
                const float at = std::abs(glm::fract(t / 0.092F) - 0.5F) * 0.092F;
                c = glm::mix(c, g.colour[1], 0.85F * ease(0.0186F, 0.0178F, at));
                c = glm::mix(c, g.colour[2], ease(0.0042F, 0.0036F, at));
                return glm::mix(c, g.colour[3], ease(0.0014F, 0.0008F, std::abs(at - 0.030F)));
            };
            const float over = ease(-0.3F, 0.3F, std::sin((lie.x + lie.y) * 2600.0F));                       // Warp and weft each show half.
            o.colour = glm::mix(bands(lie.x, o.colour), bands(lie.y, o.colour), 0.5F + 0.22F * (over - 0.5F));
        } else if (g.pattern == "dots") {
            const vec2 c = lie / 0.021F, r = glm::fract(vec2(c.x + 0.5F * std::fmod(std::abs(std::floor(c.y)), 2.0F), c.y)) - 0.5F;
            o.colour = glm::mix(o.colour, g.colour[1], ease(0.0040F, 0.0034F, glm::length(r) * 0.021F));
        } else if (g.pattern == "tiedye") {
            const vec2 c(p.x * (part % 2 == 0 ? 1.0F : -1.0F) - 0.02F, p.y - (top ? 1.20F : 0.70F));
            const float r = glm::length(c), turn = std::atan2(c.y, c.x) / glm::two_pi<float>(), wave = turn * 3 + r * 9.0F + 0.55F * marks::cloud(q * 13.0F, 4, g.seed + 74), w = glm::fract(wave) * 4.0F;
            const size_t a = size_t(w) % 4;
            o.colour = glm::mix(g.colour[a], g.colour[(a + 1) % 4], ease(0.35F, 1.0F, w - std::floor(w)));
            o.colour = glm::mix(o.colour, vec3(0.70F), 0.55F * ease(0.30F, 0.62F, marks::cloud(vec3(lie * 34.0F, 2), 4, g.seed + 75)));
        } else if (g.pattern == "floral") {
            for (uint32_t layer = 0; layer < 2; ++layer) {
                const float size = layer == 0 ? 0.052F : 0.030F;
                const auto f = marks::spots(vec3(lie / size, 0.5F + float(layer) * 7), g.seed + 80 + layer);
                const vec2 d(f.to.x, f.to.y);
                const float r = glm::length(d) * size, a = std::atan2(d.y, d.x) + marks::unit(f.id * 3U) * 6.28F, petal = size * (0.20F + 0.12F * std::abs(std::cos(a * 2.5F)));
                if (marks::unit(f.id * 5U) < 0.30F) { continue; }
                o.colour = glm::mix(o.colour, g.colour[layer == 0 ? 1 : 2] * (0.75F + 0.35F * r / petal), ease(petal, petal - 0.0010F, r));
                o.colour = glm::mix(o.colour, g.colour[3], ease(size * 0.085F, size * 0.065F, r));
            }
        } else if (g.pattern == "leopard") {
            const auto f = marks::spots(vec3(lie / 0.026F, 0.5F) + 0.18F * noise(vec3(lie * 90.0F, 1), g.seed + 84), g.seed + 85);
            const float r = f.near + 0.10F * noise(vec3(lie * 210.0F, 3), g.seed + 86), a = std::atan2(f.to.y, f.to.x) + marks::unit(f.id) * 6.28F, broken = ease(-0.75F, -0.45F, std::cos(a * 2) + 0.4F * std::cos(a * 3));
            o.colour = glm::mix(o.colour, g.colour[2], ease(0.30F, 0.26F, r));
            o.colour = glm::mix(o.colour, g.colour[1], ease(0.40F, 0.36F, r) * ease(0.22F, 0.26F, r) * broken);
        } else if (g.pattern == "ombre") { const float low = top ? (g.whole ? 0.86F : g.hem) : std::max(g.leg, 0.1F), high2 = top ? 1.42F : g.waist; o.colour = glm::mix(g.colour[1], g.colour[0], ease(low, high2, p.y + 0.03F * big)); }
        else if (g.pattern == "block") { const float edge2 = top ? p.y - 1.345F + 0.10F * std::abs(p.x) : 0.030F - std::abs(seam); o.colour = glm::mix(o.colour, g.colour[1], ease(-0.0005F, 0.0005F, edge2)); o.height += 0.0004F * std::exp(-std::pow(edge2 / 0.0012F, 2.0F)); if (e.sleeve < 9 && g.sleeve > 0 && part >= 2) { o.colour = g.colour[2]; } }
        else if (g.pattern == "chevron") { const float w = lie.y + 0.6F * std::abs(glm::fract(lie.x / 0.05F) - 0.5F) * 0.05F; o.colour = glm::mix(o.colour, g.colour[1], ease(-0.0005F, 0.0005F, std::abs(glm::fract(w / 0.028F) - 0.5F) * 0.028F - 0.007F)); }
        else if (g.pattern == "wash") { o.colour = glm::mix(o.colour, g.colour[1], ease(-0.10F, 0.45F, marks::cloud(q * 22.0F, 5, g.seed + 88) + 0.25F * small)); }
        else if (g.pattern == "denim") {
            // Rubbed pale over the thighs, the seat and the knees; creases fan out from the hip; every slub shows.
            const float front = part % 2 == 0 ? 1.0F : 0.0F, x = lie.x, y = p.y;
            float fade = front * std::exp(-std::pow(x / 0.075F, 2.0F)) * ease(0.42F, 0.60F, y) * ease(0.90F, 0.80F, y) + (1 - front) * 0.8F * std::exp(-std::pow(x / 0.08F, 2.0F) - std::pow((y - 0.86F) / 0.07F, 2.0F)) + 0.55F * front * std::exp(-std::pow(x / 0.06F, 2.0F) - std::pow((y - 0.50F) / 0.06F, 2.0F));
            fade += front * 0.5F * std::max(0.0F, std::sin((y - 0.25F * std::abs(x)) * 150.0F + 2 * big)) * ease(0.93F, 0.90F, y) * ease(0.80F, 0.86F, y);
            fade = std::clamp(fade * g.worn * 1.6F + 0.25F * big * g.worn, 0.0F, 1.0F);
            o.colour = glm::mix(g.colour[0], g.colour[1], fade) * (1 + 0.22F * yarn + 0.10F * noise(vec3(lie.x * 60, lie.y * 1400, q.z), 3));
        }
        o.colour *= 1 + 0.05F * big + 0.05F * small + 0.05F * yarn;
        o.colour *= 1 - 0.10F * g.worn * ease(0.1F, 0.6F, big);
        if (g.worn > 0.4F && g.pattern != "denim") {
            // Worn for days: dust and sweat in blotches, more at the hem and the neck, and the creases of being sat in.
            const float amount = (g.worn - 0.4F) / 0.6F, stain = marks::cloud(q * 6.5F, 5, g.seed + 60), blot = marks::cloud(q * 27.0F, 4, g.seed + 61);
            const float dirt = amount * std::clamp(0.70F * ease(0.0F, 0.5F, stain + 0.40F * blot) + 0.45F * ease(0.11F, 0.0F, e.hem) * (0.6F + 0.9F * blot) + 0.35F * ease(0.05F, 0.0F, e.neck), 0.0F, 1.0F);
            o.colour = glm::mix(o.colour, o.colour * vec3(0.55F, 0.45F, 0.34F) + vec3(0.012F, 0.009F, 0.006F), 0.72F * dirt);
            const float crease = 1 - std::min(1.0F, std::abs(marks::cloud(q * 13.0F, 3, g.seed + 62)) * 6.0F);
            o.height += amount * (0.0008F * crease * crease + 0.0010F * marks::cloud(q * 42.0F, 3, g.seed + 63));
            o.colour *= 1 - 0.07F * amount * crease;
        }
        // What the cloth is made with.
        if (!g.relief.empty()) {
            const float x = lie.x, y = lie.y, tau = glm::two_pi<float>();
            float dark = 0;
            if (g.relief == "corduroy") { const float w = std::pow(std::abs(std::cos(x * 0.5F * tau / 0.0034F)), 0.7F); o.height += 0.0011F * w; dark = 0.42F * (1 - w); }
            else if (g.relief == "ribbed") { const float w = 0.5F + 0.5F * std::cos(x * tau / 0.0046F); o.height += 0.0008F * std::sqrt(w); dark = 0.26F * (1 - w); }
            else if (g.relief == "waffle") { const float w = std::max(std::abs(std::cos(x * 0.5F * tau / 0.0036F)), std::abs(std::cos(y * 0.5F * tau / 0.0036F))); o.height += 0.00075F * std::pow(w, 3.0F); dark = 0.34F * (1 - w * w); }
            else if (g.relief == "cable") {                                       // Ropes of stitches cross over each other, with purl between.
                const float c = x / 0.046F, in2 = (glm::fract(c) - 0.5F) * 0.046F, turn = y * tau / 0.058F, s1 = 0.0072F * std::sin(turn), s2 = -s1, over2 = std::cos(turn);
                const float r1 = std::sqrt(std::max(0.0F, 1 - std::pow((in2 - s1) / 0.0066F, 2.0F))), r2 = std::sqrt(std::max(0.0F, 1 - std::pow((in2 - s2) / 0.0066F, 2.0F)));
                const float rope = std::max(r1 * (1.0F + 0.35F * over2), r2 * (1.0F - 0.35F * over2)), stitch = std::abs(std::sin(y * tau / 0.0062F + 260.0F * (r1 > r2 ? in2 - s1 : in2 - s2)));
                const float purl = 0.35F * std::abs(std::sin(y * tau / 0.0048F)) * std::abs(std::cos(x * 0.5F * tau / 0.0050F));
                o.height += rope > 0.02F ? 0.0036F * rope + 0.0006F * stitch : 0.0010F * purl;
                dark = rope > 0.02F ? 0.30F * (1 - rope) + 0.14F * (1 - stitch) : 0.30F - 0.22F * purl;
            } else if (g.relief == "mesh") { const vec2 c(x / 0.0034F, y / 0.0030F), r = glm::fract(vec2(c.x + 0.5F * std::fmod(std::abs(std::floor(c.y)), 2.0F), c.y)) - 0.5F; const float hole = ease(0.36F, 0.22F, glm::length(r)); o.height -= 0.0006F * hole; dark = 0.62F * hole; }
            else if (g.relief == "pique") { const vec2 c(x / 0.0021F, y / 0.0017F), r = glm::fract(vec2(c.x + 0.5F * std::fmod(std::abs(std::floor(c.y)), 2.0F), c.y)) - 0.5F; const float dip = ease(0.42F, 0.15F, glm::length(r)); o.height -= 0.00035F * dip; dark = 0.20F * dip; }
            else if (g.relief == "stockinette") { const float c = x / 0.0030F, side3 = std::abs(glm::fract(c) - 0.5F) * 2, row = glm::fract(y / 0.0023F + 0.75F * side3), loop = std::sin(row * 3.14159F) * std::sin(std::clamp(side3, 0.02F, 0.98F) * 3.14159F); o.height += 0.0006F * loop; dark = 0.30F * (1 - loop); }
            else if (g.relief == "terry") { const float w = marks::cloud(q * 620.0F, 2, g.seed + 91); o.height += 0.0010F * w; dark = 0.16F * std::max(0.0F, -w) * 2; }
            else if (g.relief == "slub") { const float w = noise(vec3(x * 60, y * 1100, 1), 92) * 0.6F + noise(vec3(x * 1100, y * 60, 2), 93) * 0.6F; o.height += 0.00022F * w; dark = 0.10F * w; }
            else if (g.relief == "quilt") { const float a = std::abs(glm::fract((x + y) / 0.062F) - 0.5F) * 0.062F, b = std::abs(glm::fract((x - y) / 0.062F) - 0.5F) * 0.062F, line = std::min(a, b); o.height += 0.0042F * std::sqrt(std::min(1.0F, line / 0.016F)); dark = 0.30F * std::exp(-line / 0.0012F); }
            o.colour *= 1 - std::clamp(dark, 0.0F, 0.8F);
        }
        // Creases where a body bends and where cloth is pulled: they run out from between the legs and from under the arms, and ring the
        // waist, the knees and the elbows. Fine and shallow on tight cloth, broad and deep on loose.
        if (g.crease > 0 && g.kind != Garment::Kind::sock) {
            const float tight = ease(0.03F, -0.03F, g.ease), deep = g.crease * glm::mix(0.0024F, 0.00085F, tight), fine = glm::mix(1.0F, 2.0F, tight), x = std::abs(p.x), side2 = p.x > 0 ? 0.0F : 40.0F, back = part % 2 == 1 && part < 4 ? 1.0F : 0.0F;
            const auto fold = [&](float across, float run2, uint32_t s) { const float w = 1 - std::abs(noise(vec3(across, run2, side2 + q.z), g.seed + s)) * 1.7F; return ease(0.0F, 1.0F, std::max(w, 0.0F)); };     // Round on top: cloth folds over, it is not carved.
            const auto rays = [&](vec2 from, float reach2, float many, uint32_t s) {
                const vec2 d(x - from.x, p.y - from.y);
                const float r = glm::length(d);
                return r > reach2 * 2.6F ? 0.0F : std::exp(-std::pow(r / reach2, 2.0F)) * ease(0.018F, 0.058F, r) * fold(std::atan2(d.y, d.x) * many * glm::mix(1.0F, 1.25F, tight) + 0.9F * noise(vec3(d * 26.0F, side2), g.seed + s + 9), r * 17, s) * ease(-0.55F, 0.25F, noise(vec3(d * 19.0F, side2 + 4), g.seed + s + 5));
            };
            const auto rings = [&](float away, float wide2, uint32_t s) { return std::abs(away) > wide2 * 2.6F ? 0.0F : std::exp(-std::pow(away / wide2, 2.0F)) * fold(away * 42 * fine + 0.6F * noise(vec3(lie.x * 14, 0, side2), 5), lie.x * 8, s); };
            float w = 0;
            if (bottoms || g.whole) {
                w += (1 - 0.35F * back) * (1 - 0.7F * tight) * rays({0.038F, inside.crotch + 0.012F}, 0.085F, 2.6F, 201);
                w += back * 0.7F * rays({0.075F, inside.crotch + 0.004F}, 0.060F, 2.0F, 202);
                if (g.leg < 0.44F && !g.whole) { w += 0.9F * rings(p.y - 0.49F, 0.050F, 203) * (0.45F + 0.55F * back); }
                if (g.leg < 0.25F && g.ease > 0) { w += 1.1F * rings(e.hem - 0.035F, 0.045F, 204); }
            }
            if (top) {
                w += 0.60F * rays({0.150F, 1.352F}, glm::mix(0.095F, 0.050F, tight), 2.0F, 205);
                w += 0.55F * rings(p.y - (g.whole ? 1.075F : 1.085F), 0.045F, 206) * ease(0.03F, 0.12F, x);
                // Loose cloth hangs from the chest and the shoulder blades in long soft folds, no two alike.
                if (const float loose = ease(0.04F, 0.13F, g.ease) * (1 - tight); loose > 0 && part < 2 && !g.whole) { const float lean3 = 0.35F * noise(vec3(lie.x * 5, p.y * 3, side2 + 7), g.seed + 31), long2 = fold(lie.x * 13 + lean3 * 9 + (1.2F - p.y) * (p.x > 0 ? 1.6F : -1.6F), p.y * 2.2F, 209); w += 0.85F * loose * long2 * ease(1.30F, 1.12F, p.y) * ease(0.004F, 0.045F, x) * ease(-0.45F, 0.35F, noise(vec3(lie.x * 7, p.y * 4, side2), g.seed + 33)); }
                if (g.sleeve > 0.32F && part >= 2) { const float t = glm::dot(vec3(x, p.y, p.z) - inside.shoulder, inside.arm); w += 1.1F * rings(t - 0.275F, 0.050F, 207) + 0.8F * rings(t - g.sleeve + 0.05F, 0.035F, 208); }
            }
            o.height += deep * w;
            o.colour *= 1 - 0.05F * std::min(w, 1.0F);
        }
        // Seams at the sides, hems, and the binding of neck and arms.
        const float run = lie.y, groove = std::exp(-std::pow(seam / 0.0011F, 2.0F));
        o.height -= 0.0006F * groove;
        o.height += 0.0003F * std::exp(-std::pow(seam / 0.005F, 2.0F));
        o.colour *= 1 - 0.35F * groove;
        // Cloth drawn up along its seams.
        o.height += 0.0005F * std::exp(-std::abs(seam) / 0.008F) * noise(vec3(run * 110, seam * 40, 2), 11);
        const auto hem = [&](float off, float along, float wide) {
            if (off > wide * 2) { return; }
            o.height += 0.0005F * ease(wide + 0.0006F, wide - 0.0006F, off);
            const float s = stitches(off - wide + 0.0016F, along, 0.0032F);
            o.height += 0.00035F * s - 0.0003F * std::exp(-std::pow((off - wide + 0.0016F) / 0.002F, 2.0F));
            o.colour *= 1 - 0.18F * std::exp(-std::pow((off - wide) / 0.0012F, 2.0F));
            if (g.pattern == "denim") { o.colour = glm::mix(o.colour, g.colour[2], 0.8F * s); }
            o.height += 0.0004F * std::exp(-std::abs(off - wide * 0.6F) / 0.012F) * noise(vec3(along * 95, off * 30, 4), 12);
        };
        const float around = lie.x;
        if (!(top && g.yoke > 0)) hem(e.hem, around, g.brief > 0 ? 0.008F : top || g.pattern == "denim" ? 0.020F : 0.022F);
        if (g.piping && g.brief > 0) { o.colour = glm::mix(o.colour, g.colour[1], ease(0.0085F, 0.0078F, e.hem)); }
        if (g.piping && bottoms && g.brief <= 0) { o.colour = glm::mix(o.colour, g.colour[1], ease(0.0042F, 0.0036F, std::abs(std::abs(seam) - 0.006F))); }
        // Buttons down the front.
        if (top && part == 0 && g.placket > 0 && p.y > g.neckFront - g.placket) {
            const float x = std::abs(p.x), on = ease(0.0152F, 0.0146F, x), at2 = (g.neckFront - 0.018F - p.y) / 0.086F, near2 = (glm::fract(at2 + 0.5F) - 0.5F) * 0.086F;
            o.height += 0.0010F * on;
            o.colour *= 1 - 0.34F * std::exp(-std::pow((x - 0.0150F) / 0.0008F, 2.0F));
            if (g.piping) { o.colour = glm::mix(o.colour, g.colour[1], ease(0.0016F, 0.0010F, std::abs(x - 0.0180F))); }
            const float s = stitches(x - 0.0118F, p.y, 0.0032F); o.height += 0.0003F * s;
            const float r = std::hypot(p.x, near2), disc = ease(0.0058F, 0.0054F, r);
            if (at2 > -0.3F && r < 0.009F) {
                const float rim2 = std::exp(-std::pow((r - 0.0047F) / 0.0008F, 2.0F)), hole = ease(0.0009F, 0.0005F, std::hypot(std::abs(p.x) - 0.0013F, std::abs(near2) - 0.0013F));
                o.height += disc * (0.0016F + 0.0005F * rim2) - 0.0012F * hole;
                o.colour = glm::mix(o.colour, (g.piping ? g.colour[1] : o.colour * 0.8F) * (1 - 0.8F * hole), disc);
                o.colour *= 1 - 0.4F * std::exp(-std::pow((r - 0.0064F) / 0.0008F, 2.0F));
            }
        }
        // A number on the back, in tackle twill: raised, stitched round, with a border.
        if (top && part == 1 && g.number >= 0) {
            static constexpr std::array<uint8_t, 10> lit{0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F};
            const bool two = g.number > 9;
            float best = 9;
            for (int digit = 0; digit < (two ? 2 : 1); ++digit) {
                const uint8_t segments = lit[size_t(two ? (digit == 0 ? g.number / 10 % 10 : g.number % 10) : g.number % 10)];
                const vec2 m(-p.x - (two ? (digit == 0 ? -0.058F : 0.058F) : 0.0F), p.y - 1.225F);
                constexpr float w = 0.030F, h = 0.076F;                              // Half the distance of the strokes' middles.
                const std::array<std::array<vec2, 2>, 7> run2{{{vec2(-w, h), vec2(w, h)}, {vec2(w, h), vec2(w, 0)}, {vec2(w, 0), vec2(w, -h)}, {vec2(-w, -h), vec2(w, -h)}, {vec2(-w, 0), vec2(-w, -h)}, {vec2(-w, h), vec2(-w, 0)}, {vec2(-w, 0), vec2(w, 0)}}};
                for (size_t k = 0; k < 7; ++k) {
                    if ((segments >> k & 1) == 0) { continue; }
                    const vec2 a = run2[k][0], d = run2[k][1] - a, o2 = m - a - d * std::clamp(glm::dot(m - a, d) / glm::dot(d, d), 0.0F, 1.0F), u = glm::abs(o2);
                    best = std::min(best, std::max({u.x, u.y, (u.x + u.y) * 0.78F}) - 0.0135F);    // Corners cut off.
                }
            }
            if (best < 0.02F) {
                o.colour = glm::mix(o.colour, g.colour[2], ease(0.0062F, 0.0056F, best)); o.colour = glm::mix(o.colour, g.colour[1], ease(0.0004F, -0.0004F, best));
                o.height += 0.0007F * ease(0.0064F, 0.0054F, best) + 0.0006F * ease(0.0006F, -0.0006F, best) + 0.0003F * stitches(best + 0.0018F, p.y + p.x, 0.0024F);
            }
        }
        const auto rib = [&](float off, float along, float wide) {
            if (off > wide * 1.6F) { return; }
            const float on = ease(wide + 0.0004F, wide - 0.0004F, off);
            o.height += on * (0.0007F + 0.00025F * std::sin(along * glm::two_pi<float>() / 0.0026F));
            if (g.piping) { o.colour = glm::mix(o.colour, g.colour[1], on); }
            o.colour *= 1 - 0.30F * std::exp(-std::pow((off - wide) / 0.0009F, 2.0F));
        };
        if (top) { const float turn = std::atan2(p.x, p.z - 0.02F) * 0.10F; const bool sleek = g.ease < 0 || g.collar > 0; if (sleek) { hem(e.neck, turn, 0.009F); hem(g.sleeve < 0 ? e.sleeve : 9.0F, p.y, 0.009F); } else { rib(e.neck, turn, 0.015F); if (g.sleeve < 0) { rib(e.sleeve, p.y, 0.012F); } } if (g.sleeve >= 0) { hem(e.sleeve, around, 0.020F); if (g.piping) { o.colour = glm::mix(o.colour, g.colour[1], ease(0.0015F, 0.0008F, std::abs(e.sleeve - 0.024F))); } } }
        // Tailoring: a sewn edge is a step in the cloth with a groove along it and one or two rows of thread beside it.
        const auto sewn = [&](float off, float along, float up, int threads) {        // off: metres across the edge, above zero on the upper cloth.
            if (std::abs(off) > 0.014F) { return; }
            o.height += up * ease(-0.0006F, 0.0008F, off) * ease(0.014F, 0.006F, off);
            o.colour *= 1 - 0.46F * std::exp(-std::pow((off + 0.0003F) / 0.0010F, 2.0F)) - 0.10F * std::exp(-std::pow((off + 0.0030F) / 0.0030F, 2.0F));
            for (int k = 0; k < threads; ++k) { const float s = stitches(off - 0.0022F - 0.0055F * float(k), along, 0.0030F); o.height += 0.0003F * s; o.colour = glm::mix(o.colour, g.pattern == "denim" ? g.colour[2] : o.colour * 1.35F + 0.004F, (g.pattern == "denim" ? 0.75F : 0.45F) * s); }
        };
        if (bottoms && !g.band && g.ease > -0.02F) {
            const float x = std::abs(p.x), low = e.waist, turn = std::atan2(p.x, p.z - 0.02F) * 0.14F; const bool behind2 = part % 2 == 1; const int rows2 = g.pattern == "denim" ? 2 : 1;
            sewn(0.038F - low, turn, 0.0009F, 1);                                      // The waistband.
            if (low < 0.046F) { for (const float at2 : behind2 ? std::array<float, 2>{0.0F, 0.085F} : std::array<float, 2>{0.075F, 0.075F}) { const float w = std::abs(x - at2) - 0.0050F; if (w < 0.004F) { o.height += 0.0016F * ease(0.0006F, -0.0006F, w) * ease(0.046F, 0.044F, low); o.colour *= 1 - 0.45F * std::exp(-std::pow(w / 0.0009F, 2.0F)) - 0.20F * std::exp(-std::pow((low - 0.044F) / 0.0012F, 2.0F)) * ease(0.001F, -0.001F, w); } } }
            if (!behind2) {
                const float drop = low - 0.038F;
                if (drop > 0) {
                    // The fly folds over to one side and curves in at its foot; the seam runs on down the middle.
                    const float wide = 0.034F * std::sqrt(std::max(0.0F, 1 - std::pow(std::max(0.0F, (drop - 0.075F) / 0.045F), 2.0F)));
                    if (drop < 0.120F && p.x > 0.004F) { const float s = stitches(p.x - wide, drop, 0.0030F) + (rows2 == 2 ? stitches(p.x - wide + 0.0055F, drop, 0.0030F) : 0.0F); o.height += 0.0004F * s; o.colour = glm::mix(o.colour, g.pattern == "denim" ? g.colour[2] : o.colour * 1.35F + 0.004F, 0.6F * std::min(s, 1.0F)); }
                    if (x < 0.02F && drop < 0.17F) { sewn(p.x, drop, 0.0010F, 0); }
                    // Slant or scooped pockets at the hips.
                    const float reach = 0.150F, part2 = drop / reach, mouth = rows2 == 2 ? 0.082F + 0.062F * std::pow(std::clamp(part2 / 0.62F, 0.0F, 1.0F), 2.2F) : 0.094F + 0.050F * part2;
                    if (part2 < (rows2 == 2 ? 0.62F : 1.0F)) { sewn(mouth - x, drop, 0.0011F, rows2); }
                } else if (x < 0.012F) { const float r = std::hypot(p.x - 0.004F, low - 0.019F), disc = ease(0.0085F, 0.0080F, r); o.height += disc * 0.0020F; o.colour = glm::mix(o.colour, rows2 == 2 ? vec3(0.30F, 0.22F, 0.13F) : o.colour * 0.55F, disc); o.colour *= 1 - 0.4F * std::exp(-std::pow((r - 0.0090F) / 0.0010F, 2.0F)); }
            } else {
                const float drop = low - 0.038F;
                if (rows2 == 2) {                                                      // Jeans: a yoke, and patch pockets that end in a point.
                    sewn(0.030F + 0.030F * (1 - std::min(1.0F, x / 0.14F)) - drop, x, 0.0009F, 2);
                    const vec2 m(x - 0.086F, drop - 0.082F); const float half2 = 0.064F - 0.10F * std::max(0.0F, m.y) * 0.5F, foot = 0.128F + 0.016F * (1 - std::abs(m.x) / 0.064F), in2 = std::min({half2 - std::abs(m.x), m.y, foot - m.y}); sewn(in2, m.x + m.y, 0.0013F, 2);
                    if (in2 > 0 && m.y < 0.012F) { const float s = stitches(m.y - 0.011F, m.x, 0.0030F); o.colour = glm::mix(o.colour, g.colour[2], 0.7F * s); }
                } else if (x > 0.036F && x < 0.136F) {                                    // Trousers: a welt, with a button.
                    const vec2 m(x - 0.086F, drop - 0.070F); const float in2 = std::min(0.048F - std::abs(m.x), 0.0065F - std::abs(m.y)); sewn(in2, m.x, 0.0008F, 0); o.colour *= 1 - 0.5F * std::exp(-std::pow(m.y / 0.0007F, 2.0F)) * ease(0.0F, 0.002F, in2);
                    const float r = std::hypot(m.x, m.y - 0.018F), disc = ease(0.0058F, 0.0054F, r); o.height += disc * 0.0014F; o.colour = glm::mix(o.colour, o.colour * 0.5F, disc);
                }
            }
        }
        if (top && g.pocket && part == 0 && p.x > 0.02F) {
            const vec2 m(p.x - 0.082F, 1.330F - p.y); const float foot = 0.112F - 0.014F * std::abs(m.x) / 0.050F, in2 = std::min({0.050F - std::abs(m.x), m.y, foot - m.y}); sewn(in2, m.x + m.y, 0.0009F, 1);
            if (in2 > 0) { const float s = stitches(m.y - 0.020F, m.x, 0.0030F); o.height += 0.0003F * s; o.colour *= 1 + 0.25F * s; }
        }
        if (bottoms && g.band) {
            const float wide = 0.036F, on = ease(wide + 0.0006F, wide - 0.0006F, e.waist);
            o.height += on * (0.0010F + 0.0007F * std::sin(around * glm::two_pi<float>() / 0.0065F + 1.5F * noise(vec3(around * 40, 1, 1), 2)) * ease(0, 0.004F, e.waist) * ease(wide, wide - 0.004F, e.waist));
            o.colour *= 1 - 0.30F * std::exp(-std::pow((e.waist - wide) / 0.0012F, 2.0F));
            o.height += (1 - on) * 0.0012F * std::exp(-(e.waist - wide) / 0.03F) * std::sin(around * glm::two_pi<float>() / 0.016F + 3 * noise(vec3(around * 20, 2, 1), 4));   // Gathers.
        }
        if (g.yoke > 0) {                                                        // Doubled cloth, sewn on flat: a ridge at its edge, the panel below drawn up a little.
            const float off = bottoms ? e.waist : e.hem, on = ease(g.yoke + 0.0006F, g.yoke - 0.0006F, off), beside = off - g.yoke;
            o.height += 0.0007F * on - 0.0004F * std::exp(-std::pow(beside / 0.0012F, 2.0F)) + (1 - on) * 0.00018F * std::exp(-std::max(beside, 0.0F) / 0.006F) * noise(vec3(around * 90, 2, 1), 4);
            o.colour *= 1 - 0.26F * std::exp(-std::pow(beside / 0.0010F, 2.0F));
            if (bottoms) { const float middle = std::abs(p.x), line = std::exp(-std::pow(middle / 0.0009F, 2.0F)) * (1 - on); o.height -= 0.0005F * line; o.colour *= 1 - 0.22F * line; }
        }
        if (g.kind == Garment::Kind::sock) { rib(e.hem, around, 0.05F); }
        // A print of our own: a rising sun over a running track, faded into the cloth.
        if (top && part == 0 && !g.print.empty()) {
            const vec2 m(lie.x / 1.5F, (p.y - 1.225F) / 1.5F);
            float ink = 0;
            const float r = glm::length(m - vec2(0, 0.012F));
            if (m.y > 0.001F) { const float slit = (0.05F - m.y) * 0.075F, near2 = std::abs(std::fmod(m.y + 0.0005F, 0.0100F) - 0.005F); ink = ease(0.0006F, -0.0006F, r - 0.052F) * ease(-0.0004F, 0.0004F, near2 - std::max(slit, -0.001F)); }
            for (int k = 0; k < 4; ++k) { const float bow = -0.004F - 0.011F * float(k) - 0.35F * m.x * m.x * (1 + 0.3F * float(k)); ink = std::max(ink, ease(0.0008F, -0.0008F, std::abs(m.y - bow) - 0.0028F) * ease(0.102F - 0.006F * float(k), 0.098F - 0.006F * float(k), std::abs(m.x))); }
            const float crack = ease(-0.25F, 0.15F, marks::cloud(q * 420.0F, 3, 44)) * (1 - 0.55F * ease(0.0F, 0.5F, marks::cloud(q * 60.0F, 2, 45)));
            const vec3 dye = m.y > 0.001F ? glm::mix(g.colour[1], g.colour[2], ease(0.0F, 0.055F, m.y)) : g.colour[3];
            o.colour = glm::mix(o.colour, dye, ink * (0.45F + 0.5F * crack));
        }
        o.height += 0.00012F * small;
        o.rough = std::clamp(g.rough + 0.05F * small, 0.05F, 1.0F);
        return o;
    };
    jobs.parallelFor((of.panel.size() + 63) / 64, [&](size_t run) {
        for (size_t t = run * 64; t < std::min((run + 1) * 64, of.panel.size()); ++t) {
            std::array<vec2, 3> at{}, lie{}, beyond{};
            std::array<vec3, 3> p{};
            std::array<float, 3> s{}, ar{}, le{};
            const size_t part = of.panel[t];
            for (size_t k = 0; k < 3; ++k) { const auto& c = of.corners[t * 3 + k]; at[k] = c.uv * float(textureSize) - 0.5F; lie[k] = c.lie; beyond[k] = c.beyond; p[k] = c.at; s[k] = c.seam; ar[k] = c.arm; le[k] = c.leg; }
            const vec2 e1 = at[1] - at[0], e2 = at[2] - at[0];
            const float area = e1.x * e2.y - e1.y * e2.x;
            if (std::abs(area) < 1e-7F) { continue; }
            const auto lo = glm::max(glm::floor(glm::min(at[0], glm::min(at[1], at[2])) - 1.5F), vec2(0)), hi = glm::min(glm::ceil(glm::max(at[0], glm::max(at[1], at[2])) + 1.5F), vec2(float(textureSize - 1)));
            const float slack = 1.2F / std::sqrt(std::abs(area));
            const bool sewn = top && g.sleeve >= 0 && std::min({ar[0], ar[1], ar[2]}) < 0.75F && std::max({ar[0], ar[1], ar[2]}) > 0.25F;       // The seam of a sleeve, and how far it is.
            const float armStep = sewn ? glm::length(vec2((ar[1] - ar[0]) * e2.y - (ar[2] - ar[0]) * e1.y, (ar[2] - ar[0]) * e1.x - (ar[1] - ar[0]) * e2.x)) / std::abs(area) / texel : 0.0F;
            for (int y = int(lo.y); y <= int(hi.y); ++y) {
                for (int x = int(lo.x); x <= int(hi.x); ++x) {
                    const vec2 o = vec2(x, y) - at[0];
                    const float b = (o.x * e2.y - o.y * e2.x) / area, c = (e1.x * o.y - e1.y * o.x) / area, a = 1 - b - c;
                    const size_t cellAt = size_t(y) * textureSize + size_t(x);
                    const bool within = a >= -1e-3F && b >= -1e-3F && c >= -1e-3F;
                    if (a < -slack || b < -slack || c < -slack || (!within && filled[cellAt])) { continue; }
                    const vec3 spotAt = p[0] * a + p[1] * b + p[2] * c;
                    const float ax = ar[0] * a + ar[1] * b + ar[2] * c;
                    const bool over = sewn && (ax > 0.5F) != (part >= 2);
                    Look l = paint(spotAt, over ? beyond[0] * a + beyond[1] * b + beyond[2] * c : lie[0] * a + lie[1] * b + lie[2] * c, inside(spotAt, ax, le[0]), !over ? part : part >= 2 ? 0 : spotAt.x >= 0 ? 2 : 3, over ? 9.0F : s[0] * a + s[1] * b + s[2] * c);
                    if (sewn) { const float off = (ax - 0.5F) / std::max(armStep, 6.0F), groove = std::exp(-std::pow(off / 0.0010F, 2.0F)); l.height += 0.0004F * std::exp(-std::pow(off / 0.0045F, 2.0F)) - 0.0007F * groove; l.colour *= 1 - 0.32F * groove; }
                    height[cellAt] = l.height;
                    filled[cellAt] = within ? 2 : 1;
                    auto* rgb = reinterpret_cast<uint8_t*>(&colour->rgba[cellAt * 4]);
                    for (int k = 0; k < 3; ++k) { rgb[k] = byte(srgb(l.colour[k])); }
                    rgb[3] = 255;
                    auto* m = reinterpret_cast<uint8_t*>(&surface->rgba[cellAt * 4]);
                    m[0] = 255; m[1] = byte(l.rough); m[2] = 0; m[3] = 255;
                }
            }
        }
    });
    jobs.parallelFor(textureSize, [&](size_t y) {
        for (size_t x = 0; x < textureSize; ++x) {
            const size_t at = y * textureSize + x;
            auto* out = reinterpret_cast<uint8_t*>(&bump->rgba[at * 4]);
            out[0] = out[1] = 128; out[2] = out[3] = 255;
            if (!filled[at] || x == 0 || y == 0 || x + 1 == textureSize || y + 1 == textureSize) { continue; }
            const auto h = [&](size_t i) { return filled[i] ? height[i] : height[at]; };
            const vec3 v = glm::normalize(vec3((h(at - 1) - h(at + 1)) / (2 * texel), (h(at + textureSize) - h(at - textureSize)) / (2 * texel), 1.0F));
            out[0] = byte(v.x * 0.5F + 0.5F); out[1] = byte(v.y * 0.5F + 0.5F); out[2] = byte(v.z * 0.5F + 0.5F);
        }
    });
    if (char tell[260]{}; [&] { size_t got = 0; return getenv_s(&got, tell, sizeof tell, "HUMAN_TELL") == 0 && got > 4; }()) {     // For looking at: the maps as they are.
        if (std::FILE* out = nullptr; fopen_s(&out, (std::string(tell) + ".corners.txt").c_str(), "wb") == 0 && out) { for (size_t t = 0; t < of.panel.size(); ++t) { for (size_t k = 0; k < 3; ++k) { const auto& c = of.corners[t * 3 + k]; std::fprintf(out, "%d %.6f %.6f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n", int(of.panel[t]), double(c.uv.x), double(c.uv.y), double(c.lie.x), double(c.lie.y), double(c.at.x), double(c.at.y), double(c.at.z), double(c.seam), double(c.arm)); } } std::fclose(out); }
        for (const auto& [what, map] : {std::pair{"colour", colour}, std::pair{"bump", bump}}) { if (std::FILE* out = nullptr; fopen_s(&out, (std::string(tell) + "." + what + ".ppm").c_str(), "wb") == 0 && out) { std::fprintf(out, "P6 %d %d 255\n", int(textureSize), int(textureSize)); for (size_t i = 0; i + 3 < map->rgba.size(); i += 4) { std::fwrite(&map->rgba[i], 1, 3, out); } std::fclose(out); } }
    }
    made.albedo = colour;
    made.normal = bump;
    made.roughnessMap = made.metallicMap = surface;
    return made;
}

void hideSkin(const Atlas& atlas, const std::vector<uint8_t>& hidden, assets::Mesh& figure) {
    std::vector<uint32_t> kept;
    kept.reserve(figure.indices.size());
    const auto gone = [&](uint32_t i) { return i < atlas.cornerVertex.size() && (hidden[atlas.cornerVertex[i]] & 1) != 0; };
    for (size_t i = 0; i < figure.indices.size(); i += 3) { if (!(gone(figure.indices[i]) && gone(figure.indices[i + 1]) && gone(figure.indices[i + 2]))) { kept.insert(kept.end(), {figure.indices[i], figure.indices[i + 1], figure.indices[i + 2]}); } }
    figure.indices = std::move(kept);
    for (size_t i = 0; i < std::min(figure.vertices.size(), atlas.cornerVertex.size()); ++i) { if (const auto s = sunk(hidden[atlas.cornerVertex[i]])) { figure.vertices[i].position -= figure.vertices[i].normal * (sinkStep * float(s)); } }
}

Garment readGarment(const nlohmann::json& j) {
    Garment g;
    const auto take = [&](const char* key, auto& into) { if (j.contains(key)) { j.at(key).get_to(into); } };
    const std::string kind = j.value("kind", "top");
    g.kind = kind == "bottoms" ? Garment::Kind::bottoms : kind == "sock" ? Garment::Kind::sock : Garment::Kind::top;
    take("name", g.name); take("neckFront", g.neckFront); take("neckBack", g.neckBack); take("neckHalf", g.neckHalf); take("sleeve", g.sleeve); take("strap", g.strap); take("armhole", g.armhole);
    take("hem", g.hem); take("racer", g.racer); take("whole", g.whole); take("placket", g.placket); take("collar", g.collar); take("pocket", g.pocket); take("brief", g.brief); take("seat", g.seat); take("dip", g.dip); take("yoke", g.yoke); take("scoop", g.scoop); take("slant", g.slant); take("relief", g.relief); take("number", g.number); take("piping", g.piping); take("crease", g.crease);
    take("waist", g.waist); take("leg", g.leg); take("ease", g.ease); take("limbEase", g.limbEase); take("hang", g.hang); take("flare", g.flare); take("band", g.band);
    take("thick", g.thick); take("hemThick", g.hemThick); take("bend", g.bend); take("sway", g.sway); take("weave", g.weave); take("pattern", g.pattern); take("print", g.print);
    take("rough", g.rough); take("sheen", g.sheen); take("worn", g.worn); take("weaveTile", g.weaveTile); take("weaveDetail", g.weaveDetail); take("seed", g.seed);
    if (g.sleeve < 0) { g.strap = std::max(g.strap, g.neckHalf * 1.10F + 0.018F); }     // Any narrower and a strap is cut through where it crosses the shoulder.
    if (g.whole && g.brief <= 0) { g.brief = 0.93F; }
    // `fit`, from -1 a size or two too small to 1 far too large: room, and with it the length of hem and sleeve.
    if (const float fit = j.value("fit", 0.0F); fit != 0) {
        const float more = std::max(fit, 0.0F), less = std::max(-fit, 0.0F);
        g.ease += 0.26F * more - (g.ease + 0.05F) * less; g.limbEase += 0.17F * more - (g.limbEase + 0.04F) * less;
        g.hang = glm::mix(g.hang, 0.95F, more) * (1 - less);
        if (g.kind == Garment::Kind::top && !g.whole) { g.hem -= 0.07F * more; if (g.sleeve > 0 && g.sleeve < 0.40F) { g.sleeve += 0.075F * more - 0.03F * less; } }
        if (g.kind == Garment::Kind::bottoms && g.leg > 0.3F && g.brief <= 0) { g.leg -= 0.06F * more; }
    }
    // `long` and `sleeves`: from the shortest there is (-1) over as cut (0) to the longest (1).
    if (const float l = std::clamp(j.value("long", 0.0F), -1.0F, 1.0F); l != 0 && !g.whole) {
        if (g.kind == Garment::Kind::top) { g.hem = l < 0 ? glm::mix(g.hem, std::max(g.hem, 1.165F), -l) : glm::mix(g.hem, std::min(g.hem, 0.862F), l); }
        if (g.kind == Garment::Kind::bottoms && g.brief <= 0) { g.leg = l < 0 ? glm::mix(g.leg, std::max(g.leg, 0.80F), -l) : glm::mix(g.leg, std::min(g.leg, 0.075F), l); }
    }
    if (const float l = std::clamp(j.value("sleeves", 0.0F), -1.0F, 1.0F); l != 0 && g.sleeve > 0) { g.sleeve = l < 0 ? glm::mix(g.sleeve, std::min(g.sleeve, 0.075F), -l) : glm::mix(g.sleeve, std::max(g.sleeve, 0.434F), l); }
    // Lower than this there is a cloth round each leg: a shirt would end as shorts.
    if (g.kind == Garment::Kind::top && !g.whole) { g.hem = std::max(g.hem, 0.862F); }
    if (j.contains("colour")) { size_t k = 0; for (const auto& c : j.at("colour")) { if (k < 4) { g.colour[k++] = {c.at(0).get<float>(), c.at(1).get<float>(), c.at(2).get<float>()}; } } }
    return g;
}

} // namespace engine::human

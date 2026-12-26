#include "human/shapes.hpp"

#include "core/jobs.hpp"
#include "human/hair.hpp"
#include "human/marks.hpp"

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <unordered_map>

namespace engine::human {
namespace {
using glm::vec3;
using marks::ease;

float bump(float x) { return std::exp(-x * x); }

// The face's shapes, each a sum of the atlas's own.
struct Part { const char* name; float amount; };
const std::array<std::vector<Part>, faceCount> faces{{
    {{"x/eye-left-closure", 1}}, {{"x/eye-right-closure", 1}},
    {{"x/eye-left-slit", 1}}, {{"x/eye-right-slit", 1}},
    {{"x/eye-left-opened-up", 1}}, {{"x/eye-right-opened-up", 1}},
    {{"x/eyebrows-left-down", 1}}, {{"x/eyebrows-right-down", 1}},
    {{"x/eyebrows-left-inner-up", 1}}, {{"x/eyebrows-right-inner-up", 1}},
    {{"x/eyebrows-left-up", 0.7F}, {"x/eyebrows-left-extern-up", 0.4F}}, {{"x/eyebrows-right-up", 0.7F}, {"x/eyebrows-right-extern-up", 0.4F}},
    {{"x/mouth-compression", 1}},
    {{"x/mouth-corner-puller", 1}},
    {{"x/mouth-retraction", 0.6F}, {"x/mouth-upward-retraction", 0.5F}},
    {{"x/mouth-pursing", 0.6F}, {"x/mouth-protusion", 0.4F}},
    {{"x/mouth-parling", 1}},
    {{"x/nose-left-elevation", 1}}, {{"x/nose-right-elevation", 1}},
    {{"x/nose-left-dilatation", 1}}, {{"x/nose-right-dilatation", 1}},
    {{"x/neck-platysma", 1}},
}};

// What a limb's joint does, told on the plain body and carried out on this one.
struct Limb {
    vec3 at, up, on;           // The joint, toward it along the first bone and on along the second, on the plain body.
    vec3 out, hinge;           // Out of the bend, and the hinge.
    vec3 bodyOut, bodyHinge;   // The same two on this body.
    float first, second;       // Bone lengths on the plain body.
};
Limb limb(const Atlas& atlas, const Body& body, const std::string& a, const std::string& b, const std::string& c, vec3 fallback) {
    const auto of = [&](const Body& k, vec3& out, vec3& hinge, vec3* up, vec3* on, vec3* at, float* l1, float* l2) {
        const vec3 p = k.joint[size_t(atlas.joint(a))], q = k.joint[size_t(atlas.joint(b))], r = k.joint[size_t(atlas.joint(c))];
        const vec3 u = glm::normalize(q - p), f = glm::normalize(r - q);
        out = u - f;
        out = glm::length(out) > 0.12F ? out : fallback;
        out = glm::normalize(out - u * glm::dot(out, u));
        hinge = glm::normalize(glm::cross(u, out));
        if (up) { *up = u; *on = f; *at = q; *l1 = glm::length(q - p); *l2 = glm::length(r - q); }
    };
    Limb l{};
    of(atlas.plain(), l.out, l.hinge, &l.up, &l.on, &l.at, &l.first, &l.second);
    of(body, l.bodyOut, l.bodyHinge, nullptr, nullptr, nullptr, nullptr, nullptr);
    return l;
}

// Skin over a bent joint, done the slow way once and remembered. Bones alone fold it: a shoulder with the arm down gets a
// step, a hip a crease. Skin keeps its own detail over a smooth bend instead. So the posed surface is smoothed, and the detail
// the rest pose has over its own smoothed self is laid back on; the difference, brought back to the rest pose, is a shape.
class Settled {
public:
    Settled(const Atlas& atlas, const Body& body) : atlas_(atlas), body_(body), rig_(atlas, body), start_(body.fine.size() + 1, 0), first_(body.fine.size(), UINT32_MAX) {
        const auto n = body.fine.size();
        std::vector<bool> in(n, false);
        for (size_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin) { for (int k = 0; k < 4; ++k) { in[atlas.fineQuads[4 * q + size_t(k)]] = true; } } }
        for (size_t v = 0; v < n; ++v) { in[v] = in[v] && atlas.plain().fine[v].y < 1.57F; }
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
            if (atlas.quadPart[q] != Atlas::skin) { continue; }
            for (size_t k = 0; k < 4; ++k) { const uint32_t a = atlas.fineQuads[4 * q + k], b = atlas.fineQuads[4 * q + (k + 1) % 4]; edges.emplace_back(a, b); edges.emplace_back(b, a); }
        }
        std::ranges::sort(edges);
        edges.erase(std::ranges::unique(edges).begin(), edges.end());
        for (const auto& [a, b] : edges) { if (in[a]) { ++start_[a + 1]; if (first_[a] == UINT32_MAX) { first_[a] = b; } } }
        for (size_t v = 0; v < n; ++v) { start_[v + 1] += start_[v]; }
        near_.reserve(edges.size());
        for (const auto& [a, b] : edges) { if (in[a]) { near_.push_back(b); } }
        const auto soft = smooth(body.fine);
        std::vector<vec3> normal;
        atlas.normals(soft, normal);
        detail_.assign(n, vec3(0.0F));
        for (size_t v = 0; v < n; ++v) { if (first_[v] != UINT32_MAX) { detail_[v] = glm::transpose(frame(soft, normal, v)) * (body.fine[v] - soft[v]); } }
    }
    const Rig& rig() const { return rig_; }

    // Adds what the skin lacks in a pose.
    void add(const std::array<glm::quat, driverCount>& drivers, std::vector<vec3>& out) const {
        const auto& nodes = rig_.skeleton->nodes;
        Touch open;
        for (auto& hand : open.curl) { hand.fill(0.0F); }
        std::vector<glm::quat> turn(nodes.size()), whole(nodes.size());
        std::vector<vec3> at(nodes.size());
        rig_.pose(drivers, open, turn);
        for (size_t j = 0; j < nodes.size(); ++j) {
            const int p = nodes[j].parent;
            whole[j] = p < 0 ? turn[j] : glm::normalize(whole[size_t(p)] * turn[j]);
            at[j] = p < 0 ? body_.joint[j] : at[size_t(p)] + whole[size_t(p)] * (body_.joint[j] - body_.joint[size_t(p)]);
        }
        const size_t n = body_.fine.size();
        std::vector<vec3> posed(n), normal;
        std::vector<glm::quat> turned(n);
        for (size_t v = 0; v < n; ++v) {
            // As the shader does it.
            vec3 centre(0.0F);
            glm::quat sum(0, 0, 0, 0);
            const auto& lead = whole[atlas_.skinJoint[4 * v]];
            for (size_t k = 0; k < 4; ++k) {
                const float w = atlas_.skinWeight[4 * v + k];
                if (w <= 0) { continue; }
                const size_t j = atlas_.skinJoint[4 * v + k];
                centre += (at[j] + whole[j] * (body_.centre[v] - body_.joint[j])) * w;
                sum = sum + whole[j] * (glm::dot(lead, whole[j]) < 0 ? -w : w);
            }
            turned[v] = glm::normalize(sum);
            posed[v] = centre + turned[v] * (body_.fine[v] - body_.centre[v]);
        }
        const auto soft = smooth(posed);
        atlas_.normals(soft, normal);
        for (size_t v = 0; v < n; ++v) {
            if (first_[v] == UINT32_MAX) { continue; }
            const vec3 lacks = soft[v] + frame(soft, normal, v) * detail_[v] - posed[v];
            const float far = glm::length(lacks);
            if (far > 0.0002F) { out[v] += glm::inverse(turned[v]) * lacks * (std::min(far, 0.030F) / far) * ease(0.0002F, 0.0010F, far); }
        }
    }

private:
    std::vector<vec3> smooth(std::vector<vec3> p) const {
        std::vector<vec3> next = p;
        constexpr size_t grain = 4096;
        for (int pass = 0; pass < 36; ++pass) {
            core::JobSystem::shared().parallelFor((p.size() + grain - 1) / grain, [&](size_t run) {
                for (size_t v = run * grain; v < std::min(p.size(), (run + 1) * grain); ++v) {
                    if (start_[v] == start_[v + 1]) { continue; }
                    vec3 sum(0.0F);
                    for (uint32_t k = start_[v]; k < start_[v + 1]; ++k) { sum += p[near_[k]]; }
                    next[v] = glm::mix(p[v], sum / float(start_[v + 1] - start_[v]), 0.6F);
                }
            });
            std::swap(p, next);
        }
        return p;
    }
    glm::mat3 frame(const std::vector<vec3>& p, const std::vector<vec3>& normal, size_t v) const {
        const vec3 e = p[first_[v]] - p[v], t = glm::normalize(e - normal[v] * glm::dot(e, normal[v]) + vec3(1e-9F));
        return {t, glm::cross(normal[v], t), normal[v]};
    }
    const Atlas& atlas_;
    const Body& body_;
    Rig rig_;
    std::vector<uint32_t> start_, near_, first_;
    std::vector<vec3> detail_;
};

glm::quat between(vec3 a, vec3 b) { a = glm::normalize(a); b = glm::normalize(b); return glm::rotation(a, b); }

} // namespace

Moves moves(const Atlas& atlas, const Body& body) {
    const Body& plain = atlas.plain();
    const size_t n = body.fine.size();
    Moves moved(flexCount);
    const auto of = [&](Flex f) -> std::vector<vec3>& { auto& m = moved[size_t(f)]; if (m.empty()) { m.assign(n, vec3(0.0F)); } return m; };
    const float size = body.scale / plain.scale;

    for (int side = 0; side < 2; ++side) {
        const std::string s = side == 0 ? "l" : "r";
        const float o = side == 0 ? 1.0F : -1.0F;
        const auto pick = [&](Flex left) { return Flex(uint8_t(left) + uint8_t(side)); };
        const Limb arm = limb(atlas, body, s + "arm", s + "fore", s + "hand", vec3(0, 0, -1)), leg = limb(atlas, body, s + "thigh", s + "calf", s + "foot", vec3(0, 0, 1));
        const vec3 shoulder = plain.joint[size_t(atlas.joint(s + "arm"))], wrist = plain.joint[size_t(atlas.joint(s + "hand"))], ankle = plain.joint[size_t(atlas.joint(s + "foot"))];
        auto &elbow = of(pick(Flex::elbowL)), &biceps = of(pick(Flex::bicepsL)), &raise = of(pick(Flex::raiseL)), &ahead = of(pick(Flex::aheadL)), &knee = of(pick(Flex::kneeL)), &calf = of(pick(Flex::calfL)), &fist = of(pick(Flex::fistL));
        std::array<vec3, 4> knuckles{};
        for (size_t f = 0; f < 4; ++f) { knuckles[f] = plain.joint[size_t(atlas.joint(s + "f" + std::to_string(f + 2) + "1"))]; }
        const vec3 armOut = arm.out;
        for (size_t v = 0; v < n; ++v) {
            const vec3 p = plain.fine[v], normal = body.normal[v], was = plain.normal[v];
            if (p.x * o < 0 || p.y > 1.56F) { continue; }
            const bool isArm = p.x * o > 0.155F && p.y > 0.80F;
            if (isArm) {
                // The elbow: the ulna's tip comes through and the sides draw in; the triceps' tendon lies flat above it.
                const vec3 r = p - arm.at;
                const float back = glm::dot(r, arm.out), aside = glm::dot(r, arm.hinge), up = -glm::dot(r, arm.up), on = glm::dot(r, arm.on), facing = glm::dot(was, armOut);
                const float tip = std::exp(-(aside * aside) / (0.0150F * 0.0150F) - std::pow((on - 0.004F) / 0.021F, 2.0F)) * ease(0.1F, 0.7F, facing);
                const float flat = bump(aside / 0.030F) * bump((up - 0.055F) / 0.030F) * ease(0.0F, 0.7F, facing);
                const float sides = bump(on / 0.036F) * ease(0.012F, 0.034F, std::abs(aside)) * ease(-0.030F, 0.0F, back) * ease(0.95F, 0.4F, std::abs(facing));
                const float condyle = bump((up - 0.006F) / 0.012F) * bump((std::abs(aside) - 0.036F) / 0.012F) * ease(-0.2F, 0.3F, facing);
                elbow[v] += (arm.bodyOut * (0.0125F * tip - 0.0050F * flat) - normal * (0.0055F * sides) + normal * (0.0030F * condyle)) * size;
                // The forearm's flexors are pressed up against the arm.
                elbow[v] += normal * (0.0050F * bump((on - 0.060F) / 0.030F) * ease(0.1F, 0.8F, -facing) * size);
                // The biceps bunches toward the shoulder and draws away from the elbow.
                const float t = glm::dot(p - shoulder, arm.up) / arm.first;
                const vec3 fromBone = p - shoulder - arm.up * glm::dot(p - shoulder, arm.up);
                const float inFront = glm::dot(glm::normalize(fromBone + vec3(1e-6F)), -arm.out);
                if (t > 0.05F && t < 1.05F) {
                    biceps[v] += normal * ((0.0105F * bump((t - 0.56F) / 0.17F) * ease(0.15F, 0.90F, inFront) - 0.0045F * bump((t - 0.88F) / 0.09F) * ease(0.3F, 0.9F, inFront) + 0.0030F * bump((t - 0.55F) / 0.20F) * ease(0.3F, 0.9F, -inFront)) * size);
                }
                // Knuckles through the skin of a closed hand.
                if (glm::length(p - wrist) < 0.16F) {
                    float most = 0;
                    for (const vec3& k : knuckles) { most = std::max(most, bump(glm::length(p - k - was * 0.010F) / 0.0085F)); }
                    fist[v] += normal * (0.0030F * most * size);
                }
            }
            if (p.y > 1.18F && p.x * o > 0.02F && p.y < 1.56F) {
                // Arm up: the deltoid bunches onto the shoulder's roof, a dimple over the joint, and the lat's edge is drawn out.
                const vec3 r = p - shoulder;
                const float top = ease(0.2F, 0.85F, was.y);
                raise[v] += normal * ((0.0080F * bump(glm::length(r - vec3(o * 0.028F, 0.030F, 0)) / 0.045F) - 0.0065F * bump(glm::length(r - vec3(-o * 0.022F, 0.055F, -0.004F)) / 0.022F) * top + 0.0060F * bump(glm::length(r - vec3(-o * 0.075F, 0.070F, -0.030F)) / 0.050F) * top) * size);
                // Arm forward: the chest bunches beside the armpit, the collar bone stands out.
                ahead[v] += normal * ((0.0085F * bump(glm::length(r - vec3(-o * 0.075F, -0.055F, 0.095F)) / 0.055F) * ease(0.1F, 0.7F, was.z) + 0.0050F * bump(glm::length(r - vec3(o * 0.012F, -0.012F, 0.055F)) / 0.040F) * ease(0.0F, 0.6F, was.z)) * size);
            }
            if (p.y < 0.86F && !isArm) {
                const vec3 r = p - leg.at;
                const float front = glm::dot(was, leg.out), aside = glm::dot(r, leg.hinge), up = -glm::dot(r, leg.up), on = glm::dot(r, leg.on);
                // The kneecap sits square on the end of the thigh bone, its tendon runs down to the shin.
                const float cap = bump(aside / 0.026F) * bump((up - 0.004F) / 0.030F) * ease(0.2F, 0.8F, front), corners = bump((std::abs(aside) - 0.036F) / 0.014F) * bump((up - 0.012F) / 0.026F) * ease(-0.1F, 0.5F, front);
                const float dents = bump((std::abs(aside) - 0.030F) / 0.010F) * bump((on - 0.030F) / 0.016F) * ease(0.1F, 0.6F, front), shin = bump(aside / 0.013F) * bump((on - 0.058F) / 0.016F) * ease(0.3F, 0.8F, front);
                knee[v] += (leg.bodyOut * (0.0060F * cap + 0.0035F * shin) + normal * (0.0070F * corners - 0.0045F * dents)) * size;
                const float t = on / glm::length(ankle - leg.at), behind = ease(0.1F, 0.8F, -was.z);
                calf[v] += normal * ((0.0075F * bump((t - 0.27F) / 0.13F) * behind - 0.0030F * bump((t - 0.52F) / 0.08F) * behind) * size);
            }
        }
    }
    {
        auto& breath = of(Flex::breath);
        for (size_t v = 0; v < n; ++v) {
            const vec3 p = plain.fine[v];
            if (std::abs(p.x) > 0.19F || p.y < 0.95F || p.y > 1.50F) { continue; }
            const float ribs = bump((p.y - 1.27F) / 0.11F), belly = bump((p.y - 1.06F) / 0.07F) * ease(0.0F, 0.6F, plain.normal[v].z);
            breath[v] = (vec3(0, 0.0050F, 0) * ease(1.12F, 1.38F, p.y) * ease(1.52F, 1.44F, p.y) + body.normal[v] * (0.0075F * ribs * ease(0.19F, 0.12F, std::abs(p.x)) + 0.0060F * belly)) * size;
        }
    }
    // What is soft lags behind and swings back. How far is up to who asks; here is only where, and how it thins out.
    {
        const auto swing = [&](Flex f, float o, vec3 at, vec3 wide, float front) {
            auto& m = of(f);
            for (size_t v = 0; v < n; ++v) {
                const vec3 p = plain.fine[v], d = (p - vec3(at.x * o, at.y, at.z)) / wide;
                const float r = glm::dot(d, d);
                if (r > 4.0F || (std::abs(p.x) > 0.155F && p.y > 0.80F && p.y < 1.25F && p.x * at.x * o <= 0)) { continue; }
                m[v] = vec3(0, 0.010F, 0) * (std::exp(-r * 1.6F) * ease(-0.5F, 0.4F, plain.normal[v].z * front) * size);
            }
        };
        for (int s = 0; s < 2; ++s) {
            const float o = s == 0 ? 1.0F : -1.0F;
            swing(Flex(uint8_t(Flex::chestL) + uint8_t(s)), o, {0.085F, 1.285F, 0.105F}, {0.072F, 0.078F, 0.09F}, 1);
            swing(Flex(uint8_t(Flex::seatL) + uint8_t(s)), o, {0.075F, 0.905F, -0.105F}, {0.085F, 0.095F, 0.10F}, -1);
            swing(Flex(uint8_t(Flex::thighL) + uint8_t(s)), o, {0.105F, 0.715F, 0.0F}, {0.10F, 0.115F, 0.12F}, 0);
        }
        swing(Flex::belly, 1, {0, 1.035F, 0.10F}, {0.12F, 0.085F, 0.10F}, 1);
    }
    core::JobSystem::shared().parallelFor(faceCount, [&](size_t f) {
        auto& m = moved[firstFace + f];
        m.assign(n, vec3(0.0F));
        for (const auto& part : faces[f]) { for (const auto& [v, d] : atlas.offsets(part.name, body.scale)) { m[v] += d * part.amount; } }
    });

    // What the bones alone get wrong, at the poses the weights in flex() run up to.
    {
        const Settled skin(atlas, body);
        const auto rest = skin.rig().rest();
        const glm::quat still(1, 0, 0, 0);
        struct Key { Flex left; std::function<void(std::array<glm::quat, driverCount>&, size_t, float)> pose; };
        const auto aim = [&](std::array<glm::quat, driverCount>& q, size_t arm, vec3 way, float collar, float o) { q[arm - 1] = glm::angleAxis(o * collar, vec3(0, 0, 1)); q[arm] = glm::inverse(q[arm - 1]) * between(rest[arm + 1] - rest[arm], way); };
        const std::array<Key, 8> keys{{
            {Flex::downL, [&](auto& q, size_t s, float o) { aim(q, s == 0 ? 8 : 12, vec3(o * 0.10F, -0.99F, 0.02F), -0.13F, o); }},
            {Flex::aheadL, [&](auto& q, size_t s, float o) { aim(q, s == 0 ? 8 : 12, vec3(o * 0.20F, -0.40F, 0.88F), 0.0F, o); }},
            {Flex::behindL, [&](auto& q, size_t s, float o) { aim(q, s == 0 ? 8 : 12, vec3(o * 0.30F, -0.72F, -0.62F), -0.08F, o); }},
            {Flex::raiseL, [&](auto& q, size_t s, float o) { aim(q, s == 0 ? 8 : 12, vec3(o * 0.80F, 0.55F, 0.10F), 0.20F, o); }},
            {Flex::elbowL, [&](auto& q, size_t s, float) { const size_t a = s == 0 ? 8 : 12; q[a + 1] = glm::angleAxis(1.55F, glm::normalize(glm::cross(rest[a + 1] - rest[a], rest[a + 2] - rest[a + 1]))); }},
            {Flex::kneeL, [&](auto& q, size_t s, float) { q[(s == 0 ? 15U : 19U) + 1] = glm::angleAxis(1.55F, vec3(1, 0, 0)); }},
            {Flex::hipL, [&](auto& q, size_t s, float) { q[s == 0 ? 15 : 19] = glm::angleAxis(-1.35F, vec3(1, 0, 0)); }},
            {Flex::strideL, [&](auto& q, size_t s, float) { q[s == 0 ? 15 : 19] = glm::angleAxis(0.50F, vec3(1, 0, 0)); }},
        }};
        for (const auto& key : keys) { for (size_t s = 0; s < 2; ++s) { of(Flex(uint8_t(key.left) + uint8_t(s))); } }
        core::JobSystem::shared().parallelFor(keys.size() * 2, [&](size_t i) {
            std::array<glm::quat, driverCount> q;
            q.fill(still);
            const size_t s = i % 2;
            keys[i / 2].pose(q, s, s == 0 ? 1.0F : -1.0F);
            skin.add(q, moved[size_t(keys[i / 2].left) + s]);
        });
    }
    return moved;
}

std::vector<uint32_t> addShapes(const Atlas& atlas, const Body& body, const Moves& moved, assets::Mesh& mesh, bool all) {
    const size_t n = body.fine.size();
    // One row for every fine vertex that both moves and is in this mesh.
    std::vector<uint32_t> row(n, UINT32_MAX);
    std::vector<bool> used(n, false);
    for (const auto& v : mesh.vertices) { if (v.morph < n) { used[v.morph] = true; } }
    std::vector<uint32_t> vertexOf;
    for (size_t v = 0; v < n; ++v) {
        if (used[v] && (all || std::ranges::any_of(moved, [&](const auto& m) { return !m.empty() && glm::dot(m[v], m[v]) > 1e-10F; }))) { row[v] = uint32_t(vertexOf.size()); vertexOf.push_back(uint32_t(v)); }
    }
    // Long hair has rows of its own, one for each step down the strand.
    uint32_t steps = 0;
    for (const auto& v : mesh.vertices) { if (v.morph >= n && v.morph < n + hairSteps) { steps = std::max(steps, uint32_t(v.morph - n) + 1); } }
    const auto swinging = uint32_t(vertexOf.size());
    for (uint32_t k = 0; k < steps; ++k) { vertexOf.push_back(uint32_t(n) + k); }
    mesh.morphRows = uint32_t(vertexOf.size());
    for (auto& v : mesh.vertices) { v.morph = v.morph < n ? row[v.morph] : v.morph < n + steps ? swinging + uint32_t(v.morph - n) : UINT32_MAX; }
    mesh.morphs.assign(flexCount, {});
    core::JobSystem::shared().parallelFor(flexCount, [&](size_t f) {
        auto& out = mesh.morphs[f];
        out.name = "flex" + std::to_string(f);
        for (size_t k = 0; k < 3; ++k) {
            if (f != size_t(Flex::hairAside) + k) { continue; }
            for (uint32_t s = 0; s < steps; ++s) { vec3 by(0); by[k == 0 ? 0 : k == 1 ? 2 : 1] = 0.05F * std::pow(float(s + 1) / float(steps), 1.5F) * std::min(1.0F, float(steps) / 14.0F); out.offsets.emplace_back(swinging + s, by); out.tilts.push_back(vec3(0)); }
        }
        const auto& m = moved[f];
        if (m.empty()) { return; }
        std::vector<vec3> place = body.fine, normal;
        for (size_t v = 0; v < n; ++v) { place[v] += m[v]; }
        atlas.normals(place, normal);
        for (size_t v = 0; v < n; ++v) {
            if (row[v] == UINT32_MAX) { continue; }
            const vec3 tilt = normal[v] - body.normal[v];
            if (glm::dot(m[v], m[v]) < 1e-10F && glm::dot(tilt, tilt) < 1e-5F) { continue; }
            out.offsets.emplace_back(row[v], m[v]);
            out.tilts.push_back(tilt);
        }
    });
    return vertexOf;
}

void followSkin(const Body& body, assets::Mesh& mesh, size_t first) {
    // Boxes of two centimetres, each with the skin that is in it.
    constexpr float cell = 0.02F;
    const auto key = [](glm::ivec3 c) { return (uint64_t(uint32_t(c.x + 512)) << 40U) | (uint64_t(uint32_t(c.y + 512)) << 20U) | uint64_t(uint32_t(c.z + 512)); };
    std::unordered_map<uint64_t, std::vector<uint32_t>> boxes;
    for (uint32_t v = 0; v < body.fine.size(); ++v) { boxes[key(glm::ivec3(glm::floor(body.fine[v] / cell)))].push_back(v); }
    core::JobSystem::shared().parallelFor((mesh.vertices.size() - first + 2047) / 2048, [&](size_t run) {
        for (size_t i = first + run * 2048; i < std::min(mesh.vertices.size(), first + (run + 1) * 2048); ++i) {
            auto& out = mesh.vertices[i];
            if (out.morph != UINT32_MAX) { continue; }
            const glm::ivec3 at(glm::floor(out.position / cell));
            float best = 1e9F;
            for (int reach = 1; reach <= 6 && best > 1e8F; reach += 2) {
                for (int x = -reach; x <= reach; ++x) { for (int y = -reach; y <= reach; ++y) { for (int z = -reach; z <= reach; ++z) {
                    const auto found = boxes.find(key(at + glm::ivec3(x, y, z)));
                    if (found == boxes.end()) { continue; }
                    for (const uint32_t v : found->second) { const vec3 d = body.fine[v] - out.position; const float far = glm::dot(d, d); if (far < best) { best = far; out.morph = v; } }
                } } }
            }
        }
    });
}

void flex(const Rig& rig, std::span<const glm::quat, driverCount> drivers, const Touch& touch, std::span<const float, faceCount> face, float breath, std::span<float> weights) {
    const auto at = [&](Flex f, size_t side) -> float& { return weights[size_t(f) + side]; };
    const auto angle = [](const glm::quat& q) { return 2.0F * std::acos(std::clamp(std::abs(q.w), 0.0F, 1.0F)); };
    for (size_t side = 0; side < 2; ++side) {
        const size_t a = side == 0 ? size_t(Driver::larm) : size_t(Driver::rarm), l = side == 0 ? size_t(Driver::lthigh) : size_t(Driver::rthigh);
        // The rest pose already folds the elbow some forty degrees.
        const float fold = angle(rig.fold(side, drivers[a + 1])), knee = angle(drivers[l + 1]);
        at(Flex::elbowL, side) = ease(0.10F, 1.55F, fold);
        at(Flex::bicepsL, side) = ease(0.15F, 1.50F, fold);
        const vec3 was = rig.upperArm[side], now = drivers[a - 1] * (drivers[a] * was);
        at(Flex::raiseL, side) = ease(was.y + 0.12F, 0.55F, now.y);
        at(Flex::aheadL, side) = ease(0.12F, 0.88F, now.z);
        at(Flex::downL, side) = ease(was.y, -0.985F, now.y);
        at(Flex::behindL, side) = ease(-0.12F, -0.62F, now.z);
        const float thigh = angle(drivers[l]) * (glm::dot(drivers[l] * vec3(0, -1, 0), vec3(0, 0, 1)) > 0 ? 1.0F : -1.0F);
        at(Flex::hipL, side) = std::pow(std::clamp(thigh / 1.35F, 0.0F, 1.0F), 1.3F);
        at(Flex::strideL, side) = ease(0.0F, 0.50F, -thigh);
        at(Flex::kneeL, side) = ease(0.35F, 1.55F, knee);
        at(Flex::calfL, side) = std::max(0.8F * ease(0.9F, 1.9F, knee), ease(0.10F, 0.55F, angle(drivers[l + 2])));
        float curl = 0;
        for (size_t f = 1; f < 5; ++f) { curl += 0.25F * touch.curl[side][f]; }
        at(Flex::fistL, side) = ease(0.35F, 0.85F, curl);
    }
    weights[size_t(Flex::breath)] = breath;
    for (size_t f = size_t(Flex::chestL); f <= size_t(Flex::hairUp); ++f) { weights[f] = 0; }
    for (size_t f = 0; f < faceCount; ++f) { weights[firstFace + f] = face[f]; }
}

} // namespace engine::human

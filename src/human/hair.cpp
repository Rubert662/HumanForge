#include "human/hair.hpp"

#include "human/gear.hpp"

#include "core/jobs.hpp"
#include "human/marks.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <unordered_map>

namespace engine::human {
namespace {

using glm::vec2;
using glm::vec3;
using marks::ease;
using marks::noise;

struct Dice {
    uint32_t state;
    float operator()() { state = state * 1664525U + 1013904223U; return marks::unit(marks::mixed(state)); }
    float operator()(float a, float b) { return a + (b - a) * (*this)(); }
};

// A place on the skin, on the person and on the plain body.
struct Root { vec3 at, normal, plain, plainNormal, centre; glm::u16vec4 joints; glm::vec4 weights; uint32_t near = 0; };

struct Grower {
    const Atlas& atlas;
    const Body& body;
    assets::Mesh& mesh;
    uint32_t material;
    Dice dice;
    uint32_t count = 0, every = 1;
    float deep = 0.45F;              // How much light is left among the roots.

    // One ribbon through some points. Inside: the span of fibres it shows (0 to 1 is four of them, 0.36 to 0.64 a single hair).
    void ribbon(const Root& root, std::span<const vec3> points, float width, float tip, vec3 colour, float from, float to, float turn, float mass) {
        const float number = float(count % 16);
        if (count++ % every != 0) { return; }
        std::array<vec3, 3> few{};
        if (every > 1) { width *= 0.75F * float(every); from = 0.36F; to = 0.64F; few = {points.front(), points[points.size() / 2], points.back()}; if (points.size() > 3) { points = few; } }
        const auto first = uint32_t(mesh.vertices.size());
        const vec3 ahead = glm::normalize(points[1] - points[0]);
        vec3 side = glm::cross(ahead, root.normal);
        side = glm::length(side) > 0.05F ? glm::normalize(side) : glm::normalize(glm::cross(ahead, vec3(0.3F, 0.9F, 0.2F)));
        side = glm::normalize(side * std::cos(turn) + glm::cross(ahead, side) * std::sin(turn));
        for (size_t i = 0; i < points.size(); ++i) {
            const vec3 way = glm::normalize(points[std::min(i + 1, points.size() - 1)] - points[i == 0 ? 0 : i - 1]);
            const vec3 across = glm::normalize(side - way * glm::dot(side, way));
            const float t = float(i) / float(points.size() - 1), w = width * (1 + (tip - 1) * t * t) * 0.5F;
            vec3 face = glm::cross(across, way);
            if (glm::dot(face, root.normal) < 0) { face = -face; }
            const vec3 shade = glm::normalize(glm::mix(face, root.normal, mass));     // The mass of hair decides the light more than each strip.
            for (const float s : {-1.0F, 1.0F}) {
                assets::Vertex v{};
                v.position = points[i] + across * (w * s);
                v.normal = shade;
                v.uv = {number + (s < 0 ? from : to), 1 - t};
                v.color = glm::vec4(colour * (deep + (1.12F - deep) * ease(0.0F, 0.95F, t)), 1);  // Darker among the roots.
                v.tangent = glm::vec4(across, glm::dot(glm::cross(shade, across), way) < 0 ? -1.0F : 1.0F);
                v.material = material;
                v.joints = root.joints;
                v.weights = root.weights;
                v.morph = root.near;
                mesh.vertices.push_back(v);
                mesh.centres.push_back(root.centre);
            }
        }
        for (uint32_t i = 0; i + 1 < points.size(); ++i) { for (const uint32_t k : {0U, 1U, 3U, 0U, 3U, 2U}) { mesh.indices.push_back(first + 2 * i + k); } }
    }

    // Scatters roots over the quads a rule picks: so many a square metre of the person's own skin.
    void scatter(uint8_t sheet, const std::function<float(vec3)>& density, const std::function<void(const Root&)>& grow) {
        const Body& plain = atlas.plain();
        const auto joints = atlas.joints().size();
        std::vector<float> sum(joints);
        for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
            if (atlas.quadPart[q] != Atlas::skin || atlas.quadSheet[q] != sheet) { continue; }
            const uint32_t* f = &atlas.fineQuads[4 * q];
            const vec3 middle = (plain.fine[f[0]] + plain.fine[f[1]] + plain.fine[f[2]] + plain.fine[f[3]]) * 0.25F;
            float most = density(middle);
            for (int k = 0; k < 4; ++k) { most = std::max(most, density(plain.fine[f[k]])); }
            if (most <= 0) { continue; }
            const float area = 0.5F * glm::length(glm::cross(body.fine[f[2]] - body.fine[f[0]], body.fine[f[3]] - body.fine[f[1]]));
            const float want = area * most;
            const int n = int(want + dice());
            for (int i = 0; i < n; ++i) {
                const float u = dice(), w = dice();
                const std::array<float, 4> share{(1 - u) * (1 - w), u * (1 - w), u * w, (1 - u) * w};
                Root r{};
                for (int k = 0; k < 4; ++k) { const auto v = f[k]; r.at += body.fine[v] * share[k]; r.normal += body.normal[v] * share[k]; r.plain += plain.fine[v] * share[k]; r.plainNormal += plain.normal[v] * share[k]; r.centre += body.centre[v] * share[k]; }
                if (dice() * most > density(r.plain)) { continue; }
                r.normal = glm::normalize(r.normal);
                r.plainNormal = glm::normalize(r.plainNormal);
                std::ranges::fill(sum, 0.0F);
                for (int k = 0; k < 4; ++k) { for (int l = 0; l < 4; ++l) { sum[atlas.skinJoint[4 * size_t(f[k]) + size_t(l)]] += atlas.skinWeight[4 * size_t(f[k]) + size_t(l)] * share[k]; } }
                float total = 0;
                for (int l = 0; l < 4; ++l) { const auto best = std::ranges::max_element(sum); r.joints[l] = uint16_t(best - sum.begin()); r.weights[l] = *best; total += *best; *best = 0; }
                r.weights /= total;
                r.near = f[0];
                grow(r);
            }
        }
    }
};

// ---- Long hair ----
// What hair lies on: the skin of the head, neck, shoulders and trunk, with the arms down.
class Ground {
public:
    Ground(const Atlas& atlas, const Body& body, const Rig* rig) {
        const Body& plain = atlas.plain();
        std::vector<uint8_t> flesh(body.fine.size(), 0);
        for (size_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin) { for (size_t k = 0; k < 4; ++k) { flesh[atlas.fineQuads[4 * q + k]] = 1; } } }
        std::vector<glm::mat4> bones;
        std::vector<glm::quat> turned;
        if (rig) {
            std::array<glm::quat, driverCount> drivers{};
            drivers.fill(glm::quat(1, 0, 0, 0));
            for (int s = 0; s < 2; ++s) { drivers[size_t(s == 0 ? Driver::larm : Driver::rarm)] = glm::angleAxis((s == 0 ? -0.55F : 0.55F), vec3(0, 0, 1)); }
            const auto& nodes = rig->skeleton->nodes;
            std::vector<glm::quat> turns(nodes.size());
            rig->pose(drivers, Touch{}, turns);
            std::vector<glm::mat4> world(nodes.size());
            bones.resize(nodes.size());
            turned.resize(nodes.size());
            for (size_t j = 0; j < nodes.size(); ++j) {
                const glm::mat4 own = glm::translate(glm::mat4(1.0F), nodes[j].translation) * glm::mat4_cast(turns[j]);
                world[j] = nodes[j].parent < 0 ? own : world[size_t(nodes[j].parent)] * own;
                bones[j] = world[j] * rig->skeleton->inverseBind[j];
                turned[j] = glm::normalize(glm::quat_cast(glm::mat3(bones[j])));
            }
        }
        for (uint32_t v = 0; v < body.fine.size(); ++v) {
            if (!flesh[v] || plain.fine[v].y < 0.85F || (std::abs(plain.fine[v].x) > 0.34F)) { continue; }
            vec3 p = body.fine[v], n = body.normal[v];
            if (rig) {
                vec3 q(0), m(0);
                for (size_t k = 0; k < 4; ++k) { const float w = atlas.skinWeight[4 * size_t(v) + k]; if (w > 0) { const auto j = atlas.skinJoint[4 * size_t(v) + k]; q += vec3(bones[j] * glm::vec4(p, 1)) * w; m += turned[j] * n * w; } }
                p = q; n = glm::normalize(m);
            }
            boxes_[key(glm::ivec3(glm::floor(p / cell)))].push_back(uint32_t(at.size()));
            at.push_back(p); normal.push_back(n); vertex.push_back(v);
        }
    }
    // The nearest place of the skin, or -1 when there is none within some four centimetres.
    int nearest(vec3 p) const {
        const vec3 c = glm::floor(p / cell - 0.5F);
        float best = 1e9F;
        int found = -1;
        for (int k = 0; k < 8; ++k) {
            const auto f = boxes_.find(key(glm::ivec3(int(c.x) + (k & 1), int(c.y) + (k >> 1 & 1), int(c.z) + (k >> 2))));
            if (f == boxes_.end()) { continue; }
            for (const uint32_t v : f->second) { const vec3 o = p - at[v]; const float r = glm::dot(o, o); if (r < best) { best = r; found = int(v); } }
        }
        return found;
    }
    // Keeps a point this far off the skin.
    void off(vec3& p, float gap, vec3* out = nullptr) const { const int v = nearest(p); if (v < 0) { return; } const vec3 n = normal[size_t(v)]; if (out) { *out = n; } const float d = glm::dot(p - at[size_t(v)], n); if (d < gap) { p += n * (gap - d); } }
    std::vector<vec3> at, normal;
    std::vector<uint32_t> vertex;
private:
    static constexpr float cell = 0.05F;
    static uint32_t key(glm::ivec3 c) { return uint32_t(c.x + 512) << 20U | uint32_t(c.y + 512) << 10U | uint32_t(c.z + 512); }
    std::unordered_map<uint32_t, std::vector<uint32_t>> boxes_;
};

struct Strand { std::vector<vec3> p; vec3 plain{0}, root{0}, normal{0}; float length = 0, gap = 0.003F; bool ahead = false, frame = false; };

vec3 sampled(const std::vector<vec3>& p, float t) {
    const float x = std::clamp(t, 0.0F, 1.0F) * float(p.size() - 1);
    const size_t i = std::min(size_t(x), p.size() - 2);
    const float u = x - float(i);
    const vec3 a = p[i], b = p[i + 1], m = (b - p[i == 0 ? 0 : i - 1]) * 0.5F, n = (p[std::min(i + 2, p.size() - 1)] - a) * 0.5F;
    return a * (1 + u * u * (2 * u - 3)) + m * (u * (1 - u) * (1 - u)) + b * (u * u * (3 - 2 * u)) + n * (u * u * (u - 1));
}
// Takes the kinks out that falling left.
void ease(std::vector<vec3>& p, int passes) { for (int k = 0; k < passes; ++k) { auto was = p; for (size_t i = 2; i + 1 < p.size(); ++i) { p[i] = was[i] * 0.5F + (was[i - 1] + was[i + 1]) * 0.25F; } } }

// Lets strands fall: held at the root, kept off the skin, none stretching, each a little stiff.
void fall(std::vector<Strand>& strands, const Ground& ground, int steps, const std::function<void(Strand&, size_t, vec3&)>& force) {
    core::JobSystem::shared().parallelFor((strands.size() + 7) / 8, [&](size_t run) {
        for (size_t s = run * 8; s < std::min(strands.size(), (run + 1) * 8); ++s) {
            auto& g = strands[s];
            auto was = g.p;
            const float seg = g.length / float(g.p.size() - 1);
            for (int step = 0; step < steps; ++step) {
                for (size_t i = 2; i < g.p.size(); ++i) { const vec3 move = (g.p[i] - was[i]) * 0.86F; was[i] = g.p[i]; g.p[i] += move + vec3(0, -0.0026F, 0); force(g, i, g.p[i]); }
                for (int pass = 0; pass < 5; ++pass) {
                    for (size_t i = 1; i + 1 < g.p.size(); ++i) { const vec3 middle = (g.p[i - 1] + g.p[i + 1]) * 0.5F, o = (middle - g.p[i]) * 0.035F; if (i > 1) { g.p[i] += o; } g.p[i + 1] -= o; }
                    for (size_t i = 1; i < g.p.size(); ++i) { const vec3 o = g.p[i] - g.p[i - 1]; const float l = std::max(glm::length(o), 1e-6F); const vec3 fix = o * ((seg - l) / l); if (i <= 2) { g.p[i] += fix; } else { g.p[i] += fix * 0.75F; g.p[i - 1] -= fix * 0.25F; } }
                    if (pass % 2 == 0) { for (size_t i = 1; i < g.p.size(); ++i) { const vec3 before = g.p[i]; ground.off(g.p[i], g.gap); if (before != g.p[i]) { was[i] = glm::mix(was[i], g.p[i], 0.5F); } } }
                }
            }
        }
    });
}

vec3 along(vec3 way, vec3 normal) { const vec3 t = way - normal * glm::dot(way, normal); const float l = glm::length(t); return l > 1e-5F ? t / l : glm::normalize(glm::cross(normal, vec3(1, 0.1F, 0))); }

} // namespace

void growHair(const Atlas& atlas, const Body& body, const HairLook& look, assets::Mesh& mesh, uint32_t every, const Rig* rig) {
    assets::Material hair;
    hair.surface = assets::Material::Surface::hair;
    hair.roughness = 0.45F;
    const auto material = uint32_t(mesh.materials.size());
    mesh.materials.push_back(hair);
    Grower g{atlas, body, mesh, material, Dice{look.seed * 7919U + 17U}};
    g.every = every;
    auto& dice = g.dice;
    const vec3 left(1, 0, 0), up(0, 1, 0), front(0, 0, 1), front2 = front;
    constexpr float tau2 = glm::two_pi<float>();
    const auto fanOf = [](uint32_t lock) { return vec3(marks::unit(lock * 3U), marks::unit(lock * 5U), marks::unit(lock * 7U)) * 2.0F - 1.0F; };
    // Grey comes in by degrees: most hairs are somewhere on the way, and neighbours have gone about as far.
    const auto shade = [&](vec3 colour, float grey, float spread, float lock = 0.5F) {
        const float k = std::exp((dice() + dice() - 1) * spread), warm = dice(-0.08F, 0.10F), gone = grey <= 0 ? 0.0F : std::clamp(grey * 1.25F - 0.12F + 0.55F * (dice() - 0.5F) + 0.30F * (lock - 0.5F), 0.0F, 1.0F);
        return glm::mix(colour * k * vec3(1 + warm, 1, 1 - warm), vec3(0.225F, 0.218F, 0.205F) * std::sqrt(k), gone * gone * (3 - 2 * gone));
    };

    // Under a hat hair lies flat, or is not there to be seen.
    const int hatted = int(look.hat + 0.5F);
    const auto covered = [&](vec3 q) { if (hatted == 0) { return 0.0F; } const float line = hatLine(marks::round(q), look.hat), over = q.y - line; return hatted < 5 ? ease(-0.002F, 0.008F, over) : ease(-0.002F, 0.004F, over) * ease(hatted == 5 ? 0.044F : 0.050F, hatted == 5 ? 0.038F : 0.043F, over); };
    // ---- Long hair ----
    const int style = std::clamp(int(look.style + 0.5F), 0, int(HairLook::styleCount) - 1);
    if (style != HairLook::crop) {
        const Body& plain = atlas.plain();
        const Ground ground(atlas, body, rig);
        const float size = body.scale / plain.scale;
        // The head's own middle, crown and chin.
        vec3 centre(0);
        float many = 0;
        for (size_t v = 0; v < ground.at.size(); ++v) { const vec3 q = plain.fine[ground.vertex[v]], p = ground.at[v]; if (q.y > 1.655F && q.y < 1.70F && std::abs(q.x) < 0.085F) { centre += p; many += 1; } }
        centre /= many;
        centre.x = 0;
        const float chin = centre.y - 0.125F * size, shoulder = centre.y - 0.235F * size;
        const bool matted = style == HairLook::locs || style == HairLook::boxBraids, pairs = style == HairLook::tails || style == HairLook::braids, tied = style == HairLook::tail || style == HairLook::bun || style == HairLook::braid || style == HairLook::half || pairs;
        const float length = std::clamp(look.length, 0.06F, 1.0F);
        const int headJoint = atlas.joint("head"), neckJoint = atlas.joint("neck"), chestJoint = atlas.joint("spine3");

        std::vector<Root> roots;
        const auto thick = [&](vec3 p) { return (matted ? 105000.0F : 205000.0F) * (1 + 0.35F * ease(1.70F, 1.75F, p.y)) * look.dense * marks::scalp(p, look.recede, matted ? 0.010F : 0.010F + 0.007F * std::clamp(-look.hairline * 2, 0.0F, 1.0F), look.hairline) * (tied ? 1 - ease(1.700F, 1.688F, p.y) * ease(0.022F, 0.034F, p.z) : 1.0F) * (hatted > 0 && !tied ? ease(66, 84, marks::round(p)) : 1.0F) * (tied || matted ? 1.0F : 1 + 1.6F * ease(0.016F, 0.004F, std::abs(p.x - look.part * (0.35F + 0.65F * ease(-0.02F, 0.08F, p.z)))) * ease(-0.02F, 0.03F, p.z)); };
        g.scatter(0, thick, [&](const Root& r) { roots.push_back(r); });
        if (roots.size() < 40) { roots.clear(); }
        const auto sideOf = [&](vec3 q) { return q.x > look.part * (0.35F + 0.65F * ease(-0.02F, 0.08F, q.z)) ? 1.0F : -1.0F; };
        // Which hair stays out of the tie: what frames the face, and the lower half of a half-up.
        // Over tied hair only a thin lock hangs loose at each temple; the rest is drawn back.
        const auto framing = [&](vec3 q) { if (tied && look.fringe <= look.bangs) { return look.bangs > 0.05F && q.z > 0.070F && q.y > 1.700F && std::abs(std::abs(q.x) - 0.039F) < 0.0035F + 0.0045F * look.bangs; } return (look.bangs > 0.05F || look.fringe > 0.05F) && q.z > 0.066F && q.y > 1.700F && std::abs(q.x - look.part * 0.7F) < (0.020F + 0.034F * std::max(look.bangs, look.fringe)); };
        const auto free = [&](vec3 q) { return !tied || framing(q) || (style == HairLook::half && q.y < 1.700F + 0.02F * ease(0.02F, -0.06F, q.z)); };
        const auto rank = [&](vec3 q) { return ease(1.600F, 1.755F, q.y); };                              // Hair from higher up lies over the rest.

        const auto press = [&](vec3& p) { const vec3 q((p.x) / size, 1.6775F + (p.y - centre.y) / size, (p.z - centre.z) / size + 0.03F); if (q.y < 1.66F) { return; } const float over = covered(q); if (over <= 0) { return; } const int v = ground.nearest(p); if (v < 0) { return; } const vec3 n = ground.normal[size_t(v)]; const float d = glm::dot(p - ground.at[size_t(v)], n); if (d > 0.0022F) { p -= n * ((d - 0.0022F) * over); } };
        // ---- Guides ----
        std::vector<Strand> guides;
        const bool wisps = tied && look.fringe <= look.bangs && look.bangs > 0.05F && style != HairLook::half;     // So few that each is a guide of its own.
        const size_t want = matted ? 150 : 420, every2 = std::max<size_t>(1, roots.size() / want);
        std::vector<vec3> taken;
        for (size_t i = 0; i < roots.size(); i += matted || wisps ? 1 : every2) {
            const auto& r = roots[i];
            if (!free(r.plain)) { continue; }
            if (wisps) { bool close = false; for (const auto& t : taken) { close = close || glm::distance(t, r.plain) < 0.0050F; } if (close) { continue; } taken.push_back(r.plain); }
            if (matted) { bool close = false; for (const auto& t : taken) { close = close || glm::distance(t, r.plain) < 0.0135F; } if (close) { continue; } taken.push_back(r.plain); }
            Strand s;
            const vec3 q = r.plain;
            const float side = sideOf(q), high = rank(q), fore = ease(0.045F, 0.095F, q.z), luck = marks::unit(marks::mixed(uint32_t(i) * 31U + look.seed));
            s.plain = q; s.root = r.at; s.normal = r.normal; s.frame = framing(q) && true;
            const bool straight = s.frame && look.fringe > look.bangs;
            s.length = length * (1 - 0.42F * look.layers * high) * (0.95F + 0.10F * luck);
            if (s.frame) { s.length = straight ? (0.078F + 0.013F * std::min(look.hairline, 0.0F)) * size * (0.92F + 0.16F * luck) : glm::mix(s.length, std::min(s.length, ((tied ? 0.11F : 0.20F) + 0.10F * luck) * size), tied ? 1.0F : look.bangs); }
            else if (fore > 0.3F) { s.length *= 1 - 0.30F * look.layers * fore; }
            s.gap = (0.0022F + (0.005F + 0.016F * look.volume) * high * (matted ? 1.0F : glm::mix(0.30F, 1.0F, ease(0.0F, 0.050F, std::abs(q.x - look.part * (0.35F + 0.65F * ease(-0.02F, 0.08F, q.z))))))) * (straight ? 0.6F : 1.0F) * (matted ? 0.8F : 1.0F);
            s.ahead = luck < (side > 0 ? look.frontL : look.frontR) * (0.45F + 1.1F * ease(-0.05F, 0.07F, q.z)) && (q.z > -0.02F || std::abs(q.x) > 0.055F);
            // Combed away from the parting, down over the head, and on from there.
            const size_t n = size_t(std::clamp(int(s.length / 0.022F), 5, 30));
            const float seg = s.length / float(n - 1);
            s.p.push_back(r.at - r.normal * 0.0008F);
            vec3 p = r.at, normal = r.normal;
            for (size_t k = 1; k < n; ++k) {
                const float down = float(k) * seg;
                const float behind3 = ease(0.02F, -0.055F, q.z);                     // The parting ends at the crown: from there it falls straight back.
                vec3 way = straight ? front2 * 0.55F - up * 0.9F + left * (q.x * 3.0F) : left * (glm::mix(side * (0.95F - 0.45F * (1 - high)), std::clamp(q.x * 9.0F, -0.7F, 0.7F), behind3)) - front2 * (0.42F * (1 - fore) + 0.02F + 0.75F * behind3) - up * (0.35F + 0.9F * (1 - high));
                if (s.frame && !straight) { const float over = ease(0.045F, 0.012F, down); way = left * (side * 1.0F) + front2 * glm::mix(0.28F, -0.10F, over) + up * glm::mix(-0.35F, 0.55F, over); }
                if (p.y < centre.y) { way = -up + left * (side * 0.12F); }
                way = along(way, normal) + normal * (0.06F + 0.42F * look.volume) * ease(0.03F, 0.0F, down);
                p += glm::normalize(way) * seg;
                ground.off(p, s.gap * ease(0.0F, 0.035F, down) + 0.0012F, &normal);
                s.p.push_back(p);
            }
            guides.push_back(std::move(s));
        }
        const float cheek = 0.061F * size, brow = centre.y + 0.045F * size;
        fall(guides, ground, 90, [&](Strand& s, size_t i, vec3& p) {
            const float side = sideOf(s.plain), t = float(i) / float(s.p.size() - 1);
            if (s.frame && look.fringe > look.bangs) { return; }
            // Not over the face: it goes round it. Layers that frame it sweep out past the cheek bones and turn back.
            const float across = ease(0.0F, -0.035F, s.plain.x * side);        // From a parting at the side it sweeps over the forehead and turns away above the eye.
            if (p.z > centre.z + 0.035F * size && p.y > shoulder - 0.02F && p.y < brow + 0.04F + 0.025F * across) { const float low2 = ease(brow, centre.y - 0.035F * size, p.y), room = cheek * (s.frame ? glm::mix(0.70F, 1.02F, low2) : glm::mix(0.88F, 1.05F, low2)), gone = room * (1 + 0.20F * look.away * ease(brow + 0.01F, centre.y - 0.02F, p.y)) - p.x * side; if (gone > 0) { p.x += side * gone * glm::mix(0.16F, 0.30F, across) * ease(brow + 0.045F + 0.015F * across, brow - 0.01F, p.y); } }
            // Beside the face, not before it: seen from the side the cheek stays free.
            { const float most = centre.z + glm::mix(s.frame ? 0.052F : 0.028F, s.frame ? 0.012F : -0.004F, look.away) * size; if (p.y < brow + 0.02F && p.y > chin - 0.02F && p.z > most && std::abs(p.x) > 0.045F * size) { p.z -= (p.z - most) * (s.frame ? 0.13F : 0.20F) * ease(brow + 0.02F, centre.y, p.y); } }
            if (s.frame) { p.x += side * 0.00042F * ease(0.20F, 0.55F, t) * ease(1.0F, 0.8F, t); p.z += (t < 0.45F ? 0.00045F : -0.0008F * ease(0.45F, 0.8F, t)); }
            if (p.y < chin + 0.03F) {
                // On the shoulder it goes to one side or the other, and never out over the arm.
                const float goal = centre.z + (s.ahead ? 0.090F : -0.115F) * size, pull = ease(chin + 0.03F, shoulder + 0.03F, p.y);
                p.z += std::clamp(goal - p.z, -0.05F, 0.05F) * 0.075F * pull;
                const float fan2 = std::clamp(s.plain.x / 0.07F, -1.0F, 1.0F) * 0.080F * size;      // Behind, each keeps its place across the back.
                if (!s.ahead) { p.x += (fan2 - p.x) * 0.030F * pull; }
                const float in = (s.ahead ? 0.055F : -0.108F) * size, outer = (s.ahead ? 0.118F : 0.108F) * size, along3 = p.x * side;
                p.x += side * (std::clamp(along3, in, outer) - along3) * 0.10F * pull;
                // Nothing hangs across the throat.
                if (p.z > centre.z + 0.01F * size && p.x * side < 0.050F * size) { p.x += (side * 0.050F * size - p.x) * 0.5F; }
            }
        });

        for (auto& s : guides) { ease(s.p, 5); }

        // ---- Ties ----
        struct Tie { vec3 at{0}, out{0}; std::vector<vec3> run; float girth = 0.011F; };
        std::vector<Tie> ties;
        if (tied) {
            for (int k = 0; k < (pairs ? 2 : 1); ++k) {
                Tie t;
                const float height = hatted > 0 && hatted < 5 ? std::min(look.tie, 0.16F) : style == HairLook::half ? std::max(look.tie, 0.62F) : look.tie, rise = glm::mix(-0.62F, 0.76F, height);
                const vec3 way = glm::normalize(vec3(pairs ? (k == 0 ? 0.78F : -0.78F) : 0.0F, rise, -std::cos(rise) * (pairs ? 0.75F : 1.0F)));
                float most = -9;
                for (size_t v = 0; v < ground.at.size(); ++v) { if (plain.fine[ground.vertex[v]].y < 1.585F) { continue; } const float d = glm::dot(glm::normalize(ground.at[v] - centre), way); if (d > most) { most = d; t.at = ground.at[v]; t.out = ground.normal[v]; } }
                t.girth = (0.0085F + 0.0045F * look.dense) * (pairs ? 0.80F : style == HairLook::half ? 0.75F : 1.0F);
                t.at += t.out * (t.girth + 0.003F);
                // The tail itself, as one thick strand.
                std::vector<Strand> one(1);
                auto& s = one[0];
                s.length = length * 0.92F; s.gap = t.girth * (style == HairLook::braid || style == HairLook::braids ? 1.25F : 1.7F);
                const size_t n = size_t(std::clamp(int(s.length / 0.022F), 6, 34));
                const float high = ease(0.45F, 0.85F, t.out.y);      // A tie near the crown leans back and arches over: it never stands up like a spike.
                const vec3 start = glm::normalize(t.out - front * (0.35F + 1.25F * high) + up * (0.10F * height * (1 - high)));
                for (size_t i = 0; i < n; ++i) { const float d = s.length * float(i) / float(n - 1); s.p.push_back(t.at + start * std::min(d, 0.030F) - up * std::max(d - 0.022F, 0.0F)); }
                const bool ahead = pairs && (k == 0 ? look.frontL : look.frontR) > 0.5F;
                fall(one, ground, 130, [&](Strand&, size_t i, vec3& p) { if (i < 4) { p += start * 0.0011F * float(4 - i) / 3.0F; } if (p.y < chin) { const float goal = centre.z + (ahead ? 0.10F : -0.12F) * size; p.z += (goal - p.z) * 0.012F; if (pairs) { p.x += ((k == 0 ? 0.09F : -0.09F) * size - p.x) * 0.02F; } } });
                ease(one[0].p, 6);
                t.run = one[0].p;
                ties.push_back(std::move(t));
            }
        }

        // ---- Ribbons ----
        // One strip through many places, each with a light, a hold and a colour of its own.
        struct Bead { vec3 at, normal, colour; float down; };
        std::vector<Bead> beads;
        std::vector<vec3> guideRoot;
        for (const auto& s : guides) { guideRoot.push_back(s.plain); }
        const auto strip = [&](const Root& r, float width, float tip, float turn) {
            const float number = float(g.count % 16);
            if (g.count++ % every != 0) { return; }
            if (every > 1) { width *= 0.70F * float(every); 
                // With fewer points a strip would cut through the curve of the head: those that stay are raised by what it lacks.
                const size_t keep = every > 4 ? 3 : 2;
                std::vector<size_t> on{0};
                for (size_t i = 1; i < beads.size(); i += keep) { on.push_back(i); }
                if (on.back() + 1 < beads.size()) { on.push_back(beads.size() - 1); }
                std::vector<float> raise(on.size(), 0.0F);
                for (size_t k = 0; k + 1 < on.size(); ++k) { for (size_t i = on[k] + 1; i < on[k + 1]; ++i) {
                    const float t = float(i - on[k]) / float(on[k + 1] - on[k]), lack = std::min(0.007F, glm::dot(beads[i].at - glm::mix(beads[on[k]].at, beads[on[k + 1]].at, t), beads[i].normal));
                    raise[k] = std::max(raise[k], lack); raise[k + 1] = std::max(raise[k + 1], lack);
                } }
                std::vector<Bead> few;
                for (size_t k = 0; k < on.size(); ++k) { few.push_back(beads[on[k]]); if (k > 0) { few.back().at += few.back().normal * raise[k]; } }
                beads = std::move(few);
            }
            const float from = every > 1 ? 0.30F : 0.0F, to = every > 1 ? 0.70F : 1.0F;
            const auto first = uint32_t(mesh.vertices.size());
            const float whole = std::max(beads.back().down, 0.01F);
            vec3 last(0);
            for (size_t i = 0; i < beads.size(); ++i) {
                const auto& b = beads[i];
                const vec3 way = glm::normalize(beads[std::min(i + 1, beads.size() - 1)].at - beads[i == 0 ? 0 : i - 1].at + vec3(1e-7F));
                vec3 side = glm::cross(way, b.normal);
                side = glm::length(side) > 0.05F ? glm::normalize(side) : last;
                const vec3 face = glm::normalize(glm::cross(side, way));
                side = side * std::cos(turn) + face * std::sin(turn);
                if (i > 0 && glm::dot(side, last) < 0) { side = -side; }
                last = side;
                const float t = b.down / whole, w = width * (0.50F + 0.50F * ease(0.0F, 0.10F, t)) * (1 + (tip - 1) * ease(0.55F, 1.0F, t)) * 0.5F;
                // Held by the head as far as the chin, then by the neck, and on the shoulders by the chest.
                const float low = ease(chin + 0.03F, shoulder + 0.01F, b.at.y), mid = 1 - std::abs(2 * std::clamp(low, 0.0F, 1.0F) - 1);
                for (const float s : {-1.0F, 1.0F}) {
                    assets::Vertex v{};
                    v.position = b.at + side * (w * s);
                    v.normal = b.normal;
                    v.uv = {number + (s < 0 ? from : to), 1 - t};
                    v.color = glm::vec4(b.colour, 1);
                    v.tangent = glm::vec4(side, glm::dot(glm::cross(b.normal, side), way) < 0 ? -1.0F : 1.0F);
                    v.material = material;
                    v.joints = {uint16_t(headJoint), uint16_t(neckJoint), uint16_t(chestJoint), 0};
                    v.weights = {(1 - low) * (1 - 0.5F * mid), 0.5F * mid, low * (1 - 0.5F * mid), 0};
                    v.weights /= v.weights.x + v.weights.y + v.weights.z;
                    v.morph = b.down < 0.05F ? r.near : uint32_t(body.fine.size()) + std::min(uint32_t((b.down - 0.05F) / hairStep), hairSteps - 1);
                    mesh.vertices.push_back(v);
                    mesh.centres.push_back(glm::mix(body.joint[size_t(headJoint)], body.joint[size_t(neckJoint)], low));
                }
            }
            for (uint32_t i = 0; i + 1 < beads.size(); ++i) { for (const uint32_t k : {0U, 1U, 3U, 0U, 3U, 2U}) { mesh.indices.push_back(first + 2 * i + k); } }
        };
        const auto lightOf = [&](vec3 p, vec3 skin) {                                                     // The mass of the hair, not each strip, decides how it is lit.
            const vec3 round = glm::normalize((p - centre) * vec3(1, 0.8F, 1)), pillar = glm::normalize(vec3(p.x, 0.0F, p.z - centre.z + 0.03F) + vec3(1e-6F));
            const float low = ease(centre.y, chin - 0.03F, p.y);
            return glm::normalize(glm::mix(round, glm::normalize(pillar * 0.45F + skin * 0.75F), low));
        };
        const auto dye = [&](uint32_t lock, float t, float over, float luck, float fall = -1) {   // fall: how far down the hair as a whole; a fringe is not its tips.
            // Lightened in fine strands, some more than others, never in blocks.
            const uint32_t fine = lock * 17U + uint32_t(luck * 7.0F) * 7919U; const float streak = marks::unit(fine) < look.streaks * 0.62F ? 0.30F + 0.45F * marks::unit(fine * 23U) : 0.0F, tint = std::max(streak * ease(0.05F, 0.25F, t), look.tipped * ease(0.25F, 0.95F, (fall < 0 ? t : fall) + 0.10F * (marks::unit(lock * 19U) - 0.5F) + 0.16F * (luck - 0.5F)));
            const vec3 base = glm::mix(shade(look.colour, look.grey, 0.0F, marks::unit(lock * 13U)), look.tips, tint);
            return base * (std::exp(0.34F * (luck - 0.5F) + 0.42F * (marks::unit(lock * 11U) - 0.5F)) * glm::mix(0.52F, 1.10F, over) * glm::mix(0.62F, 1.08F, ease(0.0F, 0.16F, t)));
        };

        for (const auto& r : roots) {
            const vec3 q = r.plain;
            const float luck = dice(), luck2 = dice(), luck3 = dice();
            beads.clear();
            if (free(q)) {
                // The three nearest guides that are combed the same way.
                std::array<std::pair<float, int>, 3> near;
                near.fill({1e9F, -1});
                const float side = sideOf(q);
                const bool frames = framing(q);
                for (size_t k = 0; k < guides.size(); ++k) {
                    if (guides[k].frame != frames || (!matted && !(frames && look.fringe > look.bangs) && q.z > -0.01F && sideOf(guideRoot[k]) != side)) { continue; }
                    const vec3 o = guideRoot[k] - q;
                    const std::pair<float, int> e{glm::dot(o, o), int(k)};
                    if (e < near[2]) { near[2] = e; if (near[2] < near[1]) { std::swap(near[1], near[2]); } if (near[1] < near[0]) { std::swap(near[0], near[1]); } }
                }
                if (near[0].second < 0 || (wisps && frames && luck3 > 0.34F)) { continue; }      // A few loose hairs, not a curtain.
                const auto& lead = guides[size_t(near[0].second)];
                std::array<float, 3> share{};
                float all = 0;
                for (size_t k = 0; k < 3; ++k) { if (near[k].second >= 0 && (k == 0 || (!matted && guides[size_t(near[k].second)].ahead == lead.ahead))) { share[k] = 1 / (near[k].first + 2e-5F); all += share[k]; } }
                for (auto& s : share) { s /= all; }
                const uint32_t lock = marks::mixed(uint32_t(near[0].second) * 7U + look.seed + (matted || look.curl > 0.3F ? 0U : uint32_t(luck3 * 3.0F) * 97U));     // A curl is one thick lock turning as one.
                const float whole = lead.length * (matted ? 1.0F : 1.03F - 0.17F * dice() * dice()), stray = !matted && luck2 < 0.05F ? 1.0F : 0.0F;
                const float fine = matted ? 0.016F : std::min({0.020F, look.curl > 0.05F ? glm::mix(0.066F, 0.030F, look.curl) / 6.0F : 1.0F, look.wave > 0.3F ? look.waveSize / 6.0F : 1.0F});
                const int parts = std::clamp(int(whole / fine), 4, matted ? 34 : 64);
                vec3 from(0);
                for (size_t k = 0; k < 3; ++k) { if (share[k] > 0) { from += guides[size_t(near[k].second)].p[0] * share[k]; } }
                vec3 off = r.at - r.normal * 0.0008F - from;
                const vec3 fan = (vec3(marks::unit(lock * 3U), marks::unit(lock * 5U), marks::unit(lock * 7U)) - 0.5F) * 0.010F;           // Each lock goes its own way a little.
                // Neighbours wave together, or many waves add up to none.
                const float phase = 1.5F * noise(q * 14.0F, look.seed + 3) + (marks::unit(lock * 23U) - 0.5F) * 0.5F + luck * 0.2F + (side > 0 ? 0.0F : 2.1F), over = std::clamp(rank(q) * 0.8F + 0.35F * luck2, 0.0F, 1.0F), around = (matted ? luck : marks::unit(lock * 43U) + 0.13F * luck) * tau2;
                for (int i = 0; i <= parts; ++i) {
                    const float t = matted || look.wave > 0.3F || look.curl > 0.05F ? float(i) / float(parts) : std::pow(float(i) / float(parts), 1.4F), down = whole * t;      // Closer together over the head, where straight hair turns down.
                    vec3 p(0), next2(0);
                    for (size_t k = 0; k < 3; ++k) { if (share[k] > 0) { const auto& s = guides[size_t(near[k].second)]; p += sampled(s.p, t) * share[k]; next2 += sampled(s.p, t + 0.05F) * share[k]; } }
                    const vec3 way = glm::normalize(next2 - p + vec3(0, -1e-5F, 0));
                    vec3 skin(0, 0, 1);
                    if (const int v = ground.nearest(p); v >= 0) { skin = ground.normal[size_t(v)]; }
                    vec3 normal = lightOf(p, skin);
                    const vec3 aside = glm::normalize(glm::cross(way, normal) + vec3(1e-6F)), out = glm::normalize(glm::cross(aside, way));
                    if (matted) {
                        const float thickness = 0.0042F * (0.80F + 0.4F * marks::unit(lock * 29U)) * (1 - 0.35F * ease(0.85F, 1.0F, t)), hold = ease(0.0F, 0.03F, down);
                        vec3 ring;
                        if (style == HairLook::locs) { const float turn = around + down * 60.0F; ring = (aside * std::cos(turn) + out * std::sin(turn)) * (thickness * std::sqrt(0.35F + 0.65F * luck2) * (1 + 0.16F * std::sin(down * 520.0F + float(lock % 63U)))); }
                        else { const float b = tau2 * (down / 0.021F + float(int(luck * 3.0F)) / 3.0F), in = (luck3 - 0.5F) * tau2; ring = aside * (0.0030F * std::sin(b) + 0.0011F * std::cos(in)) + out * (0.0017F * std::sin(2 * b) + 0.0011F * std::sin(in)); }
                        normal = glm::normalize(normal * 0.35F + glm::normalize(ring + out * 1e-5F) * 0.8F);
                        p += glm::mix(off, ring, hold);
                    } else {
                        const float ringlet = ease(0.05F, 0.35F, look.curl) * ease(0.015F, 0.09F, down), gathered = glm::mix(1 - (0.35F + 0.55F * look.clump) * ease(0.0F, 0.9F, t), 0.42F - 0.12F * t, ringlet), waves = look.wave * ease(0.05F, 0.22F, down) * 0.019F, turn = tau2 * down / look.waveSize * (0.98F + 0.04F * marks::unit(lock * 31U)) + phase;
                        p += off * gathered * (1 + 0.5F * ease(0.05F, 0.2F, down) * (1 - ringlet)) + fan * ease(0.03F, 0.25F, down) * (1 + look.messy);
                        p += (aside * (0.70F * std::sin(turn)) + out * (0.80F * std::cos(turn) + 0.30F)) * waves;     // Mostly in and out: that is what the light shows.
                        p += (aside * (luck - 0.5F) + out * std::abs(luck3 - 0.3F)) * (0.0032F + 0.030F * stray * t) * (0.5F + look.messy) * ease(0.02F, 0.12F, down);
                        vec3 turned(0);
                        if (look.curl > 0.05F) { const float coil = (marks::unit(lock * 47U) < 0.5F ? 1.0F : -1.0F) * down * 6.2831853F / (glm::mix(0.066F, 0.030F, look.curl) * (0.85F + 0.3F * marks::unit(lock * 53U))) + around; turned = aside * std::cos(coil) + out * std::sin(coil); p += turned * (glm::mix(0.0185F, 0.0110F, look.curl) * std::min(1.0F, look.curl * 3.0F) * ease(0.02F, 0.09F, down)); }
                        normal = glm::normalize(normal * (1 - 0.35F * ringlet) + turned * (1.2F * ringlet) + ((way * (1.15F * std::sin(turn)) + aside * (0.35F * std::cos(turn))) * look.wave * ease(0.05F, 0.22F, down) + aside * ((marks::unit(lock * 37U) - 0.5F) * 0.55F + (luck - 0.5F) * 0.25F)));
                    }
                    ground.off(p, i == 0 ? -0.001F : 0.0012F + 0.0015F * luck2);
                    beads.push_back({p, normal, dye(lock, t, over, luck, std::clamp((centre.y + 0.050F * size - p.y) / std::max(0.85F * length * size, 0.16F), 0.0F, 1.0F)), down});
                }
                if (hatted > 0) { for (size_t i = 1; i < beads.size(); ++i) { press(beads[i].at); } }
                if (!matted) {
                    // The skin pushed each place on its own, which left corners: round them, and turn the light with them.
                    for (int pass = 0; pass < (look.curl > 0.05F ? 1 : 3); ++pass) { vec3 was = beads[0].at, light = beads[0].normal; for (size_t i = 1; i + 1 < beads.size(); ++i) { const vec3 here = beads[i].at, lit = beads[i].normal; if (i > 1) { beads[i].at = here * 0.5F + (was + beads[i + 1].at) * 0.25F; } beads[i].normal = glm::normalize(lit * 0.5F + (light + beads[i + 1].normal) * 0.25F); was = here; light = lit; } }
                    for (size_t i = 1; i < beads.size(); ++i) { ground.off(beads[i].at, 0.0010F); }
                }
                // However it curls, it stays off the eyes and the mouth.
                if (!matted && !tied && !frames) {
                    for (size_t i = 2; i < beads.size(); ++i) {
                        vec3& b = beads[i].at;
                        if (b.z < centre.z + 0.030F * size || b.y < centre.y - 0.130F * size) { continue; }
                        const float open = (0.040F + 0.012F * ease(centre.y + 0.03F * size, centre.y - 0.03F * size, b.y) + 0.010F * luck) * size, gone = open - b.x * side;
                        if (gone > 0) { b.x += side * gone * 0.9F * std::max(ease(0.05F, 0.25F, look.curl), ease(0.35F, 0.70F, look.wave)) * ease(centre.y + 0.075F * size, centre.y + 0.040F * size, b.y); }
                    }
                }
                // Beside the parting hair is combed off from the very line: it leaves a seam, not a stripe.
                if (!matted && beads.size() > 3) { const float beside2 = std::abs(q.x - look.part * (0.35F + 0.65F * ease(-0.02F, 0.08F, q.z))), pull = std::clamp(beside2 - 0.0011F * luck * luck, 0.0F, 0.009F) * ease(0.018F, 0.006F, beside2) * ease(-0.03F, 0.0F, q.z); for (size_t i = 0; i < 3; ++i) { beads[i].at -= left * (side * pull * (1 - 0.33F * float(i))); ground.off(beads[i].at, i == 0 ? 0.0003F : 0.0014F); } }
                if (matted) { strip(r, dice(0.0016F, 0.0024F), 0.8F, dice(-0.5F, 0.5F)); }
                else { strip(r, stray > 0 ? 0.0007F : dice(0.0014F, 0.0025F) * (frames ? 0.70F : 1.0F) * glm::mix(look.hairline < 0 ? 0.26F : 0.45F, 1.0F, ease(0.001F, 0.014F, q.y - marks::hairline(marks::round(q), look.recede, look.hairline))), 0.55F, dice(-0.55F, 0.55F)); }
                continue;
            }
            // Drawn back to the tie, tight over the head.
            const auto& tie = ties[pairs && sideOf(q) < 0 ? 1 : 0];
            const vec3 a = glm::normalize(r.at - centre), b = glm::normalize(tie.at - centre);
            const float angle = std::acos(std::clamp(glm::dot(a, b), -1.0F, 1.0F)), ra = glm::distance(r.at, centre), rb = glm::distance(tie.at, centre);
            const vec3 cross = std::abs(tie.out.y) < 0.95F ? glm::normalize(glm::cross(up, tie.out)) : left, rise = glm::normalize(glm::cross(tie.out, cross));
            // Where in the tail it goes on: as it comes in, from that side.
            const vec3 came = a - b * glm::dot(a, b);
            const vec2 spot = glm::normalize(vec2(glm::dot(came, cross), glm::dot(came, rise)) + vec2(luck - 0.5F, luck2 - 0.5F) * 0.7F + 1e-5F) * std::sqrt(0.08F + 0.92F * luck3);
            const int over2 = std::clamp(int(angle * ra / 0.018F), 2, 12);
            const uint32_t lock = marks::mixed(uint32_t(std::atan2(spot.y, spot.x) * 6.0F + 40.0F) * 131U + uint32_t(luck3 * 3.0F) * 7U + look.seed);
            float down = 0;
            vec3 last = r.at;
            for (int i = 0; i <= over2; ++i) {
                const float t = float(i) / float(over2), s = std::sin(angle);
                const vec3 way = s > 0.02F ? (a * std::sin((1 - t) * angle) + b * std::sin(t * angle)) / s : glm::normalize(glm::mix(a, b, t));
                vec3 p = centre + way * glm::mix(ra, rb, t), skin = way;
                for (int pass = 0; pass < 2; ++pass) { const int v = ground.nearest(p); if (v < 0) { break; } skin = ground.normal[size_t(v)]; const float d = glm::dot(p - ground.at[size_t(v)], skin), goal = i == 0 ? -0.0008F : 0.0020F + 0.0030F * luck2 + 0.010F * look.volume * std::sin(t * 3.14159F) * rank(q) + t * t * 0.004F; if (t < 0.9F) { p -= skin * (d - goal); } }
                p = glm::mix(p, tie.at + (cross * spot.x + rise * spot.y) * tie.girth, ease(glm::mix(0.72F, 0.86F, ease(0.45F, 0.85F, tie.out.y)), 1.0F, t));
                if (t < 0.9F && hatted > 0) { press(p); }
                down += glm::distance(last, p);
                last = p;
                beads.push_back({p, glm::normalize(way * 0.6F + skin * 0.6F), dye(lock, t * 0.35F + 0.05F, 0.55F + 0.45F * luck2, luck), std::min(down, 0.0499F * float(i > 0))});
            }
            const float before = down, tailLong = glm::distance(tie.run.front(), tie.run.back()) > 0 ? length * 0.92F * dice(0.70F, 1.04F) : 0;
            if (style == HairLook::bun) {
                // Three ropes wound inward, one on top of the other, each twisted: a bun shows its strands going round and under.
                const float big = (0.020F + 0.032F * std::sqrt(length)) * (0.8F + 0.4F * look.volume), fat = big * 0.40F, bundle = std::floor(luck * 2.999F), begin = tau2 * bundle / 3.0F + 0.5F, in = luck2 * tau2, deep2 = std::sqrt(0.30F + 0.70F * luck3), turns = 1.15F, loose = marks::unit(lock * 41U) < 0.10F + 0.25F * look.messy ? (0.4F + look.messy) : 0.0F;
                const int parts = 26;
                for (int i = 1; i <= parts; ++i) {
                    const float t = float(i) / float(parts), round = begin + turns * tau2 * t, wide = big * glm::mix(0.72F, 0.20F, ease(0.0F, 1.0F, t)), tall = fat * (0.55F + 1.25F * t), rope = fat * (1 - 0.30F * t) * ease(-0.10F, 0.18F, t) * (0.92F + 0.16F * marks::unit(uint32_t(bundle) * 5U + look.seed));
                    const vec3 ring = cross * std::cos(round) + rise * std::sin(round);
                    const float twist = in + 5.5F * t;
                    const vec3 swell = ring * std::cos(twist) + tie.out * std::sin(twist);
                    vec3 p = tie.at + tie.out * tall + ring * wide + swell * (rope * deep2) + (ring * 0.7F + fanOf(lock) * 0.6F) * (loose * 0.011F * std::sin(t * 3.14159F));
                    ground.off(p, 0.0020F);
                    down += glm::distance(last, p);
                    last = p;
                    beads.push_back({p, glm::normalize(swell + 0.35F * ring + 0.35F * tie.out), dye(lock, 0.3F + 0.4F * t, 0.25F + 0.75F * deep2 * ease(-0.5F, 0.8F, std::sin(twist) + 0.4F), luck), 0.0499F});
                }
            } else {
                const bool plaited = style == HairLook::braid || style == HairLook::braids;
                const int parts = std::clamp(int(tailLong / (plaited ? 0.013F : 0.022F)), 6, 44);
                vec3 u = cross;
                const float bundle = std::floor(luck * 2.999F), in = luck2 * tau2, deep2 = std::sqrt(luck3);
                for (int i = 1; i <= parts; ++i) {
                    const float t = float(i) / float(parts), s = tailLong * t / (length * 0.92F);
                    const vec3 p0 = sampled(tie.run, s), way = glm::normalize(sampled(tie.run, s + 0.03F) - sampled(tie.run, s - 0.03F) + vec3(0, -1e-6F, 0));
                    u = glm::normalize(u - way * glm::dot(u, way));
                    const vec3 w = glm::cross(way, u);
                    vec3 o, normal;
                    if (plaited && tailLong * (1 - t) > 0.035F) {
                        // Three bundles over and under each other.
                        const float b2 = tau2 * (tailLong * t / 0.082F + bundle / 3.0F), fat = tie.girth * 0.78F * (1 - 0.35F * s) * ease(-0.05F, 0.05F, t);
                        const vec3 core = u * (1.12F * fat * std::sin(b2)) + w * (0.60F * fat * std::sin(2 * b2)), skin = u * std::cos(in) + w * std::sin(in);
                        o = core + skin * (fat * 0.80F * deep2);
                        normal = glm::normalize(skin * 0.75F + core / fat * 0.45F);
                    } else {
                        const float swell = plaited ? tie.girth * 0.9F : tie.girth * (1 + (0.55F + 1.5F * look.volume) * ease(0.0F, 0.30F, t)) * (1 - 0.45F * ease(0.55F, 1.0F, t)), turn = tau2 * tailLong * t / look.waveSize + marks::unit(lock * 23U) * 1.5F;
                        o = (u * spot.x + w * spot.y) * swell + (u * std::sin(turn) + w * std::cos(turn) * 0.6F) * (look.wave * 0.013F * ease(0.05F, 0.3F, t)) + fanOf(lock) * (0.010F * t * (0.6F + look.messy));
                        vec3 rolled(0);
                        if (look.curl > 0.05F) { const float coil = (marks::unit(lock * 43U) + 0.13F * luck) * tau2 + tailLong * t * 6.2831853F / glm::mix(0.050F, 0.022F, look.curl); o = o * (1 - 0.35F * ease(0.0F, 0.2F, t)) + (u * std::cos(coil) + w * std::sin(coil)) * (0.019F * std::min(1.0F, look.curl * 2.0F) * ease(0.0F, 0.15F, t)); rolled = (u * std::cos(coil) + w * std::sin(coil)) * (1.4F * ease(0.05F, 0.35F, look.curl) * ease(0.0F, 0.12F, t)); o *= 1 + 0.45F * look.curl * ease(0.05F, 0.35F, t); }
                        normal = glm::normalize((u * spot.x + w * spot.y) * 1.0F + u * std::sin(turn) * 0.25F * look.wave + rolled + vec3(1e-5F));
                    }
                    vec3 p = p0 + o;
                    ground.off(p, 0.0015F);
                    down += glm::distance(last, p);
                    last = p;
                    beads.push_back({p, normal, dye(lock, 0.35F + 0.65F * t, 0.30F + 0.70F * deep2, luck), 0.05F + tailLong * t});
                }
            }
            (void)before;
            const float edge = q.y - marks::hairline(marks::round(q), look.recede, look.hairline);
            strip(r, dice(0.0014F, 0.0026F) * glm::mix(0.26F, 1.0F, ease(0.001F, 0.016F, edge)), 0.5F, dice(-0.45F, 0.45F));
        }
        // Along the hairline short fine hairs that no tie reaches: they soften the edge.
        if (!matted) {
            const auto fluff = [&](vec3 p) { const float edge = p.y - marks::hairline(marks::round(p), look.recede, look.hairline); return 210000.0F * look.dense * ease(-0.006F, 0.001F, edge) * ease(0.012F, 0.004F, edge) * marks::scalp(p, look.recede, 0.012F, look.hairline); };
            g.deep = 0.55F;
            g.scatter(0, fluff, [&](const Root& r) {
                const float a = marks::round(r.plain), behind = ease(60, 100, a);
                const vec3 flow = along(vec3(r.plain.x * 7.0F + dice(-0.35F, 0.35F), glm::mix(0.75F, -0.6F, behind), -0.45F + dice(-0.3F, 0.3F)), r.normal);
                const float long2 = dice(0.006F, 0.020F);
                std::array<vec3, 4> points{};
                points[0] = r.at - r.normal * 0.0003F;
                for (int i = 1; i <= 3; ++i) { points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(flow + r.normal * (0.22F - 0.16F * float(i))) * (long2 / 3); }
                g.ribbon(r, points, dice(0.00014F, 0.00024F), 0.35F, shade(look.colour * 0.9F, look.grey, 0.4F), 0.36F, 0.64F, dice(-0.5F, 0.5F), 0.6F);
            });
        }
        // What holds it: a band round the root of each tail.
        for (const auto& t : ties) {
            if (style == HairLook::bun) { break; }
            assets::Material band;
            band.roughness = 0.85F;
            band.baseColor = glm::vec4(glm::mix(look.colour * 0.6F, vec3(0.02F), 0.6F), 1);
            const auto of = uint32_t(mesh.materials.size());
            mesh.materials.push_back(band);
            const vec3 way = glm::normalize(sampled(t.run, 0.08F) - t.at), u = glm::normalize(glm::cross(way, std::abs(way.y) < 0.9F ? up : front)), w = glm::cross(way, u);
            const auto first = uint32_t(mesh.vertices.size());
            for (uint32_t i = 0; i <= 20; ++i) { for (uint32_t k = 0; k <= 8; ++k) {
                const float a = tau2 * float(i) / 20, b = tau2 * float(k) / 8;
                const vec3 ring = u * std::cos(a) + w * std::sin(a), n = ring * std::cos(b) + way * std::sin(b);
                assets::Vertex v{};
                v.position = t.at + way * 0.004F + ring * (t.girth * 1.02F) + n * 0.0032F;
                v.normal = n; v.color = glm::vec4(1); v.material = of; v.uv = {float(i), float(k)}; v.tangent = glm::vec4(way, 1);
                v.joints = {uint16_t(headJoint), 0, 0, 0}; v.weights = {1, 0, 0, 0}; v.morph = roots.empty() ? 0U : roots.front().near;
                mesh.vertices.push_back(v);
                mesh.centres.push_back(body.joint[size_t(headJoint)]);
            } }
            for (uint32_t i = 0; i < 20; ++i) { for (uint32_t k = 0; k < 8; ++k) { const uint32_t a = first + i * 9 + k; for (const uint32_t e : {0U, 9U, 10U, 0U, 10U, 1U}) { mesh.indices.push_back(a + e); } } }
        }
    }
    // ---- The head ----
    if (style == HairLook::crop && look.top > 0.001F) {
        const vec3 crown(0.014F, 1.766F, 0.004F);
        // Cropped hair is many fine hairs that stand; longer hair is locks that lie, and takes fewer, wider strips.
        const float crop = ease(0.050F, 0.024F, look.top), coil = ease(0.55F, 0.95F, look.curl) * crop;
        const auto thick = [&](vec3 p) { return (210000.0F + 130000.0F * ease(1.70F, 1.74F, p.y)) * glm::mix(1.0F, 3.3F - 1.2F * ease(1.700F, 1.742F, p.y), crop) * look.dense * marks::faded(p, look.fade * crop, look.recede) * marks::scalp(p, look.recede, 0.013F + 0.010F * ease(0.06F, 0.09F, p.z), look.hairline) * (1 - ease(0.35F, 0.65F, covered(p))); };
        g.scatter(0, thick, [&](const Root& r) {
            const vec3 p = r.plain;
            const float a = marks::round(p), high = ease(1.700F, 1.742F, p.y), behind = ease(95, 140, a);
            // Clippers: short at the edge, longer upward.
            const float edge = p.y - marks::hairline(a, look.recede, look.hairline), side = glm::mix(look.nape, look.sides, ease(0.004F, 0.022F + 0.050F * look.fade, edge));
            float length = glm::mix(side, look.top, ease(0.0F, 1.0F, high * (1 - 0.25F * behind)));
            if (a < 50) { length = glm::mix(length * 0.40F, length, ease(-0.001F, 0.014F, edge)); }     // Fine short hairs along the forehead.
            // Tufts: hairs a few millimetres round lean one way, and their tips find each other.
            const vec3 q = p * 1000.0F;
            const float cell = glm::mix(6.0F + 90.0F * look.top, 3.1F + 60.0F * look.top, crop) * glm::mix(1.0F, 0.72F, coil);
            const auto lock = marks::spots(q / cell + 0.4F * noise(q / 5.0F, 5), look.seed + 3);
            const float wild = look.messy * (marks::unit(lock.id * 3U) - 0.5F) * 2, tall = marks::unit(lock.id * 5U);
            length *= (1 + 0.60F * look.messy * (tall - 0.5F)) * dice(0.72F, 1.08F);
            // Which way it lies: out from the crown; forward, back or across on top; down the sides.
            vec3 flow = along(p - crown, r.plainNormal) * (0.55F + 0.5F * behind);
            flow += front * look.ahead * high * (1 - behind) + left * look.sweep * high * ease(0.0F, 0.09F, p.z) + left * (p.x > 0 ? 1.0F : -1.0F) * 0.15F * high - up * (1 - high) * 0.9F;
            // Along the forehead hairs are finer, stand up and point forward, never sideways.
            const float fringe = a < 60 ? ease(0.013F, 0.001F, edge) * ease(60, 45, a) : 0.0F;
            flow = glm::mix(flow, front * 0.6F + up * 0.8F + left * p.x * 6.0F, 0.85F * fringe);
            flow = along(flow, r.normal);
            const float bend = wild * 1.1F + dice(-0.22F, 0.22F) * (0.5F + look.messy);
            flow = glm::normalize(flow * std::cos(bend) + glm::cross(r.normal, flow) * std::sin(bend));
            const float stand = glm::mix(look.lift, std::max(look.lift, 0.66F), crop), lift = std::clamp(stand * (glm::mix(0.60F, 0.36F, crop) + glm::mix(0.40F, 0.64F, crop) * high) + 0.30F * look.messy * (tall - 0.4F) + dice(-0.12F, 0.12F), 0.08F, 1.0F);
            const int parts = length > 0.045F ? 6 : length > 0.018F || coil > 0.3F ? 4 : length > 0.007F ? 3 : 2;
            std::array<vec3, 8> points{};
            points[0] = r.at - r.normal * 0.0006F;
            const float step = length / float(parts), twist = marks::unit(lock.id * 7U) * 6.3F, droop = glm::mix(0.85F, 0.40F, crop);
            const vec3 gather = (lock.to - r.plainNormal * glm::dot(lock.to, r.plainNormal)) * (cell * 0.001F * glm::mix(0.35F, 0.62F, crop) * (0.4F + look.clump) * (1 + 0.35F * coil)) * std::min(1.0F, length / 0.006F);
            for (int i = 1; i <= parts; ++i) {
                const float t = float(i) / float(parts);
                vec3 way = r.normal * lift * (1.15F - droop * t) + flow * (0.30F + 0.9F * (1 - lift) + (0.95F - droop) * 0.55F * t);
                way += (vec3(std::cos(twist + t * 7), std::sin(twist * 1.7F + t * 6), std::sin(twist + t * 7))) * look.curl * (0.35F + 0.8F * t) * (1 - 0.4F * coil);
                way -= up * (0.35F + 1.9F * ease(0.040F, 0.062F, length) * ease(0.62F, 0.30F, look.lift)) * t * std::min(1.0F, length / 0.06F);      // Long and laid flat, it drapes over the round of the head.
                points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(way) * step;
                const vec3 off = points[size_t(i)] - r.at;                          // Never back into the scalp.
                const float out = glm::dot(off, r.normal), least = 0.0009F + 0.0012F * t - glm::dot(off - r.normal * out, off - r.normal * out) / 0.18F;
                if (out < least) { points[size_t(i)] += r.normal * (least - out); }
            }
            const vec3 aside = glm::cross(r.normal, flow);
            for (int i = 1; i <= parts; ++i) {
                const float t = float(i) / float(parts);
                points[size_t(i)] += gather * (t * std::sqrt(t));
                if (coil > 0) { const float turn = twist + t * 5.6F; points[size_t(i)] += (flow * std::cos(turn) + aside * std::sin(turn)) * (0.0010F * coil * t); }
            }
            const float width = glm::mix(length > 0.012F ? dice(0.0012F, 0.0021F) : dice(0.0007F, 0.0012F), dice(0.00055F, 0.00090F), crop) * (1 - 0.55F * fringe);
            g.deep = glm::mix(glm::mix(0.40F, 0.20F, crop), 0.60F, fringe);
            g.ribbon(r, std::span(points).first(size_t(parts) + 1), width, 0.5F, shade(look.colour, look.grey, 0.45F, marks::unit(lock.id * 13U)) * std::exp(0.40F * (marks::unit(lock.id * 11U) - 0.5F)), 0.0F, 1.0F, dice(-1.1F, 1.1F), glm::mix(0.62F, 0.45F, crop));
        });
    }

    // ---- Beard ----
    if (look.beard > 0.0004F && look.beardDense > 0) {
        const bool real = look.beard > 0.006F;
        const auto thick = [&](vec3 p) { return (real ? 780000.0F : 1300000.0F) * look.beardDense * std::pow(marks::beard(p), 1.25F); };
        g.scatter(0, thick, [&](const Root& r) {
            const vec3 p = r.plain;
            const float x = std::abs(p.x), a = marks::round(p), lip = ease(1.600F, 1.606F, p.y) * ease(26, 18, a);
            const float length = look.beard * dice(0.55F, 1.1F) * glm::mix(1.0F, 0.62F, ease(25, 60, a)) * (1 - 0.25F * lip);
            vec3 flow = -up * 0.9F + left * (p.x > 0 ? 1.0F : -1.0F) * (lip * ease(0.002F, 0.014F, x) * 1.0F + 0.12F) + front * 0.20F;
            if (p.y < 1.560F) { flow = -up * 0.2F + front * 0.8F; }
            flow = along(flow, r.normal);
            const auto lock = marks::spots(p * 1000.0F / 3.0F, look.seed + 41);
            const float bend = dice(-0.40F, 0.40F) + 0.6F * noise(p * 260.0F, 21), coil = ease(0.4F, 1.0F, look.curl), twist = marks::unit(lock.id * 7U) * 6.3F;
            flow = glm::normalize(flow * std::cos(bend) + glm::cross(r.normal, flow) * std::sin(bend));
            const float lift = real ? dice(0.30F, 0.62F) : dice(0.35F, 0.8F);
            const int parts = real ? 4 : 2;
            std::array<vec3, 5> points{};
            points[0] = r.at - r.normal * 0.0003F;
            for (int i = 1; i <= parts; ++i) {
                const float t = float(i) / float(parts);
                const vec3 way = r.normal * lift * (1.2F - 0.6F * t) + flow * (0.7F + 0.4F * t) + vec3(dice(-1, 1), dice(-1, 1), dice(-1, 1)) * 0.10F;
                points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(way) * (length / float(parts));
            }
            if (real) {
                const vec3 gather = (lock.to - r.plainNormal * glm::dot(lock.to, r.plainNormal)) * 0.0015F, aside = glm::cross(r.normal, flow);
                for (int i = 1; i <= parts; ++i) { const float t = float(i) / float(parts), turn = twist + t * 5.0F; points[size_t(i)] += gather * t + (flow * std::cos(turn) + aside * std::sin(turn)) * (0.0009F * coil * t); }
            }
            const vec3 colour = shade(look.beardColour, look.beardGrey, 0.6F, marks::unit(lock.id * 13U));
            g.deep = real ? 0.26F : 0.75F;
            if (real) { g.ribbon(r, std::span(points).first(size_t(parts) + 1), dice(0.00030F, 0.00046F), 0.5F, colour, 0.25F, 0.75F, dice(-1.2F, 1.2F), 0.45F); }
            else { g.ribbon(r, std::span(points).first(size_t(parts) + 1), dice(0.00021F, 0.00031F), 0.55F, colour * 0.85F, 0.37F, 0.63F, dice(-0.7F, 0.7F), 0.5F); }
        });
    }

    // ---- Brows ----
    g.deep = 0.6F;
    if (look.brows > 0) {
        const vec3 arch(look.browArch, look.browThick, look.browLift);
        const auto thick = [&](vec3 p) { return (1500000.0F + 1100000.0F * look.browSoft) * std::min(look.brows, 2.6F) * marks::brow(p, arch); };
        g.scatter(0, thick, [&](const Root& r) {
            vec3 way(1, 0, 0);
            marks::brow(r.plain, arch, &way);
            const vec3 flow = along(way + vec3(dice(-0.10F, 0.10F), dice(-0.42F, 0.42F), 0), r.normal);
            const float x = std::abs(r.plain.x), length = dice(0.0055F, 0.0088F) * (0.75F + 0.35F * ease(0.012F, 0.028F, x)) * (1 - 0.30F * ease(0.042F, 0.054F, x));
            std::array<vec3, 4> points{};
            points[0] = r.at - r.normal * 0.0002F;
            for (int i = 1; i <= 3; ++i) { const float t = float(i) / 3; points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(flow + r.normal * (0.34F - 0.42F * t) - up * 0.10F * t) * (length / 3); }
            g.ribbon(r, points, dice(0.00016F, 0.00025F) * (1 - 0.30F * look.browSoft), 0.40F, shade(look.beardColour * (0.80F - 0.38F * look.browSoft), look.beardGrey * 0.40F, 0.5F - 0.35F * look.browSoft), 0.36F, 0.64F, dice(-0.4F, 0.4F), 0.6F);
        });
    }

    // ---- Lashes ----
    if (look.lashes > 0) {
        const int head = atlas.joint("head");
        std::vector<uint32_t> lids;  // The skin round the eyes, which the lashes go with.
        for (uint32_t v = 0; v < body.fine.size(); ++v) { const vec3 p = atlas.plain().fine[v]; if (p.z > 0.08F && std::abs(p.y - 1.667F) < 0.014F && std::abs(std::abs(p.x) - 0.032F) < 0.024F) { lids.push_back(v); } }
        for (int lid = 0; lid < 2; ++lid) {
            const auto rows = lid == 0 ? atlas.lashUp : atlas.lashLow;
            const size_t columns = rows.size() / 6;
            for (size_t eye = 0; eye < 2; ++eye) {
                const auto at = [&](float c, size_t k) {
                    const size_t i = std::min(size_t(c), columns - 2);
                    const float t = c - float(i);
                    return glm::mix(body.base[rows[(eye * columns + i) * 3 + k]], body.base[rows[(eye * columns + i + 1) * 3 + k]], t);
                };
                const int n = lid == 0 ? 132 : 44;
                for (int i = 0; i < n; ++i) {
                    const float u = (float(i) + dice()) / float(n), c = u * float(columns - 1) * 0.94F, group = std::sin(u * 95.0F) * 0.35F;
                    Root r{};
                    r.at = at(c, 0);
                    r.normal = glm::normalize(at(c, 2) - at(c, 0) + vec3(0, 0, 0.004F));
                    r.centre = r.at;
                    float nearest = 1e9F;
                    for (const uint32_t v : lids) { const vec3 d = body.fine[v] - r.at; if (glm::dot(d, d) < nearest) { nearest = glm::dot(d, d); r.near = v; } }
                    r.joints[0] = uint16_t(head);
                    r.weights[0] = 1;
                    const float length = (lid == 0 ? 0.0066F : 0.0034F) * dice(0.75F, 1.1F) * look.lashes * (0.72F + 0.4F * ease(0.75F, 0.25F, u));
                    const vec3 out = glm::normalize(at(c, 1) - at(c, 0) + (at(c, 2) - at(c, 0)) * 0.3F + left * ((eye == 0 ? 1.0F : -1.0F) * (0.0035F * (0.6F - u) + 0.0006F * group))), curl = (lid == 0 ? up : -up);
                    std::array<vec3, 5> points{};
                    points[0] = r.at;
                    for (int k = 1; k <= 4; ++k) { const float t = float(k) / 4; points[size_t(k)] = points[size_t(k - 1)] + glm::normalize(out + curl * ((lid == 0 ? -0.35F : -0.10F) + 1.25F * t) * 0.75F) * (length / 4); }
                    g.ribbon(r, points, lid == 0 ? 0.00022F : 0.00015F, 0.25F, look.beardColour * 0.35F, 0.36F, 0.64F, 0, 0.3F);
                }
            }
        }
    }

    // ---- Chest, and down the middle of the belly ----
    if (look.chest > 0) {
        const auto thick = [&](vec3 p) {
            const float x = std::abs(p.x);
            if (p.z < 0.04F || p.y > 1.45F || p.y < 0.98F || x > 0.15F) { return 0.0F; }
            const float breast = std::exp(-std::pow((p.y - 1.325F) / 0.055F, 2.0F)) * (0.75F * std::exp(-std::pow(x / 0.034F, 2.0F)) + 0.45F * std::exp(-std::pow((x - 0.070F) / 0.036F, 2.0F))), ring = 0.35F * std::exp(-std::pow((std::hypot(x - 0.106F, p.y - 1.300F) - 0.016F) / 0.007F, 2.0F));
            const float line = std::exp(-std::pow(x / (0.007F + 0.030F * ease(1.08F, 0.99F, p.y)), 2.0F)) * ease(1.24F, 1.08F, p.y) * 0.8F;
            return 62000.0F * look.chest * std::max(std::max(breast, ring), line) * (0.75F + 0.5F * noise(p * 60.0F, 91));
        };
        g.scatter(1, thick, [&](const Root& r) {
            const float x = r.plain.x;
            const vec3 flow = along(vec3(x * -4.0F + dice(-0.5F, 0.5F), (r.plain.y > 1.27F ? 0.35F : -0.9F) + dice(-0.45F, 0.45F), 0), r.normal), aside = glm::cross(r.normal, flow);
            const float length = dice(0.007F, 0.018F), curl = dice(-1.6F, 1.6F);
            std::array<vec3, 4> points{};
            points[0] = r.at - r.normal * 0.0002F;
            for (int i = 1; i <= 3; ++i) { const float t = float(i) / 3; points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(flow * std::cos(curl * t) + aside * std::sin(curl * t) + r.normal * (0.40F - 0.40F * t)) * (length / 3); }
            g.ribbon(r, points, dice(0.00016F, 0.00025F), 0.4F, shade(look.beardColour * 1.5F, look.beardGrey, 0.5F), 0.37F, 0.63F, dice(-0.5F, 0.5F), 0.6F);
        });
    }

    // ---- Forearms and shins ----
    if (look.arms > 0) {
        const auto& plain = atlas.plain();
        std::array<vec3, 8> bone{};
        for (int s = 0; s < 2; ++s) { const std::string n = s == 0 ? "l" : "r"; const size_t k = size_t(s) * 4; bone[k] = plain.joint[size_t(atlas.joint(n + "fore"))]; bone[k + 1] = plain.joint[size_t(atlas.joint(n + "hand"))]; bone[k + 2] = plain.joint[size_t(atlas.joint(n + "calf"))]; bone[k + 3] = plain.joint[size_t(atlas.joint(n + "foot"))]; }
        const auto limb = [&](vec3 p, bool arm, vec3& way) {
            const size_t k = (p.x > 0 ? 0U : 4U) + (arm ? 0U : 2U);
            const vec3 d = bone[k + 1] - bone[k];
            way = glm::normalize(d);
            return glm::dot(p - bone[k], d) / glm::dot(d, d);
        };
        const auto thick = [&](vec3 p) {
            vec3 way;
            const bool arm = std::abs(p.x) > 0.26F && p.y > 0.75F;
            if (!arm && p.y > 0.60F) { return 0.0F; }
            const float t = limb(p, arm, way);
            if (arm) { const vec3 back = glm::normalize(vec3(p.x > 0 ? 0.6F : -0.6F, 0.6F, 0.2F)); const vec3 from = p - bone[p.x > 0 ? 0 : 4] - way * glm::dot(p - bone[p.x > 0 ? 0 : 4], way); return 95000.0F * look.arms * ease(0.0F, 0.25F, t) * ease(1.02F, 0.93F, t) * (0.18F + 0.82F * ease(-0.2F, 0.5F, glm::dot(glm::normalize(from), back))); }
            return 60000.0F * look.arms * ease(-0.15F, 0.15F, t) * ease(1.0F, 0.90F, t);
        };
        g.scatter(1, thick, [&](const Root& r) {
            vec3 way;
            const bool arm = std::abs(r.plain.x) > 0.26F && r.plain.y > 0.75F;
            limb(r.plain, arm, way);
            const vec3 round2 = glm::cross(r.normal, way) * (arm ? 0.55F : 0.15F) * (r.plain.x > 0 ? 1.0F : -1.0F);
            const vec3 flow = along(way + round2 + vec3(dice(-1, 1), dice(-1, 1), dice(-1, 1)) * 0.28F, r.normal);
            const float length = dice(0.008F, 0.019F);
            std::array<vec3, 4> points{};
            points[0] = r.at - r.normal * 0.0002F;
            for (int i = 1; i <= 3; ++i) { points[size_t(i)] = points[size_t(i - 1)] + glm::normalize(flow + r.normal * (0.42F - 0.16F * float(i)) + glm::cross(r.normal, flow) * dice(-0.15F, 0.15F)) * (length / 3); }
            g.ribbon(r, points, dice(0.00016F, 0.00026F), 0.4F, shade(look.beardColour * 2.6F + vec3(0.030F, 0.016F, 0.006F), look.beardGrey * 0.7F, 0.5F), 0.37F, 0.63F, dice(-0.5F, 0.5F), 0.6F);
        });
    }
}

} // namespace engine::human

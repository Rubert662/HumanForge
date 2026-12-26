#include "human/gear.hpp"

#include "core/jobs.hpp"
#include "human/marks.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <mutex>

namespace engine::human {
namespace {

using glm::vec2;
using glm::vec3;
using marks::ease;
using marks::noise;

constexpr float tau = glm::two_pi<float>();

struct Bones { glm::u16vec4 joints{0}; glm::vec4 weights{1, 0, 0, 0}; vec3 centre{0}; };

struct Builder {
    assets::Mesh& mesh;
    std::function<Bones(vec3)> bones;

    uint32_t vertex(vec3 at, vec2 uv, uint32_t material, vec3 colour = vec3(1)) {
        assets::Vertex v{};
        v.position = at;
        v.uv = uv;
        v.material = material;
        v.color = glm::vec4(colour, 1);
        const auto b = bones(at);
        v.joints = b.joints;
        v.weights = b.weights;
        mesh.vertices.push_back(v);
        mesh.centres.push_back(b.centre);
        return uint32_t(mesh.vertices.size() - 1);
    }
    // A grid of points, `wide` a row. Facing: which way the quads turn.
    void grid(const std::vector<vec3>& points, const std::vector<vec2>& uv, size_t wide, uint32_t material, bool flip, vec3 colour = vec3(1), bool closed = false) {
        const auto first = uint32_t(mesh.vertices.size());
        for (size_t i = 0; i < points.size(); ++i) { vertex(points[i], uv[i], material, colour); }
        const size_t rows = points.size() / wide;
        const size_t from = mesh.indices.size();
        for (size_t r = 0; r + 1 < rows; ++r) {
            for (size_t c = 0; c + 1 < wide; ++c) {
                const auto a = first + uint32_t(r * wide + c), b = a + 1, e = a + uint32_t(wide), f = e + 1;
                for (const auto i : flip ? std::array{a, e, f, a, f, b} : std::array{a, f, e, a, b, f}) { mesh.indices.push_back(i); }
            }
        }
        shade(first, from, wide, closed);
    }
    void shade(uint32_t first, size_t from, size_t wide = 0, bool closed = false) {
        std::vector<vec3> normal(mesh.vertices.size() - first, vec3(0)), along(normal.size(), vec3(0));
        for (size_t i = from; i < mesh.indices.size(); i += 3) {
            const auto &a = mesh.vertices[mesh.indices[i]], &b = mesh.vertices[mesh.indices[i + 1]], &c = mesh.vertices[mesh.indices[i + 2]];
            const vec3 n = glm::cross(b.position - a.position, c.position - a.position);
            const vec2 s = b.uv - a.uv, t = c.uv - a.uv;
            const float area = s.x * t.y - s.y * t.x;
            const vec3 u = ((b.position - a.position) * t.y - (c.position - a.position) * s.y) * (area < 0 ? -1.0F : 1.0F);
            for (size_t k = 0; k < 3; ++k) { normal[mesh.indices[i + k] - first] += n; along[mesh.indices[i + k] - first] += u; }
        }
        if (closed && wide > 1) { for (size_t r = 0; r + wide <= normal.size(); r += wide) { normal[r] = normal[r + wide - 1] = normal[r] + normal[r + wide - 1]; } }
        for (size_t i = 0; i < normal.size(); ++i) {
            auto& v = mesh.vertices[first + i];
            v.normal = glm::length(normal[i]) > 1e-14F ? glm::normalize(normal[i]) : vec3(0, 1, 0);
            const vec3 t = along[i] - v.normal * glm::dot(along[i], v.normal);
            v.tangent = glm::vec4(glm::length(t) > 1e-14F ? glm::normalize(t) : glm::normalize(glm::cross(v.normal, vec3(0.3F, 0.2F, 0.9F))), 1);
        }
    }
    // A tube along points; `flat` squeezes it against `up`.
    void tube(const std::vector<vec3>& path, const std::function<float(float)>& radius, float flat, const std::function<vec3(size_t)>& up, uint32_t material, vec2 uv0, vec2 uv1, vec3 colour = vec3(1), float twist = 0, size_t around = 9) {
        std::vector<vec3> p;
        std::vector<vec2> uv;
        for (size_t i = 0; i < path.size(); ++i) {
            const vec3 way = glm::normalize(path[std::min(i + 1, path.size() - 1)] - path[i == 0 ? 0 : i - 1]), u = glm::normalize(up(i) - way * glm::dot(up(i), way)), s = glm::cross(way, u);
            const float t = float(i) / float(path.size() - 1);
            for (size_t k = 0; k < around; ++k) {
                const float a = tau * float(k) / float(around - 1), turn = twist * float(i);
                const vec2 q(std::cos(a), std::sin(a) * flat), w(q.x * std::cos(turn) - q.y * std::sin(turn), q.x * std::sin(turn) + q.y * std::cos(turn));
                p.push_back(path[i] + (s * w.x + u * w.y) * radius(t));
                uv.push_back(glm::mix(uv0, uv1, vec2(t, float(k) / float(around - 1))));
            }
        }
        grid(p, uv, around, material, true, colour, true);
    }
};

template <class T> T spline(const std::vector<T>& k, float t) {
    const float x = std::clamp(t, 0.0F, 1.0F) * float(k.size() - 1);
    const size_t i = std::min(size_t(x), k.size() - 2);
    const float f = x - float(i);
    const T a = i == 0 ? k[0] * 2.0F - k[1] : k[i - 1], b = k[i], c = k[i + 1], d = i + 2 < k.size() ? k[i + 2] : c * 2.0F - b;
    return b + ((c - a) * 0.5F + (a * 2.0F - b * 5.0F + c * 4.0F - d) * 0.5F * f + ((b - c) * 3.0F + d - a) * 0.5F * f * f) * f;
}

// Pictures painted by a function of place: colour, height in metres and roughness.
struct Dab { vec3 colour; float height = 0, rough = 0.8F; };
void paintMaps(assets::Material& m, uint32_t wide, uint32_t high, const std::function<vec2(vec2)>& metres, const std::function<Dab(vec2)>& at) {
    if (m.albedo) { return; }                       // Painted before.
    const auto made = [&] { auto i = std::make_shared<assets::Image>(); i->width = wide; i->height = high; i->rgba.resize(size_t(wide) * high * 4); return i; };
    auto colour = made(), bump = made(), surface = made();
    std::vector<float> h(size_t(wide) * high);
    const auto byte = [](float v) { return std::byte(uint8_t(std::clamp(v, 0.0F, 1.0F) * 255 + 0.5F)); };
    auto& jobs = core::JobSystem::shared();
    jobs.parallelFor(high, [&](size_t row) { const auto y = uint32_t(row); for (uint32_t x = 0; x < wide; ++x) {
        const Dab d = at((vec2(x, y) + 0.5F) / vec2(wide, high));
        const size_t i = size_t(y) * wide + x;
        h[i] = d.height;
        for (size_t k = 0; k < 3; ++k) { colour->rgba[i * 4 + k] = byte(marks::srgb(d.colour[int(k)])); }
        surface->rgba[i * 4] = std::byte{255}; surface->rgba[i * 4 + 1] = byte(d.rough); surface->rgba[i * 4 + 2] = std::byte{0};
        colour->rgba[i * 4 + 3] = surface->rgba[i * 4 + 3] = std::byte{255};
    } });
    jobs.parallelFor(high, [&](size_t row) { const auto y = uint32_t(row); for (uint32_t x = 0; x < wide; ++x) {
        const size_t i = size_t(y) * wide + x;
        const vec2 size = metres((vec2(x, y) + 0.5F) / vec2(wide, high)) / vec2(wide, high);
        const float dx = h[y * size_t(wide) + std::min(x + 1, wide - 1)] - h[y * size_t(wide) + (x ? x - 1 : 0)], dy = h[size_t(std::min(y + 1, high - 1)) * wide + x] - h[size_t(y ? y - 1 : 0) * wide + x];
        const vec3 n = glm::normalize(vec3(-dx / (2 * size.x), dy / (2 * size.y), 1));
        for (size_t k = 0; k < 3; ++k) { bump->rgba[i * 4 + k] = byte(n[int(k)] * 0.5F + 0.5F); }
        bump->rgba[i * 4 + 3] = std::byte{255};
    } });
    m.albedo = colour; m.normal = bump; m.roughnessMap = m.metallicMap = surface; m.gltfMetalRough = true; m.roughness = 1;
}

// Where a ray from inside first meets the skin.
float reach(const Atlas& atlas, const Body& body, vec3 from, vec3 way, float most, uint32_t* near = nullptr) {
    float best = most;
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
        if (atlas.quadPart[q] != Atlas::skin) { continue; }
        const uint32_t* c = &atlas.fineQuads[4 * q];
        if (glm::distance(body.fine[c[0]], from) > most + 0.05F) { continue; }
        for (int half = 0; half < 2; ++half) {
            const vec3 a = body.fine[c[0]], e1 = body.fine[c[half + 1]] - a, e2 = body.fine[c[half + 2]] - a, p = glm::cross(way, e2), s = from - a, r = glm::cross(s, e1);
            const float det = glm::dot(e1, p);
            if (std::abs(det) < 1e-12F) { continue; }
            const float u = glm::dot(s, p) / det, v = glm::dot(way, r) / det, t = glm::dot(e2, r) / det;
            if (u >= -0.001F && v >= -0.001F && u + v <= 1.001F && t > 0 && t < best) { best = t; if (near) { *near = c[0]; } }
        }
    }
    return best;
}

} // namespace

Shoe readShoe(const nlohmann::json& j) {
    Shoe s;
    const auto take = [&](const char* key, vec3& into) { if (j.contains(key)) { const auto& c = j.at(key); into = {c.at(0).get<float>(), c.at(1).get<float>(), c.at(2).get<float>()}; } };
    take("fabric", s.fabric); take("overlay", s.overlay); take("mark", s.mark); take("foam", s.foam); take("outsole", s.outsole); take("lace", s.lace); take("lining", s.lining);
    s.dirt = j.value("dirt", s.dirt);
    s.seed = j.value("seed", s.seed);
    return s;
}

void addShoes(const Atlas& atlas, const Body& body, const Shoe& shoe, assets::Mesh& mesh, std::vector<uint8_t>* hidden) {
    const auto base = uint32_t(mesh.materials.size());
    // The last, for a shoe 0.290 long: x outward, y up from the foot bed, z from heel to toe. Outer side, then inner.
    const std::array<std::vector<vec3>, 2> feather{{{{0, 0, 0}, {0.020F, 0, 0.004F}, {0.032F, 0, 0.022F}, {0.0350F, 0, 0.055F}, {0.0365F, 0, 0.095F}, {0.0420F, 0, 0.135F}, {0.0490F, 0, 0.175F}, {0.0495F, 0, 0.210F}, {0.0400F, 0, 0.248F}, {0.0210F, 0, 0.278F}, {-0.004F, 0, 0.290F}},
        {{0, 0, 0}, {-0.020F, 0, 0.004F}, {-0.031F, 0, 0.022F}, {-0.0325F, 0, 0.055F}, {-0.0300F, 0, 0.095F}, {-0.0340F, 0, 0.135F}, {-0.0430F, 0, 0.175F}, {-0.0465F, 0, 0.210F}, {-0.0410F, 0, 0.248F}, {-0.0260F, 0, 0.278F}, {-0.004F, 0, 0.290F}}}};
    const std::array<std::vector<vec3>, 2> edge{{{{0, 0.100F, 0.004F}, {0.017F, 0.094F, 0.010F}, {0.0275F, 0.080F, 0.028F}, {0.0310F, 0.070F, 0.056F}, {0.0300F, 0.074F, 0.084F}, {0.0225F, 0.091F, 0.108F}, {0.0170F, 0.0905F, 0.134F}, {0.0110F, 0.0775F, 0.168F}, {-0.001F, 0.0640F, 0.196F}, {-0.003F, 0.0530F, 0.232F}, {-0.004F, 0.0360F, 0.268F}},
        {{0, 0.100F, 0.004F}, {-0.017F, 0.094F, 0.010F}, {-0.0270F, 0.082F, 0.028F}, {-0.0300F, 0.074F, 0.056F}, {-0.0290F, 0.078F, 0.084F}, {-0.0215F, 0.093F, 0.108F}, {-0.0170F, 0.0905F, 0.134F}, {-0.0115F, 0.0775F, 0.168F}, {-0.001F, 0.0640F, 0.196F}, {-0.003F, 0.0530F, 0.232F}, {-0.004F, 0.0360F, 0.268F}}}};
    constexpr size_t columns = 60, rows = 13;
    const auto plan = [&](size_t side, float s, float v) {
        const vec3 p = spline(feather[side], s), e = spline(edge[side], s);
        const float roof = ease(0.60F, 0.80F, s), out = p.x - e.x;
        const vec3 a = p + vec3(out * 0.05F + (side == 0 ? 0.0015F : -0.0015F), e.y * glm::mix(0.42F, 0.62F, roof), (s < 0.12F ? -0.003F : 0.0F) + 0.010F * ease(0.8F, 1.0F, s)), b = e + glm::mix(vec3(out * 0.35F, -e.y * 0.34F, 0), vec3(out * 0.62F, 0.0015F, 0.012F * ease(0.85F, 1.0F, s)), roof), h(1 - v, v, 0);
        return p * (h.x * h.x * h.x) + a * (3 * h.x * h.x * v) + b * (3 * h.x * v * v) + e * (v * v * v);
    };
    // The last few pairs keep their paint, whatever the size of the foot.
    static std::mutex shelf;
    static std::vector<std::pair<Shoe, std::array<assets::Material, 3>>> pairs;
    assets::Material upper, sole, soft;
    { const std::lock_guard hold(shelf); for (const auto& [of, coat] : pairs) { if (of == shoe) { upper = coat[0]; sole = coat[1]; soft = coat[2]; } } }
    const bool fresh = !upper.albedo;
    // Paint. The upper: outer side in the left half, inner in the right; s runs across, v up.
    const auto spotOf = [&](vec2 uv) { const size_t side = uv.x < 0.5F ? 0 : 1; return std::pair(side, vec2((uv.x - (side == 0 ? 0.0F : 0.5F)) * 2, 1 - uv.y)); };
    paintMaps(upper, 2048, 512, [](vec2) { return vec2(0.70F, 0.095F); }, [&](vec2 uv) {
        const auto [side, sv] = spotOf(uv);
        const vec3 p = plan(side, sv.x, sv.y);
        const float s = sv.x, z = p.z, top = glm::distance(p, spline(edge[side], s)) * (s < 0.62F || s > 0.74F ? 1.0F : 1.0F), low = p.y;
        const vec3 q(s * 330, sv.y * 95, float(side) * 50 + float(shoe.seed));                             // About millimetres on the cloth.
        // Knitted mesh with open cells.
        const vec2 cell = vec2(q.x / 2.3F, q.y / 2.0F);
        const vec2 in = glm::fract(vec2(cell.x + 0.5F * std::fmod(std::floor(cell.y), 2.0F), cell.y)) - 0.5F;
        const float hole = ease(0.36F, 0.22F, glm::length(in * vec2(1, 1.1F)));
        Dab d{shoe.fabric * (1 - 0.55F * hole) * (1 + 0.10F * noise(q * 0.9F, 3)), -0.0005F * hole, 0.92F};
        // What is sewn on: a guard round the toe and along the sole, a counter at the heel, stays for the laces.
        const float wave = 0.013F + 0.006F * std::sin(s * 9 + 0.5F);
        float sewn = wave * (1 - ease(0.72F, 0.80F, s)) + 0.030F * ease(0.76F, 0.88F, s) - low;
        sewn = std::max(sewn, (0.058F + 0.012F * (sv.y - 0.5F) - z) * ease(0.95F, 0.80F, sv.y) * 1.0F);
        if (s > 0.44F) { sewn = std::max(sewn, 0.0135F - top - 0.02F * ease(0.74F, 0.80F, s)); }
        const float on = ease(-0.0004F, 0.0004F, sewn), thread = std::exp(-std::pow((sewn - 0.0024F) / 0.00045F, 2.0F));
        const float grain = noise(q * 1.7F, 5) * 0.5F + noise(q * 3.9F, 6) * 0.3F;
        d.colour = glm::mix(d.colour, shoe.overlay * (1 + 0.05F * grain), on);
        d.height = glm::mix(d.height, 0.0011F + 0.00005F * grain, on);
        d.rough = glm::mix(d.rough, 0.52F + 0.06F * grain, on);
        const float dash = ease(-0.1F, 0.4F, std::sin((s * 330 + sv.y * 60) * 2.4F));
        d.height += 0.00025F * thread * dash - 0.0002F * thread;
        d.colour *= 1 - 0.20F * thread * (1 - dash);
        // Two slanting bars, ours.
        for (int k = 0; k < 2; ++k) { const float bar = std::abs(z - 0.108F - 0.017F * float(k) - (p.y - 0.035F) * 0.55F) - 0.0046F; const float m = ease(0.0003F, -0.0003F, std::max(bar, std::max(p.y - (side == 0 ? 0.070F : 0.055F), 0.010F - p.y))); d.colour = glm::mix(d.colour, shoe.mark, m); d.height += 0.0005F * m; d.rough = glm::mix(d.rough, 0.42F, m); }
        // Eyelets.
        for (int k = 0; k < 6; ++k) { const vec3 at = spline(edge[side], 0.505F + 0.040F * float(k)) ; const float r = glm::distance(p, at + vec3(side == 0 ? 0.0065F : -0.0065F, -0.003F, 0)); d.colour = glm::mix(d.colour, vec3(0.012F), ease(0.0026F, 0.0019F, r)); d.height += 0.0005F * std::exp(-std::pow((r - 0.0032F) / 0.0007F, 2.0F)); }
        d.colour = glm::mix(d.colour, shoe.lining, ease(0.0035F, 0.0025F, top) * ease(0.50F, 0.46F, s));
        const float grime = shoe.dirt * std::clamp(ease(0.030F, 0.0F, low) * (0.7F + 0.6F * marks::cloud(q * 0.06F, 3, 8)) + 0.35F * ease(0.0F, 0.6F, marks::cloud(q * 0.05F, 3, 9)), 0.0F, 1.0F);
        d.colour = glm::mix(d.colour, d.colour * vec3(0.58F, 0.50F, 0.40F), grime);
        // Creases where the toes bend.
        d.height += -0.0007F * std::exp(-std::pow((z - 0.196F - 0.004F * noise(vec3(sv.y * 5, 1, 1), 2)) / 0.0016F, 2.0F)) * ease(0.3F, 0.7F, sv.y) - 0.0005F * std::exp(-std::pow((z - 0.206F - 0.005F * noise(vec3(sv.y * 6, 4, 1), 2)) / 0.0014F, 2.0F)) * ease(0.35F, 0.7F, sv.y);
        return d;
    });
    paintMaps(sole, 2048, 512, [](vec2 uv) { return uv.y < 0.5F ? vec2(0.70F, 0.090F) : vec2(0.35F, 0.24F); }, [&](vec2 uv) {
        if (uv.y < 0.5F) {                                                                                 // The side: foam above, rubber below.
            const float v = uv.y * 2, u = uv.x * 700;                                                      // v from the top edge down.
            const vec3 q(u, v * 45, 3);
            const float rubber = ease(0.775F, 0.785F, v + 0.02F * std::sin(u * 0.03F));
            Dab d{glm::mix(shoe.foam * (1 + 0.03F * noise(q * 0.7F, 1)), shoe.outsole, rubber), 0, glm::mix(0.62F, 0.78F, rubber)};
            d.height += -0.0010F * std::exp(-std::pow((v - 0.36F - 0.10F * std::sin(u * 0.018F + 1)) / 0.022F, 2.0F)) - 0.0008F * std::exp(-std::pow((v - 0.78F) / 0.012F, 2.0F));
            d.height += 0.00006F * noise(q * 2.2F, 2) + rubber * 0.0004F * std::sin(u * 1.4F);
            const float grime = shoe.dirt * std::clamp(ease(0.25F, 0.9F, v) * (0.6F + 0.8F * marks::cloud(q * 0.08F, 3, 5)) + 0.4F * ease(0.2F, 0.6F, marks::cloud(vec3(u * 0.02F, v * 9, 1), 3, 6)), 0.0F, 1.0F);
            d.colour = glm::mix(d.colour, vec3(0.20F, 0.16F, 0.115F), 0.6F * grime * (1 - 0.5F * rubber));
            return d;
        }
        const vec2 m = vec2(uv.x * 350, (uv.y - 0.5F) * 480);                                              // Lugs under the sole.
        const vec2 c = glm::fract(vec2((m.x + m.y * 0.35F) / 11, (m.y - std::abs(std::fmod(m.x, 60.0F) - 30) * 0.25F) / 8)) - 0.5F;
        const float lug = ease(0.42F, 0.34F, std::max(std::abs(c.x), std::abs(c.y)));
        return Dab{glm::mix(shoe.outsole * 0.6F, glm::mix(shoe.outsole, vec3(0.16F, 0.13F, 0.10F), 0.5F * shoe.dirt), lug), 0.002F * lug, 0.85F};
    });
                                                                                                        // Tongue, lining, laces.
    paintMaps(soft, 256, 256, [](vec2) { return vec2(0.05F, 0.05F); }, [&](vec2 uv) {
        const vec2 m = uv * 50.0F;
        if (uv.y > 0.5F) { const float w = std::sin(m.x * tau / 2.0F) * std::sin(m.y * tau / 2.0F + (std::fmod(std::floor(m.x), 2.0F) < 1 ? 0.0F : 3.1F)); return Dab{vec3(0.93F + 0.07F * w), 0.00022F * w, 0.9F}; }
        const vec2 c = glm::fract(m / 1.9F) - 0.5F;
        const float hole = ease(0.36F, 0.2F, glm::length(c));
        return Dab{vec3(1 - 0.45F * hole), -0.0003F * hole, 0.95F};
    });
    soft.sheenColor = vec3(0.04F);
    soft.sheenRoughness = 0.6F;
    if (fresh) { const std::lock_guard hold(shelf); if (pairs.size() >= 6) { pairs.erase(pairs.begin()); } pairs.push_back({shoe, {upper, sole, soft}}); }
    mesh.materials.push_back(upper);
    mesh.materials.push_back(sole);
    mesh.materials.push_back(soft);

    for (int foot = 0; foot < 2; ++foot) {
        const std::string n = foot == 0 ? "l" : "r";
        const int ankle = atlas.joint(n + "foot"), toes = atlas.joint(n + "ball");
        const vec3 a = body.joint[size_t(ankle)], b = body.joint[size_t(toes)];
        const float hand = foot == 0 ? 1.0F : -1.0F;
        vec3 ahead = glm::normalize(vec3(b.x - a.x, 0, b.z - a.z)), out = glm::cross(vec3(0, 1, 0), ahead) * hand;
        float heel = 9, tip = -9, floor_ = 9, wide = 0;
        std::vector<uint32_t> own;
        for (uint32_t v = 0; v < body.fine.size(); ++v) { const vec3 p = body.fine[v]; if (p.x * hand > 0 && p.y < a.y + 0.03F) { own.push_back(v); } }
        for (int pass = 0; pass < 2; ++pass) {                                                              // Straight along the foot: from the middle of the heel to the second toe.
            heel = 9; tip = -9;
            vec3 point(0), back(0);
            for (const auto v : own) { const vec3 p = body.fine[v]; if (p.y > 0.05F) { continue; } const float t = glm::dot(p - a, ahead); floor_ = std::min(floor_, p.y); if (t < heel) { heel = t; back = p; } if (t > tip) { tip = t; point = p; } }
            if (pass == 0) { const vec3 c = a + ahead * heel; const vec3 aim = point - out * 0.004F * -1.0F - c; ahead = glm::normalize(vec3(aim.x, 0, aim.z)); out = glm::cross(vec3(0, 1, 0), ahead) * hand; }
        }
        float middle = 0, low = 9, high = -9;
        for (const auto v : own) { const vec3 p = body.fine[v]; const float t = glm::dot(p - a, ahead) - heel; if (p.y < 0.05F && t > 0.6F * (tip - heel) && t < 0.8F * (tip - heel)) { const float x = glm::dot(p - a, out); low = std::min(low, x); high = std::max(high, x); } }
        middle = (low + high) * 0.5F;
        wide = high - low;
        const float length = tip - heel + 0.014F, sz = length / 0.290F, sx = std::max(sz * 0.98F, (wide + 0.004F) / 0.0955F), sy = sz;
        const vec3 origin(a.x, floor_, a.z);
        const auto world = [&](vec3 p) { return origin + out * (p.x * sx + middle * ease(0.02F, 0.14F, p.z) - 0.0015F) + vec3(0, 1, 0) * (p.y * sy) + ahead * (p.z * sz + heel - 0.006F); };
        const float bend = glm::dot(b - origin, ahead);
        Builder build{mesh, [&](vec3 p) {
            Bones o;
            const float t = ease(bend - 0.030F, bend + 0.026F, glm::dot(p - origin, ahead));
            o.joints = {uint16_t(ankle), uint16_t(toes), 0, 0};
            o.weights = {1 - t, t, 0, 0};
            o.centre = b;
            return o;
        }};
        const auto bed = [](float z) { return 0.010F * ease(0.20F, 0.30F, z) * ease(0.20F, 0.30F, z) + 0.001F; };   // The toe springs up.
        const auto lifted = [&](vec3 p) { return world(p + vec3(0, bed(p.z) * (1 - std::clamp(p.y / 0.11F, 0.0F, 1.0F)), 0)); };
        const auto ground = [](float z) { return 0.0125F * ease(0.205F, 0.315F, z) + 0.0045F * ease(0.03F, -0.012F, z); };
        for (size_t side = 0; side < 2; ++side) {
            std::vector<vec3> p;
            std::vector<vec2> uv;
            const float half = side == 0 ? 0.0F : 0.5F;
            for (size_t r = 0; r < rows; ++r) { for (size_t c = 0; c < columns; ++c) { const float s = float(c) / (columns - 1), v = float(r) / (rows - 1); p.push_back(lifted(plan(side, s, v))); uv.emplace_back(half + s * 0.5F, 1 - v); } }
            const bool flip = (side == 0) == (foot == 0);
            const size_t firstUpper = mesh.vertices.size();
            build.grid(p, uv, columns, base, !flip);
            for (size_t r = 0; r < rows; ++r) { for (size_t c = 0; c < columns; ++c) {                      // The halves meet without a crease.
                const float s = float(c) / (columns - 1);
                const float meet = std::max({r + 1 == rows ? ease(0.74F, 0.80F, s) : 0.0F, c == 0 ? 1.0F : 0.0F, c + 1 == columns ? 1.0F : 0.0F});
                auto& n2 = mesh.vertices[firstUpper + r * columns + c].normal;
                n2 = glm::normalize(n2 - out * (glm::dot(n2, out) * meet) + vec3(0, 1e-6F, 0));
            } }
            // The padded edge and the lining, down to the foot bed. Round the opening only.
            p.clear(); uv.clear();
            constexpr size_t open = 44, roll = 7;
            const std::array<vec2, roll> profile{{{0, 0}, {0.0010F, 0.0022F}, {0.0035F, 0.0032F}, {0.0062F, 0.0018F}, {0.0074F, -0.0030F}, {0.0066F, -0.0120F}, {0.0040F, -0.0420F}}};
            for (size_t r = 0; r < roll; ++r) { for (size_t c = 0; c < open; ++c) {
                const float s = 0.745F * float(c) / (open - 1);
                const vec3 e = spline(edge[side], s), next = spline(edge[side], s + 0.01F), way = glm::normalize(next - e);
                vec3 in = glm::normalize(glm::cross(vec3(0, 1, 0), way) * (side == 0 ? -1.0F : 1.0F));
                in = glm::normalize(in * vec3(1, 0, 1) + vec3(0, 0, s < 0.06F ? 1.0F : 0.0F));
                const float thin = glm::mix(1.0F, 0.35F, ease(0.45F, 0.55F, s));
                p.push_back(lifted(e + in * (profile[r].x * thin) + vec3(0, profile[r].y * thin, 0)));
                uv.emplace_back(s * 5, 0.45F * float(r) / (roll - 1));
            } }
            build.grid(p, uv, open, base + 2, !flip, shoe.lining);
        }
        // The sole's wall, once round: out along the outer side to the toe, back along the inner.
        constexpr size_t wall = 8, half = 64;
        const std::array<vec2, wall> profile{{{-0.0030F, 0.0085F}, {0.0014F, 0.0088F}, {0.0030F, 0.0062F}, {0.0044F, -0.002F}, {0.0058F, -0.012F}, {0.0066F, -0.0205F}, {0.0052F, -0.0268F}, {0.0010F, -0.0280F}}};
        std::vector<vec3> p, rim[2];
        std::vector<vec2> uv;
        const auto outline = [&](size_t k) { const size_t side = k < half ? 0 : 1; const float s = side == 0 ? float(k) / (half - 1) : float(2 * half - 1 - k) / (half - 1); return std::pair(side, s); };
        for (size_t r = 0; r < wall; ++r) { for (size_t k = 0; k < 2 * half; ++k) {
            const auto [side, s] = outline(k);
            const vec3 e = spline(feather[side], s);
            const vec3 before = s > 0.006F ? spline(feather[side], s - 0.006F) : spline(feather[1 - side], 0.006F - s), after = s < 0.994F ? spline(feather[side], s + 0.006F) : spline(feather[1 - side], 1 - (s + 0.006F - 1));
            const vec3 way = glm::normalize(after - before), o = vec3(way.z, 0, -way.x) * (side == 0 ? 1.0F : -1.0F);
            const float flare = 1 + 0.5F * ease(0.06F, 0.0F, e.z), y = profile[r].y;
            const float drop = y > 0 ? y * (1 + 0.5F * ease(0.25F, 0.29F, e.z)) + bed(e.z) : glm::mix(bed(e.z), -shoeSole / sy + ground(e.z), -y / 0.028F);
            p.push_back(world(e + o * (profile[r].x * flare) + vec3(0, drop, 0)));
            uv.emplace_back(float(k) / float(2 * half - 1), 0.49F * float(r) / (wall - 1));
            if (r + 1 == wall) { rim[side].push_back(p.back()); }
        } }
        build.grid(p, uv, 2 * half, base + 1, foot == 0, vec3(1), true);
        p.clear(); uv.clear();
        std::ranges::reverse(rim[1]);
        for (size_t c = 0; c < half; ++c) { for (size_t r = 0; r < 6; ++r) { const float t = float(r) / 5; p.push_back(glm::mix(rim[0][c], rim[1][c], t)); const vec3 q = p.back() - origin; uv.emplace_back((glm::dot(q, ahead) - heel) / 0.35F + 0.05F, 0.52F + (glm::dot(q, out) + 0.06F) / 0.24F * 0.46F); } }
        build.grid(p, uv, 6, base + 1, foot == 0);
        // Tongue.
        p.clear(); uv.clear();
        for (size_t r = 0; r < 16; ++r) { for (size_t c = 0; c < 13; ++c) {
            const float t = float(r) / 15, x = float(c) / 12 * 2 - 1;
            const vec3 mid = spline(std::vector<vec3>{{0, 0.0560F, 0.200F}, {0, 0.0700F, 0.168F}, {0, 0.0850F, 0.134F}, {0, 0.0960F, 0.108F}, {0, 0.1130F, 0.092F}, {0, 0.1180F, 0.0875F}, {0, 0.1165F, 0.0840F}, {0, 0.100F, 0.0860F}}, t);
            const float w = glm::mix(0.017F, 0.029F, ease(0.0F, 0.6F, t)) * (1 - 0.12F * std::pow(std::max(0.0F, t - 0.7F) / 0.3F, 2.0F));
            p.push_back(lifted(mid + vec3(x * w, -0.012F * x * x - 0.0012F + (t < 0.8F ? 0.0F : 0.0F), -0.010F * x * x * ease(0.4F, 0.8F, t))));
            uv.emplace_back(x * 0.55F, t * 0.45F);
        } }
        build.grid(p, uv, 13, base + 2, foot != 0, shoe.fabric * 0.85F);
        // Laces: across at every pair of holes, crossing between them, and a bow.
        const auto hole = [&](size_t side, int k) { const vec3 e = spline(edge[side], 0.505F + 0.040F * float(k)); return e + vec3(side == 0 ? 0.0060F : -0.0060F, -0.0015F, 0); };
        const auto lace = [&](std::vector<vec3> keys, int steps) {
            std::vector<vec3> path;
            for (int i = 0; i <= steps; ++i) { path.push_back(lifted(spline(keys, float(i) / float(steps)))); }
            build.tube(path, [](float) { return 0.0031F; }, 0.42F, [&](size_t) { return glm::normalize(vec3(0, 1, 0) + ahead * 0.55F); }, base + 2, {0, 0.55F}, {float(steps) * 0.12F, 0.95F}, shoe.lace);
        };
        for (int k = 0; k < 6; ++k) {
            for (size_t side = 0; side < 2; ++side) {
                if (k == 5) { if (side == 0) { const vec3 u = hole(0, 5), w = hole(1, 5), m = (u + w) * 0.5F; lace({u - vec3(0, 0.004F, 0), u + vec3(0.0F, 0.003F, 0), m + vec3(0, 0.0065F, 0), w + vec3(0, 0.003F, 0), w - vec3(0, 0.004F, 0)}, 14); } break; }
                const vec3 u = hole(side, k + 1), w = hole(1 - side, k), m = (u + w) * 0.5F;
                lace({u - vec3(0, 0.004F, 0), u + vec3(0, 0.0030F, 0), m + vec3(0, 0.0065F + 0.0020F * float(side), 0), w + vec3(0, 0.0030F, 0), w - vec3(0, 0.004F, 0)}, 14);
            }
        }
        const vec3 knot = (hole(0, 0) + hole(1, 0)) * 0.5F + vec3(0, 0.0075F, 0.002F);
        lace({hole(0, 0) - vec3(0, 0.004F, 0), hole(0, 0) + vec3(0, 0.004F, 0), knot, hole(1, 0) + vec3(0, 0.004F, 0), hole(1, 0) - vec3(0, 0.004F, 0)}, 14);
        for (int side = 0; side < 2; ++side) {
            const float w = side == 0 ? 1.0F : -1.0F;
            lace({knot, knot + vec3(0.014F * w, 0.007F, 0.003F), knot + vec3(0.031F * w, -0.002F, 0.010F), knot + vec3(0.034F * w, -0.013F, 0.019F), knot + vec3(0.021F * w, -0.006F, 0.015F), knot + vec3(0.002F * w, 0.001F, 0.003F)}, 26);
            lace({knot, knot + vec3(0.010F * w, 0.003F, 0.011F), knot + vec3(0.022F * w, -0.007F, 0.030F), knot + vec3(0.032F * w, -0.022F, 0.041F)}, 16);
        }
        lace({knot + vec3(-0.005F, 0, 0), knot + vec3(0, 0.0035F, 0.001F), knot + vec3(0.005F, 0, 0)}, 6);
        // Socks end where nobody can look.
        {
            const auto in = [&](uint32_t i) { const vec3 q = mesh.vertices[i].position; const float z = glm::dot(q - origin, ahead) - heel; return mesh.vertices[i].material < base && q.x * hand > 0 && q.y < (z < 0.12F ? 0.050F : 0.2F) * sy && q.y < a.y + 0.05F; };
            std::vector<uint32_t> kept;
            for (size_t i = 0; i < mesh.indices.size(); i += 3) { if (!(in(mesh.indices[i]) && in(mesh.indices[i + 1]) && in(mesh.indices[i + 2]))) { kept.insert(kept.end(), {mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]}); } }
            mesh.indices = std::move(kept);
        }
        if (hidden) { for (const auto v : own) { const float z = glm::dot(body.fine[v] - origin, ahead) - heel; if (body.fine[v].y < (z < 0.12F ? 0.045F : 0.2F) * sy) { (*hidden)[v] = 1; } } }
    }
}

void addWatch(const Atlas& atlas, const Body& body, glm::vec3 strap, assets::Mesh& mesh) {
    const auto base = uint32_t(mesh.materials.size());
    assets::Material rubber, metal, glass;
    rubber.baseColor = glm::vec4(strap, 1); rubber.roughness = 0.62F;
    metal.baseColor = {0.055F, 0.057F, 0.06F, 1}; metal.metallic = 0.9F; metal.roughness = 0.34F;
    glass.baseColor = {0.006F, 0.008F, 0.011F, 1}; glass.roughness = 0.10F; glass.clearcoat = 1; glass.clearcoatRoughness = 0.04F;
    mesh.materials.insert(mesh.materials.end(), {rubber, metal, glass});
    const int fore = atlas.joint("lfore"), hand = atlas.joint("lhand"), last = atlas.joint("lforeC");
    const vec3 wrist = body.joint[size_t(hand)], way = glm::normalize(wrist - body.joint[size_t(fore)]), at = wrist - way * 0.030F;
    const vec3 knuckle = body.joint[size_t(atlas.joint("lf21"))], little = body.joint[size_t(atlas.joint("lf51"))];
    vec3 back = glm::normalize(glm::cross(knuckle - little, knuckle - wrist));
    if (back.y < 0) { back = -back; }
    back = glm::normalize(back - way * glm::dot(back, way));
    const vec3 side = glm::cross(way, back);
    Builder build{mesh, [&](vec3) { Bones b; b.joints[0] = uint16_t(last); b.centre = at; return b; }};
    constexpr size_t around = 49;
    std::array<float, around> far{};
    for (size_t k = 0; k + 1 < around; ++k) { const float a = tau * float(k) / (around - 1); float most = 0; for (const float off : {-0.009F, 0.0F, 0.009F}) { most = std::max(most, reach(atlas, body, at + way * off, back * std::cos(a) + side * std::sin(a), 0.06F)); } far[k] = most > 0.055F ? 0.030F : most; }
    far[around - 1] = far[0];
    for (int pass = 0; pass < 3; ++pass) { auto was = far; for (size_t k = 0; k + 1 < around; ++k) { const size_t n = around - 1; far[k] = std::max(was[k], (was[(k + n - 1) % n] + was[(k + 1) % n]) * 0.5F); } far[around - 1] = far[0]; }
    const std::array<vec2, 8> band{{{-0.0105F, 0.0002F}, {-0.0108F, 0.0022F}, {-0.0095F, 0.0030F}, {0, 0.0034F}, {0.0095F, 0.0030F}, {0.0108F, 0.0022F}, {0.0105F, 0.0002F}, {-0.0105F, 0.0002F}}};
    std::vector<vec3> p;
    std::vector<vec2> uv;
    for (const auto& b : band) { for (size_t k = 0; k < around; ++k) { const float a = tau * float(k) / (around - 1); p.push_back(at + way * b.x + (back * std::cos(a) + side * std::sin(a)) * (far[k] + b.y)); uv.emplace_back(float(k) / (around - 1), b.x * 10); } }
    build.grid(p, uv, around, base, true, vec3(1), true);
    const vec3 seat = at + back * (far[0] + 0.0020F);
    const auto turned = [&](std::initializer_list<vec2> profile, uint32_t material) {
        p.clear(); uv.clear();
        for (const auto& r : profile) { for (size_t k = 0; k < around; ++k) { const float a = tau * float(k) / (around - 1); p.push_back(seat + (way * std::cos(a) + side * std::sin(a)) * r.x + back * r.y); uv.emplace_back(0.5F + std::cos(a) * r.x * 20, 0.5F + std::sin(a) * r.x * 20); } }
        build.grid(p, uv, around, material, false, vec3(1), true);
    };
    turned({{0.0190F, -0.002F}, {0.0212F, 0.0005F}, {0.0218F, 0.0050F}, {0.0212F, 0.0078F}}, base + 1);
    turned({{0.0212F, 0.0078F}, {0.0200F, 0.0092F}, {0.0180F, 0.0092F}, {0.0174F, 0.0084F}}, base + 1);
    turned({{0.0174F, 0.0084F}, {0.0100F, 0.0087F}, {0.0001F, 0.0088F}}, base + 2);
    for (const float s : {-0.5F, 0.5F}) { p.clear(); std::vector<vec3> path{seat + (way * std::cos(s) + side * std::sin(s)) * 0.0205F + back * 0.004F, seat + (way * std::cos(s) + side * std::sin(s)) * 0.0235F + back * 0.004F}; build.tube(path, [](float) { return 0.0018F; }, 1, [&](size_t) { return back; }, base + 1, {0, 0}, {1, 1}); }
}

void addChain(const Atlas& atlas, const Body& body, glm::vec3 metal, float drop, assets::Mesh& mesh) {
    const auto base = uint32_t(mesh.materials.size());
    assets::Material m;
    m.baseColor = glm::vec4(metal, 1); m.metallic = 1; m.roughness = 0.28F;
    mesh.materials.push_back(m);
    const float s = body.scale;
    const vec3 neck = body.joint[size_t(atlas.joint("neck"))];
    (void)s;
    std::vector<vec3> path, out, ways;
    std::vector<float> far;
    std::vector<uint32_t> near;
    constexpr size_t steps = 56;
    for (size_t k = 0; k <= steps; ++k) {
        const float a = tau * float(k) / steps, front = 0.5F - 0.5F * std::cos(a);                       // 0 behind, 1 in front.
        const vec3 from(neck.x, neck.y + 0.014F - (drop + 0.034F) * std::pow(front, 2.6F), neck.z + 0.012F * front), way = glm::normalize(vec3(-std::sin(a) * (1 - 0.35F * front), 0, -std::cos(a)));
        uint32_t v = 0;
        const float r = reach(atlas, body, from, way, 0.25F, &v);
        path.push_back(from);
        ways.push_back(way);
        far.push_back(std::min(r, 0.2F));
        near.push_back(v);
        out.push_back(body.normal[v]);
    }
    // Pulled taut: it bridges the hollows and rides on the ridges.
    for (int pass = 0; pass < 40; ++pass) { const auto was = far; for (size_t k = 0; k <= steps; ++k) { far[k] = std::max(was[k], (was[(k % steps + steps - 1) % steps] + was[(k + 1) % steps]) * 0.5F * 0.9995F); } }
    for (int pass = 0; pass < 3; ++pass) { const auto was = far; for (size_t k = 0; k <= steps; ++k) { far[k] = (was[(k % steps + steps - 1) % steps] + 2 * was[k] + was[(k + 1) % steps]) / 4; } }
    for (int pass = 0; pass < 6; ++pass) { const auto was = out; for (size_t k = 0; k <= steps; ++k) { out[k] = glm::normalize(was[(k % steps + steps - 1) % steps] + was[k] + was[(k + 1) % steps]); } }
    for (size_t k = 0; k <= steps; ++k) { path[k] += ways[k] * far[k]; }
    path[steps] = path[0];
    out[steps] = out[0];
    std::vector<vec3> fine, up;
    for (size_t k = 0; k < steps; ++k) { for (int i = 0; i < 9; ++i) { const float t = float(i) / 9; const auto at = [&](size_t q) { return path[q % steps]; }; const std::vector<vec3> keys{at(k + steps - 1), at(k), at(k + 1), at(k + 2)}; const vec3 u = glm::normalize(glm::mix(out[k], out[k + 1], t)); fine.push_back(spline(keys, (1 + t) / 3) + u * 0.0022F); up.push_back(u); } }
    fine.push_back(fine[0]); up.push_back(up[0]);
    // It hangs from the whole of the neck and the shoulders, not from single points of the skin: else it kinks where those part.
    std::vector<std::vector<float>> pull(steps, std::vector<float>(body.joint.size(), 0.0F)); std::vector<vec3> middle(steps);
    for (size_t k = 0; k < steps; ++k) { for (size_t i = 0; i < 4; ++i) { pull[k][atlas.skinJoint[4 * size_t(near[k]) + i]] += atlas.skinWeight[4 * size_t(near[k]) + i]; } middle[k] = body.centre[near[k]]; }
    for (int pass = 0; pass < 14; ++pass) { const auto was = pull; const auto old = middle; for (size_t k = 0; k < steps; ++k) { const size_t p = (k + steps - 1) % steps, n = (k + 1) % steps; for (size_t j = 0; j < pull[k].size(); ++j) { pull[k][j] = (was[p][j] + was[k][j] + was[n][j]) / 3; } middle[k] = (old[p] + old[k] + old[n]) / 3.0F; } }
    Builder build{mesh, [&](vec3 p) {
        size_t best = 0;
        for (size_t k = 1; k < steps; ++k) { if (glm::distance(path[k], p) < glm::distance(path[best], p)) { best = k; } }
        const size_t before = (best + steps - 1) % steps, after = (best + 1) % steps, other = glm::distance(path[before], p) < glm::distance(path[after], p) ? before : after;
        const vec3 d = path[other] - path[best]; const float t = std::clamp(glm::dot(p - path[best], d) / std::max(glm::dot(d, d), 1e-9F), 0.0F, 1.0F);
        std::vector<std::pair<float, uint16_t>> all; for (size_t j = 0; j < pull[best].size(); ++j) { if (const float w = glm::mix(pull[best][j], pull[other][j], t); w > 0) { all.emplace_back(w, uint16_t(j)); } }
        std::sort(all.rbegin(), all.rend()); all.resize(4); float sum = 0; for (const auto& a : all) { sum += a.first; }
        Bones b;
        for (int k = 0; k < 4; ++k) { b.joints[k] = all[size_t(k)].second; b.weights[k] = all[size_t(k)].first / sum; }
        b.centre = glm::mix(middle[best], middle[other], t);
        return b;
    }};
    build.tube(fine, [](float) { return 0.00145F; }, 0.45F, [&](size_t i) { return up[i]; }, base, {0, 0}, {40, 1}, vec3(1), 0.80F, 7);
}

// ---- Hats ----
Hat readHat(const nlohmann::json& j) {
    Hat h;
    static const std::array<const char*, 6> names{"cap", "beanie", "bucket", "sun", "visor", "band"};
    const auto style = j.value("style", "cap");
    for (size_t i = 0; i < names.size(); ++i) { if (style == names[i]) { h.kind = HatKind(i + 1); } }
    const auto colour = [&](const char* name, vec3 v) { if (j.contains(name)) { const auto& c = j.at(name); v = {c[0].get<float>(), c[1].get<float>(), c[2].get<float>()}; } return v; };
    h.trim = colour("trim", h.trim); h.mark = j.value("mark", ""); h.weave = j.value("weave", h.kind == HatKind::beanie ? "knit" : h.kind == HatKind::band ? "towel" : h.kind == HatKind::sun ? "straw" : "twill"); h.worn = j.value("worn", h.worn); h.seed = j.value("seed", h.seed); h.slouch = j.value("slouch", h.slouch);
    return h;
}

void addHat(const Atlas& atlas, const Body& body, const Hat& hat, assets::Mesh& mesh) {
    const float size = body.scale / atlas.plain().scale;
    vec3 middle(0);
    float many = 0;
    for (size_t v = 0; v < body.fine.size(); ++v) { const vec3 q = atlas.plain().fine[v]; if (q.y > 1.655F && q.y < 1.70F && std::abs(q.x) < 0.085F) { middle += body.fine[v]; many += 1; } }
    middle /= many; middle.x = 0;
    float crown = -9;
    for (size_t v = 0; v < body.fine.size(); ++v) { if (atlas.plain().fine[v].y > 1.70F) { crown = std::max(crown, body.fine[v].y); } }
    const vec3 c(0, middle.y + 0.030F * size, middle.z - 0.006F * size);
    const auto plainY = [&](float y) { return middle.y + (y - 1.6775F) * size; };
    const int head = atlas.joint("head");
    Builder build{mesh, [&](vec3) { Bones b; b.joints[0] = uint16_t(head); b.centre = body.joint[size_t(head)]; return b; }};
    const auto base = uint32_t(mesh.materials.size());
    // How far the skull goes, all round and up: measured, then without its hollows.
    constexpr size_t around = 144, rings = 40, coarse = 48, steps = 14;
    const bool open = hat.kind == HatKind::visor || hat.kind == HatKind::band;
    const auto rimAt = [&](float a) { return plainY(hatLine(a * 57.29578F, float(hat.kind))); };
    std::vector<float> far(coarse * (steps + 1));
    const auto wayOf = [&](float a, float t) {                                                     // t: 0 on top, 1 at the rim.
        const float low = std::atan2(rimAt(a) - c.y, 0.088F * size), up = glm::mix(1.5707963F, low, t);
        return vec3(std::sin(a) * std::cos(up), std::sin(up), std::cos(a) * std::cos(up));
    };
    core::JobSystem::shared().parallelFor(far.size(), [&](size_t i) { const float r = reach(atlas, body, c, wayOf(tau * float(i % coarse) / coarse, float(i / coarse) / steps), 0.16F * size); far[i] = r > 0.155F * size ? 0.09F * size : r; });
    for (int pass = 0; pass < 5; ++pass) { const auto was = far; for (size_t r = 0; r <= steps; ++r) { for (size_t k = 0; k < coarse; ++k) { const float beside = (was[r * coarse + (k + coarse - 1) % coarse] + was[r * coarse + (k + 1) % coarse]) * 0.5F; far[r * coarse + k] = std::max(was[r * coarse + k], beside * 0.999F); } } }
    for (int pass = 0; pass < 4; ++pass) { const auto was = far; for (size_t r = 0; r <= steps; ++r) { for (size_t k = 0; k < coarse; ++k) { const size_t u = r > 0 ? r - 1 : 1, d = std::min(r + 1, steps); far[r * coarse + k] = (was[r * coarse + (k + coarse - 1) % coarse] + was[r * coarse + (k + 1) % coarse] + was[u * coarse + k] + was[d * coarse + k] + 2 * was[r * coarse + k]) / 6; } } }
    { float top = 0; for (size_t k = 0; k < coarse; ++k) { top += far[k] / coarse; } for (size_t k = 0; k < coarse; ++k) { far[k] = top; } }
    const auto skull = [&](float a, float t) {
        const float x = (a < 0 ? a + tau : a) / tau * coarse, y = std::clamp(t, 0.0F, 1.0F) * steps; const size_t i = size_t(x) % coarse, j = std::min(size_t(y), steps - 1); const float u = x - std::floor(x), v = y - float(j);
        const auto at = [&](size_t r, size_t k) { return far[r * coarse + k % coarse]; };
        return glm::mix(glm::mix(at(j, i), at(j, i + 1), u), glm::mix(at(j + 1, i), at(j + 1, i + 1), u), v);
    };
    const float gap = (hat.kind == HatKind::beanie ? 0.0045F : hat.kind == HatKind::band ? 0.0030F : 0.0062F) * size;
    // The outside of the crown.
    const auto shell = [&](float a, float t, float out) -> vec3 {
        const float front = 0.5F + 0.5F * std::cos(a);
        const vec3 way = wayOf(a, t);
        float r = skull(a, t) + gap + out;
        switch (hat.kind) {
        case HatKind::cap: r += size * (0.0165F * std::pow(std::sin(3.14159F * std::clamp(t * 0.94F, 0.0F, 1.0F)), 0.7F) * (0.34F + 0.66F * front) + 0.0085F * ease(1.0F, 0.35F, t)); break;     // A cap stands off the head, most of all in front, where it is stiffened: tight on the skull it is a bathing cap.
        case HatKind::beanie: r += size * hat.slouch * (0.030F * ease(0.75F, 0.0F, t) * (1.15F - 0.5F * front)) + size * 0.0022F * noise(way * 9.0F, int(hat.seed)) * ease(0.95F, 0.6F, t); break;
        case HatKind::bucket: case HatKind::sun: {
            // Straight sides and a flat lid: a cone cut off, never inside the skull.
            const float lid = crown + (hat.kind == HatKind::sun ? 0.022F : 0.014F) * size - c.y, side = 0.45F;
            const vec3 rim = c + wayOf(a, 1) * (skull(a, 1) + gap); const float wide = glm::length(vec2(rim.x - c.x, rim.z - c.z)), low = rim.y - c.y;
            vec3 p;
            if (t > side) { const float s = (1 - t) / (1 - side); const float w = wide * (1 - 0.10F * s) + out; p = {std::sin(a) * w, glm::mix(low, lid - 0.006F * size, s), std::cos(a) * w}; }
            else { const float s = t / side, w = wide * 0.90F * s + out * s; p = {std::sin(a) * w, lid + 0.003F * size * (1 - s * s) - 0.006F * size * std::pow(s, 8.0F) + out, std::cos(a) * w}; }
            const float need = skull(a, std::clamp(t, 0.0F, 1.0F)) + 0.004F * size, have = glm::length(p); if (have < need && t > side) { p *= need / have; }
            p += way * (size * 0.0022F * noise(way * 6.0F, int(hat.seed)));
            return c + p;
        }
        default: break;
        }
        return c + way * r;
    };
    std::vector<vec3> p;
    std::vector<vec2> uv;
    const float arc = 0.155F;                                                                       // From the button to the rim, as the picture has it.
    const auto place = [&](float a, float t) { return vec2(0.5F + std::sin(a) * t * 0.47F, 0.5F - std::cos(a) * t * 0.47F); };
    assets::Material cloth, under, trim;
    cloth.roughness = under.roughness = 0.9F; cloth.sheenColor = under.sheenColor = vec3(0.03F); cloth.sheenRoughness = under.sheenRoughness = 0.5F;
    const vec3 plainCloth(0.5F);
    const auto worn = [&](vec2 m) { return 1 + hat.worn * (0.10F * noise(vec3(m * 34.0F, 1), int(hat.seed)) + 0.08F * noise(vec3(m * 160.0F, 2), int(hat.seed) + 3)); };
    // Dashes of thread along a line: `off` across it, `run` along it, both in metres.
    const auto stitch = [](float off, float run) { const float d = run / 0.0034F - std::floor(run / 0.0034F); return ease(0.00055F, 0.00020F, std::abs(off)) * ease(0.0F, 0.12F, d) * ease(0.86F, 0.72F, d); };
    const auto weave = [&](assets::Material& m, float metresWide) { m.weave = hat.weave == "twill" ? assets::Material::Weave::twill : hat.weave == "canvas" ? assets::Material::Weave::plain : hat.weave == "fleece" ? assets::Material::Weave::fleece : assets::Material::Weave::none; m.weaveTile = 0.0064F; m.weaveDetail = 1.1F; (void)metresWide; };
    weave(cloth, 0.33F); weave(under, 0.3F);
    const auto dabOf = [&](float a, float off, float along2, vec2 m) {                                  // Plain cloth of this kind: a, metres from the button, metres round, place.
        Dab d{plainCloth * worn(m), 0, 0.90F};
        if (hat.weave == "knit") {
            // Ribs of knit; near the top wedges of them close in on each other.
            const float wedge = tau / 8, in = a - wedge * std::floor(a / wedge) - wedge / 2, girth = 0.092F * std::sin(std::min(off / 0.092F, 1.5707963F)), x = off < 0.085F ? girth * in : 0.092F * std::sin(0.924F) * in + 0.0F;
            const float rib = 0.0058F, s = x / rib - std::floor(x / rib), row = off / 0.0036F, tilt = std::abs(s - 0.5F) * 2, loop = row + tilt * 0.55F; const float l = loop - std::floor(loop);
            d.height = 0.0011F * std::sin(s * 3.14159F) + 0.00035F * std::sin(l * 3.14159F); d.colour *= 0.50F + 0.62F * std::sin(s * 3.14159F) * (0.72F + 0.28F * std::sin(l * 3.14159F)); d.rough = 0.95F;
            if (off < 0.085F) { const float edge = girth * (wedge / 2 - std::abs(in)); d.height -= 0.0007F * ease(0.0020F, 0.0F, edge); d.colour *= 1 - 0.30F * ease(0.0020F, 0.0F, edge); }
        } else if (hat.weave == "towel") {
            const float n = noise(vec3(m * 1500.0F, 4), 9), k = noise(vec3(m * 700.0F, 5), 8); d.height = 0.0007F * n + 0.0005F * k; d.colour *= 0.88F + 0.22F * n + 0.10F * k; d.rough = 0.97F;
        } else if (hat.weave == "straw") {
            const float cell = 0.0042F; const vec2 g(along2 / cell, off / cell), i = glm::floor(g), f = g - i; const bool over = (int(i.x) + int(i.y)) % 2 == 0; const float u = over ? f.x : f.y, v = over ? f.y : f.x, pick = marks::unit(uint32_t(int(over ? i.y : i.x) * 7919 + (over ? 3 : 77)));
            d.height = 0.0007F * std::sin(u * 3.14159F) * std::sqrt(std::max(0.0F, std::sin(v * 3.14159F))); d.colour *= (0.72F + 0.42F * pick) * (0.55F + 0.50F * std::sin(u * 3.14159F)) * (0.75F + 0.30F * std::sqrt(std::max(0.0F, std::sin(v * 3.14159F)))); d.rough = 0.62F;
        }
        return d;
    };
    const auto crownDab = [&](vec2 at) {
        const vec2 q((at.x - 0.5F) / 0.47F, (0.5F - at.y) / 0.47F); const float t = glm::length(q), off = t * arc; float a = std::atan2(q.x, q.y); if (a < 0) { a += tau; } const float girth = 0.092F * std::sin(std::min(off / 0.092F, 1.5707963F)), along2 = a * girth; const vec2 m = q * arc;
        Dab d = dabOf(a, off, along2, m);
        if (hat.kind == HatKind::cap) {
            const float wedge = tau / 6, in = a - wedge * std::round(a / wedge), x = in * girth;
            d.height -= 0.0006F * ease(0.0010F, 0.0F, std::abs(x)); d.colour *= 1 - 0.32F * ease(0.0010F, 0.0F, std::abs(x)); d.height += 0.00030F * ease(0.0052F, 0.0044F, std::abs(x));
            const float s = stitch(std::abs(x) - 0.0036F, off) * ease(0.008F, 0.012F, off); d.height += 0.00028F * s; d.colour = glm::mix(d.colour, plainCloth * 1.25F, 0.8F * s);
            // An eyelet in every panel.
            const float ia = (a - wedge * (std::floor(a / wedge) + 0.5F)) * girth, io = off - 0.052F, ring = std::sqrt(ia * ia + io * io), thread = ease(0.0016F, 0.0010F, std::abs(ring - 0.0034F)); d.height += 0.0006F * thread * (0.75F + 0.25F * std::sin(std::atan2(ia, io) * 26.0F)); d.colour = glm::mix(d.colour, plainCloth * 1.18F, thread); if (ring < 0.0022F) { d.colour *= 0.10F; d.height -= 0.0008F; }
            const float rim = stitch(off - arc + 0.0060F, along2 * 1.0F) + stitch(off - arc + 0.0280F, along2); d.height += 0.00025F * rim; d.colour = glm::mix(d.colour, plainCloth * 1.2F, 0.7F * std::min(rim, 1.0F));
            if (!hat.mark.empty()) {
                // Three hills in raised thread, on the front panels.
                const float turn = a > 3.14159F ? a - tau : a, mx = turn * 0.088F, my = (arc - off) - 0.052F; float inside = -1;
                for (const vec2 hill : {vec2(-0.011F, 0.012F), vec2(0.002F, 0.021F), vec2(0.015F, 0.010F)}) { const float slope = hill.y - std::abs(mx - hill.x) * 1.35F - my; inside = std::max(inside, std::min({slope, my + 0.002F, 0.03F})); }
                const float solid = ease(0.0F, 0.0007F, inside), cut = 1 - ease(0.0011F, 0.0005F, std::abs(inside - 0.0045F)) * 0.9F; const float on = solid * cut; d.height += 0.0011F * on + 0.00022F * on * std::sin(mx * 9000.0F + my * 2500.0F); d.colour = glm::mix(d.colour, hat.trim * (0.85F + 0.18F * std::sin(mx * 9000.0F + my * 2500.0F)), on); d.rough = glm::mix(d.rough, 0.55F, on);
            }
        } else if (hat.kind == HatKind::bucket) {
            const float lid = off - arc * 0.45F; d.height += 0.0005F * ease(0.0035F, 0.0025F, std::abs(lid)); const float s = stitch(std::abs(lid) - 0.0045F, along2) + stitch(off - arc + 0.004F, along2); d.height += 0.00028F * s; d.colour = glm::mix(d.colour, plainCloth * 1.2F, 0.7F * std::min(s, 1.0F)); d.colour *= 1 - 0.25F * ease(0.0012F, 0.0F, std::abs(lid));
            for (const float seam : {0.0F, 3.14159F}) { const float x = std::remainder(a - 1.5707963F - seam, tau) * 0.088F; if (off > arc * 0.45F) { d.colour *= 1 - 0.28F * ease(0.0010F, 0.0F, std::abs(x)); d.height -= 0.0005F * ease(0.0010F, 0.0F, std::abs(x)); } }
            for (const float side : {1.5707963F, 4.712389F}) { for (const float dx : {-0.012F, 0.012F}) { const vec2 e(std::remainder(a - side, tau) * 0.088F - dx, off - arc * 0.72F); const float ring = glm::length(e), metal = ease(0.0009F, 0.0004F, std::abs(ring - 0.0030F)); d.height += 0.0007F * metal; d.colour = glm::mix(d.colour, vec3(0.30F), metal); if (ring < 0.0024F) { d.colour *= 0.10F; } } }
        } else if (hat.kind == HatKind::sun) {
            const float ribbon = ease(arc - 0.030F, arc - 0.029F, off); d.colour = glm::mix(d.colour, hat.trim * (0.94F + 0.10F * std::sin(off * 9000.0F)), ribbon); d.height = glm::mix(d.height, 0.0010F + 0.00005F * std::sin(off * 9000.0F), ribbon); d.rough = glm::mix(d.rough, 0.55F, ribbon);
        } else if (hat.kind == HatKind::beanie) { d.colour *= 1 - 0.35F * ease(arc * 0.70F, arc * 0.735F, off) * ease(arc * 0.78F, arc * 0.75F, off); }
        return d;
    };
    paintMaps(cloth, 1536, 1536, [&](vec2) { return vec2(2 * arc / 0.94F); }, crownDab);
    mesh.materials.push_back(cloth);
    if (!open) {
        for (size_t r = 0; r <= rings; ++r) { const float t = std::max(0.004F, float(r) / rings); for (size_t k = 0; k <= around; ++k) { const float a = tau * float(k) / around; p.push_back(shell(a, t, 0)); uv.push_back(place(a, t)); } }
        // Rolled in at the rim.
        for (const vec2 e : {vec2(1.012F, -0.0010F), vec2(1.010F, -0.0032F), vec2(0.96F, -0.0045F), vec2(0.86F, -0.0050F)}) { for (size_t k = 0; k <= around; ++k) { const float a = tau * float(k) / around; vec3 q = shell(a, std::min(e.x, 1.0F), e.y * size); if (e.x > 1) { q.y -= (e.x - 1) * 0.12F * size; } p.push_back(q); uv.push_back(place(a, std::min(e.x, 1.0F) - 0.01F)); } }
        build.grid(p, uv, around + 1, base, true, vec3(1), true);
    }
    const auto strip = [&](std::initializer_list<vec2> profile, float tall, uint32_t material) {         // A band round the head: (up, out) over its height.
        p.clear(); uv.clear(); size_t row = 0; const size_t last = profile.size() - 1;
        for (const vec2 e : profile) { for (size_t k = 0; k <= around; ++k) { const float a = tau * float(k) / around; const vec3 rim = c + wayOf(a, 1) * (skull(a, 1) + gap), out = glm::normalize(vec3(rim.x - c.x, 0, rim.z - c.z)); const float lift = e.x * tall * size, t = std::clamp(1 - lift / (0.125F * size), 0.0F, 1.0F); vec3 on = c + wayOf(a, t) * (skull(a, t) + gap); p.push_back(on + out * (e.y * size)); uv.emplace_back(float(k) / around * 6.0F, float(row) / float(last)); } ++row; }
        build.grid(p, uv, around + 1, material, false, vec3(1), true);
    };
    if (hat.kind == HatKind::beanie) {
        // The cuff, turned up: twice as thick.
        assets::Material cuff = cloth; cuff.albedo = cuff.normal = cuff.roughnessMap = cuff.metallicMap = nullptr;
        paintMaps(cuff, 1024, 512, [&](vec2) { return vec2(0.098F, 0.058F); }, [&](vec2 at) { const float x = at.x * 0.0986F, rib = 0.0058F, s = x / rib - std::floor(x / rib), row = at.y * 0.058F / 0.0036F + std::abs(s - 0.5F) * 1.1F, l = row - std::floor(row); Dab d{plainCloth * worn(at * 0.09F), 0.0013F * std::sin(s * 3.14159F) + 0.0004F * std::sin(l * 3.14159F), 0.95F}; d.colour *= 0.48F + 0.64F * std::sin(s * 3.14159F) * (0.72F + 0.28F * std::sin(l * 3.14159F)); return d; });
        mesh.materials.push_back(cuff);
        strip({{-0.02F, -0.0010F}, {-0.05F, 0.0010F}, {-0.045F, 0.0040F}, {0.02F, 0.0060F}, {0.25F, 0.0068F}, {0.55F, 0.0066F}, {0.85F, 0.0060F}, {1.00F, 0.0048F}, {1.03F, 0.0028F}, {0.99F, 0.0002F}}, 0.050F, base + 1);
        return;
    }
    if (open) {
        assets::Material band = cloth; band.albedo = band.normal = band.roughnessMap = band.metallicMap = nullptr;
        const bool towel = hat.kind == HatKind::band;
        paintMaps(band, 1024, 512, [&](vec2) { return vec2(0.0986F, towel ? 0.050F : 0.040F); }, [&](vec2 at) { const vec2 m = at * vec2(0.0986F, towel ? 0.050F : 0.040F); Dab d = dabOf(at.x * tau, m.y, m.x, m); if (!towel) { const float s = stitch(m.y - 0.006F, m.x) + stitch(m.y - 0.034F, m.x); d.height += 0.00028F * s; d.colour = glm::mix(d.colour, plainCloth * 1.2F, 0.7F * s); } else { for (const float line : {0.018F, 0.032F}) { const float on = ease(0.0030F, 0.0025F, std::abs(m.y - line)); d.colour = glm::mix(d.colour, hat.trim * (0.9F + 0.2F * noise(vec3(m * 1500.0F, 4), 9)), on); } } return d; });
        mesh.materials.push_back(band);
        if (towel) { strip({{0.0F, -0.0022F}, {-0.02F, 0.0010F}, {0.06F, 0.0034F}, {0.25F, 0.0050F}, {0.5F, 0.0055F}, {0.75F, 0.0050F}, {0.94F, 0.0034F}, {1.02F, 0.0010F}, {1.0F, -0.0022F}}, 0.046F, base + 1); return; }
        strip({{0.0F, -0.0030F}, {-0.02F, 0.0004F}, {0.05F, 0.0020F}, {0.5F, 0.0024F}, {0.95F, 0.0020F}, {1.02F, 0.0004F}, {1.0F, -0.0030F}}, 0.040F, base + 1);
    } else { mesh.materials.push_back(cloth); }
    // ---- The brim ----
    const bool peak = hat.kind == HatKind::cap || hat.kind == HatKind::visor;
    const float deep = (peak ? 0.075F : hat.kind == HatKind::sun ? 0.092F : 0.052F) * size, thick = (hat.kind == HatKind::sun ? 0.0014F : peak ? 0.0028F : 0.0022F) * size, span = 1.13F;
    assets::Material brim = cloth; brim.albedo = brim.normal = brim.roughnessMap = brim.metallicMap = nullptr;
    const float round = peak ? 0.22F : 0.62F, repeat = peak ? 1.0F : 4.0F;
    paintMaps(brim, 1024, 512, [&](vec2) { return vec2(round / repeat, deep); }, [&](vec2 at) {
        const vec2 m(at.x * round / repeat, at.y * deep); Dab d = dabOf(at.x, m.y, m.x, m);
        if (hat.kind != HatKind::sun) { for (int row = 0; row < (peak ? 6 : 5); ++row) { const float s = stitch(m.y - deep * (0.16F + 0.145F * float(row) * (peak ? 1.0F : 1.2F)), m.x); d.height += 0.00022F * s; d.colour = glm::mix(d.colour, plainCloth * 1.2F, 0.6F * s); } }
        d.colour *= 1 - 0.22F * ease(0.0032F, 0.0026F, std::abs(at.y - 0.965F) * deep) * 0.5F; return d;
    });
    const auto edgeOf = uint32_t(mesh.materials.size());
    mesh.materials.push_back(brim);
    const size_t wide = peak ? 57 : around + 1, rows = 14;
    const auto sheet = [&](float down, bool turned) {
        p.clear(); uv.clear();
        for (size_t r = 0; r <= rows; ++r) { for (size_t k = 0; k < wide; ++k) {
            const float v = float(r) / rows, u = peak ? 2 * float(k) / float(wide - 1) - 1 : 0, a = peak ? u * span : tau * float(k) / around;
            const vec3 rim = peak && !open ? shell(a, 0.985F, 0.0F) : c + wayOf(a, 1) * (skull(a, 1) + gap + 0.001F * size) + vec3(0, open ? 0.004F * size : 0, 0);
            vec3 q;
            if (peak) { const float reach2 = deep * std::sqrt(std::max(0.0F, 1 - 0.995F * u * u)), bow = u * u; const float level = glm::mix(rim.y, shell(0, 0.985F, 0).y, 0.35F * v); q = {rim.x * (1 + 0.05F * v), level - (reach2 / deep) * size * (0.012F * v + 0.034F * v * bow), rim.z + reach2 * v}; if (open) { q.y = rim.y - (reach2 / deep) * size * (0.012F * v + 0.034F * v * bow); } }     // It falls as it reaches out: at the corners it runs into the crown.
            else { const vec3 out = glm::normalize(vec3(rim.x - c.x, 0, rim.z - c.z)); const float fall = hat.kind == HatKind::sun ? 0.20F : 0.80F; q = rim + out * (deep * v * (fall > 0.5F ? 0.78F : 0.98F)) - vec3(0, deep * v * fall - 0.0F, 0); q.y += size * v * v * (hat.kind == HatKind::sun ? 0.010F : 0.0045F) * std::sin(a * 3 + float(hat.seed)) + size * v * 0.004F * std::sin(a * 5 + 1.7F * float(hat.seed)); }
            const float round2 = ease(0.0F, 0.14F, 1 - v); q.y -= (down > 0.5F ? thick * (0.5F + 0.5F * round2) : thick * (0.5F - 0.5F * round2));
            p.push_back(q); uv.emplace_back(peak ? 0.5F + 0.5F * u : float(k) / around * repeat, v);
        } }
        build.grid(p, uv, wide, edgeOf, turned, vec3(down > 0.5F && peak ? 0.55F : 1.0F), !peak);
    };
    sheet(0, false); sheet(1, true);
    if (hat.kind == HatKind::cap) {
        const vec3 top = shell(0, 0.004F, 0); p.clear(); uv.clear(); constexpr size_t n = 21;
        for (const vec2 e : {vec2(0.0001F, 0.0044F), vec2(0.0032F, 0.0040F), vec2(0.0058F, 0.0024F), vec2(0.0066F, 0.0F), vec2(0.0062F, -0.003F)}) { for (size_t k = 0; k < n; ++k) { const float a = tau * float(k) / (n - 1); p.push_back(top + vec3(std::sin(a) * e.x, e.y, std::cos(a) * e.x) * size); uv.emplace_back(0.5F + 0.02F * std::sin(a) * e.x / 0.0066F, 0.40F + 0.02F * std::cos(a) * e.x / 0.0066F); } }
        build.grid(p, uv, n, base, true, vec3(1), true);
    }
}

} // namespace engine::human

#include "human/skin.hpp"

#include "core/jobs.hpp"
#include "human/marks.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace engine::human {
namespace {

using glm::vec2;
using glm::vec3;
using marks::along;
using marks::cloud;
using marks::ease;
using marks::noise;

constexpr float mm = 0.001F;

// A line in the skin, drawn as seen from in front (or the side) of the face.
struct Line { std::vector<vec2> points; float width, depth, fade; };

float toSegment(vec2 p, vec2 a, vec2 b, float& t) {
    const vec2 d = b - a;
    t = std::clamp(glm::dot(p - a, d) / glm::dot(d, d), 0.0F, 1.0F);
    return glm::length(p - a - d * t);
}
// A groove along a line, with a little welt on each side; thins out at both ends.
float groove(const Line& line, vec2 p) {
    float best = 1e9F, at = 0;
    const float parts = float(line.points.size() - 1);
    for (size_t i = 0; i + 1 < line.points.size(); ++i) {
        float t = 0;
        const float d = toSegment(p, line.points[i], line.points[i + 1], t);
        if (d < best) { best = d; at = (float(i) + t) / parts; }
    }
    const float x = best / line.width;
    if (x > 3) { return 0; }
    const float ends = ease(0, line.fade, at) * ease(0, line.fade, 1 - at);
    return line.depth * ends * (-std::exp(-x * x) + 0.35F * std::exp(-(x - 1.6F) * (x - 1.6F) * 1.6F));
}

struct Limb { vec3 a, axis, front, side; float length; };

// The plain body's own places.
struct Places {
    std::span<const Atlas::Form> forms;
    Limb arm[2], fore[2], thigh[2], calf[2];
    struct Finger { vec3 at[4]; } finger[2][5];
    vec3 hand[2], back[2], across[2], elbow[2], knee[2], foot[2], ball[2];
};

struct Texel { vec3 height3; float height = 0, rough = 0.5F, fine = 1, open = 1; vec3 colour{0.5F}; };

struct Painter {
    const SkinLook& look;
    Places at;
    std::vector<Line> face;       // Seen from in front, for x > 0; the other side is much the same.
    float age, weather;

    Painter(const SkinLook& l, const Atlas& atlas, const Body& body) : look(l) {
        age = std::clamp((l.years - 22) / 50, 0.0F, 1.0F);
        at.forms = atlas.forms();
        weather = std::clamp(0.18F + 0.85F * age + 0.25F * (l.sun - 0.4F), 0.05F, 1.2F);
        const auto j = [&](const std::string& n) { return body.joint[size_t(atlas.joint(n))]; };
        const auto limb = [&](vec3 a, vec3 b, vec3 ahead) { Limb m; m.a = a; m.length = glm::length(b - a); m.axis = (b - a) / m.length; m.front = glm::normalize(ahead - m.axis * glm::dot(ahead, m.axis)); m.side = glm::cross(m.axis, m.front); return m; };
        for (int s = 0; s < 2; ++s) {
            const std::string n = s == 0 ? "l" : "r";
            for (int f = 0; f < 5; ++f) {
                for (int k = 0; k < 3; ++k) { at.finger[s][f].at[k] = j(n + "f" + std::to_string(f + 1) + std::to_string(k + 1)); }
                at.finger[s][f].at[3] = at.finger[s][f].at[2] + (at.finger[s][f].at[2] - at.finger[s][f].at[1]) * (f == 0 ? 0.95F : 1.05F);
            }
            at.hand[s] = j(n + "hand");
            at.across[s] = glm::normalize(at.finger[s][1].at[0] - at.finger[s][4].at[0]);
            const vec3 ahead = glm::normalize(at.finger[s][2].at[0] - at.hand[s]);
            at.back[s] = glm::normalize(glm::cross(at.across[s], ahead)) * (s == 0 ? 1.0F : -1.0F);
            at.elbow[s] = j(n + "fore"); at.knee[s] = j(n + "calf"); at.foot[s] = j(n + "foot"); at.ball[s] = j(n + "ball");
            at.arm[s] = limb(j(n + "arm"), at.elbow[s], vec3(0, 0, 1));
            at.fore[s] = limb(at.elbow[s], at.hand[s], at.back[s]);
            at.thigh[s] = limb(j(n + "thigh"), at.knee[s], vec3(0, 0, 1));
            at.calf[s] = limb(at.knee[s], at.foot[s], vec3(0, 0, 1));
        }
        const auto add = [&](std::initializer_list<vec2> p, float w, float d, float f = 0.3F) { face.push_back({p, w * mm, d * mm, f}); };
        // Nose to mouth, mouth to chin, and the inner corner of the eye down the cheek.
        add({{0.0185F, 1.6330F}, {0.0232F, 1.6235F}, {0.0288F, 1.6130F}, {0.0325F, 1.6010F}, {0.0335F, 1.5900F}}, 1.9F, 0.05F + 0.45F * weather, 0.35F);
        add({{0.0268F, 1.5960F}, {0.0295F, 1.5890F}, {0.0305F, 1.5800F}, {0.0290F, 1.5720F}}, 1.4F, 0.03F + 0.48F * weather, 0.4F);
        add({{0.0145F, 1.6610F}, {0.0190F, 1.6555F}, {0.0255F, 1.6505F}, {0.0330F, 1.6470F}}, 1.5F, 0.05F + 0.42F * weather, 0.4F);
        // Under the eye.
        add({{0.0200F, 1.6610F}, {0.0265F, 1.6566F}, {0.0335F, 1.6553F}, {0.0405F, 1.6573F}, {0.0460F, 1.6618F}}, 0.8F, 0.05F + 0.26F * weather);
        add({{0.0225F, 1.6625F}, {0.0290F, 1.6597F}, {0.0350F, 1.6592F}, {0.0410F, 1.6612F}}, 0.45F, 0.03F + 0.14F * weather);
        // Beside it.
        add({{0.0465F, 1.6690F}, {0.0520F, 1.6712F}, {0.0590F, 1.6752F}}, 0.55F, 0.01F + 0.26F * weather);
        add({{0.0470F, 1.6672F}, {0.0530F, 1.6675F}, {0.0610F, 1.6690F}}, 0.60F, 0.02F + 0.30F * weather);
        add({{0.0466F, 1.6652F}, {0.0525F, 1.6632F}, {0.0600F, 1.6620F}}, 0.55F, 0.01F + 0.28F * weather);
        add({{0.0455F, 1.6630F}, {0.0505F, 1.6595F}, {0.0570F, 1.6560F}}, 0.5F, 0.20F * weather);
        // Between the brows, and across the bridge.
        add({{0.0072F, 1.6765F}, {0.0082F, 1.6840F}, {0.0070F, 1.6925F}}, 1.0F, 0.05F + 0.50F * weather, 0.4F);
        add({{0.0000F, 1.6725F}, {0.0060F, 1.6716F}, {0.0100F, 1.6690F}}, 0.8F, 0.26F * weather, 0.5F);
        // The crease under the lower lip.
        add({{0.0000F, 1.5795F}, {0.0070F, 1.5802F}, {0.0130F, 1.5830F}}, 1.8F, 0.18F, 0.5F);
    }

    // Muscles' borders, tendons, bones close under the skin.
    float form(vec3 p) const {
        vec3 k(std::abs(p.x), p.y, p.z);
        const float side = p.x > 0 ? 0.0F : 5.0F;       // No two sides are quite alike.
        const auto near = [&](const Atlas::Form& f, float more) { return k.x > f.low.x - more && k.y > f.low.y - more && k.z > f.low.z - more && k.x < f.high.x + more && k.y < f.high.y + more && k.z < f.high.z + more; };
        if (std::ranges::none_of(at.forms, [&](const auto& f) { return near(f, 0.0025F); })) { return 0; }
        k += 0.0022F * vec3(noise({k.x * 38, k.y * 38, k.z * 38 + side}, 71), noise({k.x * 38, k.y * 38, k.z * 38 + side}, 72), noise({k.x * 38, k.y * 38, k.z * 38 + side}, 73));
        float h = 0;
        for (const auto& f : at.forms) {
            const float much = f.bone ? look.lean : look.cut;
            if (much < 0.02F || !near(f, 0.0F)) { continue; }
            float best = 1e9F, along = 0;
            for (size_t i = 0; i + 1 < f.points.size(); ++i) {
                const vec3 d = f.points[i + 1] - f.points[i];
                const float t = std::clamp(glm::dot(k - f.points[i], d) / std::max(glm::dot(d, d), 1e-12F), 0.0F, 1.0F), away = glm::length(k - f.points[i] - d * t);
                if (away < best) { best = away; along = (float(i) + t) / float(f.points.size() - 1); }
            }
            const float x = best / f.width;
            if (x > 2.6F) { continue; }
            const float ends = f.points.size() > 2 ? 0.45F + 0.55F * ease(0.0F, 0.18F, along) * ease(1.0F, 0.82F, along) : 1.0F, uneven = 1 + 0.35F * noise({along * 5.0F + side, f.points[0].x * 90, f.points[0].y * 90}, 74);
            // A furrow has soft lips; a cord only stands up.
            h += 0.62F * f.height * much * ends * uneven * (std::exp(-x * x) - (f.height < 0 ? 0.22F * std::exp(-(x - 1.5F) * (x - 1.5F) * 2.2F) : 0.0F));
        }
        return h;
    }
    // Lines, knuckles and veins of the arms and hands, in metres of height; veins also give their share for colour.
    float vein(vec3 p, float& blue) const {
        const int s = p.x > 0 ? 0 : 1;
        float h = 0;
        const auto on = [&](const Limb& l, std::initializer_list<std::array<float, 5>> runs, float width, float rise, float from, float to, uint32_t seed) {
            const vec3 d = p - l.a;
            const float t = glm::dot(d, l.axis) / l.length;
            if (t < from || t > to) { return; }
            const vec3 out = d - l.axis * (t * l.length);
            const float r = glm::length(out), turn = std::atan2(glm::dot(out, l.side) * (s == 0 ? 1.0F : -1.0F), glm::dot(out, l.front));
            uint32_t k = seed;
            for (const auto& [a0, a1, t0, t1, w] : runs) {
                ++k;
                if (t < t0 || t > t1) { continue; }
                const float u = (t - t0) / (t1 - t0), a = a0 + (a1 - a0) * u + 0.20F * noise({t * 7.0F, float(k) * 7.3F, float(s) * 3.1F}, k) + 0.07F * noise({t * 24.0F, float(k), 0.5F}, k + 9);
                float off = turn - a;
                off = (off - glm::two_pi<float>() * std::round(off / glm::two_pi<float>())) * r;
                const float x = off / (width * w), e = ease(0, 0.15F, u) * ease(0, 0.15F, 1 - u) * (0.75F + 0.35F * noise({t * 9.0F, float(k), 4.0F}, k));
                if (std::abs(x) < 3) { const float b = std::exp(-x * x) * e; h += rise * b * w; blue = std::max(blue, std::exp(-x * x * 0.55F) * e); }
            }
        };
        const float strong = look.veins;
        on(at.fore[s], {{0.9F, 0.35F, 0.05F, 1.02F, 1.0F}, {2.5F, 1.55F, 0.0F, 0.62F, 0.9F}, {-1.5F, -0.45F, 0.10F, 1.02F, 0.9F}, {1.6F, 0.65F, 0.50F, 1.0F, 0.75F}, {-0.2F, 0.45F, 0.35F, 0.80F, 0.6F}, {3.4F, 2.6F, 0.05F, 0.70F, 0.7F}}, 1.9F * mm, 1.15F * mm * strong, 0, 1.03F, 100);
        on(at.arm[s], {{0.75F, 0.40F, 0.12F, 1.0F, 1.0F}, {-0.6F, -0.35F, 0.55F, 1.0F, 0.7F}, {0.45F, -0.40F, 0.72F, 1.02F, 0.8F}}, 2.2F * mm, 1.10F * mm * strong, 0.1F, 1, 200);
        on(at.calf[s], {{1.9F, 1.5F, 0.2F, 0.95F, 1.0F}, {-2.3F, -1.8F, 0.3F, 0.8F, 0.8F}}, 2.4F * mm, 0.40F * mm * strong, 0, 1, 300);
        // The back of the hand: cords to the knuckles, and veins that cross between them.
        const vec3 d = p - at.hand[s];
        const float up = glm::dot(d, at.back[s]);
        if (glm::length(d) < 0.13F && up > -0.02F) {
            for (int f = 1; f < 5; ++f) {
                const vec3 a = at.hand[s] + (at.finger[s][f].at[0] - at.hand[s]) * 0.10F, b = at.finger[s][f].at[0], ab = b - a;
                const float t = glm::dot(p - a, ab) / glm::dot(ab, ab);
                const vec3 q = p - a - ab * t;
                const float away = std::abs(glm::dot(q, at.across[s])), face2 = ease(0.000F, 0.006F, glm::dot(q, at.back[s]));
                h += 0.60F * mm * std::exp(-std::pow(away / (2.1F * mm), 2.0F)) * ease(0.12F, 0.5F, t) * ease(1.12F, 0.92F, t) * face2;
                h -= 0.42F * mm * std::exp(-std::pow((away - 7.5F * mm) / (3.4F * mm), 2.0F)) * ease(0.35F, 0.7F, t) * ease(1.02F, 0.88F, t) * face2;
            }
            const vec3 ahead = glm::normalize(at.finger[s][2].at[0] - at.hand[s]);
            const float u = glm::dot(d, ahead) / glm::length(at.finger[s][2].at[0] - at.hand[s]), v = glm::dot(d, at.across[s]);
            const float show = ease(0.0F, 0.006F, up) * ease(-0.05F, 0.15F, u) * ease(1.02F, 0.82F, u);
            const auto cord = [&](float v0, float v1, float w, uint32_t k) {
                const float c = v0 + (v1 - v0) * std::clamp(u, 0.0F, 1.0F) + 4.5F * mm * noise({u * 4.0F, float(k) * 5.0F, float(s)}, k) + 1.4F * mm * noise({u * 13.0F, float(k), 0.0F}, k + 3), x = (v - c) / w;
                const float b = std::exp(-x * x) * show; h += 0.62F * mm * strong * b; blue = std::max(blue, std::exp(-x * x * 0.5F) * show);
            };
            cord(0.004F, 0.013F, 1.96F * mm, 401); cord(-0.006F, -0.004F, 1.81F * mm, 402); cord(-0.012F, -0.021F, 1.89F * mm, 403); cord(0.012F, 0.024F, 1.74F * mm, 404); cord(0.000F, -0.014F, 1.45F * mm, 405);
        }
        return h;
    }

    Texel paint(vec3 p, vec3 n, bool head) const {
        Texel out;
        const float x = std::abs(p.x), a = marks::round(p);
        const vec3 q = p * 1000.0F;                                    // Millimetres.
        float h = 0, mel = 0, blood = 0, blue = 0, dark = 0, fold = 0, under2 = 0, wet = 0, inner = 0;           // Relief in metres; pigment; redness; venous; soot of hair.
        const bool front = head && p.z > 0.075F && p.y > 1.52F;
        const float lip = head ? marks::lips(p) : 0, grown = head ? marks::beard(p) : 0, scalp = head ? marks::scalp(p, look.recede, 0.021F, look.hairline) : 0;   // Painted softer than hair grows, or the roots draw a line round the forehead.
        const float nose = front ? ease(0.021F, 0.013F, x) * ease(1.6190F, 1.6245F, p.y) * ease(1.662F, 1.645F, p.y) : 0;
        const float wing = front ? ease(0.022F, 0.016F, x) * ease(0.006F, 0.012F, x) * ease(1.619F, 1.624F, p.y) * ease(1.642F, 1.634F, p.y) : 0;
        const float cheek = front ? std::exp(-(std::pow((x - 0.043F) / 0.020F, 2.0F) + std::pow((p.y - 1.634F) / 0.019F, 2.0F))) : 0;
        const float brow = front ? ease(1.690F, 1.700F, p.y) * ease(1.740F, 1.725F, p.y) * ease(0.062F, 0.045F, x) : 0;
        const float chin = front ? std::exp(-(std::pow(x / 0.017F, 2.0F) + std::pow((p.y - 1.568F) / 0.012F, 2.0F))) : 0;
        const float eye = front ? std::exp(-(std::pow((x - 0.033F) / 0.016F, 2.0F) + std::pow((p.y - 1.6665F) / 0.0085F, 2.0F))) : 0;
        const float ear = head ? ease(0.0755F, 0.080F, x) * ease(1.60F, 1.62F, p.y) * ease(1.71F, 1.69F, p.y) : 0;

        // ---- Relief ----
        // Skin is a net of tiny furrows; coarser and stretched one way where it folds.
        const auto net = marks::spots(q / 0.85F + 0.35F * vec3(noise(q * 0.7F, 5), noise(q * 0.7F, 6), noise(q * 0.7F, 7)), 11);
        const float cell = net.next - net.near;                        // 0 in the furrows between the plates.
        h -= (0.013F + 0.016F * weather) * mm * std::exp(-cell * 9.0F);
        h += 0.010F * mm * noise(q * 2.9F, 13) + 0.022F * mm * cloud(q * 0.55F, 3, 15);
        // Between a pore and a feature skin is never smooth: a fine leather a few millimetres across, and soft unevenness over a centimetre.
        // It is what tears a highlight to pieces.
        const float calm = (1 - lip) * (1 - 0.75F * ear) * (1 - 0.7F * eye), hide = cloud(q / 2.3F + 0.3F * vec3(noise(q / 1.7F, 8), noise(q / 1.7F, 9), 0), 3, 18), swell = cloud(q / 8.5F, 3, 19);
        h += calm * mm * ((0.050F + 0.030F * weather) * hide + (0.150F + 0.080F * weather) * swell);
        const float shaped = p.y < 1.60F && (!front || p.y < 1.545F) ? form(p) : 0.0F;
        h += shaped;
        blood += 0.10F * std::clamp(-shaped / mm, 0.0F, 2.0F);
        float pores = 0;
        if (head) {
            const float many = std::clamp(0.32F + 0.75F * nose + 0.55F * wing + 0.65F * cheek + 0.25F * brow + 0.45F * chin, 0.0F, 1.15F) * (1 - lip) * (1 - 0.8F * eye) * (1 - 0.9F * ear);
            const auto big = marks::spots(q / (1.05F - 0.22F * nose), 21);
            const float size = 0.10F + 0.17F * marks::unit(big.id * 3U), open = many * (0.35F + 0.65F * marks::unit(big.id * 7U));
            pores = std::exp(-std::pow(big.near / size, 2.0F)) * open;
            h -= 0.260F * mm * pores;
            const auto small = marks::spots(q / 0.52F, 23);
            h -= 0.034F * mm * std::exp(-std::pow(small.near / 0.24F, 2.0F)) * many;
        }
        if (front) {
            const vec2 at2(x + 0.0010F * noise({p.x * 60, p.y * 60, 1}, 31), p.y + 0.0012F * noise({p.x * 60, p.y * 60, 2}, 32));
            float lines = 0;
            for (const auto& l : face) { lines += groove(l, at2); }
            lines *= 1 - lip;
            // The forehead's own, wandering.
            for (int i = 0; i < 4; ++i) {
                const float level = 1.6985F + 0.0098F * float(i) + 0.0030F * std::cos(p.x * 48.0F + float(i)) + 0.0022F * noise({p.x * 45.0F, float(i) * 3.0F, 0}, 41 + look.seed), d = (p.y - level) / (0.85F * mm);
                const float run = ease(0.052F, 0.026F, x + 0.012F * noise({float(i) * 9.0F, p.x * 30.0F, 1}, 43)) * (0.55F + 0.45F * noise({p.x * 70.0F, float(i) * 5.0F, 3}, 44));
                if (std::abs(d) < 4) { lines += (0.015F + 0.22F * weather) * mm * run * (-std::exp(-d * d) + 0.12F * std::exp(-std::pow(std::abs(d) - 1.7F, 2.0F))); }
            }
            // Crepe round the eye: fine creases that follow the lid.
            const float ring = std::sqrt(std::pow((x - 0.033F), 2.0F) + std::pow((p.y - 1.6665F) * 1.55F, 2.0F));
            const float crepe = ease(0.012F, 0.016F, ring) * ease(0.030F, 0.020F, ring) * (p.y < 1.668F || x > 0.046F ? 1.0F : 0.35F);
            const float wave = std::sin(ring * 5200.0F + 5.0F * noise(q * 0.32F, 45) + 2.0F * noise(q * 1.1F, 46));
            lines += crepe * (0.012F + 0.030F * weather) * mm * wave * (0.6F + 0.4F * noise(q * 0.4F, 47));
            h += lines;
            fold = std::clamp(-lines / (0.42F * mm), 0.0F, 1.0F);
        }
        if (lip > 0) {
            // Lips are pleated from the mouth outward.
            const float fan = p.x * 1000.0F + (p.y - 1.5962F) * p.x * 9000.0F;
            const float bent = fan + 0.9F * noise(q * 0.55F, 53), pleat = (noise({bent * 0.85F, p.y * 190.0F, 0}, 51) + 0.55F * noise({bent * 2.2F, p.y * 420.0F, 0}, 52)) * (0.55F + 0.6F * noise(q * 0.35F, 54));
            h += lip * (0.170F * mm * pleat - 0.05F * mm * std::exp(-std::abs(pleat) * 5.0F));
            mel -= 0.03F * lip * pleat;
            blood += lip * (0.06F * pleat + 0.16F * noise(q * 0.45F, 55));
        }
        if (head) {
            // Rings of the neck.
            for (int i = 0; i < 3; ++i) {
                const float level = 1.498F + 0.021F * float(i) + 0.006F * std::cos(p.x * 24.0F) + 0.003F * noise({p.x * 30, p.z * 30, float(i)}, 61), d = (p.y - level) / (1.0F * mm);
                if (std::abs(d) < 4 && p.z > 0.02F) { h += (0.05F + 0.42F * weather) * mm * (0.6F + 0.5F * noise({p.x * 50, float(i), 0}, 62)) * -std::exp(-d * d) * ease(0.02F, 0.06F, p.z); }
            }
        }
        float nail = 0;
        if (!head) {
            h += 0.028F * mm * cloud(q * vec3(0.9F, 0.35F, 0.9F), 2, 17);
            const float v = vein(p, blue);
            h += v;
            for (int s = 0; s < 2; ++s) {
                if ((s == 0) != (p.x > 0)) { continue; }
                for (int f = 0; f < 5; ++f) {
                    const auto& k = at.finger[s][f];
                    if (glm::distance(p, k.at[1]) > 0.075F) { continue; }
                    for (int b = f == 0 ? 1 : 0; b < 3; ++b) {         // Knuckle folds on the back, creases inside.
                        const vec3 bone = glm::normalize(k.at[b + 1] - k.at[b]), d = p - k.at[b];
                        const float t = glm::dot(d, bone) * 1000, up = glm::dot(glm::normalize(d - bone * glm::dot(d, bone) + vec3(1e-7F)), f == 0 ? glm::normalize(at.back[s] + at.across[s] * 0.7F) : at.back[s]);
                        if (glm::length(d) > (b == 0 ? 0.020F : 0.014F)) { continue; }
                        const float back = ease(0.15F, 0.75F, up), palm = ease(-0.1F, -0.7F, up), bend = 1.6F * noise(q * 0.22F, 91);
                        if (b > 0) {
                            h += back * mm * (0.30F * std::exp(-t * t / 40.0F) - 0.19F * std::exp(-t * t / 32.0F) * (0.5F + 0.5F * std::sin(t * 2.1F + bend * 2)));
                            blood += 0.55F * back * std::exp(-t * t / 45.0F); mel += 0.25F * back * std::exp(-t * t / 40.0F);
                            h -= palm * mm * 0.38F * std::exp(-std::pow((t + bend * 0.4F) / 0.75F, 2.0F));
                        } else { blood += 0.40F * back * std::exp(-t * t / 70.0F); h -= back * 0.06F * mm * std::exp(-t * t / 60.0F) * std::sin(t * 2.6F + bend * 3); }
                    }
                    // The nail.
                    const vec3 bone = glm::normalize(k.at[3] - k.at[2]), d = p - k.at[2];
                    const float t = glm::dot(d, bone) / glm::length(k.at[3] - k.at[2]);
                    const vec3 up = f == 0 ? glm::normalize(at.back[s] * 0.75F + at.across[s] * 0.75F) : at.back[s];
                    const vec3 cross = glm::normalize(glm::cross(bone, up));
                    if (t > 0.35F && glm::dot(n, up) > 0.15F && glm::length(d - bone * glm::dot(d, bone)) < 0.013F) {
                        const float w = glm::dot(d, cross) / (f == 0 ? 0.0072F : f == 4 ? 0.0046F : 0.0056F), base = 0.50F + 0.10F * w * w;
                        const float in = ease(1.05F, 0.93F, std::abs(w)) * ease(base - 0.02F, base + 0.03F, t);
                        nail = std::max(nail, in);
                        h -= mm * 0.16F * std::exp(-std::pow((std::abs(w) - 1.03F) / 0.10F, 2.0F)) * ease(base - 0.06F, base, t);
                        h -= mm * 0.14F * std::exp(-std::pow((t - base) / 0.03F, 2.0F)) * ease(1.1F, 0.9F, std::abs(w));
                        if (in > 0) { h += in * 0.012F * mm * noise({w * 9.0F, 0, float(f)}, 95); mel -= in * 0.45F * std::exp(-std::pow((t - base - 0.04F) / 0.07F, 2.0F)) * ease(0.8F, 0.3F, std::abs(w)); mel -= in * 0.6F * ease(0.93F, 0.98F, t); }
                    }
                }
                // Palms: redder, smoother, lined.
                const vec3 dh = p - at.hand[s];
                const float in = glm::length(dh) < 0.20F ? ease(0.15F, -0.45F, glm::dot(n, at.back[s])) * ease(0.21F, 0.17F, glm::length(dh)) * ease(-0.012F, 0.012F, glm::dot(dh, glm::normalize(at.finger[s][2].at[0] - at.hand[s]))) : 0;
                if (in > 0) {
                    const vec3 ahead = glm::normalize(at.finger[s][2].at[0] - at.hand[s]);
                    const float u = glm::dot(dh, ahead) * 1000, w = glm::dot(dh, at.across[s]) * 1000;
                    const auto crease = [&](float c, float width) { return std::exp(-std::pow(c / width, 2.0F)); };
                    const float bend = 2.0F * noise(q * 0.07F, 97);
                    h -= in * 0.55F * mm * (crease(u - 78 + 0.012F * (w - 28) * (w - 28) + bend, 1.0F) * ease(34, 20, w) + crease(u - 62 - 0.30F * w + bend, 1.0F) * ease(-34, -20, w) + crease(std::hypot(u - 30, w - 42) - 36 + bend, 1.1F) * ease(62, 50, u));
                    mel -= 0.35F * in; blood += 0.35F * in; out.fine = 0.45F;
                }
                // Elbows, knees, heels.
                const float el = std::exp(-std::pow(glm::distance(p, at.elbow[s] - vec3(0, 0, 0.035F)) / 0.030F, 2.0F)), kn = std::exp(-std::pow(glm::distance(p, at.knee[s] + vec3(0, 0, 0.055F)) / 0.040F, 2.0F));
                h -= (el * 0.20F + kn * 0.12F) * mm * std::pow(std::abs(std::sin(p.y * 1500.0F + 4 * noise(q * 0.09F, 98))), 3.0F) * (0.6F + 0.6F * noise(q * 0.13F, 99));
                blood += 0.40F * el + 0.32F * kn; mel += 0.28F * el + 0.18F * kn;
                const float sole = p.y < 0.05F ? ease(-0.2F, -0.7F, n.y) : 0;
                mel -= 0.35F * sole; blood += 0.30F * sole;
            }
            // Nipples.
            const vec3 nip(0.106F, 1.300F, 0.0F);
            const float r = std::hypot(x - nip.x, p.y - nip.y) + 0.0006F * noise(q * 0.4F, 101);
            if (p.z > 0.04F && r < 0.02F) { const float ring = ease(0.0135F, 0.0105F, r); mel += 0.75F * ring; blood += 0.55F * ring; h += mm * (1.5F * ease(0.0045F, 0.0025F, r) + 0.12F * ring * noise(q * 0.9F, 102)); }
            // Sun reaches arms, neck and calves more.
            const float open = std::max(ease(0.22F, 0.34F, x) * ease(0.95F, 1.05F, p.y + (x > 0.3F ? 0.3F : 0.0F)), std::max(ease(1.40F, 1.46F, p.y), ease(0.62F, 0.50F, p.y)));
            mel += look.sun * (0.58F * open - 0.20F);
        }

        // ---- Colour ----
        const float patch = cloud(q / 24.0F, 4, 111 + look.seed), mottle = cloud(q / 5.5F, 3, 121 + look.seed), speck = noise(q * 0.9F, 131);
        const float even = head ? 1.0F : 0.55F;   // A body is more of one colour than a face.
        blood += even * 0.52F * patch + even * 0.55F * mottle + 0.24F * speck;
        mel += even * 0.17F * cloud(q / 34.0F, 3, 141 + look.seed) + 0.22F * mottle * noise(q / 9.0F, 142) + 0.15F * noise(q * 0.45F, 143);
        blood += glm::mix(0.58F, 1.05F, ease(0.08F, 0.17F, look.burn)) * nose + 0.55F * wing + 0.30F * cheek + 0.36F * chin + 1.05F * ear + 0.22F * eye;      // Only sunburn makes a nose really red.
        if (front) {
            blood -= 0.30F * brow; mel += 0.10F * brow;
            const float under = std::exp(-(std::pow((x - 0.028F) / 0.013F, 2.0F) + std::pow((p.y - 1.6572F) / 0.0052F, 2.0F))), lid = std::exp(-(std::pow((x - 0.033F) / 0.013F, 2.0F) + std::pow((p.y - 1.6735F) / 0.0045F, 2.0F)));
            const float pale = ease(0.165F, 0.235F, look.tone.g);   // On fair skin the same pigment reads as sore.
            blue += 0.55F * under * (0.6F + 0.5F * age); mel += 0.32F * under + 0.35F * lid * (1 - 0.55F * pale); blood += 0.35F * lid * (1 - 0.85F * pale);
            const float open = std::sqrt(std::pow((x - 0.0328F) / 0.0135F, 2.0F) + std::pow((p.y - 1.6672F) / 0.0052F, 2.0F)), rim = ease(1.28F, 1.02F, open); blood += 0.16F * rim; mel += 0.42F * rim; wet = ease(1.16F, 1.03F, open) * ease(0.0130F, 0.0095F, std::abs(x - 0.0328F)); { const float corner = std::exp(-(std::pow((x - 0.0188F) / 0.0022F, 2.0F) + std::pow((p.y - 1.6655F) / 0.0020F, 2.0F))); blood += 1.1F * corner; mel -= 0.35F * corner; wet = std::max(wet, 0.8F * corner); }
            const float nostril = std::exp(-(std::pow((x - 0.0085F) / 0.0050F, 2.0F) + std::pow((p.y - 1.6222F) / 0.0028F, 2.0F))); dark += 0.85F * nostril; blood += nostril; inner = nostril;
        }
        // Weather. The sun burns what faces it, in blotches, and stops where cloth began; faces are darker round the eyes, at the temples and
        // under the cheekbones; dust and sweat dry in the hollows and get smeared.
        const float wide = cloud(q / 62.0F, 4, 201 + look.seed), rag = cloud(q / 13.0F, 4, 202 + look.seed);
        blood += 0.55F * wide; mel += 0.42F * wide * (0.5F + look.sun);
        if (!head) { blood += 0.08F * patch + 0.14F * rag; mel += 0.18F * rag; }
        {
            const float upward = ease(-0.1F, 0.75F, n.y), fore = head ? 0.0F : ease(0.26F, 0.42F, x + 0.02F * rag) * ease(0.80F, 0.90F, p.y), shoulder = head ? 0.0F : ease(1.36F, 1.45F, p.y) * upward, shin = head ? 0.0F : ease(0.60F, 0.50F, p.y);
            const float burnt = std::clamp((head ? 0.45F * upward + 0.75F * nose + 0.45F * cheek + 0.60F * brow + 0.8F * ease(1.56F, 1.50F, p.y) + 0.5F * ear : 1.1F * shoulder + 0.75F * fore + 0.35F * shin) * (0.80F + 0.75F * rag), 0.0F, 1.5F) * look.burn;
            blood += 2.1F * burnt; mel += 0.85F * burnt;
            if (front) {
                const float socket = std::exp(-(std::pow((x - 0.031F) / 0.019F, 2.0F) + std::pow((p.y - 1.6690F) / 0.0125F, 2.0F))), corner = std::exp(-(std::pow((x - 0.014F) / 0.006F, 2.0F) + std::pow((p.y - 1.6710F) / 0.010F, 2.0F)));
                mel += 0.62F * socket + 0.45F * corner; blood += 0.45F * socket;
                mel += 0.10F * std::exp(-std::pow((p.y - 1.612F - 0.35F * (x - 0.03F)) / 0.012F, 2.0F)) * ease(0.030F, 0.046F, x);
                dark += (0.42F + 0.36F * look.browSoft) * marks::brow(p, vec3(look.browArch, look.browThick, look.browLift));
            }
            if (head) { mel += 0.38F * ease(0.050F, 0.066F, x) * ease(1.66F, 1.69F, p.y) * (1 - ear); }
        }
        const float hollow = std::clamp(-1.6F * swell + 0.5F, 0.0F, 1.0F), smear = cloud(q * vec3(0.9F, 0.45F, 0.9F) / 21.0F, 5, 205 + look.seed);
        const float dirty = look.grime * std::clamp((ease(0.05F, 0.55F, smear + 0.25F * rag) * 0.75F + 0.35F * hollow * ease(-0.2F, 0.4F, smear)) * (head ? 0.55F : 1.0F) * (1 - lip) * (1 - 0.8F * eye) * (head ? 1.0F : 0.75F + 0.8F * ease(0.36F, 0.50F, x) + 0.5F * ease(0.55F, 0.20F, p.y)), 0.0F, 1.0F);
        // Freckles and moles.
        const float sunny = head ? std::clamp(0.35F + 0.9F * cheek + 0.8F * nose + 0.3F * brow, 0.0F, 1.2F) : 0.5F;
        const auto f1 = marks::spots(q / 3.1F + 0.3F * vec3(noise(q * 0.5F, 151), noise(q * 0.5F, 152), 0), 153 + look.seed);
        if (marks::unit(f1.id * 3U) < look.freckles * sunny + 0.10F * age) { mel += (0.45F + 0.75F * marks::unit(f1.id * 5U)) * ease(0.36F, 0.12F, f1.near / (0.5F + marks::unit(f1.id * 9U))) ; }
        const auto m1 = marks::spots(q / 34.0F, 161 + look.seed);
        if (marks::unit(m1.id * 3U) < 0.30F * look.moles) { const float r = m1.near * 34.0F + 0.25F * noise(q * 1.1F, 162), s = 0.55F + 0.95F * marks::unit(m1.id * 7U), in = ease(s, s * 0.55F, r); mel += 3.2F * in; h += 0.16F * mm * in * marks::unit(m1.id * 11U); }
        if (age > 0.4F) { const auto s1 = marks::spots(q / 17.0F, 171 + look.seed); if (marks::unit(s1.id * 3U) < (age - 0.4F) * 0.9F * look.sun) { mel += 0.85F * ease(0.24F, 0.10F, s1.near + 0.05F * noise(q * 0.6F, 172)); } }
        blood += 0.35F * ease(0.02F * mm, 0.09F * mm, h * 0 + pores * 0.09F * mm); mel += 0.80F * pores + (0.55F * std::max(0.0F, -hide) + 0.30F * cloud(q / 0.95F, 2, 193)) * calm; blood += (0.80F * hide + 0.45F * cloud(q / 1.6F, 2, 194)) * calm;
        blue += 0.10F * std::max(0.0F, patch);

        // Follicles: shaved beard, and the roots of the hair on the head.
        if (grown > 0.02F || scalp > 0.02F) {
            const auto g = marks::spots(q / 0.80F, 181);
            const float dot = ease(0.30F, 0.12F, g.near) * (0.45F + 0.55F * marks::unit(g.id * 3U)), shaved = grown * look.stubble * (1 - scalp), rooted = scalp * look.roots, left = marks::faded(p, look.fade, look.recede);   // Where clippers went close, the scalp shows with the ends of cut hairs in it.
            dark += shaved * (0.40F + 0.12F * mottle + 0.46F * dot); under2 = std::min(1.0F, 1.08F * rooted) * (0.94F + 0.06F * dot) * left * (0.80F + 0.20F * left); dark += rooted * (1 - left * left) * (0.34F + 0.42F * dot);
            blue += 0.12F * shaved; blood -= 0.15F * shaved; h += 0.020F * mm * dot * shaved;
        }

        if (head && look.base > 0) { const float cover = look.base * (1 - lip) * (1 - 0.8F * ear); mel = glm::mix(mel, 0.12F, 0.62F * cover); blood = glm::mix(blood, 0.25F, 0.66F * cover); blue *= 1 - 0.8F * cover; }
        const vec3 pigment(0.80F, 0.66F, 0.52F), red(0.985F, 0.76F, 0.735F), vein3(0.82F, 0.93F, 0.985F);   // What one more unit of each leaves of the light.
        vec3 c = look.tone * glm::pow(pigment, vec3(std::clamp(mel, -1.4F, 4.5F))) * glm::pow(red, vec3(std::clamp(blood * (0.35F + 1.3F * look.flush), -1.5F, 3.0F))) * glm::pow(vein3, vec3(std::clamp(blue, 0.0F, 1.2F)));
        if (lip > 0) { const float grey = glm::dot(look.tone, vec3(0.33F)); const vec3 l = glm::mix(vec3(0.36F, 0.150F, 0.120F), look.tone * vec3(0.78F, 0.52F, 0.50F), 0.80F) * (0.75F + 0.8F * grey) * glm::pow(red, vec3(0.5F * blood)) * glm::pow(pigment, vec3(mel)); c = glm::mix(c, l, 0.72F * lip); const float seam = std::exp(-std::pow((p.y - 1.5962F) / 0.0024F, 2.0F)), upper = ease(1.5960F, 1.5985F, p.y); c *= glm::mix(vec3(1), vec3(0.50F, 0.36F, 0.36F), lip * seam) * glm::mix(vec3(1), vec3(0.84F, 0.76F, 0.77F), lip * upper); }
        if (nail > 0) { c = glm::mix(c, look.tone * vec3(1.16F, 0.98F, 0.94F) * glm::pow(pigment, vec3(mel)), nail); }
        // Makeup lies on the skin, and the skin still shows through it.
        if (lip > 0 && look.lipstick > 0) { const float grey2 = glm::dot(c, vec3(0.33F)) / std::max(glm::dot(look.tone, vec3(0.33F)) * 0.62F, 0.02F); c = glm::mix(c, look.lipColour * glm::clamp(0.45F + 0.55F * grey2, 0.35F, 1.3F), 0.90F * look.lipstick * lip); }
        if (nail > 0 && look.polish > 0) { c = glm::mix(c, look.polishColour, 0.96F * look.polish * nail); }
        if (front) {
            const float along2 = (x - 0.046F) * 0.80F + (p.y - 1.637F) * 0.60F, across = (p.y - 1.637F) * 0.80F - (x - 0.046F) * 0.60F;
            const float rosy = look.blush * std::exp(-std::pow(along2 / 0.017F, 2.0F) - std::pow(across / 0.0095F, 2.0F)) * (0.92F + 0.10F * noise(q * 0.7F, 71));
            c = glm::mix(c, c * glm::mix(vec3(1), look.blushColour / 0.55F, 0.55F) * 0.98F, rosy);
            const float up2 = (p.y - 1.6672F) / 0.0052F, side2 = (x - 0.0328F) / 0.0135F, away = std::sqrt(side2 * side2 + up2 * up2);
            const float lidded = ease(1.75F, 0.95F, std::abs(side2 - 0.18F)) * ease(0.0F, 0.5F, up2 + 0.5F * side2) * ease(3.1F, 1.15F, up2 - 0.35F * side2), below3 = 0.35F * ease(1.55F, 1.05F, away) * ease(0.0F, -0.4F, up2);
            c = glm::mix(c, glm::mix(c * 0.45F, look.shadowColour, 0.55F), look.shadow * std::max(lidded, below3) * (0.94F + 0.10F * noise(q * 0.6F, 72)) * 0.85F);
            // The line along the lashes, drawn out past the corner.
            const float line = ease(1.34F, 1.12F, away) * ease(-0.10F, 0.18F, up2 + 0.25F * side2), t = (x - 0.0445F) / 0.0085F, flick = t > -0.2F && t < 1 ? ease(0.0013F * (1 - t) + 0.0003F, 0.0004F * (1 - t), std::abs(p.y - (1.6685F + 0.0042F * t))) * ease(-0.2F, 0.1F, t) : 0.0F;
            c = glm::mix(c, vec3(0.010F, 0.008F, 0.008F), std::min(1.0F, look.liner * (0.92F * line + ease(0.45F, 0.8F, look.liner) * flick)));
        }
        // Creases and the scalp under hair get less light, not another colour.
        c *= glm::mix(vec3(1), vec3(0.72F, 0.64F, 0.60F), fold);
        c *= glm::mix(vec3(1), look.fade > 0 ? vec3(0.105F, 0.090F, 0.085F) : vec3(0.075F, 0.055F, 0.045F), std::min(under2, 1.0F));
        const vec3 drawn = look.hair * 1.4F + vec3(0.012F); c = glm::mix(c, inner > 0.02F ? glm::min(drawn, vec3(0.060F, 0.042F, 0.036F)) : drawn, std::clamp(dark, 0.0F, 0.85F));   // Inside the nose it is dark, whatever the hair.
        c = glm::mix(c, c * vec3(0.52F, 0.46F, 0.40F) + vec3(0.016F, 0.011F, 0.007F), 0.85F * dirty);
        // The engine mutes every skin map a little, for maps graded elsewhere; this one is right as it is.
        { const vec3 full = c / vec3(0.82F, 0.80F, 0.82F); const float grey = glm::dot(full, vec3(0.2126F, 0.7152F, 0.0722F)); c = vec3(grey) + (full - vec3(grey)) / 0.86F; }
        out.colour = glm::clamp(c, vec3(0.004F), vec3(0.9F));

        // ---- Gloss ----
        float rough = 0.690F - 0.30F * look.oil * std::clamp(1.1F * nose + 0.75F * brow + 0.45F * chin + 0.30F * cheek, 0.0F, 1.2F) - 0.03F * look.oil;
        rough += 0.060F * mottle + 0.075F * hide + 0.050F * swell + 0.045F * noise(q * 1.3F, 191) + 0.20F * pores + 0.03F * age;
        rough = glm::mix(rough, 0.47F + 0.08F * noise(q * 0.8F, 192), 0.85F * lip);
        rough = glm::mix(rough, 0.24F, 0.9F * look.gloss * lip);
        rough = glm::mix(rough, 0.16F, 0.9F * wet);        // Tears stand along the lids.
        rough = glm::mix(rough, 0.26F, nail);
        rough += 0.16F * dirty;
        rough = glm::mix(rough, 0.88F, 0.9F * std::min(under2, 1.0F));   // Under hair the scalp neither shines nor sees the sky.
        out.open = 1 - 0.80F * std::min(under2, 1.0F);
        out.rough = std::clamp(rough, 0.2F, 0.9F);
        if (head) { out.fine = 0.35F * (1 - 0.7F * lip); } else { out.fine *= 1 - nail; }
        out.height = h;
        (void)a;
        return out;
    }
};

uint8_t byte(float v) { return uint8_t(std::clamp(v * 255.0F + 0.5F, 0.0F, 255.0F)); }

} // namespace

void matchSkin(const Shape& s, SkinLook& look) {
    const float fat = std::clamp(0.30F + 1.1F * (s.weight - 0.5F) - 0.35F * (s.muscle - 0.5F) + 0.10F * (1 - s.male), 0.0F, 1.0F), old = std::clamp((s.years - 40.0F) / 45.0F, 0.0F, 1.0F);
    const auto step = [](float v) { return std::round(v * 12.0F) / 12.0F; };
    look.cut = step(1.25F * std::pow(std::clamp(s.definition, 0.0F, 1.0F) * (1 - 0.9F * fat), 1.1F) * (0.35F + 0.75F * s.muscle) * (1 - 0.35F * old));
    look.lean = step(std::pow(1 - fat, 1.4F) * (0.55F + 0.45F * s.definition) * (0.75F + 0.25F * s.male));
}

SkinMaps paintSkin(const Atlas& atlas, const SkinLook& look, uint32_t headSize, uint32_t bodySize, const SkinMaps* before) {
    const Body& body = atlas.plain();
    const Painter painter(look, atlas, body);
    SkinMaps maps;
    maps.look = look;
    // Hair, stubble and lips are on the head alone.
    const auto below = [](SkinLook l) { l.hair = glm::vec3(0); l.stubble = l.roots = l.recede = l.fade = l.base = l.lipstick = l.gloss = l.blush = l.shadow = l.liner = 0; l.lipColour = l.blushColour = l.shadowColour = glm::vec3(0); return l; };
    auto& jobs = core::JobSystem::shared();
    for (uint32_t sheet = 0; sheet < 2; ++sheet) {
        const uint32_t size = sheet == 0 ? headSize : bodySize;
        if (before && before->sheet[sheet].colour && before->sheet[sheet].colour->width == size && (sheet == 0 ? look == before->look : below(look) == below(before->look))) { maps.sheet[sheet] = before->sheet[sheet]; continue; }
        const auto made = [&] { auto i = std::make_shared<assets::Image>(); i->width = i->height = size; i->rgba.resize(size_t(size) * size * 4); return i; };
        auto colour = made(), normal = made(), surface = made();
        struct Cell { float height = 0; vec2 metres{1}; };             // How far one texel goes on the skin, along u and v.
        std::vector<Cell> cells(size_t(size) * size);
        std::vector<uint8_t> filled(cells.size(), 0);
        std::vector<uint32_t> quads;
        for (uint32_t q = 0; q < atlas.quadPart.size(); ++q) { if (atlas.quadPart[q] == Atlas::skin && atlas.quadSheet[q] == sheet) { quads.push_back(q); } }
        jobs.parallelFor((quads.size() + 63) / 64, [&](size_t run) {
            for (size_t i = run * 64; i < std::min((run + 1) * 64, quads.size()); ++i) {
                const uint32_t* c = &atlas.corners[size_t(4) * quads[i]];
                for (int half = 0; half < 2; ++half) {
                    const std::array<uint32_t, 3> k{c[0], c[half + 1], c[half + 2]};
                    std::array<vec2, 3> t{};
                    std::array<vec3, 3> p{}, n{};
                    std::array<float, 3> o{1, 1, 1};
                    for (size_t j = 0; j < 3; ++j) { const uint32_t v = atlas.cornerVertex[k[j]]; t[j] = vec2(atlas.cornerUv[k[j]].x, 1 - atlas.cornerUv[k[j]].y) * float(size) - 0.5F; p[j] = body.fine[v]; n[j] = body.normal[v]; if (!atlas.open.empty()) { o[j] = float(atlas.open[v]) / 255; } }
                    const vec2 e1 = t[1] - t[0], e2 = t[2] - t[0];
                    const float area = e1.x * e2.y - e1.y * e2.x;
                    if (std::abs(area) < 1e-9F) { continue; }
                    const vec3 du = ((p[1] - p[0]) * e2.y - (p[2] - p[0]) * e1.y) / area, dv = ((p[2] - p[0]) * e1.x - (p[1] - p[0]) * e2.x) / area;
                    const vec2 metres(glm::length(du), glm::length(dv));
                    const int x0 = std::max(0, int(std::floor(std::min({t[0].x, t[1].x, t[2].x})))), x1 = std::min(int(size) - 1, int(std::ceil(std::max({t[0].x, t[1].x, t[2].x}))));
                    const int y0 = std::max(0, int(std::floor(std::min({t[0].y, t[1].y, t[2].y})))), y1 = std::min(int(size) - 1, int(std::ceil(std::max({t[0].y, t[1].y, t[2].y}))));
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            const vec2 d = vec2(x, y) - t[0];
                            const float b = (d.x * e2.y - d.y * e2.x) / area, g = (e1.x * d.y - e1.y * d.x) / area;
                            if (b < -1e-4F || g < -1e-4F || b + g > 1.0001F) { continue; }
                            const size_t at = size_t(y) * size + size_t(x);
                            const Texel s = painter.paint(p[0] + (p[1] - p[0]) * b + (p[2] - p[0]) * g, glm::normalize(n[0] + (n[1] - n[0]) * b + (n[2] - n[0]) * g), sheet == 0);
                            cells[at] = {s.height, metres};
                            filled[at] = 1;
                            auto* rgb = reinterpret_cast<uint8_t*>(&colour->rgba[at * 4]);
                            for (int j = 0; j < 3; ++j) { rgb[j] = byte(marks::srgb(s.colour[j])); }
                            rgb[3] = 255;
                            auto* m = reinterpret_cast<uint8_t*>(&surface->rgba[at * 4]);
                            m[0] = byte(std::pow(std::clamp(o[0] + (o[1] - o[0]) * b + (o[2] - o[0]) * g, 0.0F, 1.0F), 1.7F) * s.open); m[1] = byte(s.rough); m[2] = byte(s.fine); m[3] = 255;
                        }
                    }
                }
            }
        });
        jobs.parallelFor(size, [&](size_t y) {
            for (size_t x = 0; x < size; ++x) {
                const size_t at = y * size + x;
                auto* out = reinterpret_cast<uint8_t*>(&normal->rgba[at * 4]);
                out[0] = out[1] = 128; out[2] = out[3] = 255;
                if (!filled[at]) { continue; }
                const auto slope = [&](size_t before, size_t after, bool low, bool high, float metres) {
                    const float a = low && filled[before] ? cells[before].height : cells[at].height, b = high && filled[after] ? cells[after].height : cells[at].height;
                    const float steps = float(low && filled[before]) + float(high && filled[after]);
                    return steps > 0 ? (b - a) / (steps * metres) : 0.0F;
                };
                // The picture's rows run down; the frame's second axis runs up.
                const vec3 n = glm::normalize(vec3(-slope(at - 1, at + 1, x > 0, x + 1 < size, cells[at].metres.x), slope(at - size, at + size, y > 0, y + 1 < size, cells[at].metres.y), 1.0F));
                out[0] = byte(n.x * 0.5F + 0.5F); out[1] = byte(n.y * 0.5F + 0.5F); out[2] = byte(n.z * 0.5F + 0.5F);
            }
        });
        // Past the edges the nearest colour goes on, so that smaller copies do not bleed.
        for (int pass = 0; pass < 24; ++pass) {
            std::vector<uint32_t> grown;
            const uint8_t mark = uint8_t(pass + 2);
            for (uint32_t y = 1; y + 1 < size; ++y) {
                for (uint32_t x = 1; x + 1 < size; ++x) {
                    const uint32_t at = y * size + x;
                    if (filled[at]) { continue; }
                    for (const uint32_t o : {at - 1, at + 1, at - size, at + size}) {
                        if (filled[o] && filled[o] < mark) { for (auto* i : {colour.get(), normal.get(), surface.get()}) { std::copy_n(&i->rgba[size_t(o) * 4], 4, &i->rgba[size_t(at) * 4]); } grown.push_back(at); break; }
                    }
                }
            }
            for (const auto at : grown) { filled[at] = mark; }
        }
        maps.sheet[sheet] = {colour, normal, surface};
    }
    return maps;
}

} // namespace engine::human

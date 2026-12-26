#pragma once
#include <nlohmann/json.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace studio {
using glm::quat;
using glm::vec2;
using glm::vec3;
using json = nlohmann::json;
inline constexpr float pi = 3.14159265F;

inline vec2 wayOf(float yaw) { return {std::sin(yaw), std::cos(yaw)}; }
inline float saturate(float v) { return std::clamp(v, 0.0F, 1.0F); }
inline float smooth(float a, float b, float v) { const float t = saturate((v - a) / (b - a)); return t * t * (3 - 2 * t); }

}

// How bodies move. A Figure says where the trunk, feet and arms are; solve() turns it into joint rotations.
// Bodies face +Z, their left is +X. Angles are radians unless a name says otherwise.

#include <array>

namespace studio {

enum Joint { jRoot, jHips, jSpine1, jSpine2, jSpine3, jNeck, jHead, jLClav, jLArm, jLFore, jLHand, jRClav, jRArm, jRFore, jRHand, jLThigh, jLCalf, jLFoot, jLBall, jRThigh, jRCalf, jRFoot, jRBall, jointCount };

struct Skeleton23 { std::array<vec3, jointCount> at{}; std::array<int, jointCount> parent{}; float sole = 0.028F, slope = 0, wide = 0; };   // wide: how far out the arms hang at least, clear of the hips and the clothes on them.
//   // slope: how far the collar bones sink when the arms hang.
struct Bones { std::array<quat, jointCount> turn; vec3 hips{0, 1, 0}; };

// Only floats, so that two can be mixed number by number.
struct Figure {
    vec3 hips{0};                       // From where they rest.
    vec3 pelvis{0}, chest{0}, head{0};  // Pitch forward, yaw left, roll right side down... about X, Y, Z.
    struct Leg { vec3 ankle{0}; float pitch = 0, toe = 0, yaw = 0, knee = 0; } leg[2];       // Ankle from the point below the hips; toe: how much the toes lie flat; knee: outward.
    struct Arm { float swing = 0, abduct = 0.1F, elbow = 0.2F, inward = 0, twist = 0, shrug = 0; } arm[2];
};
inline constexpr size_t figureFloats = sizeof(Figure) / sizeof(float);
inline Figure mix(const Figure& a, const Figure& b, float t) {
    Figure out; const auto *p = reinterpret_cast<const float*>(&a), *q = reinterpret_cast<const float*>(&b); auto* r = reinterpret_cast<float*>(&out);
    for (size_t i = 0; i < figureFloats; ++i) { r[i] = p[i] + (q[i] - p[i]) * t; }
    return out;
}

inline quat euler(vec3 e) { return glm::angleAxis(e.y, vec3(0, 1, 0)) * glm::angleAxis(e.x, vec3(1, 0, 0)) * glm::angleAxis(e.z, vec3(0, 0, 1)); }
// The turn that takes one direction and the axis beside it to another pair.
inline quat align(vec3 d0, vec3 n0, vec3 d1, vec3 n1) {
    const auto frame = [](vec3 d, vec3 n) { d = glm::normalize(d); n = glm::normalize(n - d * glm::dot(n, d)); return glm::mat3(d, n, glm::cross(d, n)); };
    return glm::normalize(glm::quat_cast(frame(d1, n1) * glm::transpose(frame(d0, n0))));
}

inline Bones solve(const Figure& f, const Skeleton23& s) {
    std::array<quat, jointCount> m{}; m[jRoot] = quat(1, 0, 0, 0); std::array<vec3, jointCount> at{};
    const auto step = [&](int j) { const int p = s.parent[size_t(j)]; return at[size_t(p)] + m[size_t(p)] * (s.at[size_t(j)] - s.at[size_t(p)]); };
    at[jHips] = s.at[jHips] + f.hips; m[jHips] = euler(f.pelvis); const quat chest = euler(f.chest), head = euler(f.head);
    m[jSpine1] = glm::slerp(m[jHips], chest, 0.34F); m[jSpine2] = glm::slerp(m[jHips], chest, 0.7F); m[jSpine3] = chest; m[jNeck] = glm::slerp(chest, head, 0.5F); m[jHead] = head;
    for (const int j : {jSpine1, jSpine2, jSpine3, jNeck, jHead}) { at[size_t(j)] = step(j); }
    for (int e = 0; e < 2; ++e) {
        const float out = e == 0 ? 1.0F : -1.0F; const auto& a = f.arm[e]; const size_t c = e == 0 ? jLClav : jRClav;
        m[c] = chest * glm::angleAxis(out * (a.shrug - s.slope * (1 - smooth(0.35F, 1.1F, std::abs(a.abduct)))), vec3(0, 0, 1)); at[c] = step(int(c)); at[c + 1] = step(int(c + 1));
        const vec3 d0 = glm::normalize(s.at[c + 2] - s.at[c + 1]), f0 = glm::normalize(s.at[c + 3] - s.at[c + 2]), n0 = glm::normalize(glm::cross(d0, f0));
        const quat lift = glm::angleAxis(-a.swing, vec3(1, 0, 0)) * glm::angleAxis(out * a.abduct, vec3(0, 0, 1)); const vec3 d = lift * vec3(0, -1, 0); vec3 n = lift * vec3(-1, 0, 0); n = glm::angleAxis(out * a.inward, d) * n;
        const vec3 fore = glm::angleAxis(a.elbow, n) * d;
        m[c + 1] = chest * align(d0, n0, d, n); m[c + 2] = chest * glm::angleAxis(out * a.twist * 0.5F, fore) * align(f0, n0, fore, n); m[c + 3] = chest * glm::angleAxis(out * a.twist, fore) * align(f0, n0, fore, n);
        const size_t t = e == 0 ? jLThigh : jRThigh; const auto& l = f.leg[e]; at[t] = step(int(t));
        const vec3 ahead = wayOf(l.yaw + out * l.knee).x * vec3(1, 0, 0) + wayOf(l.yaw + out * l.knee).y * vec3(0, 0, 1); const float A = glm::distance(s.at[t + 1], s.at[t]), B = glm::distance(s.at[t + 2], s.at[t + 1]);
        vec3 D = l.ankle - at[t]; float reach = glm::length(D); const float most = (A + B) * 0.997F; if (reach > most) { D *= most / reach; reach = most; } reach = std::max(reach, std::abs(A - B) + 0.02F);
        const vec3 u = glm::normalize(D); vec3 front = ahead - u * glm::dot(ahead, u); front = glm::length(front) < 0.05F ? vec3(0, 1, 0) - u * u.y : front; front = glm::normalize(front);
        const float x = (A * A - B * B + reach * reach) / (2 * reach), h = std::sqrt(std::max(0.0F, A * A - x * x)); const vec3 knee = u * x + front * h, side = glm::cross(u, front);
        const vec3 r0 = s.at[t + 1] - s.at[t], r1 = s.at[t + 2] - s.at[t + 1]; m[t] = align(r0, glm::cross(r0, vec3(0, 0, 1)), knee, side); m[t + 1] = align(r1, glm::cross(r1, vec3(0, 0, 1)), D - knee, side);
        m[t + 2] = euler({l.pitch, l.yaw, 0}); m[t + 3] = euler({l.pitch - l.toe, l.yaw, 0});
    }
    Bones out; out.hips = at[jHips];
    for (size_t j = 0; j < jointCount; ++j) { out.turn[j] = s.parent[j] < 0 ? m[j] : glm::normalize(glm::inverse(m[size_t(s.parent[j])]) * m[j]); }
    return out;
}

// ---- Running and walking ------------------------------------------------------------------------------------------
struct Gait {
    float phase = 0;                            // 0 to 1 over two steps; the left foot lands at 0.
    float speed = 0, grade = 0, turn = 0;       // m/s; rise per metre ahead; how fast it turns left, rad/s.
    float tired = 0, locked = 0;                // 0 to 1: form going, legs seizing up.
    float cadence = 1;                          // On top of what the speed asks for.
    float push = 0;                             // Extra lean when speeding up.
    float sway = 0;                             // Own habits: a number from -1 to 1.
};

inline float table(float v, std::initializer_list<vec2> keys) {
    const vec2* p = keys.begin(); if (v <= p->x) { return p->y; }
    for (++p; p != keys.end(); ++p) { if (v <= p->x) { const vec2 a = p[-1]; return a.y + (p->y - a.y) * (v - a.x) / (p->x - a.x); } }
    return keys.end()[-1].y;
}
inline float stepsPerMinute(float speed) { return table(speed, {{0.4F, 74}, {1.4F, 112}, {1.95F, 132}, {2.35F, 156}, {3, 166}, {4.5F, 179}, {6, 197}, {8, 236}, {10, 268}}); }

inline Figure stride(const Gait& g, const Skeleton23& s) {
    Figure f; const float v = std::max(g.speed, 0.05F), run = smooth(1.9F, 2.5F, v), fast = smooth(3.0F, 8.0F, v), bad = std::max(g.tired * 0.8F, g.locked), T = 120.0F / (stepsPerMinute(v) * g.cadence), duty = glm::mix(0.62F, table(v, {{2.3F, 0.38F}, {3.4F, 0.325F}, {4.5F, 0.29F}, {6, 0.255F}, {9, 0.215F}}), run), gone = v * T * duty;
    const float ankle = s.at[jLFoot].y, foot = s.at[jLBall].z - s.at[jLFoot].z, front = glm::mix(0.50F, table(v, {{2.3F, 0.37F}, {5, 0.34F}, {9, 0.32F}}), run), width = glm::mix(0.075F, 0.035F, run), hill = std::atan(g.grade);
    const float landing = gone * front - foot * 0.35F, rise = glm::mix(1.0F, 0.78F, bad);
    for (int e = 0; e < 2; ++e) {
        const float out = e == 0 ? 1.0F : -1.0F; float u = g.phase + (e == 0 ? 0.0F : 0.5F); u -= std::floor(u); auto& l = f.leg[e];
        // On the ground the ball of the foot stays put; the ankle rolls over it.
        const auto planted = [&](float w, float& pitch, float& toe) {
            const float strike = glm::mix(glm::mix(-0.34F, -0.16F, run), 0.10F, fast), off = glm::mix(glm::mix(0.62F, 0.88F, run), 1.02F, fast) * glm::mix(1.0F, 0.85F, bad);
            pitch = strike * (1 - smooth(0.0F, 0.26F, w)) + off * smooth(glm::mix(0.55F, 0.42F, run), 1.02F, w); toe = std::max(0.0F, pitch) * 0.85F; const float ball = landing + foot - gone * w;
            return pitch >= 0 ? vec2(ball - foot * std::cos(pitch) + ankle * std::sin(pitch) * 0.6F, ankle * std::cos(pitch) + foot * std::sin(pitch)) : vec2(ball - foot, ankle - 0.05F * std::sin(pitch));
        };
        vec2 p;
        if (u < duty) { p = planted(u / duty, l.pitch, l.toe); }
        else {
            const float w = (u - duty) / (1 - duty); float a0, a1, t0, t1; const vec2 p0 = planted(1, a0, t0), p1 = planted(0, a1, t1);
            // Where the ankle is, and how far the foot points down, on its way forward. The running ones come from the angles real hips and knees go through: the thigh leads, the shin folds up behind it and is let out again just before landing.
            const auto pick = [&](vec3 walk, vec3 jog, vec3 sprint) { const vec3 r = glm::mix(walk, glm::mix(jog, sprint, fast), run); return vec3(r.x, ankle + (r.y - ankle) * rise, r.z); };
            const float k[6] = {0, 0.25F, 0.48F, 0.70F, 0.88F, 1}; const vec3 q[6] = {vec3(p0, a0), pick({-0.26F, 0.20F, 0.75F}, {-0.52F, 0.365F, 1.38F}, {-0.49F, 0.640F, 1.90F}), pick({0.0F, 0.145F, 0.22F}, {-0.32F, 0.430F, 1.28F}, {-0.23F, 0.630F, 1.68F}), pick({0.25F, 0.12F, 0.06F}, {-0.03F, 0.265F, 0.58F}, {0.07F, 0.440F, 0.76F}), pick({0.36F, 0.14F, -0.20F}, {0.28F, 0.145F, -0.14F}, {0.36F, 0.270F, 0.02F}), vec3(p1, a1)};
            int i = 0; while (i < 4 && w > k[i + 1]) { ++i; }
            const float h = k[i + 1] - k[i], x = (w - k[i]) / h, swing = T * (1 - duty); const auto slope = [&](int j) { return j == 0 ? vec3(-v * swing * 0.55F, 0.5F, 1.2F) : j == 5 ? vec3(-v * swing * 0.7F, -0.25F, 0) : (q[j + 1] - q[j - 1]) / (k[j + 1] - k[j - 1]); };
            const float x2 = x * x, x3 = x2 * x; const vec3 now = q[i] * (2 * x3 - 3 * x2 + 1) + slope(i) * h * (x3 - 2 * x2 + x) + q[i + 1] * (3 * x2 - 2 * x3) + slope(i + 1) * h * (x3 - x2); p = {now.x, std::max(now.y, ankle * 0.96F)}; l.pitch = now.z; l.toe = t0 * (1 - smooth(0, 0.2F, w));
        }
        l.ankle = {out * width, p.y + p.x * std::sin(hill), p.x}; l.pitch -= hill * (u < duty ? 1.0F : 0.4F); l.yaw = out * 0.07F;
        // Arms work against the legs.
        auto& a = f.arm[e]; const float wave = std::cos(2 * pi * (g.phase + (e == 0 ? 0.5F : 0.0F)) - 0.25F), amount = glm::mix(0.32F * saturate(v), glm::mix(0.47F, 0.95F, fast), run) * glm::mix(1.0F, 0.72F, bad);
        a.swing = wave * amount - glm::mix(0.02F, 0.24F, run); a.elbow = glm::mix(0.32F + 0.16F * std::max(0.0F, wave), glm::mix(1.60F, 1.58F, fast) + wave * glm::mix(0.16F, 0.40F, fast), run) + 0.22F * bad; a.abduct = std::max(glm::mix(0.10F, 0.20F + 0.10F * std::max(0.0F, -wave), run), s.wide * (1 - 0.5F * run)) + 0.12F * bad; a.inward = glm::mix(0.12F, 0.28F + 0.18F * std::max(0.0F, wave), run) + 0.22F * bad; a.twist = glm::mix(0.55F, 0.15F, run); a.shrug = 0.16F * bad;
    }
    const float mid = g.phase - duty / 2, bounce = std::cos(4 * pi * mid), side = std::cos(2 * pi * mid), swing = std::cos(2 * pi * g.phase);
    f.hips.y = glm::mix(-0.018F + 0.016F * bounce, -0.040F - 0.014F * fast - glm::mix(0.031F, 0.024F, fast) * bounce, run) - 0.045F * bad; f.hips.x = side * glm::mix(0.022F, 0.010F + 0.02F * bad, run); f.hips.z = -0.01F - 0.02F * run;
    const float lean = glm::mix(0.03F, 0.092F + 0.06F * fast, run) + g.push * 0.16F + glm::clamp(g.grade, -0.25F, 0.3F) * 0.65F - 0.17F * g.locked - 0.03F * g.tired, bank = glm::clamp(g.turn * v / 9.8F, -0.35F, 0.35F) * 0.75F;
    f.pelvis = {lean * glm::mix(0.55F, 0.80F, run) + 0.04F, -swing * glm::mix(0.07F, 0.13F, run), side * glm::mix(0.045F, 0.06F, run) + bank}; f.chest = {lean + 0.012F * bounce, swing * glm::mix(0.06F, 0.17F + 0.05F * bad, run), -side * (0.025F + 0.07F * bad) + bank + 0.02F * g.sway};
    f.head = {0.02F + lean * 0.25F - 0.22F * g.locked - 0.07F * g.tired + 0.02F * bounce * run, 0.02F * swing, bank * 0.4F + side * 0.06F * bad + 0.05F * g.sway * bad};
    return f;
}

// ---- Everything else ----------------------------------------------------------------------------------------------
inline Figure standing(const Skeleton23& s, float t, float seed) {
    // The weight rests on one leg: that hip rides up, the shoulders tilt the other way, the free knee is soft and its foot a little ahead.
    Figure f; const float breath = std::sin(t * 1.5F + seed), shift = std::sin(t * 0.33F + seed * 2.1F), on = std::sin(seed * 5.7F + 0.8F) < 0 ? -1.0F : 1.0F, lean = on * (0.80F + 0.20F * shift); f.hips = {0.042F * lean, -0.020F, 0.006F * shift};
    for (int e = 0; e < 2; ++e) {
        const float o = e == 0 ? 1.0F : -1.0F, free = 0.5F - 0.5F * o * lean; f.leg[e].ankle = {o * (0.095F + 0.035F * free), s.at[jLFoot].y, 0.075F * free - 0.02F}; f.leg[e].yaw = o * (0.12F + 0.20F * free);
        f.arm[e].swing = 0.02F * breath - 0.02F + 0.13F * free; f.arm[e].abduct = std::max(0.105F + 0.035F * free, s.wide); f.arm[e].elbow = 0.20F + 0.20F * free; f.arm[e].inward = 0.16F; f.arm[e].twist = 0.10F; f.arm[e].shrug = -0.030F + 0.012F * breath + 0.040F * free;
    }
    f.pelvis = {0.0F, 0.07F * lean, 0.075F * lean}; f.chest = {0.004F + 0.012F * breath, 0.05F * std::sin(t * 0.21F + seed) - 0.05F * lean, -0.050F * lean};
    // Heads turn, stay, and turn again; they do not swing.
    const float beat = t / 4.3F + seed * 3, n = std::floor(beat), k = std::clamp((beat - n) * 5.5F, 0.0F, 1.0F), ease = k * k * (3 - 2 * k); const auto look = [&](float i) { const float a = std::sin(i * 12.9898F + seed * 4) * 43758.5F; return (a - std::floor(a) - 0.5F) * 0.46F; };
    const float to = look(n - 1) + (look(n) - look(n - 1)) * ease; f.head = {0.035F + 0.05F * std::abs(to), to, 0.035F * lean + 0.10F * to};
    // As high as the leg that carries allows: it stands all but straight.
    { const int e = lean > 0 ? 0 : 1; const size_t j = e == 0 ? jLThigh : jRThigh; const float whole = (glm::distance(s.at[j + 1], s.at[j]) + glm::distance(s.at[j + 2], s.at[j + 1])) * 0.9975F; const vec3 hip = s.at[jHips] + f.hips + euler(f.pelvis) * (s.at[j] - s.at[jHips]); const float aside = glm::length(vec2(hip.x - f.leg[e].ankle.x, hip.z - f.leg[e].ankle.z)); f.hips.y = std::clamp(f.hips.y + f.leg[e].ankle.y + std::sqrt(std::max(0.0F, whole * whole - aside * aside)) - hip.y, -0.045F, 0.03F); }
    return f;
}

}

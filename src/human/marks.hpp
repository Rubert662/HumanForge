#pragma once

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <smmintrin.h>

// Where things are on a person, said once on the plain body (1.78 m, standing) that every shape starts from.
// Skin, hair and beards all ask here, so they agree. Metres; x to the left, y up, z ahead.
namespace engine::human::marks {

inline float ease(float a, float b, float x) { const float t = std::clamp((x - a) / (b - a), 0.0F, 1.0F); return t * t * (3 - 2 * t); }
struct Key { float first, second; };
inline float along(float x, std::initializer_list<Key> keys) {
    const auto* k = keys.begin();
    if (x <= k->first) { return k->second; }
    for (++k; k != keys.end(); ++k) {
        if (x <= k->first) { const auto& p = k[-1]; const float t = (x - p.first) / (k->first - p.first); return p.second + (k->second - p.second) * t * t * (3 - 2 * t); }
    }
    return keys.end()[-1].second;
}

inline uint32_t mixed(uint32_t h) { h ^= h >> 15U; h *= 0x2c1b3c6dU; h ^= h >> 12U; h *= 0x297a2d39U; return h ^ (h >> 15U); }
inline uint32_t hash(int x, int y, int z, uint32_t seed) { return mixed(uint32_t(x) * 0x8da6b343U ^ uint32_t(y) * 0xd8163841U ^ uint32_t(z) * 0xcb1ab31fU ^ seed * 0x9e3779b9U); }
inline float unit(uint32_t h) { return float(h >> 8U) / 16777216.0F; }

// Smooth noise, about -1 to 1. Skin, eyes and cloth are painted with little else, so its eight corners are worked out four at a time.
inline float noise(glm::vec3 p, uint32_t seed = 0) {
    const __m128 at = _mm_setr_ps(p.x, p.y, p.z, 0), floor = _mm_floor_ps(at);
    alignas(16) float f[4], u[4];
    alignas(16) int32_t cell[4];
    const __m128 in = _mm_sub_ps(at, floor);
    _mm_store_ps(f, in);
    _mm_store_si128(reinterpret_cast<__m128i*>(cell), _mm_cvttps_epi32(floor));
    _mm_store_ps(u, _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(in, in), in), _mm_add_ps(_mm_mul_ps(in, _mm_sub_ps(_mm_mul_ps(in, _mm_set1_ps(6)), _mm_set1_ps(15))), _mm_set1_ps(10))));
    const uint32_t x0 = uint32_t(cell[0]) * 0x8da6b343U, x1 = uint32_t(cell[0] + 1) * 0x8da6b343U, y0 = uint32_t(cell[1]) * 0xd8163841U, y1 = uint32_t(cell[1] + 1) * 0xd8163841U, own = seed * 0x9e3779b9U;
    const __m128i plane = _mm_setr_epi32(int(x0 ^ y0 ^ own), int(x1 ^ y0 ^ own), int(x0 ^ y1 ^ own), int(x1 ^ y1 ^ own));
    const __m128 dx = _mm_setr_ps(f[0], f[0] - 1, f[0], f[0] - 1), dy = _mm_setr_ps(f[1], f[1], f[1] - 1, f[1] - 1);
    const auto corners = [&](int k) {
        __m128i h = _mm_xor_si128(plane, _mm_set1_epi32(int(uint32_t(cell[2] + k) * 0xcb1ab31fU)));
        h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 15)), _mm_set1_epi32(0x2c1b3c6d));
        h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 12)), _mm_set1_epi32(0x297a2d39));
        h = _mm_xor_si128(h, _mm_srli_epi32(h, 15));
        const __m128i turned = _mm_xor_si128(h, _mm_set1_epi32(-1));
        const auto part = [&](__m128 d, int bit, int times) {
            const __m128 sign = _mm_castsi128_ps(_mm_slli_epi32(_mm_srli_epi32(_mm_slli_epi32(turned, 31 - bit), 31), 31));
            const __m128 size = _mm_add_ps(_mm_set1_ps(0.5F), _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(_mm_mullo_epi32(h, _mm_set1_epi32(times)), 8)), _mm_set1_ps(1.0F / 16777216.0F)));
            return _mm_mul_ps(_mm_xor_ps(d, sign), size);
        };
        return _mm_add_ps(_mm_add_ps(part(dx, 0, 3), part(dy, 1, 7)), part(_mm_set1_ps(f[2] - float(k)), 2, 13));
    };
    const __m128 near = corners(0), far = corners(1), q = _mm_add_ps(near, _mm_mul_ps(_mm_sub_ps(far, near), _mm_set1_ps(u[2])));
    alignas(16) float c[4];
    _mm_store_ps(c, q);
    const float a = c[0] + (c[1] - c[0]) * u[0], b = c[2] + (c[3] - c[2]) * u[0];
    return a + (b - a) * u[1];
}
inline float cloud(glm::vec3 p, int octaves, uint32_t seed = 0) {
    float sum = 0, w = 1, all = 0;
    for (int i = 0; i < octaves; ++i) { sum += noise(p, seed + uint32_t(i)) * w; all += w; w *= 0.5F; p = p * 2.03F + 3.7F; }
    return sum / all;
}
// The nearest of scattered points, one a cell: how far (in cells), and a number of its own.
struct Spot { float near = 9, next = 9; uint32_t id = 0; glm::vec3 to{0}; };   // to: the way there.
inline Spot spots(glm::vec3 p, uint32_t seed = 0) {
    const glm::vec3 f = glm::floor(p), in = p - f;
    const int cx = int(f.x), cy = int(f.y), cz = int(f.z);
    const uint32_t own = seed * 0x9e3779b9U;
    const __m128i across = _mm_setr_epi32(int(uint32_t(cx - 1) * 0x8da6b343U), int(uint32_t(cx) * 0x8da6b343U), int(uint32_t(cx + 1) * 0x8da6b343U), 0);
    const __m128 side = _mm_setr_ps(-1 - in.x, -in.x, 1 - in.x, 1e6F), one = _mm_set1_ps(1.0F / 16777216.0F);
    const auto share = [&](__m128i h) { return _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(h, 8)), one); };
    Spot s;
    // The middle rows first: a row that cannot hold anything nearer than the second nearest is left out.
    for (const int k : {0, -1, 1}) {
        const float gz = k == 0 ? 0 : k < 0 ? in.z : 1 - in.z;
        if (gz * gz >= s.next) { continue; }
        for (const int j : {0, -1, 1}) {
            const float gy = j == 0 ? 0 : j < 0 ? in.y : 1 - in.y;
            if (gz * gz + gy * gy >= s.next) { continue; }
            __m128i h = _mm_xor_si128(across, _mm_set1_epi32(int((uint32_t(cy + j) * 0xd8163841U) ^ (uint32_t(cz + k) * 0xcb1ab31fU) ^ own)));
            h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 15)), _mm_set1_epi32(0x2c1b3c6d));
            h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 12)), _mm_set1_epi32(0x297a2d39));
            h = _mm_xor_si128(h, _mm_srli_epi32(h, 15));
            const __m128 x = _mm_add_ps(side, share(h));
            const __m128 y = _mm_add_ps(_mm_set1_ps(float(j) - in.y), share(_mm_add_epi32(_mm_mullo_epi32(h, _mm_set1_epi32(5)), _mm_set1_epi32(1))));
            const __m128 z = _mm_add_ps(_mm_set1_ps(float(k) - in.z), share(_mm_add_epi32(_mm_mullo_epi32(h, _mm_set1_epi32(11)), _mm_set1_epi32(2))));
            alignas(16) float r[4], ax[4], ay[4], az[4];
            alignas(16) uint32_t id[4];
            _mm_store_ps(r, _mm_add_ps(_mm_add_ps(_mm_mul_ps(x, x), _mm_mul_ps(y, y)), _mm_mul_ps(z, z)));
            for (int i = 0; i < 3; ++i) {
                if (r[i] < s.near) { _mm_store_ps(ax, x); _mm_store_ps(ay, y); _mm_store_ps(az, z); _mm_store_si128(reinterpret_cast<__m128i*>(id), h); s.next = s.near; s.near = r[i]; s.id = id[i]; s.to = {ax[i], ay[i], az[i]}; }
                else if (r[i] < s.next) { s.next = r[i]; }
            }
        }
    }
    s.near = std::sqrt(s.near); s.next = std::sqrt(s.next);
    return s;
}

// Linear light to sRGB, by table: pow() for every channel of every texel is most of what a plain cloth costs.
inline float srgb(float v) {
    static const auto table = [] { std::array<float, 4098> t{}; for (size_t i = 0; i < t.size(); ++i) { const float s = float(i) / 4096.0F, x = s * s; t[i] = x <= 0.0031308F ? 12.92F * x : 1.055F * std::pow(x, 1 / 2.4F) - 0.055F; } return t; }();
    const float s = std::sqrt(std::clamp(v, 0.0F, 1.0F)) * 4096.0F;
    const size_t i = size_t(s);
    return table[i] + (table[i + 1] - table[i]) * (s - float(i));
}

// Round the head: 0 straight ahead, 90 at the ear, 180 behind. Degrees.
inline float round(glm::vec3 p) { return glm::degrees(std::atan2(std::abs(p.x), p.z - 0.050F)); }

inline float hairline(float a, float recede = 0, float high = 0) {
    // Set lower it is rounder as well: the corners over the temples fill in.
    return 0.013F * high * ease(66, 40, a) + 0.012F * std::min(high, 0.0F) * ease(12, 28, a) * ease(62, 46, a) + along(a, {{0, 1.7375F + 0.016F * recede}, {14, 1.7385F + 0.018F * recede}, {25, 1.7425F + 0.034F * recede}, {33, 1.7400F + 0.034F * recede}, {41, 1.7230F + 0.026F * recede}, {48, 1.7120F + 0.012F * recede}, {58, 1.7050F}, {65, 1.6930F}, {71, 1.668F}, {77, 1.652F},
        {84, 1.652F}, {88, 1.676F}, {100, 1.675F}, {108, 1.652F}, {118, 1.627F}, {140, 1.602F}, {180, 1.594F}});
}
// 1 on the ear, which joins the cheek at 58 mm ahead and the skull at 32.
inline float ear(glm::vec3 p) { return ease(0.0605F, 0.0560F, p.z) * ease(0.028F, 0.033F, p.z) * ease(1.6130F, 1.6190F, p.y) * ease(1.6800F, 1.6740F, p.y) * ease(0.062F, 0.066F, std::abs(p.x)); }
// 1 where hair grows on the head, fading over `soft` metres.
inline float scalp(glm::vec3 p, float recede = 0, float soft = 0.006F, float high = 0) {
    if (p.y < 1.56F) { return 0; }
    const float wobble = 0.0042F * noise(p * 95.0F, 71) + 0.0026F * noise(p * 420.0F, 72);
    const float a = round(p), temple = ease(30, 42, a) * ease(82, 70, a);   // Thinner and ragged at the temples.
    return ease(-soft * (0.35F + 0.25F * temple), soft * (1 + 0.75F * temple), p.y - hairline(a, recede, high) + wobble * (1 + 0.9F * temple)) * (1 - ear(p));
}

// What the clippers left at the sides and the back: little at the edge, all of it further up. 1 is all.
inline float faded(glm::vec3 p, float fade, float recede = 0) {
    const float a = round(p), up = p.y - hairline(a, recede) + 0.004F * noise(p * 130.0F, 73), side = ease(46, 64, a);
    return 1 - side * fade * 0.86F * (1 - ease(0.0F, 0.018F + 0.054F * fade, up));
}

// The lips' red, 1 inside, fading at the border.
inline float lips(glm::vec3 p, float soft = 0.0012F) {
    const float x = std::abs(p.x);
    if (p.z < 0.115F || x > 0.030F || p.y < 1.575F || p.y > 1.615F) { return 0; }
    const float top = along(x, {{0, 1.6040F}, {0.0060F, 1.6056F}, {0.0140F, 1.6030F}, {0.0215F, 1.5992F}, {0.0258F, 1.5962F}}), low = along(x, {{0, 1.5868F}, {0.0070F, 1.5870F}, {0.0150F, 1.5893F}, {0.0215F, 1.5927F}, {0.0258F, 1.5958F}});
    return ease(-1.7F * soft, 1.3F * soft, top - p.y) * ease(-1.7F * soft, 1.3F * soft, p.y - low) * ease(-0.001F, 0.001F, 0.0262F - x);
}

// How thickly a full beard grows here, 0 to 1.
inline float beard(glm::vec3 p) {
    if (p.y > 1.70F || p.y < 1.50F || p.z < 0.020F) { return 0; }
    const float a = round(p), x = std::abs(p.x), wobble = 0.0058F * noise(p * 85.0F, 81) + 0.0034F * noise(p * 260.0F, 82);
    const float cheek = along(a, {{0, 1.6205F}, {9, 1.6185F}, {14, 1.6120F}, {20, 1.6040F}, {30, 1.6015F}, {42, 1.6085F}, {56, 1.6240F}, {67, 1.6480F}, {73, 1.6640F}, {90, 1.6700F}});
    const float neck = p.z > 0.085F ? along(p.z, {{0.085F, 1.5400F}, {0.110F, 1.5420F}, {0.150F, 1.545F}}) : along(p.z, {{0.020F, 1.6000F}, {0.030F, 1.5920F}, {0.045F, 1.5800F}, {0.065F, 1.5620F}, {0.085F, 1.5400F}});
    float m = std::max(ease(-0.009F, 0.019F, cheek - p.y + wobble), 0.16F * ease(-0.022F, 0.0F, cheek - p.y + 1.5F * wobble) * ease(18, 34, a)) * ease(-0.006F, 0.014F, p.y - neck + wobble);
    if (p.y > 1.585F && a < 24) { m *= 1 - 0.75F * std::exp(-std::pow(x / 0.0030F, 2.0F)) * ease(1.604F, 1.610F, p.y); }          // The dip under the nose.
    if (p.y < 1.590F && p.y > 1.560F && a < 20) { m *= 1 - 0.65F * ease(0.0075F, 0.0105F, x) * (1 - ease(0.0135F, 0.0175F, x)) * ease(1.572F, 1.578F, p.y); }  // Bare beside the soul patch.
    m *= 1 - 0.30F * ease(30, 45, a) * (1 - ease(62, 70, a)) * ease(1.585F, 1.61F, p.y);
    return m * (1 - ear(p)) * ease(0.021F, 0.036F, p.z) * (1 - lips(p, 0.0016F)) * ease(0.0F, 0.004F, 0.0815F - x);
}

// Brows: how thickly they grow, and in `way` where their hairs point (left side; mirror x for the right).
inline float brow(glm::vec3 p, glm::vec3 shape = glm::vec3(0), glm::vec3* way = nullptr) {   // shape: arch, thickness, height; each -1..1.
    const float x = std::abs(p.x);
    if (p.z < 0.093F || p.y < 1.662F || p.y > 1.714F || x < 0.007F || x > 0.060F) { return 0; }
    const float t = (x - 0.0095F) / 0.0445F, arched = along(x, {{0.0095F, 1.6812F}, {0.022F, 1.6853F}, {0.036F, 1.6880F}, {0.046F, 1.6862F}, {0.055F, 1.6805F}}), level = along(x, {{0.0095F, 1.6822F}, {0.024F, 1.6836F}, {0.040F, 1.6848F}, {0.055F, 1.6838F}});
    const float middle = glm::mix(arched, level, -shape.x) + 0.0070F * shape.z, half = (1 + 0.45F * shape.y) * glm::mix(along(x, {{0.0095F, 0.0040F}, {0.020F, 0.0052F}, {0.036F, 0.0040F}, {0.055F, 0.0013F}}), along(x, {{0.0095F, 0.0037F}, {0.020F, 0.0042F}, {0.040F, 0.0037F}, {0.055F, 0.0015F}}), std::max(-shape.x, 0.0F));
    const float off = (p.y - middle) / (half * 1.22F);
    if (way) {
        const float lift = along(t, {{0, 1.25F}, {0.15F, 0.80F}, {0.4F, 0.30F}, {0.7F, -0.10F}, {1, -0.45F}}) * (1 + 0.55F * std::min(shape.x, 0.0F)) - 0.42F * std::clamp(off, -1.0F, 1.0F);
        *way = {std::cos(lift) * (p.x < 0 ? -1.0F : 1.0F), std::sin(lift), 0};
    }
    return ease(1.65F, 0.10F, std::abs(off)) * ease(-0.05F, 0.10F, t) * ease(1.04F, 0.86F, t) * (0.65F + 0.35F * ease(0.0F, 0.2F, t));
}

} // namespace engine::human::marks

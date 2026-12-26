#include "render/frame/fabric_detail.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace engine::render {
namespace {

using Weave = assets::Material::Weave;
constexpr int size = static_cast<int>(fabricDetailSize);

uint32_t hash(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t h = x * 0x8da6b343U ^ y * 0xd8163841U ^ seed * 0xcb1ab31fU;
    h ^= h >> 15U;
    h *= 0x2c1b3c6dU;
    h ^= h >> 12U;
    h *= 0x297a2d39U;
    return h ^ (h >> 15U);
}

float unit(int x, int y, uint32_t seed) {
    return static_cast<float>(hash(static_cast<uint32_t>(x), static_cast<uint32_t>(y), seed) & 0xffffffU)
        / static_cast<float>(0xffffff);
}

int wrap(int value, int period) { return ((value % period) + period) % period; }

// Periodic value noise with `period` cells across the tile.
float valueNoise(float x, float y, int period, uint32_t seed) {
    const float u = x * static_cast<float>(period) / size;
    const float v = y * static_cast<float>(period) / size;
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    float fx = u - static_cast<float>(x0);
    float fy = v - static_cast<float>(y0);
    fx = fx * fx * (3.0F - 2.0F * fx);
    fy = fy * fy * (3.0F - 2.0F * fy);
    const auto at = [&](int i, int j) { return unit(wrap(i, period), wrap(j, period), seed); };
    const float top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
    const float bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
    return top + (bottom - top) * fy;
}

// Height of a round yarn of radius r at distance d from its centre line, flattened by tension.
float yarn(float d, float r) { return d >= r ? 0.0F : 0.6F * r * std::sqrt(1.0F - (d * d) / (r * r)); }

// Distance from p to segment ab and the position t (0-1) along it.
float segment(float px, float py, float ax, float ay, float bx, float by, float& t) {
    const float dx = bx - ax;
    const float dy = by - ay;
    t = std::clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0F, 1.0F);
    const float ex = px - (ax + dx * t);
    const float ey = py - (ay + dy * t);
    return std::sqrt(ex * ex + ey * ey);
}

struct Knit { int wales, courses; float radius; };

// Weft knitting: each stitch shows two yarn legs leaning into a V. The legs reach into the courses above and
// below, where they pass under the neighbouring loops, so they sink toward their ends.
float knit(float x, float y, const Knit& k, Weave weave) {
    const float cw = static_cast<float>(size) / static_cast<float>(k.wales);
    const float ch = static_cast<float>(size) / static_cast<float>(k.courses);
    const int i = static_cast<int>(std::floor(x / cw));
    const int j = static_cast<int>(std::floor(y / ch));
    float h = 0.0F;
    for (int dj = -1; dj <= 1; ++dj) {
        const int row = j + dj;
        const int wale = wrap(i, k.wales);
        const int course = wrap(row, k.courses);
        const float jitter = (unit(wale, course, 3U) - 0.5F) * 0.06F * cw;
        const float r = k.radius * cw * (0.9F + 0.2F * unit(wale, course, 4U));
        const float left = static_cast<float>(i) * cw;
        const float top = static_cast<float>(row) * ch;
        for (const float side : {-1.0F, 1.0F}) {
            const float ax = left + cw * (0.5F + side * 0.36F) + jitter;
            const float bx = left + cw * (0.5F + side * 0.07F) + jitter;
            float t = 0.0F;
            const float d = segment(x, y, ax, top - 0.2F * ch, bx, top + 1.15F * ch, t);
            h = std::max(h, yarn(d, r) * (0.55F + 0.45F * std::sin(std::numbers::pi_v<float> * t)));
        }
    }
    if (weave == Weave::rib && wrap(i, k.wales) % 2 == 1) {
        h = h * 0.35F - 0.25F * k.radius * cw;  // 1x1 rib: purl wales sink between the knit ones
    }
    return h;
}

float woven(float x, float y, int ends, int picks, Weave weave) {
    const float cw = static_cast<float>(size) / static_cast<float>(ends);
    const float ch = static_cast<float>(size) / static_cast<float>(picks);
    const int i = static_cast<int>(std::floor(x / cw));
    const int j = static_cast<int>(std::floor(y / ch));
    const float fx = x / cw - static_cast<float>(i);
    const float fy = y / ch - static_cast<float>(j);
    const int end = wrap(i, ends);
    const int pick = wrap(j, picks);
    // 3/1 twill: each warp end floats over three picks, offset by one per end (a steep diagonal); plain: 1/1.
    const bool warpTop = weave == Weave::twill ? wrap(end - pick, 4) < 3 : (end + pick) % 2 == 0;
    // Ring-spun warp thickens and thins along its length (slub); weft is more even.
    const float slub = 0.82F + 0.36F * valueNoise(static_cast<float>(end) * 7.0F, y, 8, 40U + static_cast<uint32_t>(end));
    const float pi = std::numbers::pi_v<float>;
    if (warpTop) {
        // A twill float runs unbroken over its three picks and dips only where it dives under the next one.
        const float along = weave == Weave::twill ? (2.0F - static_cast<float>(wrap(end - pick, 4)) + fy) / 3.0F : fy;
        const float r = 0.5F * cw * slub;
        return yarn(std::abs(fx - 0.5F) * cw, r) * (0.75F + 0.25F * std::sin(pi * along));
    }
    const float r = 0.5F * ch * (0.92F + 0.16F * unit(pick, 0, 41U));
    return yarn(std::abs(fy - 0.5F) * ch, r) * (0.8F + 0.2F * std::sin(pi * fx)) * 0.9F;
}

float leather(float x, float y) {
    // Grain: soft pebbles between fine creases.
    float h = 0.9F * valueNoise(x, y, 24, 50U) + 0.45F * valueNoise(x, y, 48, 51U) + 0.2F * valueNoise(x, y, 96, 52U);
    const float crease = std::abs(valueNoise(x, y, 12, 53U) - 0.5F);
    h -= 1.2F * std::exp(-crease * crease / 0.0015F);
    return h * 2.0F;
}

}  // namespace

int fabricDetailRepeats(Weave weave) {
    switch (weave) {
    case Weave::interlock: return 16;
    case Weave::twill:
    case Weave::plain: return 16;
    case Weave::leather: return 1;
    default: return 8;
    }
}

std::vector<std::byte> makeFabricDetail(Weave weave) {
    std::vector<float> height(static_cast<size_t>(size) * size, 0.0F);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float fx = static_cast<float>(x) + 0.5F;
            const float fy = static_cast<float>(y) + 0.5F;
            float h = 0.0F;
            switch (weave) {
            case Weave::jersey: h = knit(fx, fy, {8, 11, 0.24F}, weave); break;
            case Weave::rib: h = knit(fx, fy, {8, 10, 0.26F}, weave); break;
            case Weave::interlock: h = 0.8F * knit(fx, fy, {16, 22, 0.3F}, weave); break;
            case Weave::fleece:
                // Loopback fleece: the face is jersey, softened and fuzzed by brushed fibres, with a few pills.
                h = 0.7F * knit(fx, fy, {8, 11, 0.26F}, weave) + 2.2F * (valueNoise(fx, fy, 64, 60U) - 0.5F)
                    + 1.2F * (valueNoise(fx, fy, 128, 61U) - 0.5F)
                    + 3.0F * std::max(0.0F, valueNoise(fx, fy, 16, 62U) - 0.8F);
                break;
            case Weave::twill: h = woven(fx, fy, 16, 12, weave); break;
            case Weave::plain: h = woven(fx, fy, 16, 16, weave); break;
            case Weave::leather: h = leather(fx, fy); break;
            case Weave::none: break;
            }
            height[static_cast<size_t>(y) * size + x] = h;
        }
    }
    float low = height[0];
    float high = height[0];
    for (const float h : height) {
        low = std::min(low, h);
        high = std::max(high, h);
    }
    const float range = std::max(high - low, 1e-4F);
    std::vector<std::byte> pixels(static_cast<size_t>(size) * size * 4);
    const auto sample = [&](int x, int y) { return height[static_cast<size_t>(wrap(y, size)) * size + wrap(x, size)]; };
    const auto encode = [](float value) {
        return std::byte{static_cast<uint8_t>(std::clamp(std::lround(value * 255.0F), 0L, 255L))};
    };
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            // Heights are in texels, so the gradient is the true slope of the yarn surface.
            const float gx = 0.5F * (sample(x + 1, y) - sample(x - 1, y));
            const float gy = 0.5F * (sample(x, y + 1) - sample(x, y - 1));
            const float length = std::sqrt(gx * gx + gy * gy + 1.0F);
            const float level = (sample(x, y) - low) / range;
            const size_t texel = 4 * (static_cast<size_t>(y) * size + x);
            pixels[texel] = encode(0.5F - 0.5F * gx / length);
            pixels[texel + 1] = encode(0.5F - 0.5F * gy / length);
            pixels[texel + 2] = encode(std::clamp(0.25F + 1.1F * level, 0.0F, 1.0F));
            pixels[texel + 3] = encode(level);
        }
    }
    return pixels;
}

}  // namespace engine::render

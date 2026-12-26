#include "render/frame/skin_detail.hpp"

#include <algorithm>
#include <cmath>

namespace engine::render {
namespace {

constexpr int size = static_cast<int>(skinDetailSize);

uint32_t hash(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t h = x * 0x8da6b343U ^ y * 0xd8163841U ^ seed * 0xcb1ab31fU;
    h ^= h >> 15U;
    h *= 0x2c1b3c6dU;
    h ^= h >> 12U;
    h *= 0x297a2d39U;
    return h ^ (h >> 15U);
}

float unit(uint32_t x, uint32_t y, uint32_t seed) {
    return static_cast<float>(hash(x, y, seed) & 0xffffffU) / static_cast<float>(0xffffff);
}

int wrap(int value, int period) {
    return ((value % period) + period) % period;
}

// Periodic value noise: lattice of `period` cells across the tile, smoothly interpolated.
float valueNoise(float x, float y, int period, uint32_t seed) {
    const float u = x * static_cast<float>(period) / size;
    const float v = y * static_cast<float>(period) / size;
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    float fx = u - static_cast<float>(x0);
    float fy = v - static_cast<float>(y0);
    fx = fx * fx * (3.0F - 2.0F * fx);
    fy = fy * fy * (3.0F - 2.0F * fy);
    const auto at = [&](int cx, int cy) {
        return unit(static_cast<uint32_t>(wrap(cx, period)), static_cast<uint32_t>(wrap(cy, period)), seed);
    };
    const float top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
    const float bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
    return top + (bottom - top) * fy;
}

// Distances to the nearest and second-nearest jittered feature point, on the torus.
void voronoi(float x, float y, int cells, uint32_t seed, float& first, float& second) {
    const float cell = static_cast<float>(size) / static_cast<float>(cells);
    const int cx = static_cast<int>(std::floor(x / cell));
    const int cy = static_cast<int>(std::floor(y / cell));
    first = second = 1e9F;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const auto px = static_cast<uint32_t>(wrap(cx + dx, cells));
            const auto py = static_cast<uint32_t>(wrap(cy + dy, cells));
            const float fx = (static_cast<float>(cx + dx) + 0.15F + 0.7F * unit(px, py, seed)) * cell;
            const float fy = (static_cast<float>(cy + dy) + 0.15F + 0.7F * unit(px, py, seed + 1U)) * cell;
            const float d = std::hypot(fx - x, fy - y);
            if (d < first) {
                second = first;
                first = d;
            } else if (d < second) {
                second = d;
            }
        }
    }
}

} // namespace

std::vector<std::byte> makeSkinDetail() {
    // Scale: one tile is 20 mm, so a texel is 0.04 mm. Pores sit about 0.45 mm apart with openings of
    // 0.06-0.12 mm; the polygonal relief between skin furrows is about 1.5 mm across.
    constexpr int poreCells = 44;
    constexpr int reliefCells = 13;
    const float poreCell = static_cast<float>(size) / poreCells;
    std::vector<float> height(static_cast<size_t>(size) * size);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float fx = static_cast<float>(x) + 0.5F;
            const float fy = static_cast<float>(y) + 0.5F;
            float h = 0.0F;
            // Pores: one per jittered cell (most cells), each a soft round pit of its own size and depth.
            const int cx = static_cast<int>(fx / poreCell);
            const int cy = static_cast<int>(fy / poreCell);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto px = static_cast<uint32_t>(wrap(cx + dx, poreCells));
                    const auto py = static_cast<uint32_t>(wrap(cy + dy, poreCells));
                    if (unit(px, py, 7U) < 0.18F) {
                        continue;
                    }
                    const float centreX = (static_cast<float>(cx + dx) + 0.1F + 0.8F * unit(px, py, 3U)) * poreCell;
                    const float centreY = (static_cast<float>(cy + dy) + 0.1F + 0.8F * unit(px, py, 4U)) * poreCell;
                    const float radius = 1.3F + 1.7F * unit(px, py, 5U);
                    const float depth = 0.45F + 0.55F * unit(px, py, 6U);
                    const float d2 = (centreX - fx) * (centreX - fx) + (centreY - fy) * (centreY - fy);
                    h -= depth * std::exp(-d2 / (radius * radius));
                }
            }
            // Furrows: shallow grooves along the edges of a warped Voronoi pattern, so the relief reads as
            // the irregular diamond mesh of real skin rather than regular cracked tiles.
            const float warpX = (valueNoise(fx, fy, 16, 11U) - 0.5F) * 14.0F;
            const float warpY = (valueNoise(fx, fy, 16, 12U) - 0.5F) * 14.0F;
            float first = 0.0F;
            float second = 0.0F;
            voronoi(std::fmod(fx + warpX + size, static_cast<float>(size)),
                std::fmod(fy + warpY + size, static_cast<float>(size)), reliefCells, 21U, first, second);
            const float edge = second - first;
            h -= 0.32F * std::exp(-(edge * edge) / 5.0F);
            // Meso unevenness and fine grain.
            h += 0.18F * (valueNoise(fx, fy, 8, 31U) - 0.5F);
            h += 0.08F * (valueNoise(fx, fy, 64, 32U) - 0.5F);
            height[static_cast<size_t>(y) * size + x] = h;
        }
    }
    std::vector<std::byte> pixels(static_cast<size_t>(size) * size * 4);
    const auto sample = [&](int x, int y) { return height[static_cast<size_t>(wrap(y, size)) * size + wrap(x, size)]; };
    constexpr float slope = 1.4F;  // Pore walls tilt about 30 degrees at full strength and average density.
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float gx = 0.5F * (sample(x + 1, y) - sample(x - 1, y)) * slope;
            const float gy = 0.5F * (sample(x, y + 1) - sample(x, y - 1)) * slope;
            const float length = std::sqrt(gx * gx + gy * gy + 1.0F);
            const float h = sample(x, y);
            const auto encode = [](float value) {
                return std::byte{static_cast<uint8_t>(std::clamp(std::lround(value * 255.0F), 0L, 255L))};
            };
            const size_t texel = 4 * (static_cast<size_t>(y) * size + x);
            pixels[texel] = encode(0.5F - 0.5F * gx / length);
            pixels[texel + 1] = encode(0.5F - 0.5F * gy / length);
            pixels[texel + 2] = encode(std::clamp(1.0F + 0.7F * std::min(h + 0.1F, 0.0F), 0.0F, 1.0F));
            pixels[texel + 3] = encode(std::clamp(0.75F + 0.5F * h, 0.0F, 1.0F));
        }
    }
    return pixels;
}

} // namespace engine::render

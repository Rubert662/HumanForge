#include "render/frame/cloud_noise.hpp"

#include <algorithm>
#include <cmath>

namespace engine::render {
namespace {

size_t indexOf(uint32_t x, uint32_t y, uint32_t z, uint32_t width) {
    return (static_cast<size_t>(z) * width + y) * width + x;
}

class Noise {
public:
    Noise(uint32_t cells, uint32_t seed) : cells_(cells), grid_(static_cast<size_t>(cells) * cells * cells) {
        for (auto& value : grid_) {
            seed = seed * 747796405U + 2891336453U;
            uint32_t mixed = ((seed >> ((seed >> 28U) + 4U)) ^ seed) * 277803737U;
            mixed = (mixed >> 22U) ^ mixed;
            value = static_cast<float>(mixed >> 8U) / 16777215.0F;
        }
    }

    float sample(float x, float y, float z) const {
        const float scale = static_cast<float>(cells_);
        x *= scale;
        y *= scale;
        z *= scale;
        const auto left = static_cast<uint32_t>(x);
        const auto lower = static_cast<uint32_t>(y);
        const auto front = static_cast<uint32_t>(z);
        const float tx = smooth(x - static_cast<float>(left));
        const float ty = smooth(y - static_cast<float>(lower));
        const float tz = smooth(z - static_cast<float>(front));
        const auto slice = [&](uint32_t depth) {
            return std::lerp(std::lerp(at(left, lower, depth), at(left + 1, lower, depth), tx),
                std::lerp(at(left, lower + 1, depth), at(left + 1, lower + 1, depth), tx), ty);
        };
        return std::lerp(slice(front), slice(front + 1), tz);
    }

private:
    static float smooth(float v) {
        return v * v * (3.0F - 2.0F * v);
    }

    float at(uint32_t x, uint32_t y, uint32_t z) const {
        return grid_[indexOf(x % cells_, y % cells_, z % cells_, cells_)];
    }

    uint32_t cells_;
    std::vector<float> grid_;
};

// Tiling cellular noise: one feature point per cell, value 1 at a point
// falling to 0 a cell away. Inverted Worley noise gives the packed rounded
// billows of convective cloud.
class Cells {
public:
    Cells(uint32_t cells, uint32_t seed) : cells_(cells), points_(static_cast<size_t>(cells) * cells * cells * 3) {
        for (auto& value : points_) {
            seed = seed * 747796405U + 2891336453U;
            uint32_t mixed = ((seed >> ((seed >> 28U) + 4U)) ^ seed) * 277803737U;
            mixed = (mixed >> 22U) ^ mixed;
            value = static_cast<float>(mixed >> 8U) / 16777215.0F;
        }
    }
    float sample(float x, float y, float z) const {
        const float scale = static_cast<float>(cells_);
        x *= scale;
        y *= scale;
        z *= scale;
        const int cx = static_cast<int>(std::floor(x)), cy = static_cast<int>(std::floor(y)), cz = static_cast<int>(std::floor(z));
        float nearest = 9.0F;
        for (int k = -1; k <= 1; ++k)
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    const auto wrap = [&](int v) { return static_cast<uint32_t>((v % static_cast<int>(cells_) + static_cast<int>(cells_)) % static_cast<int>(cells_)); };
                    const size_t cell = 3 * indexOf(wrap(cx + i), wrap(cy + j), wrap(cz + k), cells_);
                    const float dx = static_cast<float>(cx + i) + points_[cell] - x;
                    const float dy = static_cast<float>(cy + j) + points_[cell + 1] - y;
                    const float dz = static_cast<float>(cz + k) + points_[cell + 2] - z;
                    nearest = std::min(nearest, dx * dx + dy * dy + dz * dz);
                }
        return std::clamp(1.0F - std::sqrt(nearest), 0.0F, 1.0F);
    }

private:
    uint32_t cells_;
    std::vector<float> points_;
};

std::byte quantize(float value) {
    return static_cast<std::byte>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
}

} // namespace

std::vector<std::byte> makeCloudNoise() {
    const Noise base(8, 583U);
    const Noise medium(16, 4109U);
    const Noise detail(32, 137U);
    const Cells billow(5, 911U), billowFine(10, 3307U), billowFiner(20, 72031U);
    constexpr uint32_t size = cloudVolumeSize;
    std::vector<std::byte> pixels(static_cast<size_t>(size) * size * size * 4);
    for (uint32_t z = 0; z < size; ++z) {
        for (uint32_t y = 0; y < size; ++y) {
            for (uint32_t x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5F) / size;
                const float v = (static_cast<float>(y) + 0.5F) / size;
                const float w = (static_cast<float>(z) + 0.5F) / size;
                const float coarse = base.sample(u, v, w) * 0.68F + medium.sample(u, v, w) * 0.23F;
                const float fine = detail.sample(u, v, w);
                const auto pixel = 4 * indexOf(x, y, z, size);
                pixels[pixel] = quantize(coarse + fine * 0.09F);
                pixels[pixel + 1] = quantize(coarse + 0.045F);
                pixels[pixel + 2] = quantize(fine);
                pixels[pixel + 3] = quantize(billow.sample(u, v, w) * 0.625F + billowFine.sample(u, v, w) * 0.25F +
                                             billowFiner.sample(u, v, w) * 0.125F);
            }
        }
    }
    return pixels;
}

} // namespace engine::render

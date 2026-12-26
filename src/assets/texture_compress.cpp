// Block compression. BC7 blocks all use mode 6: one line through RGBA space with 16 steps and endpoints of 7
// bits plus a shared low bit, the mode that suits smooth and alpha-blended content best. The line is the
// texels' principal axis, then refitted to the chosen steps by least squares.

#include "assets/texture_compress.hpp"

#include "core/jobs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>

namespace engine::assets {
namespace {

void forEach(size_t count, bool spread, const std::function<void(size_t)>& body) {
    if (spread) {
        core::JobSystem::shared().parallelFor(count, body);
    } else {
        for (size_t i = 0; i < count; ++i) { body(i); }
    }
}

constexpr std::array<int, 16> weights{0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

using Texel = std::array<float, 4>;

struct Candidate {
    std::array<std::array<int, 4>, 2> ends{};  // Seven bits each.
    std::array<int, 2> low{};                  // The shared low bits.
    std::array<uint8_t, 16> steps{};
    uint32_t error = std::numeric_limits<uint32_t>::max();
};

// Rounds an endpoint to what mode 6 can hold, with the low bit that fits better.
void quantize(const Texel& wanted, bool opaque, std::array<int, 4>& stored, int& low) {
    float best = std::numeric_limits<float>::max();
    for (int bit = opaque ? 1 : 0; bit < 2; ++bit) {
        std::array<int, 4> trial{};
        float error = 0.0F;
        for (size_t c = 0; c < 4; ++c) {
            trial[c] = std::clamp(static_cast<int>(std::floor((wanted[c] - static_cast<float>(bit)) * 0.5F + 0.5F)), 0, 127);
            const float off = static_cast<float>(trial[c] * 2 + bit) - wanted[c];
            error += off * off;
        }
        if (error < best) {
            best = error;
            stored = trial;
            low = bit;
        }
    }
}

// Picks the nearest step for every texel and keeps the result if it beats `best`.
void evaluate(const uint8_t* texels, const std::array<Texel, 2>& line, bool opaque, Candidate& best) {
    Candidate trial;
    for (size_t end = 0; end < 2; ++end) { quantize(line[end], opaque, trial.ends[end], trial.low[end]); }
    std::array<std::array<int, 16>, 4> palette{};
    std::array<int, 4> from{};
    std::array<int, 4> span{};
    int length = 0;
    for (size_t c = 0; c < 4; ++c) {
        from[c] = trial.ends[0][c] * 2 + trial.low[0];
        const int to = trial.ends[1][c] * 2 + trial.low[1];
        span[c] = to - from[c];
        length += span[c] * span[c];
        for (size_t s = 0; s < 16; ++s) { palette[c][s] = ((64 - weights[s]) * from[c] + weights[s] * to + 32) >> 6; }
    }
    const float scale = length > 0 ? 15.0F / static_cast<float>(length) : 0.0F;
    uint32_t total = 0;
    for (size_t t = 0; t < 16; ++t) {
        const uint8_t* texel = texels + t * 4;
        int along = 0;
        for (size_t c = 0; c < 4; ++c) { along += (texel[c] - from[c]) * span[c]; }
        // The steps are nearly even, so the right one is next to where the texel falls.
        const int guess = std::clamp(static_cast<int>(static_cast<float>(along) * scale + 0.5F), 0, 15);
        uint32_t nearest = std::numeric_limits<uint32_t>::max();
        for (int s = std::max(guess - 1, 0); s <= std::min(guess + 1, 15); ++s) {
            uint32_t error = 0;
            for (size_t c = 0; c < 4; ++c) {
                const int off = palette[c][static_cast<size_t>(s)] - texel[c];
                error += static_cast<uint32_t>(off * off);
            }
            if (error < nearest) {
                nearest = error;
                trial.steps[t] = static_cast<uint8_t>(s);
            }
        }
        total += nearest;
    }
    trial.error = total;
    if (total < best.error) { best = trial; }
}

struct BitWriter {
    std::array<uint64_t, 2> words{};
    size_t at = 0;
    void put(uint64_t value, size_t bits) {
        words[at / 64] |= value << (at % 64);
        if (at % 64 + bits > 64) { words[1] |= value >> (64 - at % 64); }
        at += bits;
    }
};

struct BitReader {
    std::array<uint64_t, 2> words{};
    size_t at = 0;
    int take(size_t bits) {
        uint64_t value = words[at / 64] >> (at % 64);
        if (at % 64 + bits > 64) { value |= words[1] << (64 - at % 64); }
        at += bits;
        return static_cast<int>(value & ((uint64_t{1} << bits) - 1));
    }
};

// One channel of BC5: two 8-bit ends and 3-bit steps, with six values between the ends.
std::array<int, 8> ramp(int a, int b) {
    std::array<int, 8> values{a, b};
    for (int s = 1; s < 7; ++s) { values[static_cast<size_t>(s) + 1] = ((7 - s) * a + s * b + 3) / 7; }
    return values;
}

uint32_t encodeChannel(const uint8_t* texels, std::byte* out) {
    int low = 255;
    int high = 0;
    for (size_t t = 0; t < 16; ++t) {
        low = std::min<int>(low, texels[t * 4]);
        high = std::max<int>(high, texels[t * 4]);
    }
    uint32_t best = std::numeric_limits<uint32_t>::max();
    uint64_t bits = 0;
    const auto attempt = [&](int a, int b) {
        a = std::clamp(a, 0, 255);
        b = std::clamp(b, 0, 255);
        if (a <= b) {  // The other order means four steps and the extremes.
            if (a != b || a == 0) { return std::pair{0.0F, 0.0F}; }
        }
        const auto values = ramp(a, b);
        uint64_t steps = 0;
        uint32_t total = 0;
        // For the refit: sums of share, share squared and texel over the chosen steps.
        float aa = 0, ab = 0, bb = 0, at = 0, bt = 0;
        for (size_t t = 0; t < 16; ++t) {
            const int value = texels[t * 4];
            uint32_t nearest = std::numeric_limits<uint32_t>::max();
            size_t step = 0;
            for (size_t s = 0; s < (a > b ? 8U : 1U); ++s) {
                const int off = values[s] - value;
                if (const auto error = static_cast<uint32_t>(off * off); error < nearest) {
                    nearest = error;
                    step = s;
                }
            }
            total += nearest;
            steps |= static_cast<uint64_t>(step) << (t * 3);
            const float share = step == 0 ? 0.0F : step == 1 ? 1.0F : static_cast<float>(step - 1) / 7.0F;
            aa += (1 - share) * (1 - share);
            ab += (1 - share) * share;
            bb += share * share;
            at += (1 - share) * static_cast<float>(value);
            bt += share * static_cast<float>(value);
        }
        if (total < best) {
            best = total;
            bits = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 8U) | (steps << 16U);
        }
        const float determinant = aa * bb - ab * ab;
        if (std::abs(determinant) < 1e-4F) { return std::pair{static_cast<float>(a), static_cast<float>(b)}; }
        return std::pair{(at * bb - bt * ab) / determinant, (bt * aa - at * ab) / determinant};
    };
    if (low == high) {
        best = 0;
        bits = static_cast<uint64_t>(low) | (static_cast<uint64_t>(low) << 8U);
    } else {
        const auto round = [](float value) { return static_cast<int>(std::lround(value)); };
        auto refit = attempt(high, low);
        for (int pass = 0; pass < 2 && best != 0; ++pass) { refit = attempt(round(refit.first), round(refit.second)); }
    }
    std::memcpy(out, &bits, sizeof(bits));
    return best;
}

} // namespace

uint32_t encodeBc7(std::span<const uint8_t, 64> texels, std::span<std::byte, 16> block) {
    Texel mean{};
    bool opaque = true;
    for (size_t t = 0; t < 16; ++t) {
        for (size_t c = 0; c < 4; ++c) { mean[c] += static_cast<float>(texels[t * 4 + c]) / 16.0F; }
        opaque = opaque && texels[t * 4 + 3] == 255;
    }
    std::array<Texel, 16> centred{};
    std::array<Texel, 4> covariance{};
    for (size_t t = 0; t < 16; ++t) {
        for (size_t c = 0; c < 4; ++c) { centred[t][c] = static_cast<float>(texels[t * 4 + c]) - mean[c]; }
        for (size_t a = 0; a < 4; ++a) {
            for (size_t b = 0; b < 4; ++b) { covariance[a][b] += centred[t][a] * centred[t][b]; }
        }
    }
    // Power iteration from the channel that varies most.
    size_t widest = 0;
    for (size_t c = 1; c < 4; ++c) { widest = covariance[c][c] > covariance[widest][widest] ? c : widest; }
    Texel axis = covariance[widest];
    for (int pass = 0; pass < 6; ++pass) {
        Texel next{};
        float largest = 0.0F;
        for (size_t a = 0; a < 4; ++a) {
            for (size_t b = 0; b < 4; ++b) { next[a] += covariance[a][b] * axis[b]; }
            largest = std::max(largest, std::abs(next[a]));
        }
        if (largest <= 0.0F) { break; }
        for (size_t c = 0; c < 4; ++c) { axis[c] = next[c] / largest; }
    }
    float size = 0.0F;
    for (const float value : axis) { size += value * value; }
    float least = 0.0F;
    float most = 0.0F;
    if (size > 0.0F) {
        for (const auto& texel : centred) {
            float along = 0.0F;
            for (size_t c = 0; c < 4; ++c) { along += texel[c] * axis[c] / size; }
            least = std::min(least, along);
            most = std::max(most, along);
        }
    }
    std::array<Texel, 2> line{};
    for (size_t c = 0; c < 4; ++c) {
        line[0][c] = std::clamp(mean[c] + axis[c] * least, 0.0F, 255.0F);
        line[1][c] = std::clamp(mean[c] + axis[c] * most, 0.0F, 255.0F);
    }
    Candidate best;
    evaluate(texels.data(), line, opaque, best);
    for (int pass = 0; pass < 3 && best.error > 0; ++pass) {
        const auto before = best.error;
        float aa = 0, ab = 0, bb = 0;
        Texel at{};
        Texel bt{};
        for (size_t t = 0; t < 16; ++t) {
            const float share = static_cast<float>(weights[best.steps[t]]) / 64.0F;
            aa += (1 - share) * (1 - share);
            ab += (1 - share) * share;
            bb += share * share;
            for (size_t c = 0; c < 4; ++c) {
                at[c] += (1 - share) * static_cast<float>(texels[t * 4 + c]);
                bt[c] += share * static_cast<float>(texels[t * 4 + c]);
            }
        }
        const float determinant = aa * bb - ab * ab;
        if (std::abs(determinant) < 1e-4F) { break; }
        for (size_t c = 0; c < 4; ++c) {
            line[0][c] = std::clamp((at[c] * bb - bt[c] * ab) / determinant, 0.0F, 255.0F);
            line[1][c] = std::clamp((bt[c] * aa - at[c] * ab) / determinant, 0.0F, 255.0F);
        }
        evaluate(texels.data(), line, opaque, best);
        if (best.error == before) { break; }
    }
    // The first texel's step is stored without its top bit, so it must lie in the first half.
    if (best.steps[0] >= 8) {
        std::swap(best.ends[0], best.ends[1]);
        std::swap(best.low[0], best.low[1]);
        for (auto& step : best.steps) { step = static_cast<uint8_t>(15 - step); }
    }
    BitWriter bits;
    bits.put(1U << 6U, 7);
    for (size_t c = 0; c < 4; ++c) {
        for (size_t end = 0; end < 2; ++end) { bits.put(static_cast<uint64_t>(best.ends[end][c]), 7); }
    }
    for (const int low : best.low) { bits.put(static_cast<uint64_t>(low), 1); }
    for (size_t t = 0; t < 16; ++t) { bits.put(best.steps[t], t == 0 ? 3 : 4); }
    std::memcpy(block.data(), bits.words.data(), 16);
    return best.error;
}

uint32_t encodeBc5(std::span<const uint8_t, 64> texels, std::span<std::byte, 16> block) {
    return encodeChannel(texels.data(), block.data()) + encodeChannel(texels.data() + 1, block.data() + 8);
}

void decodeBc7(std::span<const std::byte, 16> block, std::span<uint8_t, 64> texels) {
    BitReader bits;
    std::memcpy(bits.words.data(), block.data(), 16);
    std::ranges::fill(texels, uint8_t{0});
    if (bits.take(7) != 1 << 6) { return; }
    std::array<std::array<int, 4>, 2> ends{};
    for (size_t c = 0; c < 4; ++c) {
        for (auto& end : ends) { end[c] = bits.take(7) * 2; }
    }
    for (auto& end : ends) {
        const int low = bits.take(1);
        for (auto& channel : end) { channel += low; }
    }
    for (size_t t = 0; t < 16; ++t) {
        const int weight = weights[static_cast<size_t>(bits.take(t == 0 ? 3 : 4))];
        for (size_t c = 0; c < 4; ++c) {
            texels[t * 4 + c] = static_cast<uint8_t>(((64 - weight) * ends[0][c] + weight * ends[1][c] + 32) >> 6);
        }
    }
}

void decodeBc5(std::span<const std::byte, 16> block, std::span<uint8_t, 64> texels) {
    std::ranges::fill(texels, uint8_t{0});
    for (size_t channel = 0; channel < 2; ++channel) {
        uint64_t bits = 0;
        std::memcpy(&bits, block.data() + channel * 8, sizeof(bits));
        const auto values = ramp(static_cast<int>(bits & 255U), static_cast<int>((bits >> 8U) & 255U));
        for (size_t t = 0; t < 16; ++t) {
            texels[t * 4 + channel] = static_cast<uint8_t>(values[(bits >> (16 + t * 3)) & 7U]);
        }
    }
}

namespace {

const std::array<float, 256>& linearTable() {
    static const auto table = [] {
        std::array<float, 256> values{};
        for (size_t i = 0; i < values.size(); ++i) {
            const float s = static_cast<float>(i) / 255.0F;
            values[i] = s <= 0.04045F ? s / 12.92F : std::pow((s + 0.055F) / 1.055F, 2.4F);
        }
        return values;
    }();
    return table;
}

uint8_t encodeSrgb(float linear) {
    // A table of the thresholds between codes would be exact; this is within rounding of it.
    static const auto table = [] {
        std::array<uint8_t, 4097> values{};
        for (size_t i = 0; i < values.size(); ++i) {
            const float l = static_cast<float>(i) / 4096.0F;
            const float s = l <= 0.0031308F ? l * 12.92F : 1.055F * std::pow(l, 1.0F / 2.4F) - 0.055F;
            values[i] = static_cast<uint8_t>(s * 255.0F + 0.5F);
        }
        return values;
    }();
    if (linear < 0.02F) {  // The curve is too steep here for the table.
        const float s = linear <= 0.0031308F ? linear * 12.92F : 1.055F * std::pow(linear, 1.0F / 2.4F) - 0.055F;
        return static_cast<uint8_t>(s * 255.0F + 0.5F);
    }
    return table[static_cast<size_t>(std::min(linear, 1.0F) * 4096.0F + 0.5F)];
}

// Half the size, averaging 2 x 2 texels in linear light.
std::vector<uint8_t> halve(const std::vector<uint8_t>& source, uint32_t width, uint32_t height, bool srgb, bool spread) {
    const uint32_t halfWidth = std::max(1U, width / 2);
    const uint32_t halfHeight = std::max(1U, height / 2);
    std::vector<uint8_t> result(size_t{halfWidth} * halfHeight * 4);
    const auto& linear = linearTable();
    forEach((halfHeight + 15) / 16, spread, [&](size_t strip) {
        for (auto y = static_cast<uint32_t>(strip * 16); y < std::min(halfHeight, static_cast<uint32_t>(strip + 1) * 16); ++y) {
            for (uint32_t x = 0; x < halfWidth; ++x) {
                const uint32_t x1 = std::min(x * 2 + 1, width - 1);
                const uint32_t y1 = std::min(y * 2 + 1, height - 1);
                const std::array<const uint8_t*, 4> taps{&source[(size_t{y} * 2 * width + x * 2) * 4], &source[(size_t{y} * 2 * width + x1) * 4],
                    &source[(size_t{y1} * width + x * 2) * 4], &source[(size_t{y1} * width + x1) * 4]};
                auto* out = &result[(size_t{y} * halfWidth + x) * 4];
                for (size_t c = 0; c < 4; ++c) {
                    if (srgb && c < 3) {
                        float sum = 0.0F;
                        for (const auto* tap : taps) { sum += linear[tap[c]]; }
                        out[c] = encodeSrgb(sum * 0.25F);
                    } else {
                        out[c] = static_cast<uint8_t>((taps[0][c] + taps[1][c] + taps[2][c] + taps[3][c] + 2) / 4);
                    }
                }
            }
        }
    });
    return result;
}

} // namespace

CompressedImage compressTexture(const Image& image, TextureUse use, bool spread) {
    CompressedImage result;
    std::vector<uint8_t> texels(image.rgba.size());
    std::memcpy(texels.data(), image.rgba.data(), image.rgba.size());
    uint32_t width = image.width;
    uint32_t height = image.height;
    while (true) {
        const uint32_t columns = (width + 3) / 4;
        const uint32_t rows = (height + 3) / 4;
        const size_t offset = result.blocks.size();
        result.levels.push_back({width, height, offset});
        result.blocks.resize(offset + size_t{columns} * rows * 16);
        std::vector<uint64_t> errors(rows);
        forEach(rows, spread, [&](size_t row) {
            std::array<uint8_t, 64> block{};
            for (uint32_t column = 0; column < columns; ++column) {
                for (uint32_t t = 0; t < 16; ++t) {
                    const uint32_t x = std::min(column * 4 + t % 4, width - 1);
                    const uint32_t y = std::min(static_cast<uint32_t>(row) * 4 + t / 4, height - 1);
                    std::memcpy(&block[size_t{t} * 4], &texels[(size_t{y} * width + x) * 4], 4);
                }
                const std::span<std::byte, 16> out(&result.blocks[offset + (row * columns + column) * 16], 16);
                errors[row] += use == TextureUse::normal ? encodeBc5(block, out) : encodeBc7(block, out);
            }
        });
        if (result.levels.size() == 1) {
            double total = 0.0;
            for (const auto error : errors) { total += static_cast<double>(error); }
            result.meanSquaredError = total / (static_cast<double>(columns) * rows * 16.0 * (use == TextureUse::normal ? 2.0 : 3.0));
        }
        if (width == 1 && height == 1) { return result; }
        texels = halve(texels, width, height, use == TextureUse::color, spread);
        width = std::max(1U, width / 2);
        height = std::max(1U, height / 2);
    }
}

} // namespace engine::assets

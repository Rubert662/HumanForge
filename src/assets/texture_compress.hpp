#pragma once

#include "assets/assets.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace engine::assets {

enum class TextureUse : uint8_t {
    color,   // sRGB color, alpha linear: BC7.
    data,    // Linear channels such as roughness, metal and occlusion: BC7.
    normal,  // A tangent-space normal map: BC5, red and green alone; readers derive blue.
};

// An image with its mip chain in 4 x 4 blocks of 16 bytes, a quarter of the uncompressed size.
struct CompressedImage {
    struct Level {
        uint32_t width = 0;
        uint32_t height = 0;
        size_t offset = 0;  // Into blocks.
    };
    std::vector<Level> levels;
    std::vector<std::byte> blocks;
    double meanSquaredError = 0.0;  // Of the largest level, per channel, in 8-bit steps.
};

// Spreads the work over the job system, or stays on the calling thread.
CompressedImage compressTexture(const Image& image, TextureUse use, bool spread = true);

// One block of 16 RGBA texels, row by row. Returns the summed squared error over the channels it stores.
uint32_t encodeBc7(std::span<const uint8_t, 64> texels, std::span<std::byte, 16> block);
uint32_t encodeBc5(std::span<const uint8_t, 64> texels, std::span<std::byte, 16> block);
// Reads what the encoders above write (BC7: mode 6 alone), for checks.
void decodeBc7(std::span<const std::byte, 16> block, std::span<uint8_t, 64> texels);
void decodeBc5(std::span<const std::byte, 16> block, std::span<uint8_t, 64> texels);

} // namespace engine::assets

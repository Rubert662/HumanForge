#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::render {

inline constexpr uint32_t cloudVolumeSize = 128;
std::vector<std::byte> makeCloudNoise();

} // namespace engine::render

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::render {

// A tileable patch of skin micro detail, shared by every skin material: pores and the fine polygonal relief
// of the skin surface. RG is a tangent-space normal (0.5 = flat), B is cavity (1 = open skin, lower in pores
// and grooves), A is height. One tile covers skinDetailTileMetres of skin.
inline constexpr uint32_t skinDetailSize = 512;
inline constexpr float skinDetailTileMetres = 0.02F;
std::vector<std::byte> makeSkinDetail();

} // namespace engine::render

#pragma once

#include "assets/assets.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::render {

// Tileable yarn relief for fabric materials, one tile per weave (assets::Material::Weave): knitted loops
// (jersey, rib, interlock, fleece), woven crossings (twill, plain) and leather grain. Same layout as the skin
// tile: RG is a tangent-space normal (0.5 = flat), B is cavity (1 = yarn top, lower in the gaps between yarns),
// A is height. Wales and warp ends run along the texture's v axis, which garment UVs keep on the grain. A tile
// spans fabricDetailRepeats(weave) wales or warp ends; the material says how many metres that is.
inline constexpr uint32_t fabricDetailSize = 256;
int fabricDetailRepeats(assets::Material::Weave weave);
std::vector<std::byte> makeFabricDetail(assets::Material::Weave weave);

} // namespace engine::render

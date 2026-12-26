#pragma once

#include "assets/assets.hpp"
#include "human/figure.hpp"

#include <span>
#include <string_view>
#include <vector>

namespace engine::human {

// What skin does on top of the bones: muscles bunch and bones come through where a joint folds, and the face moves.
// The first ones follow the pose (left, then right); a face is asked for by whoever plays it. All run from 0 to 1.
enum class Flex : uint8_t { elbowL, elbowR, bicepsL, bicepsR, raiseL, raiseR, aheadL, aheadR, kneeL, kneeR, calfL, calfR, fistL, fistR, downL, downR, behindL, behindR, hipL, hipR, strideL, strideR, breath,
    chestL, chestR, seatL, seatR, belly, thighL, thighR,   // Soft parts, a centimetre down each at -1; soft.hpp swings them.
    hairAside, hairAhead, hairUp,                          // Long hair, five centimetres at the tips.
    blinkL, blinkR, squintL, squintR, wideL, wideR, frownL, frownR, worryL, worryR, archL, archR, press, smile, grimace, pout, part, sneerL, sneerR, flareL, flareR, strain, count };
inline constexpr size_t flexCount = size_t(Flex::count), firstFace = size_t(Flex::blinkL), faceCount = flexCount - firstFace;

// How far every fine vertex of a body goes, by Flex; empty where nothing does. Worked out once for each body.
using Moves = std::vector<std::vector<glm::vec3>>;
Moves moves(const Atlas& atlas, const Body& body);

// Gives a mesh of this body its shapes. Before, Vertex::morph names the body's fine vertex each one goes with (none:
// UINT32_MAX); after, its row. The morphs are in Flex's order. Returns the body vertex of each row. `all`: also those no
// muscle moves, for a mesh that is to be reshaped as a whole (live.hpp).
std::vector<uint32_t> addShapes(const Atlas& atlas, const Body& body, const Moves& moves, assets::Mesh& mesh, bool all = false);
// Has every vertex from `first` on that goes with no skin yet go with the nearest: clothes, shoes, a chain.
void followSkin(const Body& body, assets::Mesh& mesh, size_t first = 0);

// How strongly each shows in a pose. `face` starts at Flex::blinkL.
void flex(const Rig& rig, std::span<const glm::quat, driverCount> drivers, const Touch& touch, std::span<const float, faceCount> face, float breath, std::span<float> weights);

} // namespace engine::human

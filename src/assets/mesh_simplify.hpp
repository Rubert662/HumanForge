#pragma once

#include "assets/assets.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace engine::assets {

// A coarser version of a mesh: triangles over the same vertices.
struct LodLevel {
    std::vector<uint32_t> indices;
    float error = 0.0F;  // How far, in the mesh's units, its surface strays from the original. Grows per level.
};

// Builds ever coarser versions, each with about half the triangles of the one before, by collapsing edges in
// order of the error they cause. Open borders, seams between materials, colors or texture islands and the
// surface's topology survive. Meshes too small or too irregular to simplify get few levels or none.
std::vector<LodLevel> buildLods(const Mesh& mesh);

// Reorders triangles so the GPU reuses transformed vertices.
void reorderForVertexCache(std::vector<uint32_t>& indices, size_t vertexCount);

} // namespace engine::assets

// Lossless mesh preparation at load time: identical vertices are merged, triangles are reordered so the
// GPU's post-transform vertex cache is reused (Tom Forsyth's linear-speed algorithm), and vertices are
// renumbered in first-use order so vertex fetches stay local. Every triangle and vertex value is kept.

#include "assets/assets.hpp"
#include "assets/mesh_simplify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace engine::assets {
namespace {

constexpr int cacheSize = 16;

static_assert(sizeof(Vertex) % sizeof(uint32_t) == 0, "Vertex hashing reads whole words");

uint64_t hashVertex(const Vertex& vertex) {
    std::array<uint32_t, sizeof(Vertex) / sizeof(uint32_t)> words{};
    std::memcpy(words.data(), &vertex, sizeof(Vertex));
    uint64_t hash = 1469598103934665603ULL;
    for (const auto word : words) {
        hash = (hash ^ word) * 1099511628211ULL;
    }
    return hash ^ (hash >> 29);
}

void weld(Mesh& mesh) {
    // Open addressing over vertex indices: no per-entry allocation, which matters for million-vertex scans.
    constexpr auto empty = std::numeric_limits<uint32_t>::max();
    size_t capacity = 16;
    while (capacity < mesh.vertices.size() * 2) { capacity *= 2; }
    std::vector<uint32_t> table(capacity, empty);
    std::vector<uint32_t> remap(mesh.vertices.size());
    std::vector<Vertex> vertices;
    vertices.reserve(mesh.vertices.size());
    for (size_t index = 0; index < mesh.vertices.size(); ++index) {
        const auto& vertex = mesh.vertices[index];
        auto slot = static_cast<size_t>(hashVertex(vertex)) & (capacity - 1);
        while (table[slot] != empty && std::memcmp(&vertices[table[slot]], &vertex, sizeof(Vertex)) != 0) {
            slot = (slot + 1) & (capacity - 1);
        }
        if (table[slot] == empty) {
            table[slot] = static_cast<uint32_t>(vertices.size());
            vertices.push_back(vertex);
        }
        remap[index] = table[slot];
    }
    if (vertices.size() == mesh.vertices.size()) {
        return;
    }
    for (auto& index : mesh.indices) {
        index = remap[index];
    }
    mesh.vertices = std::move(vertices);
}

constexpr uint32_t valenceTableSize = 64;

struct ScoreTables {
    std::array<float, cacheSize> position{};
    std::array<float, valenceTableSize> valence{};
    ScoreTables() {
        for (int slot = 0; slot < cacheSize; ++slot) {
            // The last triangle's three vertices get a fixed score so the next triangle does not simply reuse them.
            position[slot] = slot < 3 ? 0.75F
                : std::pow(1.0F - static_cast<float>(slot - 3) / static_cast<float>(cacheSize - 3), 1.5F);
        }
        for (uint32_t count = 1; count < valenceTableSize; ++count) {
            valence[count] = 2.0F / std::sqrt(static_cast<float>(count));
        }
    }
};

float vertexScore(const ScoreTables& tables, int cachePosition, uint32_t remaining) {
    if (remaining == 0) {
        return -1.0F;
    }
    const float boost = remaining < valenceTableSize ? tables.valence[remaining]
        : 2.0F / std::sqrt(static_cast<float>(remaining));
    return (cachePosition >= 0 ? tables.position[cachePosition] : 0.0F) + boost;
}

void reorderVertices(Mesh& mesh) {
    constexpr auto unused = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> remap(mesh.vertices.size(), unused);
    std::vector<Vertex> vertices;
    vertices.reserve(mesh.vertices.size());
    for (auto& index : mesh.indices) {
        if (remap[index] == unused) {
            remap[index] = static_cast<uint32_t>(vertices.size());
            vertices.push_back(mesh.vertices[index]);
        }
        index = remap[index];
    }
    // Vertices no triangle uses stay at the end: bounds and colliders may still read them.
    for (size_t vertex = 0; vertex < remap.size(); ++vertex) {
        if (remap[vertex] == unused) {
            vertices.push_back(mesh.vertices[vertex]);
        }
    }
    mesh.vertices = std::move(vertices);
}

} // namespace

void reorderForVertexCache(std::vector<uint32_t>& indices, size_t vertexCount) {
    static const ScoreTables tables;
    const auto triangleCount = indices.size() / 3;
    std::vector<uint32_t> remaining(vertexCount, 0);
    for (const auto index : indices) {
        ++remaining[index];
    }
    std::vector<uint32_t> offsets(vertexCount + 1, 0);
    for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
        offsets[vertex + 1] = offsets[vertex] + remaining[vertex];
    }
    std::vector<uint32_t> adjacency(indices.size());
    {
        auto cursor = offsets;
        for (size_t triangle = 0; triangle < triangleCount; ++triangle) {
            for (size_t corner = 0; corner < 3; ++corner) {
                adjacency[cursor[indices[triangle * 3 + corner]]++] = static_cast<uint32_t>(triangle);
            }
        }
    }
    std::vector<int> cachePosition(vertexCount, -1);
    std::vector<float> score(vertexCount);
    for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
        score[vertex] = vertexScore(tables, -1, remaining[vertex]);
    }
    std::vector<uint8_t> emitted(triangleCount, 0);
    std::vector<uint32_t> output;
    output.reserve(indices.size());
    std::array<uint32_t, cacheSize + 3> cache{};
    int cached = 0;
    size_t scan = 0;
    auto best = std::numeric_limits<size_t>::max();
    for (size_t written = 0; written < triangleCount; ++written) {
        if (best == std::numeric_limits<size_t>::max()) {
            // Nothing adjacent to the cache is left: continue with the next unused triangle in file order.
            while (emitted[scan]) { ++scan; }
            best = scan;
        }
        emitted[best] = 1;
        std::array<uint32_t, cacheSize + 3> next{};
        int nextCount = 0;
        for (size_t corner = 0; corner < 3; ++corner) {
            const auto vertex = indices[best * 3 + corner];
            output.push_back(vertex);
            next[nextCount++] = vertex;
            // Drop this triangle from the vertex's list of remaining triangles.
            auto* begin = adjacency.data() + offsets[vertex];
            auto* end = begin + remaining[vertex];
            *std::find(begin, end, static_cast<uint32_t>(best)) = *(end - 1);
            --remaining[vertex];
        }
        for (int slot = 0; slot < cached; ++slot) {
            const auto vertex = cache[slot];
            if (vertex != next[0] && vertex != next[1] && vertex != next[2]) {
                next[nextCount++] = vertex;
            }
        }
        // Vertices pushed past the cache lose their position; everything in it is rescored.
        for (int slot = cacheSize; slot < nextCount; ++slot) {
            cachePosition[next[slot]] = -1;
            score[next[slot]] = vertexScore(tables, -1, remaining[next[slot]]);
        }
        cached = std::min(nextCount, cacheSize);
        cache = next;
        for (int slot = 0; slot < cached; ++slot) {
            cachePosition[cache[slot]] = slot;
            score[cache[slot]] = vertexScore(tables, slot, remaining[cache[slot]]);
        }
        best = std::numeric_limits<size_t>::max();
        float bestScore = -1.0F;
        for (int slot = 0; slot < cached; ++slot) {
            const auto vertex = cache[slot];
            for (uint32_t edge = 0; edge < remaining[vertex]; ++edge) {
                const auto triangle = adjacency[offsets[vertex] + edge];
                const auto value = score[indices[triangle * 3]] + score[indices[triangle * 3 + 1]]
                    + score[indices[triangle * 3 + 2]];
                if (value > bestScore) {
                    bestScore = value;
                    best = triangle;
                }
            }
        }
    }
    indices = std::move(output);
}

void optimizeMesh(Mesh& mesh) {
    if (mesh.indices.size() < 3 || mesh.indices.size() % 3 != 0) {
        return;
    }
    weld(mesh);
    reorderForVertexCache(mesh.indices, mesh.vertices.size());
    reorderVertices(mesh);
}

} // namespace engine::assets

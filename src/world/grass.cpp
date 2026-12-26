#include "world/grass.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace engine::world {

std::shared_ptr<const GrassField> GrassField::load(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    int32_t counts[3]{};
    float place[5]{};
    in.read(reinterpret_cast<char*>(counts), sizeof(counts));
    in.read(reinterpret_cast<char*>(place), sizeof(place));
    if (!in || counts[0] <= 0 || counts[1] <= 0 || counts[2] < 0 || counts[0] > 16384 || counts[1] > 16384) {
        throw std::runtime_error("Not a grass field: " + file.string());
    }
    auto field = std::make_shared<GrassField>();
    field->cells = {counts[0], counts[1]};
    field->origin = {place[0], place[1]};
    field->step = place[2];
    field->low = place[3];
    field->scale = place[4];
    const size_t corners = size_t(counts[0] + 1) * size_t(counts[1] + 1);
    const size_t cellCount = size_t(counts[0]) * size_t(counts[1]);
    field->kindsAt = static_cast<uint32_t>((corners + 1) / 2);
    field->edgesAt = static_cast<uint32_t>(field->kindsAt + cellCount);
    field->words.resize(field->edgesAt + size_t(counts[2]) * 2);
    if (!in.read(reinterpret_cast<char*>(field->words.data()), static_cast<std::streamsize>(field->words.size() * 4))) {
        throw std::runtime_error("Incomplete grass field: " + file.string());
    }
    field->blocks = (field->cells + blockCells - 1) / blockCells;
    field->summary.resize(size_t(field->blocks.x) * size_t(field->blocks.y));
    const auto height = [&](int x, int z) {
        const size_t i = size_t(z) * size_t(counts[0] + 1) + size_t(x);
        return field->low + field->scale * static_cast<float>(field->words[i / 2] >> (i % 2 * 16) & 0xFFFFU);
    };
    for (int bz = 0; bz < field->blocks.y; ++bz) {
        for (int bx = 0; bx < field->blocks.x; ++bx) {
            auto& block = field->summary[size_t(bz) * size_t(field->blocks.x) + size_t(bx)];
            for (int z = bz * blockCells; z < std::min((bz + 1) * blockCells, field->cells.y); ++z) {
                for (int x = bx * blockCells; x < std::min((bx + 1) * blockCells, field->cells.x); ++x) {
                    if ((field->words[field->kindsAt + size_t(z) * size_t(field->cells.x) + size_t(x)] & 7U) == 0) { continue; }
                    for (const float h : {height(x, z), height(x + 1, z + 1)}) {
                        block.low = block.grows ? std::min(block.low, h) : h;
                        block.high = block.grows ? std::max(block.high, h) : h;
                        block.grows = true;
                    }
                }
            }
        }
    }
    return field;
}

} // namespace engine::world

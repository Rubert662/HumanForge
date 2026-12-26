#include "render/frame/scene_draws.hpp"

#include "core/jobs.hpp"
#include "render/frame/frustum.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace engine::render {
namespace {

constexpr VkDeviceSize blockVertices = 1024 * 1024;
constexpr VkDeviceSize blockIndices = 4 * 1024 * 1024;
constexpr size_t chunkItems = 1024;

uint64_t mix(uint64_t value) {
    value ^= value >> 33U;
    value *= 0xFF51AFD7ED558CCDULL;
    value ^= value >> 33U;
    value *= 0xC4CEB9FE1A85EC53ULL;
    return value ^ (value >> 33U);
}

auto sourceOrder(const DrawSource& source) {
    const auto handle = [](VkBuffer buffer) { return std::bit_cast<uint64_t>(buffer); };
    return std::tuple(source.masked, handle(source.positions), source.positionOffset, handle(source.attributes),
        source.attributeOffset, handle(source.indices), source.indexOffset, static_cast<int>(source.indexType),
        handle(source.previous));
}

} // namespace

uint32_t packDirection(glm::vec3 direction) {
    const float length = std::abs(direction.x) + std::abs(direction.y) + std::abs(direction.z);
    if (length > 0.0F) {
        direction /= length;
    } else {
        direction = {0.0F, 0.0F, 1.0F};
    }
    glm::vec2 plane(direction);
    if (direction.z < 0.0F) {
        plane = (1.0F - glm::abs(glm::vec2(direction.y, direction.x)))
            * glm::vec2(direction.x >= 0.0F ? 1.0F : -1.0F, direction.y >= 0.0F ? 1.0F : -1.0F);
    }
    const auto fraction = [](float value) {
        return static_cast<uint32_t>(static_cast<uint16_t>(
            static_cast<int16_t>(std::lround(std::clamp(value, -1.0F, 1.0F) * 32767.0F))));
    };
    return fraction(plane.x) | (fraction(plane.y) << 16U);
}

VertexAttributes packAttributes(glm::vec3 normal, glm::vec2 uv, glm::vec4 color, glm::vec4 tangent, uint32_t material) {
    return {uv, packDirection(normal), packDirection(tangent),
        glm::u16vec4(glm::round(glm::clamp(color, 0.0F, 1.0F) * 65535.0F)),
        material | (tangent.w < 0.0F ? 1U << 31U : 0U)};
}

uint64_t placementKey(uint64_t serial, const glm::mat4& model) {
    std::array<uint64_t, 8> words;
    static_assert(sizeof(words) == sizeof(model));
    std::memcpy(words.data(), &model, sizeof(words));
    uint64_t key = serial * 0x9E3779B97F4A7C15ULL;
    for (const auto word : words) { key = (std::rotl(key, 27) ^ word) * 0x9FB21C651E98DF25ULL; }
    return mix(key);
}

GeometryPool::~GeometryPool() {
    for (auto& block : blocks_) {
        if (block.vertexSpace) {
            vmaClearVirtualBlock(block.vertexSpace);
            vmaDestroyVirtualBlock(block.vertexSpace);
        }
        vmaClearVirtualBlock(block.indexSpace);
        vmaDestroyVirtualBlock(block.indexSpace);
    }
}

DrawMesh GeometryPool::add(std::span<const glm::vec3> positions, std::span<const VertexAttributes> attributes,
    std::span<const uint32_t> indices, Place& place) {
    VmaVirtualAllocationCreateInfo vertexRequest{};
    vertexRequest.size = std::max<VkDeviceSize>(positions.size(), 1);
    VmaVirtualAllocationCreateInfo indexRequest{};
    indexRequest.size = std::max<VkDeviceSize>(indices.size(), 1);
    VkDeviceSize firstVertex = 0;
    VkDeviceSize firstIndex = 0;
    const auto reserve = [&](const Block& block) {
        if (!block.vertexSpace) { return false; }  // Made for levels of detail alone.
        VmaVirtualAllocation vertexAllocation = VK_NULL_HANDLE;
        VmaVirtualAllocation indexAllocation = VK_NULL_HANDLE;
        if (vmaVirtualAllocate(block.vertexSpace, &vertexRequest, &vertexAllocation, &firstVertex) != VK_SUCCESS) {
            return false;
        }
        if (vmaVirtualAllocate(block.indexSpace, &indexRequest, &indexAllocation, &firstIndex) != VK_SUCCESS) {
            vmaVirtualFree(block.vertexSpace, vertexAllocation);
            return false;
        }
        place = {0, vertexAllocation, indexAllocation};
        return true;
    };
    auto block = std::ranges::find_if(blocks_, reserve);
    if (block == blocks_.end()) {
        const VkDeviceSize vertexCapacity = std::max(blockVertices, vertexRequest.size);
        const VkDeviceSize indexCapacity = std::max(blockIndices, indexRequest.size);
        constexpr VkBufferUsageFlags shared = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        constexpr VkBufferUsageFlags vertex = shared | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        Block created{std::make_unique<Buffer>(device_, vertexCapacity * sizeof(glm::vec3), vertex),
            std::make_unique<Buffer>(device_, vertexCapacity * sizeof(VertexAttributes), vertex),
            std::make_unique<Buffer>(device_, indexCapacity * sizeof(uint32_t), shared | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)};
        VmaVirtualBlockCreateInfo space{};
        space.size = vertexCapacity;
        check(vmaCreateVirtualBlock(&space, &created.vertexSpace), "create vertex space");
        space.size = indexCapacity;
        check(vmaCreateVirtualBlock(&space, &created.indexSpace), "create index space");
        blocks_.push_back(std::move(created));
        block = std::prev(blocks_.end());
        if (!reserve(*block)) { throw std::runtime_error("Cannot place a mesh in a new geometry block"); }
    }
    place.block = static_cast<size_t>(block - blocks_.begin());
    const std::array<std::span<const std::byte>, 3> parts{
        std::as_bytes(positions), std::as_bytes(attributes), std::as_bytes(indices)};
    auto staging = std::make_unique<Buffer>(device_, std::max<size_t>(parts[0].size() + parts[1].size() + parts[2].size(), 4),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    const std::array targets{block->positions->handle, block->attributes->handle, block->indices->handle};
    const std::array<VkDeviceSize, 3> offsets{firstVertex * sizeof(glm::vec3), firstVertex * sizeof(VertexAttributes),
        firstIndex * sizeof(uint32_t)};
    std::array<VkBufferCopy, 3> copies{};
    size_t at = 0;
    for (size_t part = 0; part < parts.size(); ++part) {
        if (!parts[part].empty()) { staging->write(parts[part], at); }
        copies[part] = {at, offsets[part], parts[part].size()};
        at += parts[part].size();
    }
    const VkBuffer from = staging->handle;
    uploads_.add(std::move(staging), [from, targets, copies](VkCommandBuffer command) {
        for (size_t part = 0; part < copies.size(); ++part) {
            if (copies[part].size == 0) { continue; }
            vkCmdCopyBuffer(command, from, targets[part], 1, &copies[part]);
            bufferBarrier(command, targets[part], VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                copies[part].dstOffset, copies[part].size);
        }
    });
    DrawMesh mesh;
    mesh.source.positions = targets[0];
    mesh.source.attributes = targets[1];
    mesh.source.indices = targets[2];
    mesh.firstIndex = static_cast<uint32_t>(firstIndex);
    mesh.indexCount = static_cast<uint32_t>(indices.size());
    mesh.vertexOffset = static_cast<int32_t>(firstVertex);
    return mesh;
}

void GeometryPool::free(const Place& place) {
    const auto& block = blocks_.at(place.block);
    if (place.vertices) { vmaVirtualFree(block.vertexSpace, place.vertices); }
    if (place.indices) { vmaVirtualFree(block.indexSpace, place.indices); }
}

DrawMesh::Level GeometryPool::addLevel(std::span<const uint32_t> indices, Place& place) {
    VmaVirtualAllocationCreateInfo request{};
    request.size = indices.size();
    VkDeviceSize first = 0;
    VmaVirtualAllocation allocation = VK_NULL_HANDLE;
    auto block = std::ranges::find_if(blocks_, [&](const Block& candidate) {
        return vmaVirtualAllocate(candidate.indexSpace, &request, &allocation, &first) == VK_SUCCESS;
    });
    if (block == blocks_.end()) {
        Block created;
        const VkDeviceSize capacity = std::max(blockIndices, request.size);
        created.indices = std::make_unique<Buffer>(device_, capacity * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        VmaVirtualBlockCreateInfo space{};
        space.size = capacity;
        check(vmaCreateVirtualBlock(&space, &created.indexSpace), "create index space");
        blocks_.push_back(std::move(created));
        block = std::prev(blocks_.end());
        check(vmaVirtualAllocate(block->indexSpace, &request, &allocation, &first), "place a level of detail");
    }
    place = {static_cast<size_t>(block - blocks_.begin()), VK_NULL_HANDLE, allocation};
    auto staging = std::make_unique<Buffer>(device_, indices.size_bytes(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    staging->write(std::as_bytes(indices));
    const VkBuffer from = staging->handle;
    const VkBuffer target = block->indices->handle;
    const VkBufferCopy copy{0, first * sizeof(uint32_t), indices.size_bytes()};
    uploads_.add(std::move(staging), [from, target, copy](VkCommandBuffer command) {
        vkCmdCopyBuffer(command, from, target, 1, &copy);
        bufferBarrier(command, target, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT, copy.dstOffset, copy.size);
    });
    return {target, static_cast<uint32_t>(first), static_cast<uint32_t>(indices.size()), 0.0F};
}

namespace {

float largestScale2(const glm::mat4& model) {
    return std::max({glm::dot(glm::vec3(model[0]), glm::vec3(model[0])),
        glm::dot(glm::vec3(model[1]), glm::vec3(model[1])), glm::dot(glm::vec3(model[2]), glm::vec3(model[2]))});
}

float largestScale(const glm::mat4& model) { return std::sqrt(largestScale2(model)); }

} // namespace

// Chooses the coarsest level whose error is invisible at the item's distance. Near a switch both levels are
// drawn: the coarser one first blends in over the finer, then the finer out over the coarser, so at every
// moment an opaque surface stands behind the blend and neither its start nor its end is a visible step.
void SceneDraws::pickLevels(size_t index, const Item& item, const DrawMesh& mesh, const DetailView& detail) {
    auto& result = details_[index];
    result = {0, 0, item.overlay, item.late};
    if (mesh.levelCount == 0 || detail.distancePerError <= 0.0F) { return; }
    const float scale = largestScale(item.model);
    // To the nearest point of its box.
    const auto offset = glm::vec3(item.model * glm::vec4(mesh.center, 1.0F)) - detail.eye;
    glm::vec3 apart{0.0F};
    for (int axis = 0; axis < 3; ++axis) {
        const glm::vec3 side{item.model[axis]};
        const float length = glm::length(side);
        if (length > 0.0F) { apart[axis] = std::max(std::abs(glm::dot(offset, side)) / length - mesh.shape[axis] * length, 0.0F); }
    }
    const float distance = glm::length(apart);
    const float reach = scale * detail.distancePerError;
    uint32_t level = 0;
    while (level < mesh.levelCount && distance >= mesh.levels[level].error * reach) { ++level; }
    result.level = result.overlayLevel = static_cast<uint8_t>(level);
    if (!item.solid || item.overlay != 0 || item.late != 0 || item.animated || detail.fade <= 0.0F) { return; }
    const auto blend = [](float share) {
        return static_cast<uint8_t>(std::lround(share * share * (3.0F - 2.0F * share) * 255.0F));
    };
    if (level < mesh.levelCount) {
        const float next = mesh.levels[level].error * reach;
        if (const float start = next * (1.0F - detail.fade); distance > start) {
            result.overlayLevel = static_cast<uint8_t>(level + 1);
            result.overlay = blend((distance - start) / (next - start));
        }
    }
    if (level > 0 && result.overlay == 0) {
        const float last = mesh.levels[level - 1].error * reach;
        if (const float end = last * (1.0F + detail.fade); distance < end) {
            result.overlayLevel = static_cast<uint8_t>(level - 1);
            result.overlay = blend((end - distance) / (end - last));
        }
    }
}

uint32_t SceneDraws::levelFor(const Request& request, uint32_t item, const DrawMesh& mesh) const {
    if (mesh.levelCount == 0) { return 0; }
    if (request.bit == overlayBit) { return details_[item].overlayLevel; }
    if (request.bit >= motionBit) { return details_[item].level; }
    const auto& model = items[item].model;
    const float scale = largestScale(model);
    float depth = glm::dot(request.depthRow, model * glm::vec4(mesh.center, 1.0F));  // Of its nearest corner.
    for (int axis = 0; axis < 3; ++axis) { depth -= std::abs(glm::dot(request.depthRow, model[axis])) * mesh.shape[axis]; }
    const float allowed = depth * request.errorPerDepth / scale;
    uint32_t level = 0;
    while (level < mesh.levelCount && mesh.levels[level].error <= allowed) { ++level; }
    return level;
}

void SceneDraws::cull(const glm::mat4& viewProjection, const DetailView& detail, const ShadowPlan& plan,
    ShadowFrame& shadows) {
    masks_.resize(items.size());
    details_.resize(items.size());
    itemMeshes_.resize(items.size());
    const Frustum camera(viewProjection);
    std::vector<std::pair<uint64_t, Frustum>> spots;
    for (uint32_t slot = 0; slot < spotShadowCount; ++slot) {
        if (shadows.spotLights[slot]) {
            spots.emplace_back(uint64_t{1} << (cascadeCount + slot), Frustum(shadows.spotMatrices[slot]));
        }
    }
    // A mask keeps a bit per map and view and uses the top four itself.
    if (shadowMapCount + faces.size() > 60) { throw std::logic_error("Too many views in one frame"); }
    struct Chunk {
        ShadowPlan::Fronts front{};
        std::array<Layer, shadowMapCount> layers{};
        float reach = 0.0F;  // How far away something in view is.
    };
    std::vector<Chunk> chunks((items.size() + chunkItems - 1) / chunkItems);
    rankMeshes();
    counts_.resize(chunks.size() * meshes.size());
    core::JobSystem::shared().parallelFor(chunks.size(), [&](size_t index) {
        auto& chunk = chunks[index];
        const auto counts = std::span(counts_).subspan(index * meshes.size(), meshes.size());
        std::ranges::fill(counts, 0U);
        for (size_t i = index * chunkItems; i < std::min(items.size(), (index + 1) * chunkItems); ++i) {
            const auto& item = items[i];
            masks_[i] = 0;
            if (!item.visible) { continue; }
            itemMeshes_[i] = item.mesh;
            const auto& mesh = meshes[item.mesh];
            const bool bounded = mesh.half.x >= 0.0F;
            uint64_t maps = 0;
            if (item.castsShadow) {
                maps = plan.mapsTouched(item.model, mesh.center, mesh.half, bounded, item.animated, chunk.front);
                for (const auto& [bit, frustum] : spots) {
                    if (!bounded || frustum.intersects(item.model, mesh.center, mesh.half)) { maps |= bit; }
                }
                const uint64_t key = maps != 0 && !item.animated ? placementKey(mesh.serial, item.model) : 0;
                for (uint64_t rest = maps; rest != 0; rest &= rest - 1) {
                    auto& layer = chunk.layers[static_cast<size_t>(std::countr_zero(rest))];
                    ++(item.animated ? layer.animatedCount : layer.stillCount);
                    layer.stillKey += key;
                }
            }
            const bool seen = !bounded || camera.intersects(item.model, mesh.center, mesh.half);
            if (item.solid && !item.animated) {
                const glm::vec3 center = surrounds.empty() ? glm::vec3(0.0F) : glm::vec3(item.model * glm::vec4(mesh.center, 1.0F));
                const float radius2 = surrounds.empty() ? 0.0F : glm::dot(mesh.half, mesh.half) * largestScale2(item.model);
                for (size_t point = 0; point < surrounds.size(); ++point) {
                    const auto& surround = surrounds[point];
                    const auto offset = center - surround.eye;
                    const float distance2 = glm::dot(offset, offset);
                    const uint64_t first = uint64_t{1} << (shadowMapCount + point * 6);
                    if (!bounded) {
                        maps |= first * 63U;
                        continue;
                    }
                    if (radius2 < surround.least * surround.least * distance2) { continue; }
                    const float radius = std::sqrt(radius2);
                    if (distance2 > (surround.reach + radius) * (surround.reach + radius)) { continue; }
                    // A face's sides lean outwards by 45 degrees.
                    const float slack = radius * 1.4143F;
                    for (int axis = 0; axis < 3; ++axis) {
                        const float side = std::max(std::abs(offset[(axis + 1) % 3]), std::abs(offset[(axis + 2) % 3])) - slack;
                        maps |= offset[axis] >= side ? first << (axis * 2) : 0U;
                        maps |= -offset[axis] >= side ? first << (axis * 2 + 1) : 0U;
                    }
                }
            }
            masks_[i] = maps;
            if (!seen) {
                if (maps != 0) { ++counts[ranks_[item.mesh]]; }
                continue;
            }
            if (bounded) {
                chunk.reach = std::max(chunk.reach, glm::distance(glm::vec3(item.model * glm::vec4(mesh.center, 1.0F)), detail.eye)
                    + glm::length(mesh.half) * largestScale(item.model));
            }
            pickLevels(i, item, mesh, detail);
            masks_[i] |= (item.solid ? cameraBit : 0) | (details_[i].overlay != 0 ? overlayBit : 0)
                | (item.late != 0 ? lateBit : 0) | (item.motion != 0 && item.solid ? motionBit : 0);
            if (masks_[i] != 0) { ++counts[ranks_[item.mesh]]; }
        }
    });
    layers_ = {};
    ShadowPlan::Fronts front{};
    float reach = 0.0F;
    for (const auto& chunk : chunks) {
        reach = std::max(reach, chunk.reach);
        for (size_t layer = 0; layer < layers_.size(); ++layer) {
            layers_[layer].stillKey += chunk.layers[layer].stillKey;
            layers_[layer].stillCount += chunk.layers[layer].stillCount;
            layers_[layer].animatedCount += chunk.layers[layer].animatedCount;
        }
        for (size_t layer = 0; layer < front.size(); ++layer) { front[layer] = std::max(front[layer], chunk.front[layer]); }
    }
    plan.finish(front, shadows);
    shadows.farShadows = plan.hasFar() && reach > cascadeReach * 0.85F;
    sort(chunks.size());
}

void SceneDraws::rankMeshes() {
    const auto sameSource = [](const DrawMesh& mesh, const DrawSource& source) { return mesh.source == source; };
    if (std::ranges::equal(meshes, sortedFor_, sameSource)) { return; }
    sortedMeshes_.resize(meshes.size());
    std::iota(sortedMeshes_.begin(), sortedMeshes_.end(), 0U);
    std::ranges::sort(sortedMeshes_, [&](uint32_t a, uint32_t b) {
        const auto left = sourceOrder(meshes[a].source);
        const auto right = sourceOrder(meshes[b].source);
        return left != right ? left < right : a < b;
    });
    ranks_.resize(meshes.size());
    for (uint32_t i = 0; i < sortedMeshes_.size(); ++i) { ranks_[sortedMeshes_[i]] = i; }
    sortedFor_.clear();
    for (const auto& mesh : meshes) { sortedFor_.push_back(mesh.source); }
}

// A counting sort by mesh; meshes sharing buffers sit next to each other. Every chunk has counted its own items and
// now learns where to put each mesh's, behind those of the chunks before it.
void SceneDraws::sort(size_t chunks) {
    const size_t slots = meshes.size();
    starts_.assign(slots + 1, 0);
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto* counts = counts_.data() + chunk * slots;
        for (size_t slot = 0; slot < slots; ++slot) { starts_[slot + 1] += counts[slot]; }
    }
    std::partial_sum(starts_.begin(), starts_.end(), starts_.begin());
    order_.resize(starts_.back());
    auto next = starts_;
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        auto* places = counts_.data() + chunk * slots;
        for (size_t slot = 0; slot < slots; ++slot) {
            const auto count = places[slot];
            places[slot] = next[slot];
            next[slot] += count;
        }
    }
    core::JobSystem::shared().parallelFor(chunks, [&](size_t index) {
        auto* places = counts_.data() + index * slots;
        for (size_t i = index * chunkItems; i < std::min(items.size(), (index + 1) * chunkItems); ++i) {
            if (masks_[i]) { order_[places[ranks_[itemMeshes_[i]]]++] = static_cast<uint32_t>(i); }
        }
    });
}

void SceneDraws::buildPasses() {
    if (passes_.size() < requests_.size()) { passes_.resize(requests_.size()); }
    core::JobSystem::shared().parallelFor(requests_.size(), [&](size_t index) {
        const auto& request = requests_[index];
        const auto bit = request.bit;
        const auto casters = request.casters;
        std::array<std::vector<uint32_t>, maximumLevels + 1> byLevel;
        auto& pass = passes_[index];
        pass.groups.clear();
        pass.commands.clear();
        pass.visible.clear();
        pass.meshes.clear();
        pass.triangles = 0;
        for (size_t slot = 0; slot < sortedMeshes_.size(); ++slot) {
            const auto& mesh = meshes[sortedMeshes_[slot]];
            for (uint32_t at = starts_[slot]; at < starts_[slot + 1]; ++at) {
                const uint32_t item = order_[at];
                if (!(masks_[item] & bit)) { continue; }
                if (casters != Casters::all && items[item].animated != (casters == Casters::animated)) { continue; }
                // The shaders read the item in the low 24 bits and its blend strength above them.
                if (bit == motionBit) {
                    byLevel[levelFor(request, item, mesh)].push_back(items[item].motion - 1);
                    continue;
                }
                const uint32_t strength = bit == overlayBit ? details_[item].overlay : bit == lateBit ? details_[item].late : 0U;
                byLevel[levelFor(request, item, mesh)].push_back(item | (strength << 24U));
            }
            for (uint32_t level = 0; level <= mesh.levelCount; ++level) {
                auto& list = byLevel[level];
                if (list.empty()) { continue; }
                auto source = mesh.source;
                uint32_t firstIndex = mesh.firstIndex;
                uint32_t indexCount = mesh.indexCount;
                if (level > 0) {
                    const auto& coarse = mesh.levels[level - 1];
                    source.indices = coarse.indices;
                    firstIndex = coarse.firstIndex;
                    indexCount = coarse.indexCount;
                }
                if (pass.groups.empty() || pass.groups.back().source != source) {
                    pass.groups.push_back({source, static_cast<uint32_t>(pass.commands.size()), 0});
                }
                const auto count = static_cast<uint32_t>(list.size());
                pass.commands.push_back({indexCount, count, firstIndex, mesh.vertexOffset,
                    static_cast<uint32_t>(pass.visible.size())});
                pass.meshes.push_back(sortedMeshes_[slot]);
                ++pass.groups.back().commandCount;
                pass.triangles += uint64_t{indexCount / 3} * count;
                pass.visible.insert(pass.visible.end(), list.begin(), list.end());
                list.clear();
            }
        }
    });
    tested_ = {};
    visibleCount_ = 0;
    commandCount_ = 0;
    for (size_t index = 0; index < requests_.size(); ++index) {
        auto& pass = passes_[index];
        for (auto& command : pass.commands) { command.firstInstance += static_cast<uint32_t>(visibleCount_); }
        for (auto& group : pass.groups) { group.firstCommand += static_cast<uint32_t>(commandCount_); }
        visibleCount_ += pass.visible.size();
        commandCount_ += pass.commands.size();
    }
}

const SceneDraws::Tested& SceneDraws::test(size_t index) {
    const auto& pass = passes_[index];
    testedPass_ = index;
    const auto entries = static_cast<uint32_t>(pass.visible.size());
    const auto commands = static_cast<uint32_t>(pass.commands.size());
    if (commands == 0) { return tested_ = {}; }
    const auto first = pass.groups.front().firstCommand;
    tested_ = {pass.commands.front().firstInstance, entries, commands, static_cast<uint32_t>(commandCount_) - first,
        static_cast<uint32_t>(commandCount_) + commands - first};
    visibleCount_ += size_t{2} * entries;
    commandCount_ += size_t{2} * commands;
    return tested_;
}

void SceneDraws::writeTested(std::span<uint32_t> entryCommands, std::span<TestedBounds> bounds) const {
    const auto& pass = passes_[testedPass_];
    size_t entry = 0;
    for (uint32_t index = 0; index < pass.commands.size(); ++index) {
        const auto& mesh = meshes[pass.meshes[index]];
        bool hideable = mesh.half.x >= 0.0F;
        for (uint32_t i = 0; i < pass.commands[index].instanceCount; ++i) {
            // Bones, cloth and springs can reach beyond the bounds.
            hideable = hideable && !items[pass.visible[entry] & 0xFFFFFFU].animated;
            entryCommands[entry++] = index;
        }
        bounds[index] = {glm::vec4(mesh.center, hideable ? 1.0F : -1.0F), glm::vec4(mesh.half, 0.0F)};
    }
}

void SceneDraws::write(std::span<std::byte> visible, std::span<std::byte> commands) const {
    const auto append = [](std::span<std::byte>& target, std::span<const std::byte> source) {
        if (source.empty()) { return; }
        std::memcpy(target.data(), source.data(), source.size());
        target = target.subspan(source.size());
    };
    for (size_t index = 0; index < requests_.size(); ++index) {
        append(visible, std::as_bytes(std::span(passes_[index].visible)));
        append(commands, std::as_bytes(std::span(passes_[index].commands)));
    }
    if (tested_.commandCount == 0) { return; }
    // The GPU counts up the instances of both draws and lists them.
    auto copy = passes_[testedPass_].commands;
    for (auto& command : copy) {
        command.firstInstance += static_cast<uint32_t>(visibleCount_) - 2 * tested_.entryCount - tested_.firstEntry;
        command.instanceCount = 0;
    }
    append(commands, std::as_bytes(std::span(copy)));
    for (auto& command : copy) { command.firstInstance += tested_.entryCount; }
    append(commands, std::as_bytes(std::span(copy)));
}

} // namespace engine::render

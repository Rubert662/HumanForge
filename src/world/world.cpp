#include "world/world.hpp"

#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <random>
#include <stdexcept>

namespace engine::world {

std::string makeUuid() {
    std::random_device random;
    std::array<unsigned char, 16> bytes{};
    for (auto& byte : bytes) {
        byte = static_cast<unsigned char>(random());
    }
    bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0F) | 0x40);
    bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3F) | 0x80);
    constexpr std::string_view digits = "0123456789abcdef";
    std::string uuid;
    uuid.reserve(36);
    for (size_t index = 0; index < bytes.size(); ++index) {
        if (index == 4 || index == 6 || index == 8 || index == 10) {
            uuid.push_back('-');
        }
        uuid.push_back(digits[bytes[index] >> 4]);
        uuid.push_back(digits[bytes[index] & 0x0F]);
    }
    return uuid;
}

namespace {

std::atomic_uint64_t nextWorld = 1;

template<class Number>
Number readNumber(std::string_view field) {
    Number result{};
    const auto parsed = std::from_chars(field.data(), field.data() + field.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size()) {
        throw std::invalid_argument("Invalid entity ID");
    }
    return result;
}

} // namespace

std::string encode(Entity entity) {
    return std::to_string(entity.world) + ":" + std::to_string(entity.index)
        + ":" + std::to_string(entity.generation);
}

Entity decode(std::string_view text) {
    const auto first = text.find(':');
    const auto second = first == text.npos ? text.npos : text.find(':', first + 1);
    if (first == text.npos || second == text.npos) {
        throw std::invalid_argument("Invalid entity ID");
    }
    return {readNumber<uint64_t>(text.substr(0, first)),
        readNumber<uint32_t>(text.substr(first + 1, second - first - 1)),
        readNumber<uint32_t>(text.substr(second + 1))};
}

glm::mat4 Transform::matrix() const {
    auto result = glm::mat4_cast(rotation);
    result[0] *= scale.x;
    result[1] *= scale.y;
    result[2] *= scale.z;
    result[3] = glm::vec4(position, 1.0F);
    return result;
}

World::World() : id_(nextWorld++) {}

World World::clone() const {
    World copy;
    copy.meshRevision_ = meshRevision_;
    copy.slots_ = slots_;
    copy.free_ = free_;
    copy.identity_ = identity_;
    copy.transforms_ = transforms_;
    copy.meshes_ = meshes_;
    copy.lights_ = lights_;
    copy.cameras_ = cameras_;
    copy.uuidIndex_ = uuidIndex_;
    for (auto& slot : copy.slots_) {
        if (slot.parent) { slot.parent->world = copy.id_; }
    }
    for (auto& entry : copy.uuidIndex_) {
        entry.second.world = copy.id_;
    }
    return copy;
}

Entity World::spawn(std::string name, Kind kind, Transform transform, std::string uuid) {
    if (name.empty() || name.size() > 256) {
        throw std::invalid_argument("An entity name must contain 1 to 256 bytes");
    }
    if (uuid.empty()) {
        do {
            uuid = makeUuid();
        } while (uuidIndex_.contains(uuid));
    } else if (uuid.size() > 64 || uuidIndex_.contains(uuid)) {
        throw std::invalid_argument("Entity scene UUID is too long or duplicated");
    }
    if (free_.empty() && slots_.size() == std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Entity capacity is exhausted");
    }
    const bool reused = !free_.empty();
    const uint32_t index = reused ? free_.back() : static_cast<uint32_t>(slots_.size());
    if (!reused) {
        slots_.emplace_back();
    }
    const auto entity = handle(index);
    try {
        transforms_.set(index, transform);
        identity_.set(index, {std::move(name), uuid, kind});
        uuidIndex_.emplace(uuid, entity);
    } catch (...) {
        transforms_.erase(index);
        identity_.erase(index);
        if (!reused) {
            slots_.pop_back();
        }
        throw;
    }
    if (reused) {
        free_.pop_back();
    }
    slots_[index].alive = true;
    return entity;
}

void World::erase(Entity entity) {
    const uint32_t index = require(entity);
    auto& slot = slots_[index];
    ++meshRevision_;
    if (slot.generation < std::numeric_limits<uint32_t>::max()) {
        free_.push_back(index);
        ++slot.generation;
    }
    for (const auto child : identity_.entities()) {
        if (slots_[child].parent == entity) {
            slots_[child].parent.reset();
        }
    }
    uuidIndex_.erase(identity_.find(index)->uuid);
    identity_.erase(index);
    transforms_.erase(index);
    meshes_.erase(index);
    lights_.erase(index);
    cameras_.erase(index);
    slot.parent.reset();
    slot.alive = false;
}

bool World::alive(Entity entity) const {
    return entity.world == id_ && entity.index < slots_.size() && slots_[entity.index].alive
        && slots_[entity.index].generation == entity.generation;
}

size_t World::size() const { return identity_.entities().size(); }

uint32_t World::require(Entity entity) const {
    if (!alive(entity)) {
        throw std::out_of_range("Entity is missing or its ID is stale");
    }
    return entity.index;
}

Entity World::handle(uint32_t index) const { return {id_, index, slots_[index].generation}; }

std::vector<Entity> World::entities() const {
    std::vector<Entity> result;
    result.reserve(size());
    for (const auto index : identity_.entities()) {
        result.push_back(handle(index));
    }
    return result;
}

std::vector<Entity> World::renderables() const {
    std::vector<Entity> result;
    result.reserve(meshes_.entities().size());
    for (const auto index : meshes_.entities()) {
        result.push_back(handle(index));
    }
    return result;
}


std::vector<Entity> World::lights() const {
    auto indices = lights_.entities();
    std::ranges::sort(indices);
    std::vector<Entity> result;
    result.reserve(indices.size());
    for (const auto index : indices) { result.push_back(handle(index)); }
    return result;
}

std::optional<Entity> World::byUuid(std::string_view uuid) const {
    const auto found = uuidIndex_.find(std::string(uuid));
    return found == uuidIndex_.end() ? std::nullopt : std::optional(found->second);
}

const Identity& World::identity(Entity entity) const { return *identity_.find(require(entity)); }
Transform& World::transform(Entity entity) { return *transforms_.find(require(entity)); }
const Transform& World::transform(Entity entity) const { return *transforms_.find(require(entity)); }
const Mesh* World::mesh(Entity entity) const { return meshes_.find(require(entity)); }
const Light* World::light(Entity entity) const { return lights_.find(require(entity)); }
const Camera* World::camera(Entity entity) const { return cameras_.find(require(entity)); }
std::optional<Entity> World::parent(Entity entity) const { return slots_[require(entity)].parent; }

glm::mat4 World::matrix(Entity entity) const {
    glm::mat4 result = transform(entity).matrix();
    for (auto ancestor = parent(entity); ancestor; ancestor = parent(*ancestor)) {
        result = transform(*ancestor).matrix() * result;
    }
    return result;
}

void World::setMesh(Entity entity, Mesh mesh) {
    meshes_.set(require(entity), std::move(mesh));
    slots_[entity.index].meshRevision = ++meshRevision_;
}
void World::setLight(Entity entity, Light light) { lights_.set(require(entity), light); }
void World::setCamera(Entity entity, Camera camera) { cameras_.set(require(entity), camera); }

void World::setParent(Entity child, std::optional<Entity> parentEntity) {
    const auto index = require(child);
    for (auto ancestor = parentEntity; ancestor; ancestor = parent(*ancestor)) {
        if (*ancestor == child) {
            throw std::invalid_argument("An entity cannot be its own ancestor");
        }
    }
    slots_[index].parent = parentEntity;
}

} // namespace engine::world

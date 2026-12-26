#pragma once


#include <glm/mat4x4.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::world {

struct Entity {
    uint64_t world = 0;
    uint32_t index = 0;
    uint32_t generation = 0;
    bool operator==(const Entity&) const = default;
};

std::string encode(Entity entity);
std::string makeUuid();
Entity decode(std::string_view text);

enum class Kind { entity, mesh, light, camera };
enum class LightShape { directional, point, spot };

struct Transform {
    glm::vec3 position{};
    glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
    glm::vec3 scale{1.0F};
    glm::mat4 matrix() const;
};

struct Identity {
    std::string name;
    std::string uuid;
    Kind kind = Kind::entity;
};

// Playback of one of a skinned mesh asset's clips. Changing the clip crossfades from the previous one.
// Clips from another file, retargeted onto the mesh's humanoid skeleton (assets::retargetClip).
struct AnimationSource {
    std::string asset;  // A glTF or GLB with a skinned humanoid and clips, e.g. from tools/import-animation.py.
    std::string clip;   // One clip of that file; empty takes them all.
    std::string as;     // The name the clip plays under; empty keeps its own.
    bool operator==(const AnimationSource&) const = default;
};

// Jiggle or trailing motion on one bone (assets::SpringBone).
struct SpringBoneSettings {
    std::string bone;
    float stiffness = 120.0F;
    float damping = 9.0F;
    float length = 0.1F;
    float limit = 0.5F;
    bool operator==(const SpringBoneSettings&) const = default;
};

// Automatic blinking: the named blend shapes close and reopen every few seconds, at varied intervals.
struct BlinkSettings {
    std::vector<std::string> morphs;
    float interval = 4.0F;   // Mean seconds between blinks.
    float duration = 0.16F;  // Seconds from open to closed and back.
    bool operator==(const BlinkSettings&) const = default;
};

struct MeshAnimation {
    std::string clip;          // Empty plays the asset's first clip. Clips from sources win over the asset's own.
    float speed = 1.0F;        // Playback rate; 0 holds the pose.
    bool loop = true;
    bool inPlace = true;       // Removes a locomotion clip's root drift so the entity's transform moves it.
    float blendSeconds = 0.25F;
    std::vector<AnimationSource> sources;
    std::vector<SpringBoneSettings> springBones;
    // Blend-shape weights by name (case, dots, dashes and underscores ignored), for facial expressions.
    std::map<std::string, float> expressions;
    std::optional<BlinkSettings> blink;
    bool operator==(const MeshAnimation&) const = default;
};

struct Mesh {
    std::string asset;
    std::string material;
    glm::vec3 tint{1.0F};
    float emission = 0.0F;  // Light added over the whole surface. Games may set it down to -1: that dims the materials' own glow.
    bool directXNormals = false;
    bool castsShadow = true;
    std::optional<MeshAnimation> animation;
    std::string distantAsset;
    float lodDistance = 0.0F;
    float drawDistance = 0.0F;
    // Measure lodDistance and drawDistance to the nearest point of the mesh's world-space box instead of
    // the entity's origin: terrain tiles and other large meshes authored in world coordinates.
    bool lodFromBounds = false;
    // Seen by no camera, but its shadow falls: the head of someone whose eyes the player looks through.
    bool shadowOnly = false;
};

struct Light {
    LightShape shape = LightShape::directional;
    glm::vec3 color{1.0F};
    float intensity = 2.0F;
    float range = 12.0F;
    float innerDegrees = 20.0F;
    float outerDegrees = 35.0F;
    bool castsShadow = false;
    float sourceRadius = 0.0F;
    float shadowBias = 1.0F;       // Scale on the default depth bias.
    float shadowNormalBias = 1.0F; // Scale on the default texel-sized normal offset.
    float shadowNearPlane = 0.0F;  // Meters; zero picks min(0.04, range / 10).
};

struct Camera {
    float fovYDegrees = 50.0F;
    float nearPlane = 0.05F;
    float farPlane = 200.0F;
};

template<class Component>
class ComponentPool {
public:
    Component& set(uint32_t entity, Component component) {
        if (auto* present = find(entity)) {
            *present = std::move(component);
            return *present;
        }
        if (entity >= sparse_.size()) {
            sparse_.resize(static_cast<size_t>(entity) + 1, missing);
        }
        entities_.push_back(entity);
        try {
            values_.push_back(std::move(component));
        } catch (...) {
            entities_.pop_back();
            throw;
        }
        sparse_[entity] = values_.size() - 1;
        return values_.back();
    }

    void erase(uint32_t entity) {
        if (entity >= sparse_.size() || sparse_[entity] == missing) {
            return;
        }
        const size_t index = sparse_[entity];
        if (index != values_.size() - 1) {
            values_[index] = std::move(values_.back());
            entities_[index] = entities_.back();
            sparse_[entities_[index]] = index;
        }
        values_.pop_back();
        entities_.pop_back();
        sparse_[entity] = missing;
    }

    Component* find(uint32_t entity) {
        return const_cast<Component*>(std::as_const(*this).find(entity));
    }

    const Component* find(uint32_t entity) const {
        if (entity >= sparse_.size() || sparse_[entity] == missing) {
            return nullptr;
        }
        return &values_[sparse_[entity]];
    }

    const std::vector<uint32_t>& entities() const { return entities_; }

private:
    static constexpr size_t missing = std::numeric_limits<size_t>::max();
    std::vector<size_t> sparse_;
    std::vector<uint32_t> entities_;
    std::vector<Component> values_;
};

class World {
public:
    World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;
    World(World&&) = default;
    World& operator=(World&&) = default;
    World clone() const;

    Entity spawn(std::string name, Kind kind, Transform transform = {}, std::string uuid = {});
    void erase(Entity entity);
    bool alive(Entity entity) const;
    size_t size() const;
    std::vector<Entity> entities() const;
    std::vector<Entity> renderables() const;
    std::vector<Entity> lights() const;  // In entity order.
    std::optional<Entity> byUuid(std::string_view uuid) const;

    const Identity& identity(Entity entity) const;
    Transform& transform(Entity entity);
    const Transform& transform(Entity entity) const;
    const Mesh* mesh(Entity entity) const;
    // Changes whenever any mesh component is set or removed; one entity's value when its own is set.
    uint64_t meshRevision() const { return meshRevision_; }
    uint64_t meshRevision(Entity entity) const { return slots_[require(entity)].meshRevision; }
    const Light* light(Entity entity) const;
    const Camera* camera(Entity entity) const;
    std::optional<Entity> parent(Entity entity) const;
    glm::mat4 matrix(Entity entity) const;

    void setMesh(Entity entity, Mesh mesh);
    void setLight(Entity entity, Light light);
    void setCamera(Entity entity, Camera camera);
    void setParent(Entity child, std::optional<Entity> parent);

private:
    struct Slot {
        uint32_t generation = 1;
        bool alive = false;
        std::optional<Entity> parent;
        uint64_t meshRevision = 0;
    };

    uint32_t require(Entity entity) const;
    Entity handle(uint32_t index) const;
    uint64_t id_;
    uint64_t meshRevision_ = 1;
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_;
    ComponentPool<Identity> identity_;
    ComponentPool<Transform> transforms_;
    ComponentPool<Mesh> meshes_;
    ComponentPool<Light> lights_;
    ComponentPool<Camera> cameras_;
    std::unordered_map<std::string, Entity> uuidIndex_;
};

} // namespace engine::world

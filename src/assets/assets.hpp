#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_precision.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::assets {

struct Path {
    std::filesystem::path file;
    std::filesystem::path root;
};

class Mounts {
public:
    Mounts(std::filesystem::path project, std::filesystem::path polyHaven);
    Path resolve(std::string_view id, bool writable = false) const;

private:
    std::filesystem::path project_;
    std::filesystem::path polyHaven_;
};

struct Image {
    uint32_t width;
    uint32_t height;
    std::vector<std::byte> rgba;
    bool once = false;     // Nobody reads it again once the graphics card has it: its bytes are let go then.
    bool shrinks = false;  // For interfaces: drawn at many sizes, so it is uploaded with smaller copies of itself.
};

struct Environment {
    uint32_t width;
    uint32_t height;
    std::vector<float> rgba;
};

struct ColorLut {
    uint32_t size = 0;
    glm::vec3 domainMin{0.0F};
    glm::vec3 domainMax{1.0F};
    std::vector<glm::vec3> samples;
};

struct Material {
    glm::vec4 baseColor{1.0F};
    float roughness = 0.8F;
    float metallic = 0.0F;
    float normalScale = 1.0F;
    float occlusionStrength = 1.0F;
    float alphaCutoff = 0.0F;
    bool directXNormals = false;
    bool gltfMetalRough = false;
    bool polyHavenArm = false;
    float clearcoat = 0.0F;            // KHR_materials_clearcoat factor.
    float clearcoatRoughness = 0.0F;
    glm::vec3 sheenColor{0.0F};        // KHR_materials_sheen.
    float sheenRoughness = 0.0F;
    float dielectricF0 = 0.04F;        // From KHR_materials_ior and KHR_materials_specular.
    // Road-sign film, number plates, reflective tape: how strongly local lights are sent back to where they came
    // from, 0 to 1 (extras "chatengine_retroreflection"). Such a material has no sheen.
    float retroreflection = 0.0F;
    glm::vec3 emissive{0.0F};          // Emissive factor times KHR_materials_emissive_strength.
    // Special shading, from a glTF material's extras {"chatengine_surface": "skin" | "hair" | "eye"}: skin scatters
    // light under the surface; hair is strand ribbons with anisotropic highlights and soft dithered edges.
    enum class Surface : uint8_t { standard, skin, hair, glass, foliage, eye } surface = Surface::standard;
    // Skin only: strength of the engine's shared pore and micro-relief detail (extras "chatengine_skin_detail",
    // 0-4). Per texel it is scaled by the metal-rough texture's blue channel, which skin uses as pore density.
    float skinDetail = 1.0F;
    // Eye: a wet cornea bulging over a refracted iris. The eyeball is mapped straight from the front with the pupil
    // at (0.5, 0.5); this is the iris's radius in UV (extras "chatengine_eye_iris").
    float eyeIris = 0.146F;
    float skinSweat = 0.0F;  // Skin: a damp film and fine beads, 0 dry to 1 drenched (extras "chatengine_skin_sweat").
    // Fabric: the yarn structure the engine draws at true scale over the baked textures (extras
    // "chatengine_fabric": "jersey" | "rib" | "interlock" | "fleece" | "twill" | "plain" | "leather"), the metres
    // one tile of it spans on the garment ("chatengine_fabric_tile") and its relief strength
    // ("chatengine_fabric_detail", 0-4). Yarns are finer than any texture a garment can carry, so exporters bake
    // colour, seams and folds and leave the weave to this tile.
    enum class Weave : uint8_t { none, jersey, rib, interlock, fleece, twill, plain, leather } weave = Weave::none;
    float weaveTile = 0.0064F;
    float weaveDetail = 1.0F;
    // Garments: how this material's cloth behaves (extras "chatengine_cloth_stretch", "_bend", "_damping",
    // "_drive"): link stiffness against stretching and bending (0-1), the share of velocity lost per 60 Hz step,
    // and drive, the share of the way back to the skinned (draped) shape taken per step, which keeps baked folds.
    struct ClothBehaviour {
        float stretch = 1.0F;
        float bend = 0.25F;
        float damping = 0.035F;
        float drive = 0.0F;
    } cloth;
    std::shared_ptr<Image> albedo;
    std::shared_ptr<Image> emissiveMap;
    std::shared_ptr<Image> roughnessMap;
    std::shared_ptr<Image> metallicMap;
    std::shared_ptr<Image> occlusion;
    std::shared_ptr<Image> normal;
    std::shared_ptr<Image> displacement;
    float armHeightScale = 0.0F; // Peak-to-valley relief in UV units, packed in metallic-roughness alpha.
    // Optional game surface hook inputs. One sRGB color and two linear data textures.
    std::array<std::shared_ptr<Image>, 3> surfaceLayers{};
};

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 color{1.0F};
    glm::vec4 tangent{1.0F, 0.0F, 0.0F, 1.0F};
    uint32_t material;
    // Skinned meshes only: four palette entries and their weights (summing to one). Static meshes keep zeros.
    glm::u16vec4 joints{0};
    glm::vec4 weights{0.0F};
    // Garments: how far cloth simulation may move this vertex from its skinned position, in metres (glTF
    // attribute _CLOTH_MAX_DISTANCE). Zero pins it.
    float cloth = 0.0F;
    // Row of this vertex in the mesh's morph targets, or none when no target moves it.
    uint32_t morph = UINT32_MAX;
};

// A blend shape: offsets of the vertices it moves, by morph row, in the mesh's bind space.
struct MorphTarget {
    std::string name;
    std::vector<std::pair<uint32_t, glm::vec3>> offsets;
    std::vector<glm::vec3> tilts;  // By offset, how the surface's normal changes with it; empty: it stays.
};
// The sum of a mesh's blend shapes by row, as skinning wants it: the offset, and the normal's change packed into w.
void sumMorphs(std::span<const MorphTarget> morphs, uint32_t rows, std::span<const float> weights, std::vector<glm::vec4>& out);

// A node of an animated hierarchy. Rest values are the glTF node's own TRS.
struct SkeletonNode {
    std::string name;
    int32_t parent = -1;
    glm::vec3 translation{0.0F};
    glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
    glm::vec3 scale{1.0F};
};

// Every node of the file that a skinned vertex depends on, parents before children, plus the skinning
// palette: each entry deforms by its node's world matrix times its inverse bind matrix.
struct Skeleton {
    std::vector<SkeletonNode> nodes;
    std::vector<uint32_t> paletteNodes;
    std::vector<glm::mat4> inverseBind;
    int32_t find(std::string_view name) const;
};

struct AnimationChannel {
    enum class Target : uint8_t { translation, rotation, scale };
    uint32_t node = 0;
    Target target = Target::translation;
    bool step = false;
    std::vector<float> times;
    std::vector<glm::vec4> values;  // xyz for translation and scale, xyzw quaternions for rotation.
};

struct AnimationClip {
    std::string name;
    float duration = 0.0F;
    std::vector<AnimationChannel> channels;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Material> materials;
    // glTF material features present in the file that the renderer does not shade yet.
    std::vector<std::string> unsupportedMaterialFeatures;
    bool glassOnly = false;  // Separate static glazing uses the nearest-surface late pass.
    // Present when the file is skinned; vertices then sit in bind pose and carry joints and weights.
    std::shared_ptr<const Skeleton> skeleton;
    std::vector<AnimationClip> animations;
    // Blend shapes (glTF morph targets, or "_MORPH_<name>" vector attributes) and the number of morph rows:
    // vertices that any target moves.
    std::vector<MorphTarget> morphs;
    uint32_t morphRows = 0;
    // Skinned meshes may say what each vertex turns about where bones meet (centre of rotation, Le and Hodgins 2016):
    // the skin then turns there instead of being averaged through the joint, and keeps its volume. One per vertex, or none.
    std::vector<glm::vec3> centres;
};

// Baked irradiance probes on a regular grid. Coefficients are L2 spherical-harmonic irradiance in the
// same basis as the global environment, so the mesh shader evaluates both the same way.
inline constexpr uint32_t probeShCoefficients = 9;
inline constexpr uint32_t maximumProbeLayers = 4;
inline constexpr uint32_t probeVisibilitySize = 8; // Octahedral distance tile per probe, in texels.

struct ProbeVolume {
    glm::vec3 minimum{0.0F};
    glm::vec3 spacing{1.0F};
    glm::uvec3 counts{0};
    // Layer 0 holds every light outside the switchable groups; layer g holds group g's light alone, so
    // the renderer can scale each group's bounce by its current brightness.
    uint32_t layers = 1;
    std::vector<float> layerReference;  // Summed light intensity of each layer's group when baked.
    std::vector<glm::vec3> irradiance; // probeShCoefficients per probe, layer by layer.
    std::vector<glm::vec2> visibility; // Mean distance and mean squared distance, probeVisibilitySize^2 per probe.
    std::vector<uint8_t> valid;        // Zero for probes buried inside geometry.

    uint32_t count() const { return counts.x * counts.y * counts.z; }
};

ProbeVolume readProbes(const std::filesystem::path& file);
void writeProbes(const std::filesystem::path& file, const ProbeVolume& volume);

// A baked reflection capture: one equirectangular HDR panorama (same mapping as environments) per probe
// layer, seen from a single point. The renderer prefilters it and box-projects lookups into it.
struct ReflectionCapture {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
    std::vector<float> layerReference;  // Each layer's group intensity at bake time, as in ProbeVolume.
    std::vector<glm::vec3> radiance;    // Layer-major, rows top to bottom.
};

ReflectionCapture readReflection(const std::filesystem::path& file);
void writeReflection(const std::filesystem::path& file, const ReflectionCapture& capture);

class GltfImages;

class Store {
public:
    explicit Store(Mounts mounts);
    const Mounts& mounts() const { return mounts_; }
    std::shared_ptr<const Mesh> mesh(const std::string& id);
    // Loads every listed mesh and material that is not cached yet, in parallel on the engine's job system.
    // Afterwards mesh() and material() return them at once. A failure throws the first failing asset's error
    // (meshes before materials, each in list order); assets that did load are kept.
    void prefetch(const std::vector<std::string>& meshIds,
        const std::vector<std::pair<std::string, bool>>& materialIds);
    std::shared_ptr<const Material> material(const std::string& id, bool directX = false);
    std::shared_ptr<const Environment> environment(const std::string& id);
    std::shared_ptr<const ColorLut> colorLut(const std::string& id, bool refresh = false);
    std::shared_ptr<const ProbeVolume> probes(const std::string& id, bool refresh = false);
    void storeProbes(const std::string& id, std::shared_ptr<const ProbeVolume> volume);
    std::shared_ptr<const ReflectionCapture> reflection(const std::string& id);
    void storeReflection(const std::string& id, std::shared_ptr<const ReflectionCapture> capture);

private:
    Mounts mounts_;
    std::shared_ptr<GltfImages> gltfImages_;
    std::unordered_map<std::string, std::shared_ptr<const Mesh>> meshes_;
    std::array<std::unordered_map<std::string, std::shared_ptr<const Material>>, 2> materials_;
    std::unordered_map<std::string, std::shared_ptr<const Environment>> environments_;
    std::unordered_map<std::string, std::shared_ptr<const ColorLut>> colorLuts_;
    std::unordered_map<std::string, std::shared_ptr<const ProbeVolume>> probes_;
    std::unordered_map<std::string, std::shared_ptr<const ReflectionCapture>> reflections_;
};

std::filesystem::path contained(const std::filesystem::path& root, const std::filesystem::path& file);
std::vector<std::byte> readFile(const std::filesystem::path& file, size_t limit);
std::string utf8(const std::filesystem::path& path);
std::filesystem::path fromUtf8(std::string_view path);
std::shared_ptr<Image> decodeImage(std::span<const std::byte> contents);
double writePng(const std::filesystem::path& path, uint32_t width, uint32_t height,
    std::span<const std::byte> rgba);
Mesh importGltf(const Path& path, GltfImages* sharedImages = nullptr);
Mesh importLegacy(const Path& path);
// Merges identical vertices and reorders triangles and vertices for the GPU caches. Lossless.
void optimizeMesh(Mesh& mesh);

} // namespace engine::assets

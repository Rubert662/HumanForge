#pragma once

#include "assets/assets.hpp"
#include "world/grass.hpp"
#include "world/realism.hpp"
#include "render/frame/gpu_simulation.hpp"
#include "ui/draw_list.hpp"
#include "water/surface.hpp"

#include <volk.h>

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <cstddef>
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace engine::atmosphere {
class Convection;
}


namespace engine::render {

struct RendererConfig {
    std::filesystem::path shaders;
    bool validation = true;
    std::span<const char* const> extensions;
    std::function<VkSurfaceKHR(VkInstance)> createSurface;
    std::function<std::unique_ptr<GpuSimulation>(const Device&, const std::filesystem::path&, uint32_t)> createSimulation{};
};

struct RenderedFrame {
    bool rendered = false;
    VkExtent2D extent{};
    std::vector<std::byte> rgba;
    std::optional<float> meteredGain{};
};

struct ValidationStats {
    unsigned warnings;
    unsigned errors;
};

// probe renders HDR radiance with signed hit distance in alpha and reads back half floats for probe baking.
enum class View { color, depth, normal, albedo, material, wireframe, shadow, localShadow, probe };
inline constexpr size_t viewCount = static_cast<size_t>(View::probe) + 1;

struct CameraView {
    glm::vec3 position{2.5F, 1.8F, 3.4F};
    glm::vec3 target{0.0F};
    glm::vec3 up{0.0F, 1.0F, 0.0F};
    float fovYDegrees = 48.0F;
    float nearPlane = 0.05F;
    float farPlane = 100.0F;
};

struct LocalLight {
    glm::vec4 positionRange;
    glm::vec4 radiance;
    glm::vec4 directionOuter;
    glm::vec4 cone;
    // Depth bias scale, normal-offset scale, shadow near plane in meters, shadow strength (set by the renderer).
    glm::vec4 shadow{1.0F, 1.0F, 0.04F, 0.0F};
};

// Drawn at once; more lights than this in view lose the least important ones.
inline constexpr uint32_t maxLocalLights = 1024;

// A grid of light probes that the renderer keeps up to date by itself.
struct LiveVolume {
    glm::vec3 minimum{0.0F};
    glm::vec3 spacing{1.0F};
    glm::uvec3 counts{2};
    bool operator==(const LiveVolume&) const = default;
};

inline constexpr size_t maximumReflections = 8;

// A local reflection capture: replaces environment reflections inside its box, with lookups box-projected
// from the capture position. Layers are weighted like probe layers.
struct LocalReflection {
    std::shared_ptr<const assets::ReflectionCapture> capture;
    glm::vec3 position{0.0F};
    glm::vec3 minimum{0.0F};
    glm::vec3 maximum{0.0F};
    float fade = 0.3F;  // Metres around the box over which it gives way to what lies beneath.
    glm::vec4 weights{1.0F, 0.0F, 0.0F, 0.0F};
};

// Air that the scene's lights shine through, see volumetrics.hpp.
struct VolumetricFog {
    float density = 0.0F;     // The share of light lost per metre; zero skips it.
    float anisotropy = 0.5F;  // -1 to 1: scatters light back, evenly or onward.
    float height = 0.0F;      // It thins out above this height in metres, by the falloff per metre.
    float falloff = 0.0F;
    glm::vec3 color{1.0F};
    float distance = 100.0F;  // How far from the camera it reaches.
};

struct SceneLight {
    glm::vec3 toLight{0.45F, 0.85F, 0.55F};
    glm::vec3 radiance{0.8F};
    std::shared_ptr<const assets::Environment> environment;
    bool excludeEnvironmentSun = false;
    std::vector<LocalLight> local;
    std::vector<uint64_t> localIds;  // Names each local light across frames.
    std::shared_ptr<const assets::Environment> indirectEnvironment;
    float indirectIntensity = 1.0F;
    float contactOcclusionRadius = 0.0F;
    float bounceIntensity = 0.0F;  // Light bounced between surfaces on screen; zero skips it.
    float bounceDistance = 4.0F;
    float screenReflections = 0.0F;  // Strength of reflections of what is on screen; zero skips them.
    float screenReflectionDistance = 60.0F;
    VolumetricFog volume;
    // Screen-space shadowing toward the dominant local light, from zero (off) to one.
    float contactShadowStrength = 0.0F;
    // Square shadow map sizes for the sun cascades and for each spot or point-light face.
    uint32_t shadowResolution = 1024;
    uint32_t localShadowResolution = 1024;
    float shadowDistance = 1200.0F;  // How far from the camera the sun casts shadows, in metres.
    std::shared_ptr<const assets::ProbeVolume> probes;
    std::optional<LiveVolume> liveProbes;  // Starts from `probes`, if given, and then follows the scene.
    float probeIntensity = 1.0F;
    glm::vec4 probeWeights{1.0F, 0.0F, 0.0F, 0.0F}; // Scale on each probe layer.
    std::vector<LocalReflection> reflections;  // At most maximumReflections, each over those before it.
    world::Realism realism;
};

struct ColorSettings {
    bool live = false;     // A capture that must look like live play: nothing settles, waits or draws in full for it.
    bool temporal = false; // Temporal anti-aliasing; needs consecutive frames, so captures leave it off.
    float exposure = 1.7F;
    float bloom = 0.15F;
    float ao = 1.0F;
    float saturation = 1.0F;
    glm::vec3 whiteBalance{1.0F};
    bool autoExposure = false;
    bool sky = false;
    bool proceduralSky = false;
    bool clouds = false;
    float cloudCoverage = 0.54F;
    float cloudBase = 12.0F;
    float cloudTop = 23.5F;
    glm::vec4 cloudTravel{0.0F};  // Drift (m) and wind (m/s) of a noise layer (world::Effects).
    glm::vec2 cloudChange{0.0F};  // Its morph and the strength of its shadows.
    float cirrus = 0.0F;         // world::Effects::cirrus.
    bool cloudPhysics = false;
    float cloudHumidity = .84F;
    float cloudHeat = 280.F;
    float fogDensity = 0.0F;
    float fogFalloff = 0.1F;
    glm::vec4 fogTint{0.0F};  // w: how much of the haze's colour it makes up.
    glm::vec3 weather{0.0F};  // Wetness, puddles and rain (world::Effects).
    glm::vec4 skySun{0.0F};   // The living sky (world::Effects); w: its strength, zero without it.
    glm::vec3 skyTint{1.0F};  // world::Effects.
    glm::vec3 nightZenith{0.0F};
    glm::vec3 nightHorizon{0.0F};
    glm::vec3 groundColor{0.0F};
    float time = 0.0F;
    glm::vec3 emitter{0.0F};
    glm::vec3 particleColor{0.30F, 0.68F, 1.0F};
    float particleStrength = 0.0F;
    std::shared_ptr<const assets::ColorLut> colorLut;
    float lutStrength = 1.0F;
    const ui::DrawList* overlay = nullptr;
    float exposureLowPercentile = 0.10F;
    float exposureHighPercentile = 0.90F;
    float exposureCompensation = 0.0F;     // Automatic exposure bias, stops.
    float minimumExposureStops = -2.321928F;  // Automatic exposure gain limits, stops.
    float maximumExposureStops = 2.321928F;
    // Seconds since the previous live frame for eye adaptation; zero meters each frame on its own.
    float adaptationSeconds = 0.0F;
    float adaptToLight = 3.0F;
    float adaptToDark = 1.0F;
    float skyShare = 1.0F;                 // How much sky counts in metering.
    // Grade (world::ColorGrade explains each field). The defaults leave the image unchanged.
    uint32_t toneMapper = 0;                        // 0 ACES, 1 AgX, 2 GT, 3 Khronos PBR Neutral.
    glm::vec4 toneCurve{1.33F, 1.0F, 0.22F, 0.4F};  // GT toe, shoulder, linear start, linear length.
    float blackPoint = 0.0F;
    float contrast = 1.0F;
    float vibrance = 0.0F;
    float temperature = 6500.0F;
    float tint = 0.0F;
    glm::vec3 lift{0.0F};
    glm::vec3 gamma{1.0F};
    glm::vec3 gain{1.0F};
    const water::Surface* water = nullptr;
    const world::Grass* grass = nullptr;
    // Simulated clouds, owned by the world; null draws the noise layer.
    atmosphere::Convection* convection = nullptr;
    std::shared_ptr<const assets::Environment> waterProbe;
    std::shared_ptr<const assets::Environment> waterSurfaceProbe;
    bool caustics = true;
    bool antiAliasing = true;
    // Share of the output resolution to draw the scene at; temporal anti-aliasing rebuilds the rest over a
    // few frames. With a GPU budget in milliseconds the renderer picks the share itself.
    float renderScale = 1.0F;
    float gpuBudgetMs = 0.0F;
    // Automatic levels of detail: the largest error in pixels they may show (zero: always full detail) and
    // the share of a switch distance over which neighboring levels blend.
    float detailError = 0.0F;
    float detailFade = 0.0F;
    // Skips objects hidden behind others. The picture is the same, but which of two surfaces in exactly the
    // same place wins may differ from frame to frame, so single captures leave it off.
    bool occlusion = false;
    glm::vec4 glazingCenter{0.0F};
    glm::vec4 glazingAcross{0.0F};
    glm::vec4 glazingUp{0.0F};
};

struct DrawObject {
    glm::mat4 model{1.0F};
    glm::vec3 tint{1.0F};
    std::shared_ptr<const assets::Mesh> mesh;
    std::shared_ptr<const assets::Material> material;
    float emission = 0.0F;
    bool castsShadow = true;
    bool visible = true;  // False keeps the object's place in the list without drawing it.
    // Fading, from zero to one. overlayMesh (null: the cube) blends over the object's own mesh by `overlay`.
    // `late` blends the object over the finished scene, and over its opaque self unless solid is false.
    std::shared_ptr<const assets::Mesh> overlayMesh;
    float overlay = 0.0F;
    float late = 0.0F;
    bool solid = true;
    float shadow = 1.0F;  // Size its shadow has shrunk to. overlayMesh casts none.
    // Skinned meshes: the pose's palette (asset::Skeleton order) and a stable id per animated instance.
    std::shared_ptr<const std::vector<glm::mat4>> palette;
    uint64_t instance = 0;
    // Cloth: offsets of vertices clothFirst onward, added after skinning. Must outlive the frame's draw call.
    std::span<const glm::vec4> clothOffsets;
    uint32_t clothFirst = 0;
    // Blend shapes: the summed offset of each morph row (assets::Vertex::morph), added before skinning.
    std::span<const glm::vec4> morphOffsets;
};

struct FrameTiming {
    uint64_t frame;
    double cpuMs;  // Work only: waits on the GPU and the swapchain are in blockedMs.
    double gpuMs;
    std::array<double, 12> passes{};
    bool cloudHistory = false;
    double blockedMs = 0.0;
    float renderScale = 1.0F;    // Share of the output resolution the scene was drawn at.
    double recordMs = 0.0;       // The part of cpuMs spent recording commands.
    uint32_t drawCalls = 0;      // Main, prepass and shadow draws together.
    uint64_t triangles = 0;
};

class Renderer {
public:
    explicit Renderer(RendererConfig config);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    RenderedFrame draw(VkExtent2D extent, float angle, bool readback, bool antiAliasing = true);
    RenderedFrame drawScene(VkExtent2D extent, const CameraView& camera, const SceneLight& light,
        std::span<const DrawObject> objects, View view, bool readback, const ColorSettings& color = {});
    void reloadShaders(std::filesystem::path replacement);
    std::vector<FrameTiming> timings() const;
    // The last frame's time blocked waiting for the GPU or the swapchain, and the newest measured GPU time.
    double lastBlockedMs() const;
    double lastGpuMs() const;
    void waitIdle() const;
    // Waits for the levels of detail of every mesh drawn so far.
    void finishLevels();
    // Frees what meshes took up on the GPU, for good: call it once nothing will draw them. Skinned ones stay.
    void release(std::vector<std::shared_ptr<const assets::Mesh>> meshes);
    std::string_view deviceName() const;
    ValidationStats validationStats() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace engine::render

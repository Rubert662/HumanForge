#pragma once

#include "water/surface.hpp"
#include "world/world.hpp"
#include "world/grass.hpp"
#include "world/realism.hpp"

#include <nlohmann/json.hpp>

namespace engine::world {

struct Effects {
    bool clouds = false;
    float coverage = 0.54F;
    float cloudBase = 12.0F;
    float cloudTop = 23.5F;
    // Simulate moist convection for the clouds instead of a noise layer.
    // How a noise layer travels, for games that make their own weather. Set each frame, never saved: `cloudDrift` is how
    // far it has come (x, z, metres), `cloudWind` the wind that carries it (m/s; it also leans the foliage), `cloudMorph`
    // how far its shapes have changed, `cloudShadows` how dark its shadows on the ground are (0 none, 1 full).
    // With cloudWind zero the layer drifts slowly along x as it always has.
    glm::vec2 cloudDrift{0.0F};
    glm::vec2 cloudWind{0.0F};
    float cloudMorph = 0.0F;
    float cloudShadows = 0.0F;
    float cirrus = 0.0F;         // Thin ice cloud high above the noise layer: 0 none, 1 streaks over most of the sky.
    bool cloudPhysics = false;
    float cloudHumidity = .84F;  // relative humidity near the ground
    float cloudHeat = 280.F;     // peak sensible heat flux, W/m^2
    float cloudTimeScale = 1.F;  // simulated cloud seconds per world second
    float fogDensity = 0.0F;
    float fogFalloff = 0.1F;     // Share by which the haze thins out per metre of height.
    glm::vec3 fogTint{};         // Colour the haze leans toward, away from the sky's own,
    float fogTintShare = 0.0F;   // by this much.
    bool proceduralSky = false;  // Draw the engine's own sky instead of the environment image.
    float particles = 0.0F;
    glm::vec3 emitter{};
    glm::vec3 particleColor{0.30F, 0.68F, 1.0F};
    float wetness = 0.0F;        // How wet the outdoors is: darker, smoother surfaces.
    float puddles = 0.0F;        // Share of level ground under standing water.
    float rain = 0.0F;           // Falling rain: streaks in the air and ripples in the puddles.
    // A sky that follows a real sun: its colour, the light it sheds and the clouds' light come from where the sun
    // stands, also below the horizon. Games set it each frame; without a strength the sun light's own colour rules.
    glm::vec3 skySun{0.0F, 1.0F, 0.0F};
    float skySunStrength = 0.0F;
    glm::vec3 skyTint{1.0F};     // What the sky's light is multiplied by on surfaces: warmer where sunlit walls and ground share in it.
    glm::vec3 nightZenith{};     // The sky's own light once the sun is gone,
    glm::vec3 nightHorizon{};    // with the glow of the town along its edge.
    glm::vec3 groundColor{0.16F, 0.17F, 0.12F}; // What the ground throws back up.
};

struct Glazing {
    glm::vec3 center;
    glm::vec3 across;
    glm::vec3 up;
    float halfWidth;
    float halfHeight;
    float reflectivity;
};

// A box of irradiance probes on a regular grid, baked with lighting.bakeProbes into the data file.
// A group of lights (and emissive meshes) baked into its own probe layer, named by entity name.
// Its bounce light scales with the group's lights' current intensity, so switching them off darkens it.
struct ProbeLayer {
    std::string name;
    std::vector<std::string> members;
};

// A reflection capture taken at `position` and box-projected onto the box [minimum, maximum] (usually
// the room's walls). Baked with lighting.bakeReflections; it uses the probe layers for switchable lights.
struct ReflectionProbe {
    glm::vec3 position;
    glm::vec3 minimum;
    glm::vec3 maximum;
    std::string data;
    float fade = 0.3F;  // Metres around the box over which it gives way to larger boxes or the environment.
};

struct LightProbes {
    glm::vec3 minimum;
    glm::vec3 maximum;
    float spacing = 0.4F;
    std::string data;
    float intensity = 1.0F;
    bool live = false;  // Follow the scene's lights and geometry. The data is then optional: where they start.
    std::vector<ProbeLayer> layers; // At most three switchable groups.
    std::vector<ReflectionProbe> reflections;  // At most eight. Smaller boxes lie over larger ones.

    glm::uvec3 counts() const;
    // Per-axis spacing, at most `spacing`, that puts the first and last probe layers on the box faces.
    glm::vec3 gridSpacing() const;
};

// The scene's color grade, applied in this order: exposure, white balance, contrast, saturation and
// vibrance (scene-linear), tone mapping, black point, then lift/gamma/gain (display-encoded), then the LUT.
struct ColorGrade {
    std::string lut;
    float strength = 1.0F;
    std::string toneMapper = "aces"; // "aces" (fitted ACES), "agx", "gt" (toe, linear section, shoulder) or
                                     // "neutral" (Khronos PBR Neutral, as Blender's neutral view).
    float toe = 1.33F;               // gt: toe power; above one presses shadows toward black.
    float shoulder = 1.0F;           // gt: peak output level.
    float linearStart = 0.22F;       // gt: input level where the linear section starts.
    float linearLength = 0.4F;       // gt: length of the linear section.
    float blackPoint = 0.0F;         // Display level, after tone mapping, that becomes black.
    float temperature = 6500.0F;     // White balance in kelvin (Bradford): lower is cooler, higher is warmer.
    float tint = 0.0F;               // -1 (green) to 1 (magenta).
    float contrast = 1.0F;           // Power around 18% grey, before tone mapping.
    float saturation = 1.0F;
    float vibrance = 0.0F;           // Extra saturation that spares already saturated colors.
    glm::vec3 lift{0.0F};            // Shadow offset per channel.
    glm::vec3 gamma{1.0F};           // Midtone power per channel.
    glm::vec3 gain{1.0F};            // Highlight scale per channel.
    bool operator==(const ColorGrade&) const = default;
};

struct ExposureSettings {
    float multiplier = 1.7F;
    bool automatic = false;
    float lowPercentile = 0.10F;
    float highPercentile = 0.90F;
    float compensation = 0.0F;       // Automatic exposure bias in stops.
    float minimumStops = -2.321928F;    // Automatic exposure gain limits in stops; a lower minimum lets night stay dark.
    float maximumStops = 2.321928F;
    // Eye adaptation for automatic exposure, as rates per second of an exponential approach in stops:
    // toward brighter scenes (exposure falling) and toward darker ones. Zero adapts at once.
    float adaptToLight = 3.0F;
    float adaptToDark = 1.0F;
    float skyShare = 1.0F;              // How much sky counts in metering; less exposes for what stands on the ground.
    bool operator==(const ExposureSettings&) const = default;
};

// Levels of detail. Meshes get coarser versions by themselves, drawn where their error stays below
// pixelError pixels (0: always full detail). fade is the share of a switch or draw distance over which
// meshes blend instead of popping (0: they pop).
struct Detail {
    float pixelError = 1.0F;
    float fade = 0.15F;
    bool operator==(const Detail&) const = default;
};

// Light that surfaces on screen cast on others within `distance` metres. Zero intensity turns it off.
struct Bounce {
    float intensity = 0.0F;
    float distance = 4.0F;
    bool operator==(const Bounce&) const = default;
};

// Smooth surfaces reflect what is on screen within `distance` metres, over their reflection captures and the
// environment. Zero intensity turns it off, one replaces the latter fully.
struct ScreenReflections {
    float intensity = 0.0F;
    float distance = 60.0F;
    bool operator==(const ScreenReflections&) const = default;
};

// Fog that shows the beams of the sun and the lights.
struct VolumetricFog {
    float density = 0.0F;  // The share of light lost per metre.
    float anisotropy = 0.5F;
    float height = 0.0F;
    float falloff = 0.0F;
    glm::vec3 color{1.0F};
    float distance = 100.0F;
    bool operator==(const VolumetricFog&) const = default;
};

struct Scene {
    World world;
    std::string title;
    std::string environment;
    bool excludeEnvironmentSun = false;
    std::string ui;
    std::optional<Entity> camera;
    Effects effects;
    ColorGrade grading;
    ExposureSettings exposure;
    std::optional<water::Basin> water;
    std::string indirectEnvironment;
    float indirectIntensity = 1.0F;
    float contactOcclusionRadius = 0.0F;
    float contactShadowStrength = 0.0F;
    uint32_t shadowResolution = 1024;
    uint32_t localShadowResolution = 1024;
    float shadowDistance = 1200.0F;  // Metres from the camera to which the sun casts shadows.
    std::optional<Glazing> glazing;
    std::optional<LightProbes> lightProbes;
    Detail detail;
    Bounce bounce;
    ScreenReflections screenReflections;
    VolumetricFog volumetricFog;
    Realism realism;
    Grass grass;  // Set by the game, never saved.
};

Realism parseRealism(const nlohmann::json& settings, Realism base = {});
nlohmann::json serializeRealism(const Realism& settings);

std::string_view nameOf(Kind kind);
Kind parseKind(std::string_view value);
glm::vec3 parseVec3(const nlohmann::json& value);
Transform parseTransform(const nlohmann::json& value, Transform base = {});
Mesh parseMesh(const nlohmann::json& value);
Light parseLight(const nlohmann::json& value);
Camera parseCamera(const nlohmann::json& value);
void validateExposure(const ExposureSettings& exposure);
// Partial updates by field name, as serializeGrade and serializeExposure write them; the result is validated
// and left unchanged on error.
void applyGrade(ColorGrade& grade, const nlohmann::json& fields);
void applyExposure(ExposureSettings& exposure, const nlohmann::json& fields);
nlohmann::json serializeGrade(const ColorGrade& grade);
nlohmann::json serializeExposure(const ExposureSettings& exposure);
void validateShadowResolution(uint32_t size);

nlohmann::json toJson(const Transform& transform);
nlohmann::json inspect(const World& world, Entity entity);
Scene parseScene(const nlohmann::json& document);
Scene instantiate(const Scene& blueprint);
nlohmann::json serialize(const Scene& scene);

} // namespace engine::world

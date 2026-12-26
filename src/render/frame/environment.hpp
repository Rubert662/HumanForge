#pragma once

#include "assets/assets.hpp"

#include <array>
#include <span>

namespace engine::render {

inline constexpr uint32_t iblLevels = 5;

struct PreparedEnvironment {
    uint32_t width;
    uint32_t height;
    std::array<glm::vec4, 9> irradiance;
    std::array<std::vector<uint16_t>, iblLevels> levels;
};

PreparedEnvironment prepareEnvironment(const assets::Environment* source, bool excludeSun);
std::vector<uint16_t> packEnvironment(const assets::Environment& source);

// Roughness levels of a local reflection capture. Unlike environments (all levels 128x64), level 0 keeps the
// capture's own detail for mirror-like surfaces and each rougher level halves the size, down to 32x16.
// Prefiltering is linear, so levels of separately baked light layers can be summed with any weights.
struct ReflectionLevels {
    std::array<glm::uvec2, iblLevels> sizes{};
    std::array<std::vector<glm::vec3>, iblLevels> levels;
    std::array<glm::vec4, 9> irradiance{}; // L2 SH irradiance of the capture, in the environment basis.
};

// What a clear or clouded sky sheds with the sun at `toSun`, also below the horizon. The same air as
// atmosphere/sky.comp, looked at in few directions.
struct SkyLight {
    std::array<glm::vec4, 9> irradiance{};
    glm::vec3 cloudSun{0.0F};  // Sunlight left at the height of low clouds.
};
struct SkyInput {
    glm::vec3 toSun;
    float strength;
    glm::vec3 nightZenith;
    glm::vec3 nightHorizon;
    glm::vec3 ground;       // Albedo.
    glm::vec3 direct;       // Irradiance of the key light on level ground.
    float cover;
    bool operator==(const SkyInput&) const = default;
};
SkyLight skyLight(const SkyInput& input);

ReflectionLevels prefilterReflection(uint32_t width, uint32_t height, std::span<const glm::vec3> radiance);
std::vector<uint16_t> integrateBrdf(uint32_t size);

} // namespace engine::render

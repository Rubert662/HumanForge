#include "render/frame/environment.hpp"

#include "core/jobs.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>

namespace engine::render {
namespace {

constexpr float pi = std::numbers::pi_v<float>;

float radicalInverse(uint32_t value) {
    value = ((value & 0x55555555U) << 1) | ((value & 0xAAAAAAAAU) >> 1);
    value = ((value & 0x33333333U) << 2) | ((value & 0xCCCCCCCCU) >> 2);
    value = ((value & 0x0F0F0F0FU) << 4) | ((value & 0xF0F0F0F0U) >> 4);
    value = ((value & 0x00FF00FFU) << 8) | ((value & 0xFF00FF00U) >> 8);
    return static_cast<float>(std::rotl(value, 16)) * 2.3283064365386963e-10F;
}

glm::vec3 sphere(float u, float v) {
    const float polar = v * pi;
    const float azimuth = (u - 0.5F) * 2.0F * pi;
    const float sine = std::sin(polar);
    return {sine * std::cos(azimuth), std::cos(polar), sine * std::sin(azimuth)};
}

struct RadianceLevel {
    uint32_t width;
    uint32_t height;
    std::vector<glm::vec3> pixels;
};

glm::vec3 rgb(const assets::Environment& source, size_t pixel) {
    glm::vec3 color{source.rgba[pixel], source.rgba[pixel + 1], source.rgba[pixel + 2]};
    for (glm::length_t channel = 0; channel < 3; ++channel) {
        color[channel] = std::isfinite(color[channel]) ? std::max(color[channel], 0.0F) : 0.0F;
    }
    return color;
}

float luminance(glm::vec3 color) {
    return glm::dot(color, glm::vec3(0.2126F, 0.7152F, 0.0722F));
}

float daylightCeiling(const assets::Environment& source) {
    // Use a sky-area percentile to suppress the disk while retaining the surrounding sky.
    std::vector<float> sky;
    for (uint32_t y = 0; y < source.height / 2; y += 4) {
        for (uint32_t x = 0; x < source.width; x += 4) {
            sky.push_back(luminance(rgb(source, 4 * (static_cast<size_t>(y) * source.width + x))));
        }
    }
    if (sky.empty()) { return 64000.0F; }
    const auto percentile = sky.begin() + static_cast<std::ptrdiff_t>(sky.size() * 0.98);
    std::nth_element(sky.begin(), percentile, sky.end());
    return std::max(*percentile * 2.0F, 0.001F);
}

std::vector<RadianceLevel> radiancePyramid(const assets::Environment* source, bool excludeSun) {
    if (!source) { return {}; }
    const float limit = excludeSun ? daylightCeiling(*source) : 64000.0F;
    RadianceLevel base{std::min(source->width, 1024U), std::min(source->height, 512U), {}};
    base.pixels.reserve(static_cast<size_t>(base.width) * base.height);
    for (uint32_t y = 0; y < base.height; ++y) {
        const uint32_t start = y * source->height / base.height;
        const uint32_t end = (y + 1) * source->height / base.height;
        for (uint32_t x = 0; x < base.width; ++x) {
            const uint32_t left = x * source->width / base.width;
            const uint32_t right = (x + 1) * source->width / base.width;
            glm::vec3 energy{};
            float weight = 0.0F;
            for (uint32_t row = start; row < end; ++row) {
                const float latitude = (static_cast<float>(row) + 0.5F) * pi / static_cast<float>(source->height);
                const float area = std::sin(latitude);
                const auto pixel = static_cast<size_t>(row) * source->width;
                for (uint32_t column = left; column < right; ++column) {
                    const glm::vec3 color = rgb(*source, 4 * (pixel + column));
                    energy += color * (area * limit / std::max(limit, luminance(color)));
                }
                weight += area * static_cast<float>(right - left);
            }
            base.pixels.push_back(energy / weight);
        }
    }
    std::vector<RadianceLevel> levels;
    levels.push_back(std::move(base));
    while (levels.back().width > 1 || levels.back().height > 1) {
        const auto& previous = levels.back();
        RadianceLevel next{(previous.width + 1) / 2, (previous.height + 1) / 2, {}};
        next.pixels.reserve(static_cast<size_t>(next.width) * next.height);
        for (uint32_t y = 0; y < next.height; ++y) {
            const uint32_t upper = y * 2;
            const uint32_t lower = std::min(upper + 1, previous.height - 1);
            const float scale = pi / static_cast<float>(previous.height);
            const float a = std::sin((static_cast<float>(upper) + 0.5F) * scale);
            const float b = std::sin((static_cast<float>(lower) + 0.5F) * scale);
            const auto firstRow = static_cast<size_t>(upper) * previous.width;
            const auto secondRow = static_cast<size_t>(lower) * previous.width;
            for (uint32_t x = 0; x < next.width; ++x) {
                const uint32_t left = x * 2;
                const uint32_t right = (left + 1) % previous.width;
                next.pixels.push_back(((previous.pixels[firstRow + left] + previous.pixels[firstRow + right]) * a
                    + (previous.pixels[secondRow + left] + previous.pixels[secondRow + right]) * b) * (0.5F / (a + b)));
            }
        }
        levels.push_back(std::move(next));
    }
    return levels;
}

glm::vec2 sphereUv(glm::vec3 n) {
    const float u = std::atan2(n.z, n.x) / (2.0F * pi) + 0.5F;
    const float v = std::acos(std::clamp(n.y, -1.0F, 1.0F)) / pi;
    return {u, v};
}

glm::vec3 fetch(const RadianceLevel& source, glm::vec2 uv) {
    const float x = uv.x * static_cast<float>(source.width) - 0.5F;
    const float y = uv.y * static_cast<float>(source.height) - 0.5F;
    const int32_t x0 = static_cast<int32_t>(std::floor(x));
    const int32_t y0 = static_cast<int32_t>(std::floor(y));
    const auto sample = [&](int32_t column, int32_t row) {
        const int32_t width = static_cast<int32_t>(source.width);
        column = (column + width) % width;
        row = std::clamp(row, 0, static_cast<int32_t>(source.height) - 1);
        return source.pixels[static_cast<size_t>(row) * source.width + static_cast<size_t>(column)];
    };
    const float a = x - static_cast<float>(x0);
    const float b = y - static_cast<float>(y0);
    return glm::mix(glm::mix(sample(x0, y0), sample(x0 + 1, y0), a),
        glm::mix(sample(x0, y0 + 1), sample(x0 + 1, y0 + 1), a), b);
}

glm::vec3 radiance(const std::vector<RadianceLevel>& source, glm::vec3 direction, float lod) {
    if (!source.empty()) {
        const auto uv = sphereUv(direction);
        const float mip = std::clamp(lod, 0.0F, static_cast<float>(source.size() - 1));
        const auto floor = static_cast<size_t>(mip);
        const auto ceil = std::min(floor + 1, source.size() - 1);
        return glm::mix(fetch(source[floor], uv), fetch(source[ceil], uv), mip - static_cast<float>(floor));
    }
    const auto horizon = glm::vec3(0.68F, 0.77F, 0.91F);
    return direction.y >= 0.0F
        ? glm::mix(horizon, glm::vec3(0.12F, 0.29F, 0.69F), std::sqrt(direction.y))
        : glm::mix(horizon * 0.25F, glm::vec3(0.09F, 0.08F, 0.067F), -direction.y);
}

glm::vec3 sampleGgx(float u, float v, float roughness) {
    const float alpha = roughness * roughness;
    const float phi = 2.0F * pi * u;
    const float cosine = std::sqrt((1.0F - v) / (1.0F + (alpha * alpha - 1.0F) * v));
    const float sine = std::sqrt(std::max(0.0F, 1.0F - cosine * cosine));
    return {std::cos(phi) * sine, std::sin(phi) * sine, cosine};
}

struct FilterSample {
    glm::vec3 direction;
    float logSolidAngle;
};

std::vector<FilterSample> filterSamples(float roughness) {
    constexpr uint32_t samples = 48;
    const glm::vec3 normal{0, 0, 1};
    const float alphaSquared = roughness * roughness * roughness * roughness;
    std::vector<FilterSample> result;
    for (uint32_t i = 0; i < samples; ++i) {
        const auto h = sampleGgx((static_cast<float>(i) + 0.5F) / samples, radicalInverse(i), roughness);
        const auto direction = glm::reflect(-normal, h);
        if (direction.z > 0) {
            const float denominator = h.z * h.z * (alphaSquared - 1.0F) + 1.0F;
            const float pdf = alphaSquared / (4.0F * pi * denominator * denominator);
            result.push_back({direction, -0.5F * std::log2(static_cast<float>(samples) * pdf)});
        }
    }
    return result;
}

glm::vec3 prefiltered(const std::vector<RadianceLevel>& source, glm::vec3 n, std::span<const FilterSample> samples) {
    const auto axis = std::abs(n.y) < 0.98F ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
    const auto tangent = glm::normalize(glm::cross(axis, n));
    const auto bitangent = glm::cross(n, tangent);
    const float sizeScale = source.empty() ? 0.0F : 0.5F * std::log2(
        static_cast<float>(source[0].width * source[0].height) / (2.0F * pi * pi));
    glm::vec3 weighted{};
    float weight = 0;
    for (const auto& sample : samples) {
        const auto direction = sample.direction.x * tangent + sample.direction.y * bitangent + sample.direction.z * n;
        const float projectedArea = std::max(0.12F, 1.0F - direction.y * direction.y);
        const float mip = sizeScale + sample.logSolidAngle - 0.25F * std::log2(projectedArea);
        weighted += radiance(source, direction, mip) * sample.direction.z;
        weight += sample.direction.z;
    }
    return weighted / std::max(weight, 1.0e-6F);
}

void pack(std::vector<uint16_t>& pixels, glm::vec3 value) {
    value = glm::clamp(value, glm::vec3(0.0F), glm::vec3(64000.0F));
    pixels.push_back(glm::packHalf1x16(value.x));
    pixels.push_back(glm::packHalf1x16(value.y));
    pixels.push_back(glm::packHalf1x16(value.z));
    pixels.push_back(glm::packHalf1x16(1.0F));
}

std::array<float, 9> basis(glm::vec3 n) {
    return {0.282095F, 0.488603F * n.x, 0.488603F * n.y, 0.488603F * n.z,
        1.092548F * n.x * n.z, 1.092548F * n.x * n.y, 1.092548F * n.y * n.z,
        0.315392F * (3.0F * n.y * n.y - 1.0F), 0.546274F * (n.x * n.x - n.z * n.z)};
}

float geometry(float ndot, float alphaSquared) {
    return (2.0F * ndot) / (ndot + std::sqrt(alphaSquared + (1.0F - alphaSquared) * ndot * ndot));
}

} // namespace

PreparedEnvironment prepareEnvironment(const assets::Environment* source, bool excludeSun) {
    PreparedEnvironment result{128, 64, {}, {}};
    const auto pyramid = radiancePyramid(source, excludeSun);
    std::array<std::vector<FilterSample>, iblLevels> samples;
    for (size_t level = 1; level < samples.size(); ++level) {
        samples[level] = filterSamples(static_cast<float>(level) / static_cast<float>(samples.size() - 1));
    }
    const float width = static_cast<float>(result.width);
    const float height = static_cast<float>(result.height);
    const float beam = pyramid.empty() ? 0.0F : std::log2(std::max(1.0F, static_cast<float>(pyramid[0].width) / width));
    for (auto& level : result.levels) {
        level.reserve(static_cast<size_t>(result.width) * result.height * 4);
    }
    core::JobSystem::shared().parallelFor(samples.size() - 1, [&](size_t index) {
        for (uint32_t y = 0; y < result.height; ++y) {
            for (uint32_t x = 0; x < result.width; ++x) {
                const auto direction = sphere((static_cast<float>(x) + 0.5F) / width, (static_cast<float>(y) + 0.5F) / height);
                pack(result.levels[index + 1], prefiltered(pyramid, direction, samples[index + 1]));
            }
        }
    });
    for (uint32_t y = 0; y < result.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5F) / height;
        const float solidAngle = std::sin(v * pi) * 2.0F * pi * pi / (width * height);
        for (uint32_t x = 0; x < result.width; ++x) {
            const auto direction = sphere((static_cast<float>(x) + 0.5F) / width, v);
            const auto coefficients = basis(direction);
            const auto direct = radiance(pyramid, direction, beam);
            for (size_t index = 0; index < coefficients.size(); ++index) {
                const float kernel = index == 0 ? pi : (index < 4 ? 2.0F * pi / 3.0F : pi / 4.0F);
                result.irradiance[index] += glm::vec4(direct * (coefficients[index] * kernel * solidAngle), 0.0F);
            }
            pack(result.levels[0], direct);
        }
    }
    return result;
}

namespace {

// Kilometres, as in atmosphere/sky.comp.
constexpr float planetRadius = 6360.0F, airRadius = 6460.0F;
constexpr glm::vec3 rayleigh{0.005802F, 0.013558F, 0.033100F}, ozone{0.000650F, 0.001881F, 0.000085F};
constexpr float aerosolScattering = 0.003996F, aerosolExtinction = 0.004440F;

float airExit(glm::vec3 point, glm::vec3 ray) {
    const float r = glm::length(point), projection = glm::dot(point, ray), offset = (r - airRadius) * (r + airRadius);
    const float root = std::sqrt(std::max(0.0F, projection * projection - offset));
    return projection > 0.0F ? -offset / std::max(projection + root, 0.001F) : root - projection;
}

glm::vec3 airDensity(glm::vec3 point) {
    const float altitude = std::max(0.0F, glm::length(point) - planetRadius);
    return {std::exp(-altitude / 8.0F), std::exp(-altitude / 1.2F), std::max(0.0F, 1.0F - std::abs(altitude - 25.0F) / 15.0F)};
}

glm::vec3 airLoss(glm::vec3 density) { return density.x * rayleigh + density.y * aerosolExtinction + density.z * ozone; }

glm::vec3 sunThrough(glm::vec3 point, glm::vec3 sun) {
    const float projection = glm::dot(point, sun), r = glm::length(point);
    if (projection < 0.0F && projection * projection - (r - planetRadius) * (r + planetRadius) >= 0.0F) { return glm::vec3(0.0F); }
    const float distance = airExit(point, sun);
    glm::vec3 depth(0.0F);
    constexpr int samples = 10;
    for (int i = 0; i < samples; ++i) {
        const float from = static_cast<float>(i) / samples, to = static_cast<float>(i + 1) / samples;
        const float a = from * from * distance, b = to * to * distance;
        depth += airLoss(airDensity(point + sun * (0.5F * (a + b)))) * (b - a);
    }
    return glm::exp(-depth);
}

glm::vec3 airlight(glm::vec3 ray, glm::vec3 sun) {
    const glm::vec3 origin(0.0F, planetRadius + 0.02F, 0.0F);
    const float distance = airExit(origin, ray), angle = glm::dot(ray, sun);
    const float rayleighPhase = 3.0F * (1.0F + angle * angle) / (16.0F * pi);
    constexpr float g = 0.6F;  // Blunter than the sky's own: few directions are looked in.
    const float miePhase = (1.0F - g * g) / (4.0F * pi * std::pow(1.0F + g * g - 2.0F * g * angle, 1.5F));
    glm::vec3 sky(0.0F), through(1.0F);
    constexpr int samples = 12;
    for (int i = 0; i < samples; ++i) {
        const float from = static_cast<float>(i) / samples, to = static_cast<float>(i + 1) / samples;
        const float a = from * from * distance, b = to * to * distance;
        const glm::vec3 point = origin + ray * (0.5F * (a + b)), density = airDensity(point);
        const glm::vec3 loss = glm::max(airLoss(density), glm::vec3(1.0e-9F)), remaining = glm::exp(-loss * (b - a));
        const glm::vec3 once = density.x * rayleigh * rayleighPhase + density.y * aerosolScattering * miePhase;
        const glm::vec3 around = (density.x * rayleigh + density.y * aerosolScattering) * (0.55F / (4.0F * pi));
        sky += through * (once * sunThrough(point, sun) + around * sunThrough(point + glm::vec3(0.0F, 9.0F, 0.0F), sun)) * ((1.0F - remaining) / loss);
        through *= remaining;
    }
    return sky;
}

} // namespace

SkyLight skyLight(const SkyInput& input) {
    SkyLight result;
    const glm::vec3 sun = glm::normalize(input.toSun);
    result.cloudSun = input.strength * sunThrough({0.0F, planetRadius + 1.2F, 0.0F}, sun);
    constexpr int rings = 6, spokes = 12;
    std::array<glm::vec3, static_cast<size_t>(rings * spokes)> seen;
    glm::vec3 down(0.0F), mean(0.0F);
    for (int ring = 0; ring < rings; ++ring) {
        const float y = (static_cast<float>(ring) + 0.5F) / rings, flat = std::sqrt(1.0F - y * y);
        for (int spoke = 0; spoke < spokes; ++spoke) {
            const float turn = 2.0F * pi * (static_cast<float>(spoke) + 0.5F) / spokes;
            auto& value = seen[static_cast<size_t>(ring * spokes + spoke)];
            value = airlight({flat * std::cos(turn), y, flat * std::sin(turn)}, sun) * input.strength
                + glm::mix(input.nightHorizon, input.nightZenith, std::sqrt(y));
            down += value * (y * 2.0F * pi / (rings * spokes));
            mean += value / static_cast<float>(rings * spokes);
        }
    }
    // Clouds even the sky out: they pass on part of the sunlight above them, without its blue.
    const float veil = glm::smoothstep(0.25F, 0.85F, input.cover);
    const glm::vec3 grey = glm::mix(glm::vec3(luminance(mean)), mean, 0.35F) * 0.8F
        + result.cloudSun * (std::max(sun.y, 0.0F) * 0.22F / pi) + input.nightHorizon * 0.5F;
    down = glm::mix(down, grey * pi, veil);
    const glm::vec3 below = (down + input.direct) * input.ground / pi;
    const float solidAngle = 2.0F * pi / (rings * spokes);
    for (int ring = 0; ring < rings; ++ring) {
        const float y = (static_cast<float>(ring) + 0.5F) / rings, flat = std::sqrt(1.0F - y * y);
        for (int spoke = 0; spoke < spokes; ++spoke) {
            const float turn = 2.0F * pi * (static_cast<float>(spoke) + 0.5F) / spokes;
            for (const float side : {1.0F, -1.0F}) {
                const auto coefficients = basis({flat * std::cos(turn), y * side, flat * std::sin(turn)});
                const glm::vec3 value = side > 0.0F ? glm::mix(seen[static_cast<size_t>(ring * spokes + spoke)], grey, veil) : below;
                for (size_t index = 0; index < coefficients.size(); ++index) {
                    const float kernel = index == 0 ? pi : (index < 4 ? 2.0F * pi / 3.0F : pi / 4.0F);
                    result.irradiance[index] += glm::vec4(value * (coefficients[index] * kernel * solidAngle), 0.0F);
                }
            }
        }
    }
    return result;
}

ReflectionLevels prefilterReflection(uint32_t width, uint32_t height, std::span<const glm::vec3> radiance) {
    assets::Environment source{width, height, {}};
    source.rgba.reserve(radiance.size() * 4);
    for (const auto& value : radiance) {
        source.rgba.insert(source.rgba.end(), {value.x, value.y, value.z, 1.0F});
    }
    const auto pyramid = radiancePyramid(&source, false);
    ReflectionLevels result;
    for (size_t level = 0; level < iblLevels; ++level) {
        result.sizes[level] = {std::max(pyramid[0].width >> level, 32U), std::max(pyramid[0].height >> level, 16U)};
    }
    result.levels[0] = pyramid[0].pixels;
    result.sizes[0] = {pyramid[0].width, pyramid[0].height};
    for (size_t level = 1; level < iblLevels; ++level) {
        const auto samples = filterSamples(static_cast<float>(level) / static_cast<float>(iblLevels - 1));
        const auto size = result.sizes[level];
        auto& pixels = result.levels[level];
        pixels.resize(static_cast<size_t>(size.x) * size.y);
        core::JobSystem::shared().parallelFor(size.y, [&](size_t y) {
            const float v = (static_cast<float>(y) + 0.5F) / static_cast<float>(size.y);
            for (uint32_t x = 0; x < size.x; ++x) {
                pixels[y * size.x + x] = prefiltered(pyramid,
                    sphere((static_cast<float>(x) + 0.5F) / static_cast<float>(size.x), v), samples);
            }
        });
    }
    // Irradiance from the 64x32 level of the radiance pyramid.
    const auto& coarse = *std::find_if(pyramid.begin(), pyramid.end(), [](const auto& level) { return level.width <= 64; });
    for (uint32_t y = 0; y < coarse.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5F) / static_cast<float>(coarse.height);
        const float solidAngle = std::sin(v * pi) * 2.0F * pi * pi / static_cast<float>(coarse.width * coarse.height);
        for (uint32_t x = 0; x < coarse.width; ++x) {
            const auto direction = sphere((static_cast<float>(x) + 0.5F) / static_cast<float>(coarse.width), v);
            const auto coefficients = basis(direction);
            const auto value = coarse.pixels[static_cast<size_t>(y) * coarse.width + x];
            for (size_t index = 0; index < coefficients.size(); ++index) {
                const float kernel = index == 0 ? pi : (index < 4 ? 2.0F * pi / 3.0F : pi / 4.0F);
                result.irradiance[index] += glm::vec4(value * (coefficients[index] * kernel * solidAngle), 0.0F);
            }
        }
    }
    return result;
}

std::vector<uint16_t> packEnvironment(const assets::Environment& source) {
    std::vector<uint16_t> pixels;
    pixels.reserve(source.rgba.size());
    for (size_t index = 0; index < source.rgba.size(); index += 4) {
        const auto channel = [&](size_t offset) {
            const float value = source.rgba[index + offset];
            return std::isfinite(value) ? std::clamp(value, 0.0F, 64000.0F) : 0.0F;
        };
        pack(pixels, {channel(0), channel(1), channel(2)});
    }
    return pixels;
}

std::vector<uint16_t> integrateBrdf(uint32_t size) {
    constexpr uint32_t samples = 96;
    std::vector<uint16_t> pixels;
    pixels.reserve(static_cast<size_t>(size) * size * 4);
    for (uint32_t y = 0; y < size; ++y) {
        const float roughness = (static_cast<float>(y) + 0.5F) / static_cast<float>(size);
        const float alpha2 = roughness * roughness * roughness * roughness;
        for (uint32_t x = 0; x < size; ++x) {
            const float ndotv = (static_cast<float>(x) + 0.5F) / static_cast<float>(size);
            const glm::vec3 view{std::sqrt(1.0F - ndotv * ndotv), 0.0F, ndotv};
            float a = 0;
            float b = 0;
            for (uint32_t i = 0; i < samples; ++i) {
                const auto half = sampleGgx((static_cast<float>(i) + 0.5F) / samples, radicalInverse(i), roughness);
                const auto light = glm::reflect(-view, half);
                const float vdh = std::max(glm::dot(view, half), 0.0F);
                if (light.z > 0.0F && half.z > 0.0F) {
                    const float weight = geometry(light.z, alpha2) * geometry(ndotv, alpha2) * vdh / (half.z * ndotv);
                    const float f = std::pow(1.0F - vdh, 5.0F);
                    a += weight * (1.0F - f);
                    b += weight * f;
                }
            }
            pack(pixels, {a / samples, b / samples, 0.0F});
        }
    }
    return pixels;
}

} // namespace engine::render

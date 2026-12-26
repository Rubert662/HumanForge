#include "render/frame/lights.hpp"

#include "core/jobs.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace engine::render {
namespace {

constexpr uint32_t cellLimit = 255;  // Lights per cell.
constexpr float firstSlice = 0.5F;   // The first depth slice ends about here.

bool castsShadow(const LocalLight& light) {
    return light.cone.z > 0.5F && glm::dot(glm::vec3(light.radiance), glm::vec3(1.0F)) > 0.0F;
}

// A sphere around everything the light reaches.
glm::vec4 reachOf(const LocalLight& light) {
    const glm::vec3 position(light.positionRange);
    const float range = light.positionRange.w;
    const float cosine = light.directionOuter.w;
    if (light.cone.y <= 0.5F || cosine <= 0.0F) { return light.positionRange; }
    const glm::vec3 direction(light.directionOuter);
    if (cosine > 0.7071F) {
        const float radius = range / (2.0F * cosine);
        return {position + direction * radius, radius};
    }
    return {position + direction * (range * cosine), range * std::sqrt(1.0F - cosine * cosine)};
}

} // namespace

float lightImportance(const LocalLight& light, glm::vec3 eye) {
    const float range = light.positionRange.w;
    return range / (glm::length(glm::vec3(light.positionRange) - eye) + 0.1F * range);
}

void ShadowSlots::assign(ShadowFrame& frame, std::span<const LocalLight> lights, std::span<const uint64_t> ids,
    glm::vec3 eye, std::vector<float>& strengths) {
    strengths.assign(lights.size(), 1.0F);
    const auto slotsOf = [&](uint32_t light) { return lights[light].cone.y > 0.5F ? 1U : 6U; };
    const auto idOf = [&](uint32_t light) { return ids.size() == lights.size() ? ids[light] + 1 : uint64_t{light} + 1; };
    std::vector<uint32_t> chosen;
    uint32_t wanted = 0;
    for (uint32_t light = 0; light < lights.size(); ++light) {
        if (!castsShadow(lights[light])) { continue; }
        chosen.push_back(light);
        wanted += slotsOf(light);
    }
    if (wanted > spotShadowCount) {
        std::vector<float> importance(lights.size());
        for (const auto light : chosen) { importance[light] = lightImportance(lights[light], eye); }
        std::ranges::stable_sort(chosen, [&](uint32_t a, uint32_t b) { return importance[a] > importance[b]; });
        uint32_t used = 0;
        size_t kept = 0;
        while (kept < chosen.size() && used + slotsOf(chosen[kept]) <= spotShadowCount) { used += slotsOf(chosen[kept++]); }
        const float cut = importance[chosen[kept]];
        for (size_t i = 0; i < chosen.size(); ++i) {
            const float share = std::clamp((importance[chosen[i]] / cut - 1.0F) / 0.25F, 0.0F, 1.0F);
            strengths[chosen[i]] = i < kept ? share * share * (3.0F - 2.0F * share) : 0.0F;
        }
        chosen.resize(kept);
        std::ranges::sort(chosen);
    }

    // Lights stay where they were; the rest take the first gap that fits, or everyone moves up.
    std::array<Holder, spotShadowCount> next{};
    std::vector<uint32_t> first(lights.size(), spotShadowCount);
    const auto place = [&](uint32_t light, uint32_t slot) {
        const uint32_t count = slotsOf(light);
        if (slot + count > spotShadowCount) { return false; }
        for (uint32_t i = slot; i < slot + count; ++i) {
            if (next[i].id != 0) { return false; }
        }
        for (uint32_t i = slot; i < slot + count; ++i) { next[i].id = idOf(light); }
        first[light] = slot;
        return true;
    };
    const auto placeAll = [&] {
        for (const auto light : chosen) {
            for (uint32_t slot = 0; slot < spotShadowCount && first[light] == spotShadowCount; ++slot) { place(light, slot); }
            if (first[light] == spotShadowCount) { return false; }
        }
        return true;
    };
    for (const auto light : chosen) {
        const auto held = std::ranges::find(holders_, Holder{idOf(light)});
        if (held != holders_.end()) { place(light, static_cast<uint32_t>(held - holders_.begin())); }
    }
    if (!placeAll()) {
        next = {};
        std::ranges::fill(first, spotShadowCount);
        // Point lights first: their six slots must be in a row.
        std::ranges::stable_sort(chosen, [&](uint32_t a, uint32_t b) { return slotsOf(a) > slotsOf(b); });
        placeAll();
    }
    holders_ = next;
    for (const auto light : chosen) {
        if (strengths[light] > 0.0F) { addShadowMatrices(frame, first[light], light, lights[light]); }
    }
}

void LightClusters::build(std::span<const LocalLight> all, std::span<const float> strengths, const Camera& camera,
    glm::vec3 eye, std::vector<uint8_t>& visible) {
    visible.assign(all.size(), 0);
    lights.clear();
    sources.clear();
    std::vector<glm::vec4> spheres;  // View space; z is the depth ahead.
    const glm::vec2 slope = 1.0F / glm::abs(camera.scale);
    float reach = 2.0F * firstSlice;
    for (uint32_t i = 0; i < all.size(); ++i) {
        const auto sphere = reachOf(all[i]);
        auto center = glm::vec3(camera.view * glm::vec4(glm::vec3(sphere), 1.0F));
        center.z = -center.z;
        const float radius = sphere.w * 1.001F + 0.001F;
        if (center.z + radius < camera.nearPlane || center.z - radius > camera.farPlane
            || std::abs(center.x) > center.z * slope.x * 1.01F + radius * std::sqrt(1.0F + slope.x * slope.x)
            || std::abs(center.y) > center.z * slope.y * 1.01F + radius * std::sqrt(1.0F + slope.y * slope.y)
            || glm::dot(glm::vec3(all[i].radiance), glm::vec3(1.0F)) <= 0.0F) {
            continue;
        }
        sources.push_back(i);
        spheres.push_back({center, radius});
        reach = std::max(reach, center.z + radius);
    }
    std::vector<float> fades(sources.size(), 1.0F);
    if (sources.size() > maxLocalLights) {
        // Keep the most important and fade out the last of them, as for shadows.
        std::vector<float> importance;
        for (const auto i : sources) { importance.push_back(lightImportance(all[i], eye)); }
        auto sorted = importance;
        std::ranges::nth_element(sorted, sorted.begin() + maxLocalLights, std::greater{});
        const float cut = sorted[maxLocalLights];
        size_t kept = 0;
        for (size_t i = 0; i < sources.size(); ++i) {
            if (importance[i] <= cut) { continue; }
            sources[kept] = sources[i];
            spheres[kept] = spheres[i];
            fades[kept++] = std::min((importance[i] / cut - 1.0F) / 0.1F, 1.0F);
        }
        sources.resize(kept);
        spheres.resize(kept);
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        visible[sources[i]] = 1;
        auto light = all[sources[i]];
        light.radiance *= fades[i];
        light.shadow.w = strengths[sources[i]];
        lights.push_back(light);
    }

    reach = std::min(reach, camera.farPlane);
    depthSlices = {firstSlice, static_cast<float>(slices) / std::log2(std::max(reach / firstSlice, 2.0F))};
    const auto startOf = [&](uint32_t slice) {
        return slice == 0 ? 0.0F : firstSlice * std::exp2(static_cast<float>(slice) / depthSlices.y);
    };
    constexpr uint32_t sliceCells = columns * rows;
    cells.assign(size_t{sliceCells} * slices, 0);
    if (lights.empty()) { return; }
    core::JobSystem::shared().parallelFor(slices, [&](size_t slice) {
        struct Rectangle {
            uint32_t light, left, right, top, bottom;
        };
        // A little wider than the shader's slice, so rounding never drops a light.
        const float begin = std::max(startOf(static_cast<uint32_t>(slice)) * 0.999F, camera.nearPlane * 0.5F);
        const float end = slice + 1 == slices ? 1e30F : startOf(static_cast<uint32_t>(slice) + 1) * 1.001F;
        std::vector<Rectangle> rectangles;
        const auto range = [&](float center, float radius, float scale, float margin, uint32_t count, uint32_t& first, uint32_t& last) {
            const std::array ends{(center - radius) / begin * scale, (center + radius) / begin * scale,
                (center - radius) / end * scale, (center + radius) / end * scale};
            const auto [low, high] = std::ranges::minmax(ends);
            if (high + margin < -1.0F || low - margin > 1.0F) { return false; }
            const auto cell = [&](float at) {
                return static_cast<uint32_t>(std::clamp((at * 0.5F + 0.5F) * static_cast<float>(count), 0.0F,
                    static_cast<float>(count) - 1.0F));
            };
            first = cell(low - margin);
            last = cell(high + margin);
            return true;
        };
        for (uint32_t i = 0; i < spheres.size(); ++i) {
            const auto& sphere = spheres[i];
            const float away = std::max({begin - sphere.z, sphere.z - end, 0.0F});
            if (away >= sphere.w) { continue; }
            const float radius = std::sqrt(sphere.w * sphere.w - away * away);
            Rectangle rectangle{i, 0, 0, 0, 0};
            if (range(sphere.x, radius, camera.scale.x, camera.margin.x, columns, rectangle.left, rectangle.right)
                && range(sphere.y, radius, camera.scale.y, camera.margin.y, rows, rectangle.top, rectangle.bottom)) {
                rectangles.push_back(rectangle);
            }
        }
        auto& found = found_[slice];
        found.clear();
        if (rectangles.empty()) { return; }
        const auto eachCell = [&](const Rectangle& rectangle, const auto& visit) {
            for (uint32_t row = rectangle.top; row <= rectangle.bottom; ++row) {
                for (uint32_t column = rectangle.left; column <= rectangle.right; ++column) { visit(row * columns + column); }
            }
        };
        std::array<uint32_t, sliceCells> counts{};
        for (const auto& rectangle : rectangles) { eachCell(rectangle, [&](uint32_t cell) { ++counts[cell]; }); }
        std::array<uint32_t, sliceCells> next{};
        uint32_t total = 0;
        for (uint32_t cell = 0; cell < sliceCells; ++cell) {
            const auto count = std::min(counts[cell], cellLimit);
            cells[slice * sliceCells + cell] = total << 8U | count;
            next[cell] = total;
            total += count;
            counts[cell] = total;
        }
        found.resize(total);
        for (const auto& rectangle : rectangles) {
            eachCell(rectangle, [&](uint32_t cell) {
                if (next[cell] < counts[cell]) { found[next[cell]++] = rectangle.light; }
            });
        }
    });
    for (size_t slice = 0; slice < slices; ++slice) {
        const auto base = static_cast<uint32_t>(cells.size()) << 8U;
        for (size_t cell = slice * sliceCells; cell < (slice + 1) * sliceCells; ++cell) { cells[cell] += base; }
        cells.insert(cells.end(), found_[slice].begin(), found_[slice].end());
    }
}

} // namespace engine::render

#include "world/scene.hpp"

#include <glm/common.hpp>
#include <glm/vector_relational.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace engine::world {
namespace {

using Json = nlohmann::json;
constexpr size_t maxSceneEntities = 200000;

void requireObject(const Json& value, std::string_view label) {
    if (!value.is_object()) {
        throw std::invalid_argument(std::string(label) + " must be an object");
    }
}

float number(const Json& value) {
    const auto scalar = value.get<double>();
    if (!std::isfinite(scalar) || std::abs(scalar) > 1.0e7) {
        throw std::invalid_argument("Numeric value is out of supported range");
    }
    return static_cast<float>(scalar);
}

Json vec3(glm::vec3 value) { return Json::array({value.x, value.y, value.z}); }

LightShape lightShape(const std::string& shape) {
    if (shape == "directional") {
        return LightShape::directional;
    }
    if (shape == "point") {
        return LightShape::point;
    }
    if (shape == "spot") {
        return LightShape::spot;
    }
    throw std::invalid_argument("Unknown light shape");
}

std::string_view lightName(LightShape shape) {
    switch (shape) {
    case LightShape::directional: return "directional";
    case LightShape::point: return "point";
    case LightShape::spot: return "spot";
    }
    throw std::logic_error("Invalid light shape");
}

Json components(const World& world, Entity entity) {
    Json result = Json::object();
    if (const Mesh* mesh = world.mesh(entity)) {
        result["mesh"] = {{"assetId", mesh->asset}, {"materialId", mesh->material},
            {"tint", vec3(mesh->tint)}, {"emission", mesh->emission}, {"directXNormals", mesh->directXNormals}};
        if (!mesh->distantAsset.empty()) {
            result["mesh"]["distantAssetId"] = mesh->distantAsset;
            result["mesh"]["lodDistance"] = mesh->lodDistance;
        }
        if (mesh->drawDistance > 0.0F) { result["mesh"]["drawDistance"] = mesh->drawDistance; }
        if (mesh->lodFromBounds) { result["mesh"]["lodMeasure"] = "bounds"; }
        if (!mesh->castsShadow) { result["mesh"]["castsShadow"] = false; }
        if (const auto& animation = mesh->animation) {
            result["mesh"]["animation"] = {{"clip", animation->clip}, {"speed", animation->speed},
                {"loop", animation->loop}, {"inPlace", animation->inPlace}, {"blendSeconds", animation->blendSeconds}};
            if (!animation->sources.empty()) {
                auto& sources = result["mesh"]["animation"]["sources"] = nlohmann::json::array();
                for (const auto& source : animation->sources) {
                    nlohmann::json entry{{"assetId", source.asset}};
                    if (!source.clip.empty()) { entry["clip"] = source.clip; }
                    if (!source.as.empty()) { entry["as"] = source.as; }
                    sources.push_back(std::move(entry));
                }
            }
            if (!animation->expressions.empty()) {
                auto& expressions = result["mesh"]["animation"]["expressions"] = nlohmann::json::object();
                for (const auto& [name, weight] : animation->expressions) { expressions[name] = weight; }
            }
            if (animation->blink) {
                result["mesh"]["animation"]["blink"] = {{"morphs", animation->blink->morphs},
                    {"interval", animation->blink->interval}, {"duration", animation->blink->duration}};
            }
            if (!animation->springBones.empty()) {
                auto& springs = result["mesh"]["animation"]["springBones"] = nlohmann::json::array();
                for (const auto& spring : animation->springBones) {
                    springs.push_back({{"bone", spring.bone}, {"stiffness", spring.stiffness}, {"damping", spring.damping},
                        {"length", spring.length}, {"limit", spring.limit}});
                }
            }
        }
    }
    if (const Light* light = world.light(entity)) {
        result["light"] = {{"shape", lightName(light->shape)}, {"color", vec3(light->color)},
            {"intensity", light->intensity}, {"range", light->range},
            {"innerDegrees", light->innerDegrees}, {"outerDegrees", light->outerDegrees}};
        if (light->castsShadow) { result["light"]["castsShadow"] = true; }
        if (light->sourceRadius > 0.0F) { result["light"]["sourceRadius"] = light->sourceRadius; }
        if (light->shadowBias != 1.0F) { result["light"]["shadowBias"] = light->shadowBias; }
        if (light->shadowNormalBias != 1.0F) { result["light"]["shadowNormalBias"] = light->shadowNormalBias; }
        if (light->shadowNearPlane > 0.0F) { result["light"]["shadowNearPlane"] = light->shadowNearPlane; }
    }
    if (const Camera* camera = world.camera(entity)) {
        result["camera"] = {{"fovYDegrees", camera->fovYDegrees},
            {"nearPlane", camera->nearPlane}, {"farPlane", camera->farPlane}};
    }
    return result;
}

} // namespace

std::string_view nameOf(Kind kind) {
    switch (kind) {
    case Kind::entity: return "entity";
    case Kind::mesh: return "mesh";
    case Kind::light: return "light";
    case Kind::camera: return "camera";
    }
    throw std::logic_error("Invalid entity kind");
}

Kind parseKind(std::string_view value) {
    if (value == "entity") {
        return Kind::entity;
    }
    if (value == "mesh") {
        return Kind::mesh;
    }
    if (value == "light") {
        return Kind::light;
    }
    if (value == "camera") {
        return Kind::camera;
    }
    throw std::invalid_argument("Unknown entity kind");
}

glm::vec3 parseVec3(const Json& value) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument("Expected a three-component vector");
    }
    return {number(value.at(0)), number(value.at(1)), number(value.at(2))};
}

Transform parseTransform(const Json& value, Transform base) {
    requireObject(value, "Transform");
    for (const auto& [key, setting] : value.items()) {
        if (key == "position") {
            base.position = parseVec3(setting);
        } else if (key == "rotation") {
            if (!setting.is_array() || setting.size() != 4) {
                throw std::invalid_argument("Rotation must be [x, y, z, w]");
            }
            const glm::quat rotation(number(setting.at(3)), number(setting.at(0)),
                number(setting.at(1)), number(setting.at(2)));
            if (glm::dot(rotation, rotation) < 1.0e-10F) {
                throw std::invalid_argument("Rotation quaternion has zero length");
            }
            base.rotation = glm::normalize(rotation);
        } else if (key == "scale") {
            base.scale = parseVec3(setting);
            if (std::min({std::abs(base.scale.x), std::abs(base.scale.y), std::abs(base.scale.z)}) < 1.0e-5F) {
                throw std::invalid_argument("Transform scale is too close to zero");
            }
        } else {
            throw std::invalid_argument("Unknown transform field: " + key);
        }
    }
    return base;
}

Mesh parseMesh(const Json& value) {
    requireObject(value, "Mesh");
    Mesh mesh;
    mesh.asset = value.value("assetId", "builtin://cube");
    mesh.material = value.value("materialId", "");
    mesh.emission = number(value.value("emission", 0.0F));
    mesh.directXNormals = value.value("directXNormals", false);
    mesh.castsShadow = value.value("castsShadow", true);
    if (const auto animation = value.find("animation"); animation != value.end()) {
        requireObject(*animation, "Mesh animation");
        MeshAnimation playback;
        playback.clip = animation->value("clip", "");
        playback.speed = number(animation->value("speed", 1.0F));
        playback.loop = animation->value("loop", true);
        playback.inPlace = animation->value("inPlace", true);
        playback.blendSeconds = number(animation->value("blendSeconds", 0.25F));
        if (const auto sources = animation->find("sources"); sources != animation->end()) {
            if (!sources->is_array() || sources->size() > 64) {
                throw std::invalid_argument("Mesh animation sources must be an array of at most 64 entries");
            }
            for (const auto& entry : *sources) {
                requireObject(entry, "Mesh animation source");
                world::AnimationSource source{entry.value("assetId", ""), entry.value("clip", ""), entry.value("as", "")};
                if (source.asset.empty() || source.asset.size() > 4096 || source.clip.size() > 256 || source.as.size() > 256) {
                    throw std::invalid_argument("A mesh animation source needs an assetId and short clip names");
                }
                playback.sources.push_back(std::move(source));
            }
        }
        if (const auto expressions = animation->find("expressions"); expressions != animation->end()) {
            requireObject(*expressions, "Mesh animation expressions");
            if (expressions->size() > 256) { throw std::invalid_argument("At most 256 expressions"); }
            for (const auto& [name, weight] : expressions->items()) {
                const float amount = number(weight);
                if (name.empty() || name.size() > 256 || amount < -2.0F || amount > 2.0F) {
                    throw std::invalid_argument("Expression weights need a name and a value in -2..2");
                }
                playback.expressions[name] = amount;
            }
        }
        if (const auto blink = animation->find("blink"); blink != animation->end()) {
            requireObject(*blink, "Mesh animation blink");
            world::BlinkSettings settings;
            settings.interval = number(blink->value("interval", 4.0F));
            settings.duration = number(blink->value("duration", 0.16F));
            if (const auto morphs = blink->find("morphs"); morphs != blink->end() && morphs->is_array()) {
                for (const auto& morph : *morphs) { settings.morphs.push_back(morph.get<std::string>()); }
            }
            if (settings.morphs.empty() || settings.morphs.size() > 16 || settings.interval < 0.5F || settings.interval > 60.0F
                || settings.duration < 0.05F || settings.duration > 2.0F) {
                throw std::invalid_argument("Blink needs 1..16 morphs, an interval of 0.5..60 s and a duration of 0.05..2 s");
            }
            playback.blink = std::move(settings);
        }
        if (const auto springs = animation->find("springBones"); springs != animation->end()) {
            if (!springs->is_array() || springs->size() > 64) {
                throw std::invalid_argument("Mesh animation springBones must be an array of at most 64 entries");
            }
            for (const auto& entry : *springs) {
                requireObject(entry, "Spring bone");
                world::SpringBoneSettings spring;
                spring.bone = entry.value("bone", "");
                spring.stiffness = number(entry.value("stiffness", 120.0F));
                spring.damping = number(entry.value("damping", 9.0F));
                spring.length = number(entry.value("length", 0.1F));
                spring.limit = number(entry.value("limit", 0.5F));
                if (spring.bone.empty() || spring.bone.size() > 256 || spring.stiffness <= 0.0F || spring.stiffness > 10000.0F
                    || spring.damping < 0.0F || spring.damping > 1000.0F || spring.length <= 0.0F || spring.length > 5.0F
                    || spring.limit < 0.0F || spring.limit > 2.0F) {
                    throw std::invalid_argument("A spring bone needs a bone name, stiffness 0..10000, damping 0..1000, "
                                                "length 0..5 and limit 0..2");
                }
                playback.springBones.push_back(std::move(spring));
            }
        }
        if (playback.clip.size() > 256 || std::abs(playback.speed) > 16.0F || playback.blendSeconds < 0.0F
            || playback.blendSeconds > 10.0F) {
            throw std::invalid_argument("Mesh animation needs a clip name, |speed| <= 16 and blendSeconds 0..10");
        }
        mesh.animation = playback;
    }
    if (value.contains("tint")) {
        mesh.tint = parseVec3(value.at("tint"));
    }
    mesh.distantAsset = value.value("distantAssetId", "");
    mesh.lodDistance = number(value.value("lodDistance", 0.0F));
    mesh.drawDistance = number(value.value("drawDistance", 0.0F));
    const auto measure = value.value("lodMeasure", std::string("origin"));
    if (measure != "origin" && measure != "bounds") {
        throw std::invalid_argument("lodMeasure must be \"origin\" or \"bounds\"");
    }
    mesh.lodFromBounds = measure == "bounds";
    if (mesh.lodDistance < 0.0F || mesh.drawDistance < 0.0F || mesh.distantAsset.size() > 4096
        || mesh.distantAsset.empty() != (mesh.lodDistance == 0.0F)
        || (mesh.drawDistance > 0.0F && mesh.lodDistance >= mesh.drawDistance)
        || (mesh.animation && !mesh.distantAsset.empty())) {
        throw std::invalid_argument("Static mesh LOD needs a distant asset and positive switch distance before culling");
    }
    if (mesh.asset.empty() || mesh.asset.size() > 4096 || mesh.material.size() > 4096
        || std::min({mesh.tint.x, mesh.tint.y, mesh.tint.z, mesh.emission}) < 0.0F || mesh.emission > 16.0F) {
        throw std::invalid_argument("Invalid mesh asset or material");
    }
    return mesh;
}

Light parseLight(const Json& value) {
    requireObject(value, "Light");
    Light light;
    light.shape = lightShape(value.value("shape", "directional"));
    if (value.contains("color")) {
        light.color = parseVec3(value.at("color"));
    }
    light.intensity = number(value.value("intensity", light.intensity));
    light.range = number(value.value("range", light.range));
    light.innerDegrees = number(value.value("innerDegrees", light.innerDegrees));
    light.outerDegrees = number(value.value("outerDegrees", light.outerDegrees));
    light.castsShadow = value.value("castsShadow", false);
    light.sourceRadius = number(value.value("sourceRadius", 0.0F));
    light.shadowBias = number(value.value("shadowBias", 1.0F));
    light.shadowNormalBias = number(value.value("shadowNormalBias", 1.0F));
    light.shadowNearPlane = number(value.value("shadowNearPlane", 0.0F));
    if (light.sourceRadius < 0.0F || (light.sourceRadius > 0.0F
        && (light.shape == LightShape::directional || light.sourceRadius > light.range))) {
        throw std::invalid_argument("sourceRadius requires a spot or point light and must be between zero and its range");
    }
    if (light.castsShadow && (light.shape == LightShape::directional
        || (light.shape == LightShape::spot && light.outerDegrees <= 0.0F))) {
        throw std::invalid_argument("castsShadow requires a point light or a spotlight with a positive outer cone");
    }
    if (light.shadowBias < 0.0F || light.shadowBias > 16.0F || light.shadowNormalBias < 0.0F
        || light.shadowNormalBias > 16.0F || light.shadowNearPlane < 0.0F
        || light.shadowNearPlane >= light.range * 0.5F) {
        throw std::invalid_argument("Shadow biases must be between 0 and 16 and the near plane below half the range");
    }
    if (std::min({light.color.x, light.color.y, light.color.z, light.intensity, light.innerDegrees}) < 0.0F
        || light.range <= 0.0F || light.innerDegrees > light.outerDegrees || light.outerDegrees >= 90.0F) {
        throw std::invalid_argument("Invalid light color, intensity, range, or cone");
    }
    return light;
}

Camera parseCamera(const Json& value) {
    requireObject(value, "Camera");
    Camera camera;
    camera.fovYDegrees = number(value.value("fovYDegrees", camera.fovYDegrees));
    camera.nearPlane = number(value.value("nearPlane", camera.nearPlane));
    camera.farPlane = number(value.value("farPlane", camera.farPlane));
    if (camera.fovYDegrees <= 1.0F || camera.fovYDegrees >= 175.0F
        || camera.nearPlane < 0.001F || camera.farPlane <= camera.nearPlane) {
        throw std::invalid_argument("Invalid camera field of view or clip distances");
    }
    return camera;
}


Json toJson(const Transform& transform) {
    const auto rotation = transform.rotation;
    return {{"position", vec3(transform.position)},
        {"rotation", Json::array({rotation.x, rotation.y, rotation.z, rotation.w})},
        {"scale", vec3(transform.scale)}};
}

Json inspect(const World& world, Entity entity) {
    const auto& identity = world.identity(entity);
    Json result = {{"entityId", encode(entity)}, {"sceneUuid", identity.uuid},
        {"name", identity.name}, {"kind", nameOf(identity.kind)},
        {"transform", toJson(world.transform(entity))}, {"components", components(world, entity)}};
    if (const auto parent = world.parent(entity)) {
        result["parent"] = world.identity(*parent).uuid;
    }
    return result;
}

glm::uvec3 LightProbes::counts() const {
    const auto cells = glm::ceil((maximum - minimum) / spacing - 1.0e-3F);
    return glm::uvec3(glm::max(cells, glm::vec3(1.0F))) + 1U;
}

glm::vec3 LightProbes::gridSpacing() const {
    return (maximum - minimum) / glm::vec3(counts() - 1U);
}

void validateShadowResolution(uint32_t size) {
    if (size < 256 || size > 4096 || (size & (size - 1)) != 0) {
        throw std::invalid_argument("Shadow resolution must be a power of two from 256 to 4096");
    }
}

void validateExposure(const ExposureSettings& exposure) {
    if (!std::isfinite(exposure.multiplier) || exposure.multiplier < 0.01F || exposure.multiplier > 32.0F) {
        throw std::invalid_argument("Exposure multiplier must be between 0.01 and 32");
    }
    if (!std::isfinite(exposure.lowPercentile) || !std::isfinite(exposure.highPercentile)
        || exposure.lowPercentile < 0.0F || exposure.highPercentile > 1.0F
        || exposure.lowPercentile >= exposure.highPercentile) {
        throw std::invalid_argument("Exposure percentiles must increase within [0, 1]");
    }
    if (!(exposure.compensation >= -8.0F && exposure.compensation <= 8.0F)
        || !(exposure.minimumStops >= -12.0F && exposure.minimumStops < exposure.maximumStops
            && exposure.maximumStops <= 12.0F)) {
        throw std::invalid_argument("Exposure compensation must be within 8 stops and the stop limits must "
            "increase within [-12, 12]");
    }
    if (!(exposure.adaptToLight >= 0.0F && exposure.adaptToLight <= 100.0F && exposure.adaptToDark >= 0.0F
            && exposure.adaptToDark <= 100.0F)) {
        throw std::invalid_argument("Exposure adaptation rates must be between 0 and 100 per second");
    }
    if (!(exposure.skyShare >= 0.0F && exposure.skyShare <= 1.0F)) { throw std::invalid_argument("Exposure skyShare must be between 0 and 1"); }
}

void applyExposure(ExposureSettings& exposure, const Json& fields) {
    requireObject(fields, "Exposure");
    auto next = exposure;
    for (const auto& [key, value] : fields.items()) {
        if (key == "multiplier") { next.multiplier = number(value); }
        else if (key == "automatic") { next.automatic = value.get<bool>(); }
        else if (key == "lowPercentile") { next.lowPercentile = number(value); }
        else if (key == "highPercentile") { next.highPercentile = number(value); }
        else if (key == "compensation") { next.compensation = number(value); }
        else if (key == "minimumStops") { next.minimumStops = number(value); }
        else if (key == "maximumStops") { next.maximumStops = number(value); }
        else if (key == "adaptToLight") { next.adaptToLight = number(value); }
        else if (key == "adaptToDark") { next.adaptToDark = number(value); }
        else if (key == "skyShare") { next.skyShare = number(value); }
        else { throw std::invalid_argument("Unknown exposure field: " + key); }
    }
    validateExposure(next);
    exposure = next;
}

Json serializeExposure(const ExposureSettings& exposure) {
    return {{"multiplier", exposure.multiplier}, {"automatic", exposure.automatic},
        {"lowPercentile", exposure.lowPercentile}, {"highPercentile", exposure.highPercentile},
        {"compensation", exposure.compensation}, {"minimumStops", exposure.minimumStops},
        {"maximumStops", exposure.maximumStops}, {"adaptToLight", exposure.adaptToLight},
        {"adaptToDark", exposure.adaptToDark}, {"skyShare", exposure.skyShare}};
}

void applyGrade(ColorGrade& grade, const Json& fields) {
    requireObject(fields, "Color grade");
    auto next = grade;
    const auto ranged = [](const Json& value, float low, float high, const char* name) {
        const float result = number(value);
        if (result < low || result > high) {
            throw std::invalid_argument(std::string("Grade ") + name + " must be between " + std::to_string(low)
                + " and " + std::to_string(high));
        }
        return result;
    };
    const auto channels = [](const Json& value, float low, float high, const char* name) {
        const auto result = parseVec3(value);
        if (glm::any(glm::lessThan(result, glm::vec3(low))) || glm::any(glm::greaterThan(result, glm::vec3(high)))) {
            throw std::invalid_argument(std::string("Grade ") + name + " channels must be between "
                + std::to_string(low) + " and " + std::to_string(high));
        }
        return result;
    };
    for (const auto& [key, value] : fields.items()) {
        if (key == "lut") { next.lut = value.get<std::string>(); }
        else if (key == "strength" || key == "lutStrength") { next.strength = ranged(value, 0.0F, 1.0F, "strength"); }
        else if (key == "toneMapper") {
            next.toneMapper = value.get<std::string>();
            if (next.toneMapper != "aces" && next.toneMapper != "agx" && next.toneMapper != "gt" && next.toneMapper != "neutral") {
                throw std::invalid_argument("Grade toneMapper must be aces, agx, gt or neutral");
            }
        }
        else if (key == "toe") { next.toe = ranged(value, 0.5F, 3.0F, "toe"); }
        else if (key == "shoulder") { next.shoulder = ranged(value, 0.5F, 4.0F, "shoulder"); }
        else if (key == "linearStart") { next.linearStart = ranged(value, 0.01F, 0.9F, "linearStart"); }
        else if (key == "linearLength") { next.linearLength = ranged(value, 0.0F, 0.99F, "linearLength"); }
        else if (key == "blackPoint") { next.blackPoint = ranged(value, 0.0F, 0.2F, "blackPoint"); }
        else if (key == "temperature") { next.temperature = ranged(value, 1500.0F, 15000.0F, "temperature"); }
        else if (key == "tint") { next.tint = ranged(value, -1.0F, 1.0F, "tint"); }
        else if (key == "contrast") { next.contrast = ranged(value, 0.25F, 4.0F, "contrast"); }
        else if (key == "saturation") { next.saturation = ranged(value, 0.0F, 2.0F, "saturation"); }
        else if (key == "vibrance") { next.vibrance = ranged(value, -1.0F, 1.0F, "vibrance"); }
        else if (key == "lift") { next.lift = channels(value, -0.5F, 0.5F, "lift"); }
        else if (key == "gamma") { next.gamma = channels(value, 0.2F, 5.0F, "gamma"); }
        else if (key == "gain") { next.gain = channels(value, 0.0F, 4.0F, "gain"); }
        else { throw std::invalid_argument("Unknown grade field: " + key); }
    }
    if (next.toneMapper == "gt" && next.linearStart + next.linearLength * (next.shoulder - next.linearStart)
            >= next.shoulder) {
        throw std::invalid_argument("Grade gt curve needs its linear section to end below the shoulder");
    }
    grade = next;
}

Json serializeGrade(const ColorGrade& grade) {
    return {{"lut", grade.lut}, {"strength", grade.strength}, {"toneMapper", grade.toneMapper}, {"toe", grade.toe},
        {"shoulder", grade.shoulder}, {"linearStart", grade.linearStart}, {"linearLength", grade.linearLength},
        {"blackPoint", grade.blackPoint}, {"temperature", grade.temperature}, {"tint", grade.tint},
        {"contrast", grade.contrast}, {"saturation", grade.saturation}, {"vibrance", grade.vibrance},
        {"lift", vec3(grade.lift)}, {"gamma", vec3(grade.gamma)}, {"gain", vec3(grade.gain)}};
}

Scene parseScene(const Json& document) {
    requireObject(document, "Scene");
    if (document.value("version", 0) != 1) {
        throw std::invalid_argument("Unsupported scene version");
    }
    const auto& entities = document.at("entities");
    if (!entities.is_array() || entities.size() > maxSceneEntities) {
        throw std::invalid_argument("Scene entities must be a bounded array");
    }
    Scene scene;
    scene.title = document.value("title", "");
    scene.environment = document.value("environment", "");
    scene.excludeEnvironmentSun = document.value("excludeEnvironmentSun", false);
    scene.indirectEnvironment = document.value("indirectEnvironment", "");
    if (document.contains("realism")) { scene.realism = parseRealism(document.at("realism")); }
    scene.indirectIntensity = number(document.value("indirectIntensity", 1.0F));
    scene.contactOcclusionRadius = number(document.value("contactOcclusionRadius", 0.0F));
    if (scene.indirectIntensity < 0.0F || scene.contactOcclusionRadius < 0.0F) {
        throw std::invalid_argument("Indirect intensity and contact occlusion radius must be nonnegative");
    }
    scene.contactShadowStrength = number(document.value("contactShadowStrength", 0.0F));
    if (!(scene.contactShadowStrength >= 0.0F && scene.contactShadowStrength <= 1.0F)) {
        throw std::invalid_argument("Contact shadow strength must be between zero and one");
    }
    scene.shadowResolution = document.value("shadowResolution", 1024U);
    scene.localShadowResolution = document.value("localShadowResolution", 1024U);
    validateShadowResolution(scene.shadowResolution);
    validateShadowResolution(scene.localShadowResolution);
    scene.shadowDistance = document.value("shadowDistance", scene.shadowDistance);
    if (!(scene.shadowDistance >= 0.0F && scene.shadowDistance <= 10000.0F)) {
        throw std::invalid_argument("shadowDistance must be between 0 and 10000 metres");
    }
    if (const auto probes = document.find("lightProbes"); probes != document.end()) {
        requireObject(*probes, "Light probes");
        LightProbes volume{parseVec3(probes->at("minimum")), parseVec3(probes->at("maximum")),
            number(probes->value("spacing", 0.4F)), probes->value("data", ""), number(probes->value("intensity", 1.0F)),
            probes->value("live", false)};
        const auto counts = volume.counts();
        if (!(volume.spacing >= 0.05F && volume.spacing <= 8.0F) || (volume.data.empty() && !volume.live) || volume.data.size() > 4096
            || !(volume.intensity >= 0.0F && volume.intensity <= 16.0F)
            || glm::any(glm::lessThan(volume.maximum - volume.minimum, glm::vec3(volume.spacing)))
            || static_cast<uint64_t>(counts.x) * counts.y * counts.z > (volume.live ? 8192U : 32768U)) {
            throw std::invalid_argument("Light probes need a box at least one spacing wide, a spacing from 0.05 to 8, "
                "a data asset unless they are live, an intensity from 0 to 16, and at most 32768 probes (8192 live ones)");
        }
        if (const auto layers = probes->find("layers"); layers != probes->end()) {
            if (!layers->is_array() || layers->size() > 3) {
                throw std::invalid_argument("Light probe layers must be an array of at most three groups");
            }
            for (const auto& layer : *layers) {
                requireObject(layer, "Light probe layer");
                ProbeLayer group{layer.value("name", ""), {}};
                const auto members = layer.find("members");
                if (members == layer.end() || !members->is_array() || members->empty() || members->size() > 64) {
                    throw std::invalid_argument("A light probe layer needs one to 64 member entity names");
                }
                for (const auto& member : *members) {
                    if (!member.is_string() || member.get<std::string>().empty()) {
                        throw std::invalid_argument("Light probe layer members are entity names");
                    }
                    group.members.push_back(member.get<std::string>());
                }
                volume.layers.push_back(std::move(group));
            }
        }
        const auto capture = [&volume](const Json& source) {
            requireObject(source, "Reflection probe");
            ReflectionProbe box{parseVec3(source.at("position")), parseVec3(source.at("minimum")),
                parseVec3(source.at("maximum")), source.value("data", ""), number(source.value("fade", 0.3F))};
            if (box.data.empty() || box.data.size() > 4096 || !(box.fade >= 0.01F && box.fade <= 100.0F)
                || glm::any(glm::lessThan(box.maximum - box.minimum, glm::vec3(0.1F)))
                || glm::any(glm::lessThan(box.position, box.minimum))
                || glm::any(glm::greaterThan(box.position, box.maximum))) {
                throw std::invalid_argument("A reflection probe needs a data asset, a box at least 0.1 wide "
                    "that contains its position, and a fade from 0.01 to 100");
            }
            volume.reflections.push_back(std::move(box));
        };
        if (const auto reflection = probes->find("reflection"); reflection != probes->end()) { capture(*reflection); }
        if (const auto reflections = probes->find("reflections"); reflections != probes->end()) {
            if (!reflections->is_array() || volume.reflections.size() + reflections->size() > 8) {
                throw std::invalid_argument("Light probes take an array of at most eight reflections");
            }
            for (const auto& reflection : *reflections) { capture(reflection); }
        }
        scene.lightProbes = volume;
    }
    if (document.contains("script")) {
        throw std::invalid_argument("Gameplay scripts are unsupported. Scene game logic is native.");
    }
    scene.ui = document.value("ui", "");
    if (const auto detail = document.find("detail"); detail != document.end()) {
        if (!detail->is_object()) { throw std::invalid_argument("Scene detail must be an object"); }
        scene.detail.pixelError = detail->value("pixelError", scene.detail.pixelError);
        scene.detail.fade = detail->value("fade", scene.detail.fade);
        if (!(scene.detail.pixelError >= 0.0F && scene.detail.pixelError <= 64.0F)
            || !(scene.detail.fade >= 0.0F && scene.detail.fade <= 0.5F)) {
            throw std::invalid_argument("Scene detail needs pixelError 0..64 and fade 0..0.5");
        }
    }
    if (const auto screen = document.find("screenReflections"); screen != document.end()) {
        requireObject(*screen, "Scene screenReflections");
        scene.screenReflections = {number(screen->value("intensity", 1.0F)), number(screen->value("distance", scene.screenReflections.distance))};
        if (!(scene.screenReflections.intensity >= 0.0F && scene.screenReflections.intensity <= 1.0F)
            || !(scene.screenReflections.distance >= 0.1F && scene.screenReflections.distance <= 10000.0F)) {
            throw std::invalid_argument("Scene screenReflections need an intensity from 0 to 1 and a distance from 0.1 to 10000 metres");
        }
    }
    if (const auto found = document.find("volumetricFog"); found != document.end()) {
        requireObject(*found, "Scene volumetricFog");
        auto& fog = scene.volumetricFog;
        fog.density = number(found->value("density", 0.02F));
        fog.anisotropy = number(found->value("anisotropy", fog.anisotropy));
        fog.height = number(found->value("height", fog.height));
        fog.falloff = number(found->value("falloff", fog.falloff));
        fog.distance = number(found->value("distance", fog.distance));
        if (const auto color = found->find("color"); color != found->end()) { fog.color = parseVec3(*color); }
        if (!(fog.density >= 0.0F && fog.density <= 1.0F) || !(std::abs(fog.anisotropy) <= 0.95F)
            || !(fog.falloff >= 0.0F && fog.falloff <= 10.0F) || !(fog.distance >= 1.0F && fog.distance <= 2000.0F)
            || glm::any(glm::lessThan(fog.color, glm::vec3(0.0F)))) {
            throw std::invalid_argument("Scene volumetricFog needs density 0..1, anisotropy -0.95..0.95, falloff 0..10, "
                "distance 1..2000 and a color that is not negative");
        }
    }
    if (const auto bounce = document.find("bounce"); bounce != document.end()) {
        scene.bounce = {bounce->value("intensity", 1.0F), bounce->value("distance", scene.bounce.distance)};
        if (!(scene.bounce.intensity >= 0.0F && scene.bounce.intensity <= 4.0F)
            || !(scene.bounce.distance >= 0.1F && scene.bounce.distance <= 100.0F)) {
            throw std::invalid_argument("Scene bounce needs an intensity from 0 to 4 and a distance from 0.1 to 100 metres");
        }
    }
    if (document.contains("exposure")) {
        const auto& exposure = document.at("exposure");
        applyExposure(scene.exposure, exposure);
    }
    if (document.contains("grading")) {
        applyGrade(scene.grading, document.at("grading"));
    }
    if (const auto water = document.find("water"); water != document.end()) {
        requireObject(*water, "Water basin");
        water::Basin basin;
        basin.minimum = parseVec3(water->at("minimum"));
        basin.maximum = parseVec3(water->at("maximum"));
        if (water->contains("extinction")) { basin.extinction = parseVec3(water->at("extinction")); }
        if (water->contains("scatter")) { basin.scatter = parseVec3(water->at("scatter")); }
        basin.ior = number(water->value("ior", basin.ior));
        basin.reflectionProbe = water->value("reflectionProbe", "");
        basin.surfaceProbe = water->value("surfaceProbe", "");
        basin.swell = number(water->value("swell", 0.0F));
        if (basin.swell < 0.0F || basin.swell > 3.0F || basin.swell >= basin.maximum.y - basin.minimum.y) {
            throw std::invalid_argument("Water swell must be 0..3 meters and less than the basin depth");
        }
        if (const auto chart = water->find("chart"); chart != water->end()) {
            const auto origin = parseVec3(chart->at("grid"));
            basin.chartOrigin = {origin.x,origin.y};
            basin.chartSpacing = origin.z;
            const auto& samples = chart->at("samples");
            if (origin.z <= 0 || !samples.is_array()
                || water->contains("floor") || water->value("opticsWallInset",0.0F) != 0) {
                throw std::invalid_argument("Water chart requires positive spacing and an array of samples without a floor profile");
            }
            water::chartSideForCount(samples.size());
            basin.chart.reserve(samples.size());
            const bool regional=samples.front().size()==6;
            if(regional && chart->contains("wind")){
                const auto& wind=chart->at("wind");
                basin.wind={number(wind.at(0)),number(wind.at(1))};
            }
            for (const auto& entry : samples) {
                if (!entry.is_array() || entry.size() != (regional ? 6u : 2u)) { throw std::invalid_argument("Inconsistent chart layers"); }
                if(regional){
                    basin.currents.emplace_back(number(entry[2]),number(entry[3]));
                    basin.stages.emplace_back(number(entry[4]),number(entry[5]));
                }
                const glm::vec2 sample{number(entry[0]),number(entry[1])};
                if (sample.x < basin.minimum.y || sample.y < 0 || sample.y > 1) {
                    throw std::invalid_argument("Water chart floor or turbidity outside range");
                }
                basin.chart.push_back(sample);
            }
        }
        basin.opticsWallInset = number(water->value("opticsWallInset", 0.0F));
        if (const auto floor = water->find("floor"); floor != water->end()) {
            if (!floor->is_array() || floor->size() < 2 || floor->size() > water::maxFloorPoints) {
                throw std::invalid_argument("Water floor requires 2 to 8 control points");
            }
            for (const auto& point : *floor) {
                if (!point.is_array() || point.size() != 2) {
                    throw std::invalid_argument("Water floor control points must be [x, height]");
                }
                const glm::vec2 sample{number(point[0]), number(point[1])};
                if (sample.y < basin.minimum.y || sample.y >= basin.maximum.y
                    || (!basin.floor.empty() && basin.floor.back().x >= sample.x)) {
                    throw std::invalid_argument("Water floor control points must rise in x and stay within the basin height");
                }
                basin.floor.push_back(sample);
            }
            if (basin.floor.front().x != basin.minimum.x || basin.floor.back().x != basin.maximum.x) {
                throw std::invalid_argument("Water floor must cover the basin width");
            }
        }
        for (glm::length_t axis = 0; axis < 3; ++axis) {
            if (basin.maximum[axis] - basin.minimum[axis] < 0.05F
                || basin.extinction[axis] < 0.0F || basin.extinction[axis] > 10.0F
                || basin.scatter[axis] < 0.0F || basin.scatter[axis] > 16.0F) {
                throw std::invalid_argument("Invalid water bounds or optical coefficients");
            }
        }
        if (basin.ior < 1.0F || basin.ior > 2.0F) {
            throw std::invalid_argument("Water IOR must be between 1 and 2");
        }
        const auto span = basin.maximum - basin.minimum;
        if (basin.opticsWallInset < 0.0F || basin.opticsWallInset >= std::min(span.x, span.z) * 0.5F
            || (basin.opticsWallInset > 0.0F && !basin.floor.empty())) {
            throw std::invalid_argument("Water optics wall inset must fit inside a flat-bottomed basin");
        }
        scene.water = basin;
    }
    if (const auto pane = document.find("glazing"); pane != document.end()) {
        requireObject(*pane, "Glazing");
        Glazing glass{parseVec3(pane->at("center")), parseVec3(pane->at("across")), parseVec3(pane->at("up")),
            number(pane->at("halfWidth")), number(pane->at("halfHeight")), number(pane->value("reflectivity", 0.65F))};
        if (glass.halfWidth <= 0.0F || glass.halfHeight <= 0.0F || glass.reflectivity < 0.0F
            || glass.reflectivity > 1.0F || glm::length(glass.across) < 0.001F || glm::length(glass.up) < 0.001F) {
            throw std::invalid_argument("Invalid glazing size, orientation, or reflectivity");
        }
        glass.across = glm::normalize(glass.across);
        glass.up = glm::normalize(glass.up);
        if (std::abs(glm::dot(glass.across, glass.up)) > 0.001F) {
            throw std::invalid_argument("Glazing across and up vectors must be perpendicular");
        }
        scene.glazing = glass;
    }
    if (document.contains("effects")) {
        const auto& effects = document.at("effects");
        requireObject(effects, "Scene effects");
        auto& target = scene.effects;
        target.clouds = effects.value("clouds", target.clouds);
        target.coverage = number(effects.value("coverage", target.coverage));
        target.cloudBase = number(effects.value("cloudBase", target.cloudBase));
        target.cloudTop = number(effects.value("cloudTop", target.cloudTop));
        target.cloudPhysics = effects.value("cloudPhysics", target.cloudPhysics);
        target.cloudHumidity = number(effects.value("cloudHumidity", target.cloudHumidity));
        target.cloudHeat = number(effects.value("cloudHeat", target.cloudHeat));
        target.cloudTimeScale = number(effects.value("cloudTimeScale", target.cloudTimeScale));
        if (target.cloudHumidity < 0.05F || target.cloudHumidity > 1.0F || target.cloudHeat < 0.0F || target.cloudHeat > 1000.0F)
            throw std::invalid_argument("Cloud humidity or heating out of range");
        if (target.cloudTimeScale < 0.1F || target.cloudTimeScale > 60.0F)
            throw std::invalid_argument("Cloud time scale must be between 0.1 and 60");
        target.fogDensity = number(effects.value("fogDensity", target.fogDensity));
        target.fogFalloff = number(effects.value("fogFalloff", target.fogFalloff));
        if (effects.contains("fogTint")) { target.fogTint = parseVec3(effects.at("fogTint")); }
        target.fogTintShare = number(effects.value("fogTintShare", target.fogTintShare));
        target.proceduralSky = effects.value("proceduralSky", target.proceduralSky);
        if (target.fogFalloff < 0.00001F || target.fogFalloff > 1.0F || target.fogTintShare < 0.0F || target.fogTintShare > 1.0F
            || std::min({target.fogTint.x, target.fogTint.y, target.fogTint.z}) < 0.0F) {
            throw std::invalid_argument("Scene haze exceeds its supported range");
        }
        target.particles = number(effects.value("particles", target.particles));
        target.wetness = number(effects.value("wetness", target.wetness));
        target.puddles = number(effects.value("puddles", target.puddles));
        target.rain = number(effects.value("rain", target.rain));
        if (std::min({target.wetness, target.puddles, target.rain}) < 0.0F || std::max({target.wetness, target.puddles, target.rain}) > 1.0F) {
            throw std::invalid_argument("Wetness, puddles and rain must be between 0 and 1");
        }
        if (effects.contains("emitter")) { target.emitter = parseVec3(effects.at("emitter")); }
        if (effects.contains("particleColor")) { target.particleColor = parseVec3(effects.at("particleColor")); }
        if (target.coverage < 0.0F || target.coverage > 1.0F || target.fogDensity < 0.0F
            || target.fogDensity > 1.0F || target.particles < 0.0F || target.particles > 4.0F
            || target.cloudBase < -1000.0F || target.cloudTop > 1000.0F || target.cloudTop - target.cloudBase < 0.5F
            || std::min({target.particleColor.x, target.particleColor.y, target.particleColor.z}) < 0.0F) {
            throw std::invalid_argument("Scene effects exceed their supported range");
        }
    }
    std::vector<std::pair<Entity, std::string>> pendingParents;
    for (const auto& entry : entities) {
        requireObject(entry, "Entity");
        const auto kind = parseKind(entry.value("kind", "entity"));
        const auto entity = scene.world.spawn(entry.at("name").get<std::string>(), kind,
            parseTransform(entry.value("transform", Json::object())), entry.at("uuid").get<std::string>());
        const auto fields = entry.value("components", Json::object());
        requireObject(fields, "Components");
        for (const auto& [key, component] : fields.items()) {
            if (key == "mesh") {
                scene.world.setMesh(entity, parseMesh(component));
            } else if (key == "light") {
                scene.world.setLight(entity, parseLight(component));
            } else if (key == "camera") {
                scene.world.setCamera(entity, parseCamera(component));
            } else {
                throw std::invalid_argument("Unknown scene component: " + key);
            }
        }
        if (entry.contains("parent")) {
            pendingParents.emplace_back(entity, entry.at("parent").get<std::string>());
        }
    }
    for (const auto& [entity, uuid] : pendingParents) {
        const auto ancestor = scene.world.byUuid(uuid);
        if (!ancestor) {
            throw std::invalid_argument("Scene parent UUID is missing");
        }
        scene.world.setParent(entity, ancestor);
    }
    if (document.contains("camera")) {
        scene.camera = scene.world.byUuid(document.at("camera").get<std::string>());
        if (!scene.camera || !scene.world.camera(*scene.camera)) {
            throw std::invalid_argument("Scene camera UUID must reference a camera component");
        }
    }
    return scene;
}

Json serializeRealism(const Realism& settings) {
    Json fields = Json::object();
    for (const auto& control : realismControls) {
        fields[control.name] = settings.*control.member;
    }
    return fields;
}

Realism parseRealism(const Json& settings, Realism base) {
    requireObject(settings, "realism");
    size_t read = 0;
    for (const auto& control : realismControls) {
        if (!settings.contains(control.name)) { continue; }
        const auto& raw = settings.at(control.name);
        if (!raw.is_number() || !(raw >= control.low && raw <= control.high)) {
            throw std::invalid_argument(std::string("Invalid realism.") + control.name);
        }
        base.*control.member = number(raw);
        ++read;
    }
    if (read != settings.size()) { throw std::invalid_argument("Unknown realism control"); }
    return base;
}

Scene instantiate(const Scene& blueprint) {
    Scene scene{blueprint.world.clone(), blueprint.title, blueprint.environment, blueprint.excludeEnvironmentSun,
        blueprint.ui, std::nullopt, blueprint.effects, blueprint.grading,
        blueprint.exposure, blueprint.water, blueprint.indirectEnvironment,
        blueprint.indirectIntensity, blueprint.contactOcclusionRadius, blueprint.contactShadowStrength,
        blueprint.shadowResolution, blueprint.localShadowResolution, blueprint.shadowDistance, blueprint.glazing, blueprint.lightProbes,
        blueprint.detail,
        blueprint.bounce, blueprint.screenReflections, blueprint.volumetricFog, blueprint.realism, blueprint.grass};
    if (blueprint.camera) {
        scene.camera = scene.world.byUuid(blueprint.world.identity(*blueprint.camera).uuid);
    }
    return scene;
}

Json serialize(const Scene& scene) {
    auto result = Json{{"version", 1}, {"entities", Json::array()}};
    auto ordered = scene.world.entities();
    std::ranges::sort(ordered, [&scene](Entity a, Entity b) {
        return scene.world.identity(a).uuid < scene.world.identity(b).uuid;
    });
    for (const auto entity : ordered) {
        auto entry = inspect(scene.world, entity);
        entry["uuid"] = entry.at("sceneUuid");
        entry.erase("sceneUuid");
        entry.erase("entityId");
        result["entities"].push_back(std::move(entry));
    }
    if (!scene.environment.empty()) {
        result["environment"] = scene.environment;
        if (scene.excludeEnvironmentSun) { result["excludeEnvironmentSun"] = true; }
    }
    if (!scene.indirectEnvironment.empty()) { result["indirectEnvironment"] = scene.indirectEnvironment; }
    if (scene.indirectIntensity != 1.0F) { result["indirectIntensity"] = scene.indirectIntensity; }
    if (scene.realism != Realism{}) { result["realism"] = serializeRealism(scene.realism); }
    if (scene.contactOcclusionRadius > 0.0F) { result["contactOcclusionRadius"] = scene.contactOcclusionRadius; }
    if (scene.contactShadowStrength > 0.0F) { result["contactShadowStrength"] = scene.contactShadowStrength; }
    if (scene.shadowResolution != 1024) { result["shadowResolution"] = scene.shadowResolution; }
    if (scene.localShadowResolution != 1024) { result["localShadowResolution"] = scene.localShadowResolution; }
    if (scene.shadowDistance != 1200.0F) { result["shadowDistance"] = scene.shadowDistance; }
    if (const auto& probes = scene.lightProbes) {
        result["lightProbes"] = {{"minimum", vec3(probes->minimum)}, {"maximum", vec3(probes->maximum)},
            {"spacing", probes->spacing}, {"data", probes->data}, {"intensity", probes->intensity}};
        if (probes->live) { result["lightProbes"]["live"] = true; }
        for (const auto& layer : probes->layers) {
            result["lightProbes"]["layers"].push_back({{"name", layer.name}, {"members", layer.members}});
        }
        for (const auto& reflection : probes->reflections) {
            Json box{{"position", vec3(reflection.position)}, {"minimum", vec3(reflection.minimum)},
                {"maximum", vec3(reflection.maximum)}, {"data", reflection.data}};
            if (reflection.fade != 0.3F) { box["fade"] = reflection.fade; }
            if (probes->reflections.size() == 1) {
                result["lightProbes"]["reflection"] = std::move(box);
            } else {
                result["lightProbes"]["reflections"].push_back(std::move(box));
            }
        }
    }
    if (const auto& pane = scene.glazing) {
        result["glazing"] = {{"center", vec3(pane->center)}, {"across", vec3(pane->across)}, {"up", vec3(pane->up)},
            {"halfWidth", pane->halfWidth}, {"halfHeight", pane->halfHeight}, {"reflectivity", pane->reflectivity}};
    }
    if (!scene.title.empty()) { result["title"] = scene.title; }
    if (!scene.ui.empty()) { result["ui"] = scene.ui; }
    if (scene.detail != Detail{}) {
        result["detail"] = {{"pixelError", scene.detail.pixelError}, {"fade", scene.detail.fade}};
    }
    if (scene.bounce != Bounce{}) {
        result["bounce"] = {{"intensity", scene.bounce.intensity}, {"distance", scene.bounce.distance}};
    }
    if (const auto& fog = scene.volumetricFog; fog != VolumetricFog{}) {
        result["volumetricFog"] = {{"density", fog.density}, {"anisotropy", fog.anisotropy}, {"height", fog.height},
            {"falloff", fog.falloff}, {"color", vec3(fog.color)}, {"distance", fog.distance}};
    }
    if (scene.screenReflections != ScreenReflections{}) {
        result["screenReflections"] = {{"intensity", scene.screenReflections.intensity}, {"distance", scene.screenReflections.distance}};
    }
    if (scene.exposure != ExposureSettings{}) {
        result["exposure"] = serializeExposure(scene.exposure);
        // Older readers ignore fields they do not know; keep files minimal when the new ones are defaults.
        const ExposureSettings defaults;
        if (scene.exposure.compensation == defaults.compensation) { result["exposure"].erase("compensation"); }
        if (scene.exposure.minimumStops == defaults.minimumStops) { result["exposure"].erase("minimumStops"); }
        if (scene.exposure.maximumStops == defaults.maximumStops) { result["exposure"].erase("maximumStops"); }
        if (scene.exposure.adaptToLight == defaults.adaptToLight) { result["exposure"].erase("adaptToLight"); }
        if (scene.exposure.adaptToDark == defaults.adaptToDark) { result["exposure"].erase("adaptToDark"); }
        if (scene.exposure.skyShare == defaults.skyShare) { result["exposure"].erase("skyShare"); }
    }
    if (scene.grading != ColorGrade{}) {
        // Only the fields that differ from the defaults, so a saved grade reads as what was changed.
        const auto all = serializeGrade(scene.grading);
        const auto defaults = serializeGrade(ColorGrade{});
        Json changed = Json::object();
        for (const auto& [key, value] : all.items()) {
            if (value != defaults.at(key)) { changed[key] = value; }
        }
        result["grading"] = std::move(changed);
    }
    if (scene.camera && scene.world.alive(*scene.camera)) {
        result["camera"] = scene.world.identity(*scene.camera).uuid;
    }
    if (const auto& water = scene.water) {
        result["water"] = {{"minimum", vec3(water->minimum)}, {"maximum", vec3(water->maximum)},
            {"extinction", vec3(water->extinction)}, {"scatter", vec3(water->scatter)}, {"ior", water->ior}};
        if (!water->reflectionProbe.empty()) { result["water"]["reflectionProbe"] = water->reflectionProbe; }
        if (!water->surfaceProbe.empty()) { result["water"]["surfaceProbe"] = water->surfaceProbe; }
        if (water->swell > 0.0F) { result["water"]["swell"] = water->swell; }
        if (water->opticsWallInset > 0.0F) { result["water"]["opticsWallInset"] = water->opticsWallInset; }
        if (!water->chart.empty()) {
            auto& chart = result["water"]["chart"];
            chart["grid"] = {water->chartOrigin.x, water->chartOrigin.y, water->chartSpacing};
            auto& samples = chart["samples"];
            if(!water->currents.empty()) chart["wind"]={water->wind.x,water->wind.y};
            for(size_t k=0;k<water->chart.size();++k){
                const auto s=water->chart[k];
                if(water->currents.empty()) samples.push_back({s.x,s.y});
                else {
                    const auto c=water->currents.at(k),d=water->stages.at(k);
                    samples.push_back({s.x,s.y,c.x,c.y,d.x,d.y});
                }
            }
        }
        if (!water->floor.empty()) {
            auto floor = Json::array();
            for (const auto point : water->floor) { floor.push_back({point.x, point.y}); }
            result["water"]["floor"] = std::move(floor);
        }
    }
    if (scene.effects.clouds || scene.effects.fogDensity > 0.0F || scene.effects.particles > 0.0F || scene.effects.proceduralSky
        || scene.effects.fogTint != Effects{}.fogTint || scene.effects.fogTintShare != Effects{}.fogTintShare
        || scene.effects.fogFalloff != Effects{}.fogFalloff || scene.effects.wetness > 0.0F || scene.effects.puddles > 0.0F
        || scene.effects.rain > 0.0F) {
        const auto& effects = scene.effects;
        result["effects"] = {{"clouds", effects.clouds}, {"coverage", effects.coverage},
            {"cloudBase", effects.cloudBase}, {"cloudTop", effects.cloudTop}, {"cloudPhysics", effects.cloudPhysics},
            {"cloudHumidity", effects.cloudHumidity}, {"cloudHeat", effects.cloudHeat},
            {"cloudTimeScale", effects.cloudTimeScale}, {"fogDensity", effects.fogDensity},
            {"fogFalloff", effects.fogFalloff}, {"fogTint", vec3(effects.fogTint)}, {"fogTintShare", effects.fogTintShare},
            {"proceduralSky", effects.proceduralSky}, {"particles", effects.particles}, {"emitter", vec3(effects.emitter)},
            {"particleColor", vec3(effects.particleColor)}, {"wetness", effects.wetness}, {"puddles", effects.puddles},
            {"rain", effects.rain}};
    }
    return result;
}

} // namespace engine::world

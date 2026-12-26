#include "human/figure.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace engine::human {
namespace {

constexpr std::array<const char*, driverCount> driverNames{"root", "hips", "spine1", "spine2", "spine3", "neck", "head", "lclav", "larm", "lfore", "lhand", "rclav",
    "rarm", "rfore", "rhand", "lthigh", "lcalf", "lfoot", "lball", "rthigh", "rcalf", "rfoot", "rball"};
constexpr std::array<int, driverCount> driverParents{-1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 4, 11, 12, 13, 1, 15, 16, 17, 1, 19, 20, 21};

// The part of a turn that goes about an axis.
glm::quat twistOf(const glm::quat& q, const glm::vec3& axis) {
    const float along = glm::dot(glm::vec3(q.x, q.y, q.z), axis);
    const glm::quat t(q.w, axis.x * along, axis.y * along, axis.z * along);
    const float length = glm::length(t);
    if (length < 1e-6F) { return {1, 0, 0, 0}; }
    return t.w < 0 ? -t / length : t / length;
}
glm::quat part(const glm::quat& q, float share) { return glm::slerp(glm::quat(1, 0, 0, 0), q, share); }

} // namespace

std::array<int, driverCount> Rig::parents() { return driverParents; }

Rig::Rig(const Atlas& atlas, const Body& body) {
    auto made = std::make_shared<assets::Skeleton>();
    const auto names = atlas.joints();
    const auto parents = atlas.parents();
    for (size_t j = 0; j < names.size(); ++j) {
        assets::SkeletonNode node;
        node.name = names[j];
        node.parent = parents[j];
        node.translation = body.joint[j] - (parents[j] < 0 ? glm::vec3(0.0F) : body.joint[size_t(parents[j])]);
        made->nodes.push_back(std::move(node));
        made->paletteNodes.push_back(uint32_t(j));
        made->inverseBind.push_back(glm::translate(glm::mat4(1.0F), -body.joint[j]));
    }
    skeleton = made;
    for (size_t d = 0; d < driverCount; ++d) { joint_[d] = atlas.joint(driverNames[d]); }
    const auto toward = [&](int from, int to) { return glm::normalize(body.joint[size_t(to)] - body.joint[size_t(from)]); };
    const auto named = [&](const std::string& name) { return atlas.joint(name); };
    for (int side = 0; side < 2; ++side) {
        const std::string s = side == 0 ? "l" : "r";
        const int arm = named(s + "arm"), fore = named(s + "fore"), hand = named(s + "hand"), thigh = named(s + "thigh"), calf = named(s + "calf");
        upper_[size_t(side)] = {arm, named(s + "armA"), named(s + "armB"), side == 0 ? 8 : 12, toward(arm, fore)};
        upper_[size_t(2 + side)] = {thigh, named(s + "thighA"), named(s + "thighB"), side == 0 ? 15 : 19, toward(thigh, calf)};
        fore_[size_t(side)] = {fore, named(s + "foreB"), named(s + "foreC"), hand, toward(fore, hand)};
        // The palm's own directions: across the knuckles, and out of the back of the hand.
        const auto at = [&](int f, int k) { return body.joint[size_t(named(s + "f" + std::to_string(f) + std::to_string(k)))]; };
        const glm::vec3 across = glm::normalize(at(2, 1) - at(5, 1)), ahead = glm::normalize(at(3, 1) - body.joint[size_t(hand)]);
        const glm::vec3 back = glm::normalize(glm::cross(across, ahead)) * (side == 0 ? 1.0F : -1.0F);
        palm[size_t(side)] = {ahead, back, glm::distance(at(3, 1), body.joint[size_t(hand)])};
        for (int f = 0; f < 5; ++f) {
            auto& finger = fingers_[size_t(side)][size_t(f)];
            for (int k = 0; k < 3; ++k) {
                finger.bone[size_t(k)] = named(s + "f" + std::to_string(f + 1) + std::to_string(k + 1));
                const glm::vec3 bone = k < 2 ? at(f + 1, k + 2) - at(f + 1, k + 1) : at(f + 1, 3) - at(f + 1, 2);
                // A finger folds into the palm; the thumb folds across it.
                const glm::vec3 into = f == 0 ? glm::normalize(-across * 0.8F - back * 0.6F) : -back;
                finger.hinge[size_t(k)] = glm::normalize(glm::cross(glm::normalize(bone), into));
            }
            finger.aside = back * (side == 0 ? 1.0F : -1.0F);
        }
        eye_[size_t(side)] = named(s + "eye");
    }
    jaw_ = named("jaw");
    for (size_t side = 0; side < 2; ++side) { const std::string k = side == 0 ? "l" : "r"; upperArm[side] = glm::normalize(body.joint[size_t(atlas.joint(k + "fore"))] - body.joint[size_t(atlas.joint(k + "arm"))]); }
}

std::array<glm::vec3, driverCount> Rig::rest() const {
    std::array<glm::vec3, driverCount> out{};
    for (size_t d = 0; d < driverCount; ++d) {
        for (int j = joint_[d]; j >= 0; j = skeleton->nodes[size_t(j)].parent) { out[d] += skeleton->nodes[size_t(j)].translation; }
    }
    return out;
}

glm::quat Rig::fold(size_t side, const glm::quat& fore) const { return fore * glm::inverse(twistOf(fore, fore_[side].axis)); }

void Rig::pose(std::span<const glm::quat, driverCount> drivers, const Touch& touch, std::span<glm::quat> turns) const {
    for (auto& q : turns) { q = glm::quat(1, 0, 0, 0); }
    for (size_t d = 0; d < driverCount; ++d) { turns[size_t(joint_[d])] = drivers[d]; }
    for (const auto& limb : upper_) {
        const glm::quat whole = drivers[size_t(limb.driver)], twist = twistOf(whole, limb.axis), swing = whole * glm::inverse(twist);
        turns[size_t(limb.first)] = swing;
        turns[size_t(limb.second)] = swing * part(twist, 0.5F);
    }
    for (size_t side = 0; side < 2; ++side) {
        const auto& f = fore_[side];
        const size_t d = side == 0 ? 9 : 13;
        // The elbow only folds; the turning of the forearm and of the hand run out along it together.
        const glm::quat bend = drivers[d], turned = twistOf(bend, f.axis), fold = bend * glm::inverse(turned), hand = turned * drivers[d + 1];
        const glm::quat twist = twistOf(hand, f.axis);
        turns[size_t(f.bone)] = fold;
        turns[size_t(f.middle)] = part(twist, 0.45F);
        turns[size_t(f.end)] = part(twist, 0.92F);
        turns[size_t(f.hand)] = hand;
        for (size_t k = 0; k < 5; ++k) {
            const auto& finger = fingers_[side][k];
            const float c = touch.curl[side][k], shut = k == 0 ? std::clamp((c - 0.5F) / 0.5F, 0.0F, 1.0F) : 0.0F;   // A closing thumb comes across the fingers.
            const std::array<float, 3> fold3 = k == 0 ? std::array{0.35F * c + 0.20F * shut, 0.75F * c + 0.25F * shut, 1.0F * c + 0.15F * shut} : std::array{1.55F * c, 1.86F * c, 1.20F * c};
            for (size_t b = 0; b < 3; ++b) { turns[size_t(finger.bone[b])] = glm::angleAxis(fold3[b], finger.hinge[b]); }
            const float fan = touch.spread[side] * (k == 0 ? 0.5F : (2.0F - float(k)) * 0.16F) - 0.25F * shut;
            turns[size_t(finger.bone[0])] = glm::angleAxis(fan, finger.aside) * turns[size_t(finger.bone[0])];
        }
        turns[size_t(eye_[side])] = glm::angleAxis(touch.gaze.x, glm::vec3(0, 1, 0)) * glm::angleAxis(-touch.gaze.y, glm::vec3(1, 0, 0));
    }
    turns[size_t(jaw_)] = glm::angleAxis(touch.jaw, glm::vec3(1, 0, 0));
}

std::shared_ptr<assets::Mesh> figure(const Atlas& atlas, const Body& body, const Rig& rig, const Paint& paint) {
    auto mesh = std::make_shared<assets::Mesh>();
    mesh->skeleton = rig.skeleton;
    using Surface = assets::Material::Surface;
    assets::Material skin;
    skin.baseColor = glm::vec4(paint.skin, 1.0F);
    skin.roughness = 0.5F;
    skin.surface = Surface::skin;
    skin.skinSweat = paint.sweat;
    std::array<assets::Material, 2> skins{skin, skin};
    for (size_t s = 0; s < 2; ++s) {
        const auto& sheet = paint.maps.sheet[s];
        skins[s].albedo = sheet.colour;
        skins[s].normal = sheet.normal;
        if (sheet.surface) { skins[s].roughnessMap = skins[s].metallicMap = skins[s].occlusion = sheet.surface; skins[s].gltfMetalRough = true; skins[s].roughness = 1.0F; }
    }
    assets::Material eyes;
    eyes.surface = Surface::eye;
    eyes.roughness = 0.32F;
    eyes.clearcoat = 1.0F;
    eyes.clearcoatRoughness = 0.03F;
    eyes.dielectricF0 = 0.002F;  // The tear film does the shining; under it nothing does.
    eyes.albedo = paint.eyeColour;
    assets::Material teeth;
    teeth.baseColor = {0.42F, 0.37F, 0.30F, 1.0F};
    teeth.roughness = 0.25F;
    assets::Material gums;
    gums.baseColor = {0.42F, 0.13F, 0.11F, 1.0F};
    gums.roughness = 0.3F;
    mesh->materials = {skins[0], eyes, teeth, gums, skins[1]};

    const size_t corners = atlas.cornerVertex.size();
    mesh->vertices.resize(corners);
    mesh->centres.resize(corners);
    std::vector<glm::vec3> along(corners, glm::vec3(0.0F));
    std::vector<bool> onBody(corners, false);
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
        const auto part = atlas.quadPart[q];
        if (part == Atlas::leftEye || part == Atlas::rightEye) { continue; }  // Made below, rounder.
        const uint32_t* c = &atlas.corners[4 * q];
        for (const int k : {0, 1, 2, 0, 2, 3}) { mesh->indices.push_back(c[k]); }
        if (part == Atlas::skin && atlas.quadSheet[q] == 1) { for (int k = 0; k < 4; ++k) { onBody[c[k]] = true; } }
        const auto p = [&](int k) { return body.fine[atlas.cornerVertex[c[k]]]; };
        const auto uv = [&](int k) { return atlas.cornerUv[c[k]]; };
        const glm::vec3 a = p(1) - p(0) + p(2) - p(3), b = p(3) - p(0) + p(2) - p(1);
        const glm::vec2 s = uv(1) - uv(0) + uv(2) - uv(3), t = uv(3) - uv(0) + uv(2) - uv(1);
        const float area = s.x * t.y - s.y * t.x;
        if (std::abs(area) < 1e-14F) { continue; }
        const glm::vec3 tangent = glm::normalize((a * t.y - b * s.y) * (area < 0 ? -1.0F : 1.0F) + glm::vec3(1e-9F));
        for (int k = 0; k < 4; ++k) { along[c[k]] += tangent; }
    }
    for (size_t i = 0; i < corners; ++i) {
        const uint32_t v = atlas.cornerVertex[i];
        auto& out = mesh->vertices[i];
        out.position = body.fine[v];
        out.morph = atlas.cornerPart[i] == Atlas::skin ? v : UINT32_MAX;
        out.normal = body.normal[v];
        out.uv = {atlas.cornerUv[i].x, 1.0F - atlas.cornerUv[i].y};
        glm::vec3 t = along[i] - out.normal * glm::dot(along[i], out.normal);
        const float length = glm::length(t);
        out.tangent = glm::vec4(length > 1e-6F ? t / length : glm::vec3(1, 0, 0), 1.0F);
        const auto part = atlas.cornerPart[i];
        out.material = part == Atlas::skin ? (onBody[i] ? 4U : 0U) : part == Atlas::tongue ? 3U : part == Atlas::upperTeeth || part == Atlas::lowerTeeth ? 2U : 1U;
        for (int k = 0; k < 4; ++k) { out.joints[k] = atlas.skinJoint[4 * v + size_t(k)]; out.weights[k] = atlas.skinWeight[4 * v + size_t(k)]; }
        mesh->centres[i] = body.centre[v];
    }

    // Eyeballs, mapped by the angle from straight ahead: half the picture is 100 degrees. The iris is as wide as a real one.
    for (int side = 0; side < 2; ++side) {
        const int joint = atlas.joint(side == 0 ? "leye" : "reye");
        const glm::vec3 centre = body.joint[size_t(joint)];
        const float radius = 0.01495F * body.scale;
        const float iris = std::asin(0.00605F / radius), most = glm::radians(100.0F);
        const auto place = [&](float angle) { return angle / iris * eyes.eyeIris; };
        const uint32_t first = uint32_t(mesh->vertices.size());
        constexpr int rings = 22, spokes = 40;
        for (int r = 0; r <= rings; ++r) {
            const float x = float(r) / rings, angle = most * (0.45F * x + 0.55F * x * x);
            for (int s = 0; s < spokes; ++s) {
                const float turn = glm::two_pi<float>() * float(s) / spokes;
                assets::Vertex v{};
                v.normal = {std::sin(angle) * std::cos(turn), std::sin(angle) * std::sin(turn), std::cos(angle)};
                v.position = centre + v.normal * radius;
                v.uv = {0.5F + std::min(place(angle), 0.499F) * std::cos(turn), 0.5F - std::min(place(angle), 0.499F) * std::sin(turn)};
                const glm::vec3 t = glm::vec3(1, 0, 0) - v.normal * v.normal.x;
                v.tangent = glm::vec4(glm::normalize(t + glm::vec3(0, 0, 1e-6F)), 1.0F);
                v.material = 1;
                v.joints[0] = uint16_t(joint);
                v.weights[0] = 1.0F;
                mesh->vertices.push_back(v);
                mesh->centres.push_back(centre);
            }
        }
        for (uint32_t r = 0; r < rings; ++r) {
            for (uint32_t s = 0; s < spokes; ++s) {
                const uint32_t a = first + r * spokes + s, b = first + r * spokes + (s + 1) % spokes, c = a + spokes, d = b + spokes;
                for (const uint32_t i : {a, c, d, a, d, b}) { mesh->indices.push_back(i); }
            }
        }
    }
    return mesh;
}

void secondSkin(const Atlas& atlas, const Body& body, const std::function<bool(glm::vec3)>& covers, float out, const assets::Material& material, assets::Mesh& mesh) {
    const auto index = uint32_t(mesh.materials.size());
    mesh.materials.push_back(material);
    std::vector<uint32_t> at(atlas.cornerVertex.size(), UINT32_MAX);
    for (size_t q = 0; q < atlas.quadPart.size(); ++q) {
        if (atlas.quadPart[q] != Atlas::skin) { continue; }
        const uint32_t* c = &atlas.corners[4 * q];
        bool in = true;
        for (int k = 0; k < 4; ++k) { in = in && covers(body.fine[atlas.cornerVertex[c[k]]]); }
        if (!in) { continue; }
        for (int k = 0; k < 4; ++k) {
            if (at[c[k]] != UINT32_MAX) { continue; }
            at[c[k]] = uint32_t(mesh.vertices.size());
            auto v = mesh.vertices[c[k]];
            v.position += v.normal * out;
            v.material = index;
            mesh.vertices.push_back(v);
            mesh.centres.push_back(mesh.centres[c[k]]);
        }
        for (const int k : {0, 1, 2, 0, 2, 3}) { mesh.indices.push_back(at[c[k]]); }
    }
}

} // namespace engine::human

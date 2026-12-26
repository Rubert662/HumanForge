#include "assets/animation.hpp"

#include <cstring>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::assets {
namespace {

// Key interval and fraction for time within channel times (clamped).
std::pair<size_t, float> locate(const std::vector<float>& times, float time) {
    if (times.size() < 2 || time <= times.front()) { return {0, 0.0F}; }
    if (time >= times.back()) { return {times.size() - 1, 0.0F}; }
    const auto upper = std::ranges::upper_bound(times, time);
    const size_t index = static_cast<size_t>(upper - times.begin()) - 1;
    const float span = times[index + 1] - times[index];
    return {index, span > 0.0F ? (time - times[index]) / span : 0.0F};
}

glm::vec4 sampleChannel(const AnimationChannel& channel, float time) {
    const auto [index, fraction] = locate(channel.times, time);
    const auto& a = channel.values[index];
    if (channel.step || fraction == 0.0F || index + 1 >= channel.values.size()) { return a; }
    const auto& b = channel.values[index + 1];
    if (channel.target == AnimationChannel::Target::rotation) {
        const glm::quat qa(a.w, a.x, a.y, a.z);
        const glm::quat qb(b.w, b.x, b.y, b.z);
        const glm::quat q = glm::slerp(qa, glm::dot(qa, qb) < 0.0F ? -qb : qb, fraction);
        return {q.x, q.y, q.z, q.w};
    }
    return a + (b - a) * fraction;
}

float wrap(float time, float duration, bool loop) {
    if (duration <= 0.0F) { return 0.0F; }
    if (!loop) { return std::clamp(time, 0.0F, duration); }
    const float wrapped = std::fmod(time, duration);
    return wrapped < 0.0F ? wrapped + duration : wrapped;
}

} // namespace

void sumMorphs(std::span<const MorphTarget> morphs, uint32_t rows, std::span<const float> weights, std::vector<glm::vec4>& out) {
    out.assign(rows, glm::vec4(0.0F));
    thread_local std::vector<glm::vec3> tilts;
    bool tilted = false;
    for (size_t target = 0; target < morphs.size(); ++target) {
        const float weight = weights[target];
        if (std::abs(weight) < 1e-4F) { continue; }
        const auto& morph = morphs[target];
        for (const auto& [row, offset] : morph.offsets) { out[row] += glm::vec4(offset * weight, 0.0F); }
        if (morph.tilts.size() != morph.offsets.size()) { continue; }
        if (!tilted) { tilts.assign(rows, glm::vec3(0.0F)); tilted = true; }
        for (size_t k = 0; k < morph.tilts.size(); ++k) { tilts[morph.offsets[k].first] += morph.tilts[k] * weight; }
    }
    if (!tilted) { return; }
    for (uint32_t row = 0; row < rows; ++row) {
        const glm::ivec3 part(glm::round(glm::clamp(tilts[row], -1.0F, 1.0F) * 511.0F));
        const uint32_t packed = (uint32_t(part.x) & 1023U) | (uint32_t(part.y) & 1023U) << 10U | (uint32_t(part.z) & 1023U) << 20U;
        std::memcpy(&out[row].w, &packed, sizeof packed);  // Bits, not a number: nothing may count with it.
    }
}

Pose restPose(const Skeleton& skeleton) {
    Pose pose;
    for (const auto& node : skeleton.nodes) {
        pose.translation.push_back(node.translation);
        pose.rotation.push_back(node.rotation);
        pose.scale.push_back(node.scale);
    }
    return pose;
}

void sampleClip(const AnimationClip& clip, float time, bool loop, Pose& pose) {
    const float at = wrap(time, clip.duration, loop);
    for (const auto& channel : clip.channels) {
        if (channel.node >= pose.translation.size() || channel.values.empty()) { continue; }
        const auto value = sampleChannel(channel, at);
        switch (channel.target) {
        case AnimationChannel::Target::translation: pose.translation[channel.node] = glm::vec3(value); break;
        case AnimationChannel::Target::rotation:
            pose.rotation[channel.node] = glm::normalize(glm::quat(value.w, value.x, value.y, value.z));
            break;
        case AnimationChannel::Target::scale: pose.scale[channel.node] = glm::vec3(value); break;
        }
    }
}

void blendPoses(Pose& pose, const Pose& other, float weight) {
    const float t = std::clamp(weight, 0.0F, 1.0F);
    for (size_t node = 0; node < pose.translation.size(); ++node) {
        pose.translation[node] += (other.translation[node] - pose.translation[node]) * t;
        pose.scale[node] += (other.scale[node] - pose.scale[node]) * t;
        const glm::quat a = pose.rotation[node];
        const glm::quat b = other.rotation[node];
        pose.rotation[node] = glm::normalize(glm::slerp(a, glm::dot(a, b) < 0.0F ? -b : b, t));
    }
}

RootMotion measureRootMotion(const Skeleton& skeleton, const AnimationClip& clip) {
    RootMotion motion;
    if (clip.duration <= 0.0F) { return motion; }
    auto depth = [&](uint32_t node) {
        int levels = 0;
        for (int32_t at = static_cast<int32_t>(node); at >= 0; at = skeleton.nodes[static_cast<size_t>(at)].parent) { ++levels; }
        return levels;
    };
    const AnimationChannel* best = nullptr;
    for (const auto& channel : clip.channels) {
        if (channel.target != AnimationChannel::Target::translation || channel.values.size() < 2) { continue; }
        if (!best || depth(channel.node) < depth(best->node)) { best = &channel; }
    }
    if (!best) { return motion; }
    const glm::vec3 travel = glm::vec3(best->values.back() - best->values.front());
    const float span = best->times.back() - best->times.front();
    if (span <= 0.0F || glm::length(travel) < 0.05F) { return motion; }
    motion.node = static_cast<int32_t>(best->node);
    motion.velocity = travel / span;
    const int32_t parent = skeleton.nodes[best->node].parent;
    motion.worldVelocity = parent >= 0
        ? glm::vec3(nodeMatrices(skeleton, restPose(skeleton))[static_cast<size_t>(parent)] * glm::vec4(motion.velocity, 0.0F))
        : motion.velocity;
    return motion;
}

void removeRootMotion(const RootMotion& motion, float time, Pose& pose) {
    if (motion.node < 0) { return; }
    pose.translation[static_cast<size_t>(motion.node)] -= motion.velocity * time;
}

std::vector<glm::mat4> nodeMatrices(const Skeleton& skeleton, const Pose& pose) {
    std::vector<glm::mat4> world(skeleton.nodes.size());
    for (size_t node = 0; node < skeleton.nodes.size(); ++node) {
        const glm::mat4 local = glm::translate(glm::mat4(1.0F), pose.translation[node])
            * glm::mat4_cast(pose.rotation[node]) * glm::scale(glm::mat4(1.0F), pose.scale[node]);
        const int32_t parent = skeleton.nodes[node].parent;
        world[node] = parent >= 0 ? world[static_cast<size_t>(parent)] * local : local;
    }
    return world;
}

void skinningPalette(const Skeleton& skeleton, std::span<const glm::mat4> nodes, std::vector<glm::mat4>& palette) {
    palette.resize(skeleton.paletteNodes.size());
    for (size_t entry = 0; entry < palette.size(); ++entry) {
        palette[entry] = nodes[skeleton.paletteNodes[entry]] * skeleton.inverseBind[entry];
    }
}

namespace {

std::string canonicalName(std::string_view name) {
    std::string lower;
    for (const char c : name) { lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c)))); }
    for (const std::string_view prefix : {"mixamorig:", "mixamorig_", "mixamorig1:", "mixamorig2:", "def-", "def_", "org-",
             "bip01_", "bip01 ", "armature|", "armature_"}) {
        if (lower.starts_with(prefix)) { lower.erase(0, prefix.size()); }
    }
    if (const auto colon = lower.rfind(':'); colon != std::string::npos) { lower.erase(0, colon + 1); }
    std::string compact;
    for (const char c : lower) {
        if (c != '_' && c != '.' && c != '-' && c != ' ') { compact.push_back(c); }
    }
    return compact;
}

// Candidate names after canonicalName, for one side ("l" or "r") where the bone has one.
std::vector<std::string> candidates(HumanBone bone) {
    const auto index = static_cast<int>(bone);
    std::vector<std::string> names;
    auto sided = [&](bool left, std::initializer_list<std::string_view> list) {
        const std::string side = left ? "left" : "right", letter = left ? "l" : "r";
        for (const auto base : list) {
            names.push_back(side + std::string(base));
            names.push_back(std::string(base) + letter);
            names.push_back(letter + std::string(base));
        }
    };
    switch (bone) {
    case HumanBone::hips: return {"hips", "pelvis", "hip"};
    case HumanBone::spine: return {"spine", "spine01", "spine0"};
    case HumanBone::chest: return {"spine1", "spine02", "chest"};
    case HumanBone::upperChest: return {"spine2", "spine03", "upperchest"};
    case HumanBone::neck: return {"neck", "neck01", "neck1"};
    case HumanBone::head: return {"head"};
    default: break;
    }
    if (index >= static_cast<int>(HumanBone::leftShoulder) && index <= static_cast<int>(HumanBone::rightToes)) {
        const int limb = index - static_cast<int>(HumanBone::leftShoulder);
        const bool left = limb < 4 || (limb >= 8 && limb < 12);
        switch (limb % 4 + (limb >= 8 ? 4 : 0)) {
        case 0: sided(left, {"shoulder", "clavicle", "collar"}); break;
        case 1: sided(left, {"arm", "upperarm", "uparm"}); break;
        case 2: sided(left, {"forearm", "lowerarm", "elbow"}); break;
        case 3: sided(left, {"hand", "wrist"}); break;
        case 4: sided(left, {"upleg", "thigh", "upperleg"}); break;
        case 5: sided(left, {"leg", "calf", "lowerleg", "shin", "knee"}); break;
        case 6: sided(left, {"foot", "ankle"}); break;
        case 7: sided(left, {"toebase", "ball", "toes", "toe"}); break;
        default: break;
        }
        return names;
    }
    const int finger = index - static_cast<int>(HumanBone::leftThumb1);
    const bool left = finger < 15;
    const int digit = (finger % 15) / 3, joint = finger % 3 + 1;
    static constexpr std::array<std::array<std::string_view, 2>, 5> digits{{
        {"thumb", "thumb"}, {"index", "indexfinger"}, {"middle", "middlefinger"}, {"ring", "ringfinger"}, {"pinky", "little"}}};
    const std::string number = std::to_string(joint), padded = "0" + number;
    for (const auto base : digits[static_cast<size_t>(digit)]) {
        for (const auto& suffix : {number, padded}) {
            const std::string name = std::string(base) + suffix;
            const std::string side = left ? "left" : "right", letter = left ? "l" : "r";
            names.push_back(side + "hand" + name);
            names.push_back(side + name);
            names.push_back(name + letter);
            names.push_back(letter + name);
        }
    }
    return names;
}

glm::quat rotationOf(const glm::mat4& matrix) {
    glm::mat3 basis(matrix);
    for (int column = 0; column < 3; ++column) {
        const float length = glm::length(basis[column]);
        if (length > 1e-8F) { basis[column] /= length; }
    }
    return glm::normalize(glm::quat_cast(basis));
}

// The rotation taking direction from onto direction to (both normalised).
glm::quat between(glm::vec3 from, glm::vec3 to) {
    const float cosine = glm::dot(from, to);
    if (cosine > 0.99999F) { return glm::quat(1.0F, 0.0F, 0.0F, 0.0F); }
    if (cosine < -0.99999F) {
        glm::vec3 axis = glm::cross(glm::vec3(1, 0, 0), from);
        if (glm::dot(axis, axis) < 1e-6F) { axis = glm::cross(glm::vec3(0, 1, 0), from); }
        return glm::angleAxis(glm::pi<float>(), glm::normalize(axis));
    }
    const glm::vec3 axis = glm::cross(from, to);
    return glm::normalize(glm::quat(1.0F + cosine, axis.x, axis.y, axis.z));
}

// The bone whose position a bone points at, for lining up rest poses.
HumanBone childOf(HumanBone bone) {
    using enum HumanBone;
    switch (bone) {
    case hips: return spine;
    case spine: return chest;
    case chest: return upperChest;
    case upperChest: return neck;
    case neck: return head;
    case leftShoulder: return leftUpperArm;
    case leftUpperArm: return leftLowerArm;
    case leftLowerArm: return leftHand;
    case leftHand: return leftMiddle1;
    case rightShoulder: return rightUpperArm;
    case rightUpperArm: return rightLowerArm;
    case rightLowerArm: return rightHand;
    case rightHand: return rightMiddle1;
    case leftUpperLeg: return leftLowerLeg;
    case leftLowerLeg: return leftFoot;
    case leftFoot: return leftToes;
    case rightUpperLeg: return rightLowerLeg;
    case rightLowerLeg: return rightFoot;
    case rightFoot: return rightToes;
    default: break;
    }
    const int index = static_cast<int>(bone);
    if (index >= static_cast<int>(leftThumb1) && (index - static_cast<int>(leftThumb1)) % 3 < 2) {
        return static_cast<HumanBone>(index + 1);
    }
    return count;
}

// The torso and collarbones are upright and at ease in every rig's rest pose; the slope from one joint to the next
// there is only where the rigger put the joints. Lining those up would bend the neck and lift the shoulders to
// match the other rig. Limbs do differ (T-pose or A-pose), so they are lined up.
bool standsAlike(HumanBone bone) {
    using enum HumanBone;
    return bone == hips || bone == spine || bone == chest || bone == upperChest || bone == neck || bone == head
        || bone == leftShoulder || bone == rightShoulder;
}

} // namespace

HumanoidMap mapHumanoid(const Skeleton& skeleton) {
    HumanoidMap map;
    map.fill(-1);
    std::vector<std::string> names;
    for (const auto& node : skeleton.nodes) { names.push_back(canonicalName(node.name)); }
    for (size_t bone = 0; bone < map.size(); ++bone) {
        for (const auto& candidate : candidates(static_cast<HumanBone>(bone))) {
            const auto found = std::ranges::find(names, candidate);
            if (found != names.end()) {
                map[bone] = static_cast<int32_t>(found - names.begin());
                break;
            }
        }
    }
    // Chest bones are optional; a rig with two spine bones maps them to spine and chest.
    return map;
}

AnimationClip retargetClip(const Skeleton& source, const AnimationClip& clip, const Skeleton& target, float sampleRate) {
    using enum HumanBone;
    const auto from = mapHumanoid(source), to = mapHumanoid(target);
    auto at = [](const HumanoidMap& map, HumanBone bone) { return map[static_cast<size_t>(bone)]; };
    for (const auto bone : {hips, spine, leftUpperLeg, rightUpperLeg, leftLowerLeg, rightLowerLeg}) {
        if (at(from, bone) < 0 || at(to, bone) < 0) {
            throw std::invalid_argument("Retargeting needs hips, spine and legs on both skeletons");
        }
    }
    const auto sourceRest = nodeMatrices(source, restPose(source));
    const auto targetRestPose = restPose(target);
    const auto targetRest = nodeMatrices(target, targetRestPose);

    // Per mapped bone: the target's rest rotation in world space, lined up so the bone points where the
    // source's rest bone points.
    struct Pair { HumanBone bone; int32_t source, target; glm::quat sourceRestInverse, alignedTargetRest; };
    std::vector<Pair> pairs;
    for (size_t index = 0; index < from.size(); ++index) {
        const auto bone = static_cast<HumanBone>(index);
        if (from[index] < 0 || to[index] < 0) { continue; }
        glm::quat align(1.0F, 0.0F, 0.0F, 0.0F);
        if (const auto child = childOf(bone); child != count && at(from, child) >= 0 && at(to, child) >= 0) {
            glm::vec3 sourceDirection = glm::vec3(sourceRest[at(from, child)][3] - sourceRest[from[index]][3]);
            glm::vec3 targetDirection = glm::vec3(targetRest[at(to, child)][3] - targetRest[to[index]][3]);
            if (standsAlike(bone)) {
                sourceDirection = targetDirection;
            } else if (bone == leftFoot || bone == rightFoot) {
                // Both soles are flat on the floor at rest however high each rig puts its ankle: match only the
                // way the foot points, or a rig with a low ankle walks on its toes.
                sourceDirection.y = targetDirection.y = 0.0F;
            }
            if (glm::length(sourceDirection) > 1e-6F && glm::length(targetDirection) > 1e-6F) {
                align = between(glm::normalize(targetDirection), glm::normalize(sourceDirection));
            }
        }
        pairs.push_back({bone, from[index], to[index], glm::inverse(rotationOf(sourceRest[from[index]])),
            align * rotationOf(targetRest[to[index]])});
    }
    // Hips height ratio: target leg length over source leg length.
    auto legLength = [](const std::vector<glm::mat4>& rest, const HumanoidMap& map) {
        const glm::vec3 hip = rest[map[static_cast<size_t>(HumanBone::leftUpperLeg)]][3];
        const glm::vec3 knee = rest[map[static_cast<size_t>(HumanBone::leftLowerLeg)]][3];
        const int32_t footNode = map[static_cast<size_t>(HumanBone::leftFoot)];
        const glm::vec3 foot = footNode >= 0 ? glm::vec3(rest[footNode][3]) : knee;
        return glm::length(knee - hip) + glm::length(foot - knee);
    };
    const float sourceLegs = legLength(sourceRest, from), targetLegs = legLength(targetRest, to);
    const float scale = sourceLegs > 1e-6F ? targetLegs / sourceLegs : 1.0F;
    const int32_t sourceHips = at(from, hips), targetHips = at(to, hips);
    const glm::vec3 sourceHipsRest = sourceRest[sourceHips][3], targetHipsRest = targetRest[targetHips][3];

    AnimationClip result;
    result.name = clip.name;
    result.duration = clip.duration;
    const int frames = std::max(2, static_cast<int>(std::ceil(clip.duration * sampleRate)) + 1);
    std::vector<int32_t> pairOfNode(target.nodes.size(), -1);
    for (size_t index = 0; index < pairs.size(); ++index) { pairOfNode[pairs[index].target] = static_cast<int32_t>(index); }
    std::vector<AnimationChannel> rotations(pairs.size());
    for (size_t index = 0; index < pairs.size(); ++index) {
        rotations[index].node = static_cast<uint32_t>(pairs[index].target);
        rotations[index].target = AnimationChannel::Target::rotation;
    }
    AnimationChannel translation;
    translation.node = static_cast<uint32_t>(targetHips);
    translation.target = AnimationChannel::Target::translation;

    auto sourcePose = restPose(source);
    std::vector<glm::quat> world(target.nodes.size());
    std::vector<glm::mat4> worldMatrix(target.nodes.size());
    for (int frame = 0; frame < frames; ++frame) {
        const float time = clip.duration * static_cast<float>(frame) / static_cast<float>(frames - 1);
        sourcePose = restPose(source);
        sampleClip(clip, time, false, sourcePose);
        const auto sourceWorld = nodeMatrices(source, sourcePose);
        // Target nodes are parents first, so each parent's posed world transform is ready for its children.
        for (size_t node = 0; node < target.nodes.size(); ++node) {
            const int32_t parent = target.nodes[node].parent;
            const glm::quat parentWorld = parent >= 0 ? world[static_cast<size_t>(parent)] : glm::quat(1.0F, 0.0F, 0.0F, 0.0F);
            glm::quat local = targetRestPose.rotation[node];
            if (const int32_t index = pairOfNode[node]; index >= 0) {
                const auto& pair = pairs[static_cast<size_t>(index)];
                const glm::quat wanted = rotationOf(sourceWorld[pair.source]) * pair.sourceRestInverse * pair.alignedTargetRest;
                local = glm::normalize(glm::inverse(parentWorld) * wanted);
                rotations[static_cast<size_t>(index)].times.push_back(time);
                rotations[static_cast<size_t>(index)].values.emplace_back(local.x, local.y, local.z, local.w);
            }
            world[node] = glm::normalize(parentWorld * local);
            const glm::mat4 localMatrix = glm::translate(glm::mat4(1.0F), targetRestPose.translation[node])
                * glm::mat4_cast(local) * glm::scale(glm::mat4(1.0F), targetRestPose.scale[node]);
            worldMatrix[node] = parent >= 0 ? worldMatrix[static_cast<size_t>(parent)] * localMatrix : localMatrix;
        }
        // Hips: the source's displacement from rest, scaled, placed through the hips' parent.
        const glm::vec3 moved = targetHipsRest + (glm::vec3(sourceWorld[sourceHips][3]) - sourceHipsRest) * scale;
        const int32_t parent = target.nodes[static_cast<size_t>(targetHips)].parent;
        const glm::mat4 parentMatrix = parent >= 0 ? worldMatrix[static_cast<size_t>(parent)] : glm::mat4(1.0F);
        const glm::vec3 local = glm::vec3(glm::inverse(parentMatrix) * glm::vec4(moved, 1.0F));
        translation.times.push_back(time);
        translation.values.emplace_back(local, 0.0F);
    }
    result.channels = std::move(rotations);
    result.channels.push_back(std::move(translation));
    return result;
}

void applySpringBones(const Skeleton& skeleton, const glm::mat4& model, float seconds, std::span<SpringBone> springs,
    Pose& pose) {
    if (springs.empty()) { return; }
    auto world = nodeMatrices(skeleton, pose);
    for (auto& matrix : world) { matrix = model * matrix; }
    // Fixed substeps keep stiff springs stable at low frame rates.
    const int steps = std::clamp(static_cast<int>(std::ceil(seconds / (1.0F / 120.0F))), 1, 8);
    const float h = seconds / static_cast<float>(steps);
    for (auto& spring : springs) {
        if (spring.node < 0 || static_cast<size_t>(spring.node) >= skeleton.nodes.size()) { continue; }
        const glm::mat4& bone = world[static_cast<size_t>(spring.node)];
        const glm::vec3 head(bone[3]);
        const glm::vec3 axis = glm::normalize(glm::vec3(bone[1]));
        const float lever = spring.length * glm::length(glm::vec3(model[0]));
        const glm::vec3 target = head + axis * lever;
        if (!spring.started || glm::length(target - spring.tip) > 1.0F) {
            spring.tip = target;
            spring.velocity = glm::vec3(0.0F);
            spring.started = true;
        }
        for (int step = 0; step < steps && h > 0.0F; ++step) {
            const glm::vec3 acceleration = (target - spring.tip) * spring.stiffness - spring.velocity * spring.damping;
            spring.velocity += acceleration * h;
            spring.tip += spring.velocity * h;
        }
        glm::vec3 offset = spring.tip - target;
        const float most = spring.limit * lever;
        if (glm::length(offset) > most) {
            offset *= most / glm::length(offset);
            spring.tip = target + offset;
        }
        const glm::vec3 wanted = spring.tip - head;
        if (glm::dot(wanted, wanted) < 1e-12F) { continue; }
        const glm::quat turn = between(axis, glm::normalize(wanted));
        const int32_t parent = skeleton.nodes[static_cast<size_t>(spring.node)].parent;
        const glm::quat parentWorld = parent >= 0 ? rotationOf(world[static_cast<size_t>(parent)]) : rotationOf(model);
        pose.rotation[static_cast<size_t>(spring.node)] =
            glm::normalize(glm::inverse(parentWorld) * turn * rotationOf(bone));
    }
}

} // namespace engine::assets

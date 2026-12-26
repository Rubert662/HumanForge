#pragma once

#include "assets/assets.hpp"

#include <array>
#include <span>
#include <vector>

namespace engine::assets {

// Local transforms of every skeleton node.
struct Pose {
    std::vector<glm::vec3> translation;
    std::vector<glm::quat> rotation;
    std::vector<glm::vec3> scale;
};

Pose restPose(const Skeleton& skeleton);

// Overwrites the animated channels of pose with the clip sampled at time (wrapped when looping, clamped
// otherwise). Rotations interpolate along the shorter arc.
void sampleClip(const AnimationClip& clip, float time, bool loop, Pose& pose);

// Moves pose toward other by weight (0 keeps pose, 1 takes other), per node.
void blendPoses(Pose& pose, const Pose& other, float weight);

// A locomotion clip's root drift: the node that carries it and its average velocity over one loop in the
// node's parent space. Clips authored with root motion walk away from their origin; subtracting this drift
// keeps them in place so a character controller can move the entity at the same speed and the feet stay
// planted.
struct RootMotion {
    int32_t node = -1;
    glm::vec3 velocity{0.0F};       // In the node's parent space.
    glm::vec3 worldVelocity{0.0F};  // The same drift in asset space, for matching a controller's speed.
};
// Finds the animated node nearest the root with a translation channel; none if the clip has no drift.
RootMotion measureRootMotion(const Skeleton& skeleton, const AnimationClip& clip);
// Removes the linear drift at time from a pose sampled from the clip, keeping bob and sway. A walk loop
// returns to its starting height, so the drift is horizontal whatever axes the rig's parent space uses.
void removeRootMotion(const RootMotion& motion, float time, Pose& pose);

// World matrices of every node, in the skeleton's (asset) space.
std::vector<glm::mat4> nodeMatrices(const Skeleton& skeleton, const Pose& pose);
// The skinning palette: each entry's node matrix times its inverse bind matrix.
void skinningPalette(const Skeleton& skeleton, std::span<const glm::mat4> nodes, std::vector<glm::mat4>& palette);

// Secondary motion: a bone whose tip trails its animated position on a damped spring, then turns the bone to
// point at it (jiggle on soft tissue, ponytails, pouches). Bones point along their local +Y, as Blender and
// glTF exports write them. Leaf bones only: children of a spring bone would not follow its turn.
struct SpringBone {
    int32_t node = -1;
    float stiffness = 120.0F;  // Pull toward the animated tip, per second squared per metre.
    float damping = 9.0F;      // Velocity loss per second.
    float length = 0.1F;       // Lever from the bone's head to the simulated tip, metres.
    float limit = 0.5F;        // Largest tip offset, as a fraction of length.
    glm::vec3 tip{0.0F};
    glm::vec3 velocity{0.0F};
    bool started = false;
};
// Steps the springs by seconds with the pose placed by model, and turns their bones in pose.
void applySpringBones(const Skeleton& skeleton, const glm::mat4& model, float seconds, std::span<SpringBone> springs,
    Pose& pose);

// Humanoid retargeting. Bones are recognised by name across the common conventions (Mixamo "LeftArm",
// Unreal and MakeHuman game rigs "upperarm_l", generic "UpperArm.L", "Thumb1"/"thumb_01_l" fingers, and
// "mixamorig:" or "DEF-" style prefixes).
enum class HumanBone : uint8_t {
    hips, spine, chest, upperChest, neck, head,
    leftShoulder, leftUpperArm, leftLowerArm, leftHand,
    rightShoulder, rightUpperArm, rightLowerArm, rightHand,
    leftUpperLeg, leftLowerLeg, leftFoot, leftToes,
    rightUpperLeg, rightLowerLeg, rightFoot, rightToes,
    leftThumb1, leftThumb2, leftThumb3, leftIndex1, leftIndex2, leftIndex3, leftMiddle1, leftMiddle2, leftMiddle3,
    leftRing1, leftRing2, leftRing3, leftLittle1, leftLittle2, leftLittle3,
    rightThumb1, rightThumb2, rightThumb3, rightIndex1, rightIndex2, rightIndex3, rightMiddle1, rightMiddle2, rightMiddle3,
    rightRing1, rightRing2, rightRing3, rightLittle1, rightLittle2, rightLittle3,
    count
};
using HumanoidMap = std::array<int32_t, static_cast<size_t>(HumanBone::count)>;  // Node per bone, or -1.
HumanoidMap mapHumanoid(const Skeleton& skeleton);

// Plays a clip made for one humanoid skeleton on another. Each mapped bone takes the source bone's
// rotation away from its own rest pose, after the rest poses are lined up bone by bone, so a T-pose clip
// drives an A-pose character without driving its arms into the body. The hips also take the source's
// translation, scaled by leg length. The result samples the source at sampleRate frames a second; bones
// that do not map keep their rest pose. Throws when either skeleton lacks hips, spine and legs.
AnimationClip retargetClip(const Skeleton& source, const AnimationClip& clip, const Skeleton& target,
    float sampleRate = 30.0F);

} // namespace engine::assets

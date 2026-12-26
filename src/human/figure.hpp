#pragma once

#include "assets/assets.hpp"
#include "human/body.hpp"
#include "human/skin.hpp"

#include <array>
#include <functional>
#include <memory>
#include <span>

namespace engine::human {

// The joints a game steers a person with, in the order it gives them. The rig has more: twist bones, fingers, jaw, eyes.
enum class Driver : uint8_t { root, hips, spine1, spine2, spine3, neck, head, lclav, larm, lfore, lhand, rclav, rarm, rfore, rhand, lthigh, lcalf, lfoot, lball,
    rthigh, rcalf, rfoot, rball, count };
inline constexpr size_t driverCount = size_t(Driver::count);

// What a pose adds to the driver joints.
struct Touch {
    // Each finger, thumb first: how far it curls (0 straight, 1 closed) and spreads, for the left and the right hand.
    std::array<std::array<float, 5>, 2> curl{{{0.14F, 0.13F, 0.17F, 0.22F, 0.27F}, {0.14F, 0.13F, 0.17F, 0.22F, 0.27F}}};
    std::array<float, 2> spread{0.0F, 0.0F};
    glm::vec2 gaze{0.0F};  // Radians: to the person's left, and up.
    float jaw = 0.0F;      // Radians open.
};

// Turns of the whole rig, each against its parent, from the drivers' turns against theirs. Limbs share their twist out
// along the bone, so no wrist or shoulder wrings.
class Rig {
public:
    Rig(const Atlas& atlas, const Body& body);
    void pose(std::span<const glm::quat, driverCount> drivers, const Touch& touch, std::span<glm::quat> turns) const;
    // Where the drivers rest, for whoever works out the pose.
    std::array<glm::vec3, driverCount> rest() const;
    // The same out of any body's joints.
    std::array<glm::vec3, driverCount> drivers(std::span<const glm::vec3> joints) const { std::array<glm::vec3, driverCount> out{}; for (size_t d = 0; d < driverCount; ++d) { out[d] = joints[size_t(joint_[d])]; } return out; }
    static std::array<int, driverCount> parents();

    std::shared_ptr<const assets::Skeleton> skeleton;
    // Each hand at rest: toward the knuckles, out of its back, and how far the knuckles are from the wrist. Left, then right.
    struct Palm { glm::vec3 ahead{0}, back{0}; float length = 0; };
    std::array<Palm, 2> palm{};
    std::array<glm::vec3, 2> upperArm{};  // Along each upper arm at rest.
    // How the elbow is folded, without the turning of the forearm.
    glm::quat fold(size_t side, const glm::quat& fore) const;

private:
    struct Limb { int whole, first, second, driver; glm::vec3 axis; };
    std::array<int, driverCount> joint_{};
    std::array<Limb, 4> upper_{};                       // Arms and thighs.
    struct Fore { int bone, middle, end, hand; glm::vec3 axis; };
    std::array<Fore, 2> fore_{};
    struct Finger { std::array<int, 3> bone; std::array<glm::vec3, 3> hinge; glm::vec3 aside; };
    std::array<std::array<Finger, 5>, 2> fingers_{};
    int jaw_ = -1;
    std::array<int, 2> eye_{-1, -1};
};

// Colours are linear.
struct Paint {
    glm::vec3 skin{1.0F};  // On top of the maps.
    float sweat = 0.0F;
    SkinMaps maps;
    std::shared_ptr<assets::Image> eyeColour;
};

// The skin, eyes and mouth of a body as one skinned mesh. Materials: 0 the head's skin, 1 eyes, 2 teeth, 3 tongue
// and gums, 4 the body's skin.
std::shared_ptr<assets::Mesh> figure(const Atlas& atlas, const Body& body, const Rig& rig, const Paint& paint);

// Tight cloth: the skin inside `covers` (rest pose places) once more, a little out, with an edge of its own thickness.
void secondSkin(const Atlas& atlas, const Body& body, const std::function<bool(glm::vec3)>& covers, float out, const assets::Material& material, assets::Mesh& mesh);

} // namespace engine::human

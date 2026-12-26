#pragma once

#include <glm/vec2.hpp>

#include <bitset>

namespace engine {

// One controller of several, for games that several people play at one screen. Its buttons are the pad codes of keys.hpp.
struct Gamepad {
    bool connected = false;
    bool nintendo = false;  // Its lower button is labelled B, not A.
    glm::vec2 move{};  // Up and right are positive, as in PlayerInput.
    glm::vec2 look{};
    float leftTrigger = 0.0F;
    float rightTrigger = 0.0F;
    std::bitset<128> keys{};
    bool held(char key) const { return keys[static_cast<size_t>(key) & 127U]; }
};
inline constexpr size_t gamepadSlots = 4;

} // namespace engine

#pragma once

#include <volk.h>

#include "platform/gamepad.hpp"

#include <glm/vec2.hpp>

#include <array>
#include <bitset>
#include <span>
#include <string>

struct GLFWwindow;
struct GLFWcursor;

namespace engine::platform {

struct Controls {
    glm::vec2 move{};
    glm::vec2 look{};
    glm::vec2 mouseLook{};
    int pointerX = 0;
    int pointerY = 0;
    bool pointer = false;
    bool next = false;
    bool previous = false;
    bool confirm = false;
    bool cancel = false;
    bool jump = false;
    bool descend = false;
    bool throwPressed = false;
    bool focused = false;
    std::array<Gamepad, gamepadSlots> gamepads{};  // Each controller by itself. One keeps its slot until it is unplugged.
    // Everything held, by runtime::PlayerInput's codes, with the triggers and the wheel steps since the last call.
    std::bitset<128> keys{};
    float leftTrigger = 0.0F;
    float rightTrigger = 0.0F;
    float wheel = 0.0F;
};

class Window {
public:
    // borderless: an undecorated window covering the primary display at its own resolution (the size is
    // ignored). It stays composited, so display timing (FramePacer) keeps working.
    Window(uint32_t width, uint32_t height, bool visible, bool borderless = false);
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    std::span<const char* const> requiredExtensions() const;
    VkSurfaceKHR createSurface(VkInstance instance) const;
    VkExtent2D framebuffer() const;
    bool shouldClose(bool escapeExits = true) const;
    Controls controls();
    bool keyDown(char key) const;  // A capital letter or a digit.
    bool lockPointer(bool requested);
    void hidePointer(bool hidden) const;  // While it is over the window: for games that draw their own.
    // A pointer of the caller's own, as RGBA bytes. Without pixels: the system's arrow.
    void setPointer(int width, int height, const void* rgba, int hotX, int hotY);
    void setTitle(const std::string& title) const;
    // Between a window and an undecorated one covering the display it is on. Returns to the size it had.
    void setFullscreen(bool fullscreen);
    bool fullscreen() const { return fullscreen_; }
    GLFWwindow* nativeWindow() const { return handle_; }
    void setTitle(const char* title) const;
    void pollEvents() const;
    void sleepUntilEvent() const;
    void resize(uint32_t width, uint32_t height) const;

private:
    GLFWwindow* handle_ = nullptr;
    GLFWcursor* pointer_ = nullptr;
    std::array<int, gamepadSlots> gamepadIds_{-1, -1, -1, -1};
    bool pointerLocked_ = false;
    double cursorX_ = 0;
    double cursorY_ = 0;
    double wheel_ = 0;
    bool fullscreen_ = false;
    int windowed_[4] = {0, 0, 0, 0};  // Position and size to return to.
};

} // namespace engine::platform

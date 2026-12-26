#include "platform/window.hpp"
#include "platform/keys.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
// Static GLFW 3.4 backend. Retry enumeration when Windows announces a device
// before its driver is ready, including wireless controllers waking up.
extern "C" void _glfwDetectJoystickConnectionWin32(void);
static double nextPadScan;
// A scan holds the picture for a tenth of a second, so it only runs in the first seconds after the list of devices changed.
static double nextDeviceCount, padScansUntil;
static UINT deviceCount;
#endif

#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace engine::platform {
namespace {

std::runtime_error windowError(const char* operation) {
    const char* description = nullptr;
    glfwGetError(&description);
    return std::runtime_error(std::string(operation) + ": " + (description ? description : "unknown GLFW error"));
}

} // namespace


Window::Window(uint32_t width, uint32_t height, bool visible, bool borderless) {
    if (glfwInit() != GLFW_TRUE) {
        throw windowError("initialize GLFW");
    }
#ifdef _WIN32
    static constexpr const char* extraMappings[] = {
#include "extra_gamepads.inc"
    };
    std::string mappings;
    for (auto row : extraMappings) { mappings += row; mappings += '\n'; }
    glfwUpdateGamepadMappings(mappings.c_str());
    glfwJoystickPresent(GLFW_JOYSTICK_1);
    nextPadScan = glfwGetTime() + 2;
#endif
    // Single Joy-Cons held sideways, which GLFW does not know on Windows. The stick arrives as a hat: a D-pad to the game.
    glfwUpdateGamepadMappings(
        "030000007e0500000620000000000000,Nintendo Switch Joy-Con (L),a:b0,b:b1,x:b2,y:b3,leftshoulder:b4,righttrigger:b5,rightshoulder:b10,start:b8,back:b13,"
        "dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,\n"
        "030000007e0500000720000000000000,Nintendo Switch Joy-Con (R),a:b0,b:b1,x:b2,y:b3,leftshoulder:b4,righttrigger:b5,rightshoulder:b11,start:b9,back:b12,"
        "dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    int x = 0, y = 0;
    if (GLFWmonitor* monitor = borderless ? glfwGetPrimaryMonitor() : nullptr) {
        if (const GLFWvidmode* mode = glfwGetVideoMode(monitor)) {
            glfwGetMonitorPos(monitor, &x, &y);
            width = static_cast<uint32_t>(mode->width);
            height = static_cast<uint32_t>(mode->height);
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
        } else {
            borderless = false;
        }
    }
    handle_ = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), "Engine", nullptr, nullptr);
    if (handle_ == nullptr) {
        const auto error = windowError("create GLFW window");
        glfwTerminate();
        throw error;
    }
    if (borderless) { glfwSetWindowPos(handle_, x, y); }
    fullscreen_ = borderless;
    glfwSetWindowUserPointer(handle_, this);
    glfwSetScrollCallback(handle_, [](GLFWwindow* window, double, double steps) {
        static_cast<Window*>(glfwGetWindowUserPointer(window))->wheel_ += steps;
    });
}

Window::~Window() {
    glfwDestroyWindow(handle_);
    glfwTerminate();
}

std::span<const char* const> Window::requiredExtensions() const {
    uint32_t count = 0;
    const char** extensions = glfwGetRequiredInstanceExtensions(&count);
    if (extensions == nullptr) {
        throw windowError("query GLFW Vulkan extensions");
    }
    return {extensions, count};
}

VkSurfaceKHR Window::createSurface(VkInstance instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    const VkResult result = glfwCreateWindowSurface(instance, handle_, nullptr, &surface);
    if (result != VK_SUCCESS) {
        throw windowError("create GLFW Vulkan surface");
    }
    return surface;
}

VkExtent2D Window::framebuffer() const {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(handle_, &width, &height);
    return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

bool Window::shouldClose(bool escapeExits) const {
    return glfwWindowShouldClose(handle_) != 0 || (escapeExits && glfwGetKey(handle_, GLFW_KEY_ESCAPE) == GLFW_PRESS);
}

bool Window::lockPointer(bool requested) {
    const bool lock = requested && glfwGetWindowAttrib(handle_, GLFW_FOCUSED) == GLFW_TRUE;
    if (lock != pointerLocked_) {
        glfwSetInputMode(handle_, GLFW_CURSOR, lock ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(handle_, GLFW_RAW_MOUSE_MOTION, lock ? GLFW_TRUE : GLFW_FALSE);
        }
        glfwGetCursorPos(handle_, &cursorX_, &cursorY_);
        pointerLocked_ = lock;
    }
    return lock;
}

void Window::hidePointer(bool hidden) const {
    glfwSetInputMode(handle_, GLFW_CURSOR, hidden ? GLFW_CURSOR_HIDDEN : GLFW_CURSOR_NORMAL);
}

void Window::setPointer(int width, int height, const void* rgba, int hotX, int hotY) {
    GLFWcursor* next = nullptr;
    if (rgba != nullptr) {
        // GLFW copies the pixels but takes them as mutable.
        std::vector<unsigned char> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 4U);
        std::memcpy(pixels.data(), rgba, pixels.size());
        const GLFWimage image{width, height, pixels.data()};
        next = glfwCreateCursor(&image, hotX, hotY);
    }
    glfwSetCursor(handle_, next);
    if (pointer_ != nullptr) { glfwDestroyCursor(pointer_); }
    pointer_ = next;
}

void Window::setTitle(const std::string& title) const { glfwSetWindowTitle(handle_, title.c_str()); }

void Window::setFullscreen(bool fullscreen) {
    if (fullscreen == fullscreen_) { return; }
    int x = 0, y = 0, width = 0, height = 0;
    glfwGetWindowPos(handle_, &x, &y);
    glfwGetWindowSize(handle_, &width, &height);
    // The display that holds the window's centre.
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    int left = 0, top = 0;
    const GLFWvidmode* mode = nullptr;
    for (int i = 0; i < count; ++i) {
        const GLFWvidmode* candidate = glfwGetVideoMode(monitors[i]);
        if (!candidate) { continue; }
        int monitorX = 0, monitorY = 0;
        glfwGetMonitorPos(monitors[i], &monitorX, &monitorY);
        const int centreX = x + width / 2, centreY = y + height / 2;
        const bool holds = centreX >= monitorX && centreX < monitorX + candidate->width && centreY >= monitorY
            && centreY < monitorY + candidate->height;
        if (!mode || holds) { mode = candidate; left = monitorX; top = monitorY; }
        if (holds) { break; }
    }
    if (!mode) { return; }
    if (fullscreen) {
        windowed_[0] = x; windowed_[1] = y; windowed_[2] = width; windowed_[3] = height;
        glfwSetWindowAttrib(handle_, GLFW_DECORATED, GLFW_FALSE);
        glfwSetWindowPos(handle_, left, top);
        glfwSetWindowSize(handle_, mode->width, mode->height);
    } else {
        // Started without borders: a window of two thirds of the display.
        if (windowed_[2] == 0) {
            windowed_[2] = mode->width * 2 / 3;
            windowed_[3] = mode->height * 2 / 3;
            windowed_[0] = left + mode->width / 6;
            windowed_[1] = top + mode->height / 6;
        }
        glfwSetWindowAttrib(handle_, GLFW_DECORATED, GLFW_TRUE);
        glfwSetWindowPos(handle_, windowed_[0], windowed_[1]);
        glfwSetWindowSize(handle_, windowed_[2], windowed_[3]);
    }
    fullscreen_ = fullscreen;
}

bool Window::keyDown(char key) const { return glfwGetKey(handle_, key) == GLFW_PRESS; }

Controls Window::controls() {
    const auto key = [this](int code) { return glfwGetKey(handle_, code) == GLFW_PRESS; };
    Controls result;
    result.move.x = static_cast<float>(key(GLFW_KEY_D) || key(GLFW_KEY_RIGHT))
        - static_cast<float>(key(GLFW_KEY_A) || key(GLFW_KEY_LEFT));
    result.move.y = static_cast<float>(key(GLFW_KEY_W) || key(GLFW_KEY_UP))
        - static_cast<float>(key(GLFW_KEY_S) || key(GLFW_KEY_DOWN));
    result.jump = key(GLFW_KEY_SPACE);
    result.descend = key(GLFW_KEY_C);
    result.look.x = static_cast<float>(key(GLFW_KEY_J)) - static_cast<float>(key(GLFW_KEY_L));
    result.look.y = static_cast<float>(key(GLFW_KEY_I)) - static_cast<float>(key(GLFW_KEY_K));
    result.confirm = key(GLFW_KEY_ENTER);
    result.cancel = key(GLFW_KEY_ESCAPE);
    result.previous = key(GLFW_KEY_TAB) && (key(GLFW_KEY_LEFT_SHIFT) || key(GLFW_KEY_RIGHT_SHIFT));
    result.next = key(GLFW_KEY_TAB) && !result.previous;

    namespace codes = keys;
    for (int code = '0'; code <= 'Z'; ++code) {
        if (code <= '9' || code >= 'A') { result.keys[static_cast<size_t>(code)] = key(code); }
    }
    const auto hold = [&result](char code, bool down) { if (down) { result.keys.set(static_cast<size_t>(code)); } };
    hold(codes::shift, key(GLFW_KEY_LEFT_SHIFT) || key(GLFW_KEY_RIGHT_SHIFT));
    hold(codes::control, key(GLFW_KEY_LEFT_CONTROL) || key(GLFW_KEY_RIGHT_CONTROL));
    hold(codes::alt, key(GLFW_KEY_LEFT_ALT) || key(GLFW_KEY_RIGHT_ALT));
    hold(codes::tab, key(GLFW_KEY_TAB));
    hold(codes::space, key(GLFW_KEY_SPACE));
    hold(codes::enter, key(GLFW_KEY_ENTER));
    hold(codes::backspace, key(GLFW_KEY_BACKSPACE));
    hold(codes::escape, key(GLFW_KEY_ESCAPE));
    hold(codes::up, key(GLFW_KEY_UP));
    hold(codes::down, key(GLFW_KEY_DOWN));
    hold(codes::left, key(GLFW_KEY_LEFT));
    hold(codes::right, key(GLFW_KEY_RIGHT));
    hold(codes::mouseLeft, glfwGetMouseButton(handle_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    hold(codes::mouseRight, glfwGetMouseButton(handle_, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
    hold(codes::mouseMiddle, glfwGetMouseButton(handle_, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    result.leftTrigger = result.keys[static_cast<size_t>(codes::mouseRight)] ? 1.0F : 0.0F;
    result.wheel = static_cast<float>(std::exchange(wheel_, 0.0));

    double x = 0;
    double y = 0;
    int windowWidth = 0;
    int windowHeight = 0;
    glfwGetCursorPos(handle_, &x, &y);
    glfwGetWindowSize(handle_, &windowWidth, &windowHeight);
    const auto extent = framebuffer();
    result.pointerX = static_cast<int>(x * extent.width / std::max(windowWidth, 1));
    result.pointerY = static_cast<int>(y * extent.height / std::max(windowHeight, 1));
    const bool click = glfwGetMouseButton(handle_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    result.focused = glfwGetWindowAttrib(handle_, GLFW_FOCUSED) == GLFW_TRUE;
    result.pointer = click && !pointerLocked_;
    result.throwPressed = key(GLFW_KEY_F) || (click && pointerLocked_);
    if (pointerLocked_) {
        constexpr float radiansPerPixel = 0.0022F;
        result.mouseLook = glm::vec2(cursorX_ - x, cursorY_ - y) * radiansPerPixel;
    }
    cursorX_ = x;
    cursorY_ = y;

    for (int index = GLFW_JOYSTICK_1; index <= GLFW_JOYSTICK_LAST; ++index) {
        GLFWgamepadstate gamepad{};
        if (glfwGetGamepadState(index, &gamepad) == GLFW_TRUE) {
            const auto stick = [&gamepad](int axis) {
                const float value = gamepad.axes[axis];
                return std::abs(value) >= 0.18F ? value : 0.0F;
            };
            result.move.x = std::clamp(result.move.x + stick(GLFW_GAMEPAD_AXIS_LEFT_X), -1.0F, 1.0F);
            result.move.y = std::clamp(result.move.y - stick(GLFW_GAMEPAD_AXIS_LEFT_Y), -1.0F, 1.0F);
            result.look.x = std::clamp(result.look.x + stick(GLFW_GAMEPAD_AXIS_RIGHT_X), -1.0F, 1.0F);
            result.look.y = std::clamp(result.look.y - stick(GLFW_GAMEPAD_AXIS_RIGHT_Y), -1.0F, 1.0F);
            result.throwPressed = result.throwPressed || gamepad.buttons[GLFW_GAMEPAD_BUTTON_X] == GLFW_PRESS;
            result.descend = result.descend || gamepad.buttons[GLFW_GAMEPAD_BUTTON_B] == GLFW_PRESS;
            result.jump = result.jump || gamepad.buttons[GLFW_GAMEPAD_BUTTON_A] == GLFW_PRESS;
            result.confirm = result.confirm || gamepad.buttons[GLFW_GAMEPAD_BUTTON_A] == GLFW_PRESS;
            result.cancel = result.cancel || gamepad.buttons[GLFW_GAMEPAD_BUTTON_START] == GLFW_PRESS;
            result.next = result.next || gamepad.buttons[GLFW_GAMEPAD_BUTTON_DPAD_DOWN] == GLFW_PRESS;
            result.previous = result.previous || gamepad.buttons[GLFW_GAMEPAD_BUTTON_DPAD_UP] == GLFW_PRESS;
            constexpr std::pair<int, char> buttons[] = {{GLFW_GAMEPAD_BUTTON_A, codes::padA}, {GLFW_GAMEPAD_BUTTON_B, codes::padB},
                {GLFW_GAMEPAD_BUTTON_X, codes::padX}, {GLFW_GAMEPAD_BUTTON_Y, codes::padY},
                {GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, codes::padLeftBumper}, {GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, codes::padRightBumper},
                {GLFW_GAMEPAD_BUTTON_DPAD_UP, codes::padUp}, {GLFW_GAMEPAD_BUTTON_DPAD_DOWN, codes::padDown},
                {GLFW_GAMEPAD_BUTTON_DPAD_LEFT, codes::padLeft}, {GLFW_GAMEPAD_BUTTON_DPAD_RIGHT, codes::padRight},
                {GLFW_GAMEPAD_BUTTON_LEFT_THUMB, codes::padLeftStick}, {GLFW_GAMEPAD_BUTTON_RIGHT_THUMB, codes::padRightStick},
                {GLFW_GAMEPAD_BUTTON_BACK, codes::padBack}, {GLFW_GAMEPAD_BUTTON_START, codes::padStart}};
            for (const auto& [button, code] : buttons) { hold(code, gamepad.buttons[button] == GLFW_PRESS); }
            const auto trigger = [&gamepad](int axis) { return std::clamp(gamepad.axes[axis] * 0.5F + 0.5F, 0.0F, 1.0F); };
            result.leftTrigger = std::max(result.leftTrigger, trigger(GLFW_GAMEPAD_AXIS_LEFT_TRIGGER));
            result.rightTrigger = trigger(GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER);
            break;
        }
    }
    // The same controllers one by one, for games with several players.
    for (int& id : gamepadIds_) { if (id >= 0 && glfwJoystickIsGamepad(id) != GLFW_TRUE) { id = -1; } }
    for (int index = GLFW_JOYSTICK_1; index <= GLFW_JOYSTICK_LAST; ++index) {
        if (std::find(gamepadIds_.begin(), gamepadIds_.end(), index) != gamepadIds_.end() || glfwJoystickIsGamepad(index) != GLFW_TRUE) { continue; }
        if (const auto free = std::find(gamepadIds_.begin(), gamepadIds_.end(), -1); free != gamepadIds_.end()) { *free = index; }
    }
    for (size_t slot = 0; slot < gamepadSlots; ++slot) {
        GLFWgamepadstate state{};
        if (gamepadIds_[slot] < 0 || glfwGetGamepadState(gamepadIds_[slot], &state) != GLFW_TRUE) { continue; }
        auto& pad = result.gamepads[slot];
        const auto stick = [&state](int axis) { return std::abs(state.axes[axis]) >= 0.18F ? state.axes[axis] : 0.0F; };
        const auto trigger = [&state](int axis) { return std::clamp(state.axes[axis] * 0.5F + 0.5F, 0.0F, 1.0F); };
        pad.connected = true;
        const std::string_view name = glfwGetGamepadName(gamepadIds_[slot]) ? glfwGetGamepadName(gamepadIds_[slot]) : "";
        pad.nintendo = name.find("Nintendo") != std::string_view::npos || name.find("Switch") != std::string_view::npos;
        pad.move = {stick(GLFW_GAMEPAD_AXIS_LEFT_X), -stick(GLFW_GAMEPAD_AXIS_LEFT_Y)};
        pad.look = {stick(GLFW_GAMEPAD_AXIS_RIGHT_X), -stick(GLFW_GAMEPAD_AXIS_RIGHT_Y)};
        pad.leftTrigger = trigger(GLFW_GAMEPAD_AXIS_LEFT_TRIGGER);
        pad.rightTrigger = trigger(GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER);
        constexpr std::pair<int, char> buttons[] = {{GLFW_GAMEPAD_BUTTON_A, codes::padA}, {GLFW_GAMEPAD_BUTTON_B, codes::padB},
            {GLFW_GAMEPAD_BUTTON_X, codes::padX}, {GLFW_GAMEPAD_BUTTON_Y, codes::padY},
            {GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, codes::padLeftBumper}, {GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, codes::padRightBumper},
            {GLFW_GAMEPAD_BUTTON_DPAD_UP, codes::padUp}, {GLFW_GAMEPAD_BUTTON_DPAD_DOWN, codes::padDown},
            {GLFW_GAMEPAD_BUTTON_DPAD_LEFT, codes::padLeft}, {GLFW_GAMEPAD_BUTTON_DPAD_RIGHT, codes::padRight},
            {GLFW_GAMEPAD_BUTTON_LEFT_THUMB, codes::padLeftStick}, {GLFW_GAMEPAD_BUTTON_RIGHT_THUMB, codes::padRightStick},
            {GLFW_GAMEPAD_BUTTON_BACK, codes::padBack}, {GLFW_GAMEPAD_BUTTON_START, codes::padStart}};
        for (const auto& [button, code] : buttons) { pad.keys[static_cast<size_t>(code)] = state.buttons[button] == GLFW_PRESS; }
    }
    return result;
}

void Window::setTitle(const char* title) const { glfwSetWindowTitle(handle_, title); }

void Window::pollEvents() const {
    glfwPollEvents();
#ifdef _WIN32
    const double now = glfwGetTime();
    if (now >= nextDeviceCount) {
        nextDeviceCount = now + 1;
        UINT count = 0;
        if (GetRawInputDeviceList(nullptr, &count, sizeof(RAWINPUTDEVICELIST)) == 0 && count != deviceCount) {
            deviceCount = count;
            nextPadScan = std::min(nextPadScan, now + 0.5);
            padScansUntil = now + 16;
        }
    }
    if (now >= nextPadScan && now < padScansUntil) {
        _glfwDetectJoystickConnectionWin32();
        nextPadScan = now + 5;
    }
#endif
}

void Window::sleepUntilEvent() const {
    glfwWaitEventsTimeout(0.05);
}

void Window::resize(uint32_t width, uint32_t height) const {
    glfwSetWindowSize(handle_, static_cast<int>(width), static_cast<int>(height));
}

} // namespace engine::platform

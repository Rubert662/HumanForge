#pragma once

#include "render/vulkan/device.hpp"

#include <vector>

namespace engine::render {

struct SwapchainImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSemaphore readyToPresent = VK_NULL_HANDLE;
};

class Swapchain {
public:
    Swapchain(const Device& device, VkExtent2D framebuffer, VkSwapchainKHR previous);
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkSurfaceFormatKHR format{};
    std::vector<SwapchainImage> images;

private:
    explicit Swapchain(const Device& device) : device_(device) {}
    const Device& device_;
};

} // namespace engine::render

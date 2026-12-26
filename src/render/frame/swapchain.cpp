#include "render/frame/swapchain.hpp"
#include "render/vulkan/resources.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace engine::render {
namespace {

VkSurfaceFormatKHR selectFormat(const Device& device) {
    uint32_t count = 0;
    check(vkGetPhysicalDeviceSurfaceFormatsKHR(device.physical, device.surface, &count, nullptr),
        "enumerate surface formats");
    std::vector<VkSurfaceFormatKHR> formats(count);
    check(vkGetPhysicalDeviceSurfaceFormatsKHR(device.physical, device.surface, &count, formats.data()),
        "read surface formats");
    constexpr std::array preferred{VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED) {
        return {preferred.front(), VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    }
    for (const VkFormat requested : preferred) {
        const auto found = std::ranges::find_if(formats, [requested](VkSurfaceFormatKHR candidate) {
            return candidate.format == requested && candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (found != formats.end()) {
            return *found;
        }
    }
    throw std::runtime_error("The window has no supported SDR swapchain format");
}

VkCompositeAlphaFlagBitsKHR selectAlpha(VkCompositeAlphaFlagsKHR supported) {
    for (const auto mode : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
             VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
             VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
        if (supported & mode) {
            return mode;
        }
    }
    throw std::runtime_error("The window has no supported swapchain alpha mode");
}

} // namespace

Swapchain::Swapchain(const Device& device, VkExtent2D framebuffer, VkSwapchainKHR previous)
    : Swapchain(device) {
    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device_.physical, device_.surface, &capabilities),
        "query surface capabilities");
    if ((capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
        throw std::runtime_error("Swapchain images cannot be used as color targets");
    }
    extent = capabilities.currentExtent;
    if (extent.width == std::numeric_limits<uint32_t>::max()) {
        extent.width = std::clamp(framebuffer.width,
            capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        extent.height = std::clamp(framebuffer.height,
            capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        return;
    }
    format = selectFormat(device_);
    uint32_t count = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount != 0) {
        count = std::min(count, capabilities.maxImageCount);
    }
    const std::array families{device_.graphicsFamily, device_.presentFamily};
    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = device_.surface;
    info.minImageCount = count;
    info.imageFormat = format.format;
    info.imageColorSpace = format.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (families[0] != families[1]) {
        info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = static_cast<uint32_t>(families.size());
        info.pQueueFamilyIndices = families.data();
    }
    info.preTransform = capabilities.currentTransform;
    info.compositeAlpha = selectAlpha(capabilities.supportedCompositeAlpha);
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    info.oldSwapchain = previous;
    check(vkCreateSwapchainKHR(device_.logical, &info, nullptr, &handle), "create window swapchain");

    check(vkGetSwapchainImagesKHR(device_.logical, handle, &count, nullptr), "enumerate swapchain images");
    std::vector<VkImage> handles(count);
    check(vkGetSwapchainImagesKHR(device_.logical, handle, &count, handles.data()), "read swapchain images");
    images.reserve(count);
    for (const VkImage image : handles) {
        auto& entry = images.emplace_back();
        entry.image = image;
        entry.view = createImageView(device_, image, format.format, VK_IMAGE_ASPECT_COLOR_BIT);
        entry.readyToPresent = createBinarySemaphore(device_);
    }
}

Swapchain::~Swapchain() {
    for (const SwapchainImage& image : images) {
        vkDestroySemaphore(device_.logical, image.readyToPresent, nullptr);
        vkDestroyImageView(device_.logical, image.view, nullptr);
    }
    vkDestroySwapchainKHR(device_.logical, handle, nullptr);
}

} // namespace engine::render

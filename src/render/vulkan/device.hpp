#pragma once

#include <filesystem>
#include <volk.h>
#include <vk_mem_alloc.h>

#include <atomic>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace engine::render {

// Where results worth keeping between runs go. HUMANFORGE_PIPELINE_CACHE overrides the folder; "off" makes it
// empty, as it is when there is none.
std::filesystem::path cacheFolder();

// Throws when an operation failed. If the device was lost, the message tells what the driver knows of the reason.
void check(VkResult result, std::string_view operation);

struct DeviceConfig {
    bool validation = true;
    std::span<const char* const> extensions;
    std::function<VkSurfaceKHR(VkInstance)> createSurface;
};

class Device {
public:
    explicit Device(const DeviceConfig& config);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice logical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VkQueue presentQueue = VK_NULL_HANDLE;
    uint32_t graphicsFamily = 0;
    uint32_t presentFamily = 0;
    uint32_t timestampBits = 0;
    bool wireframe = false;
    bool anisotropy = false;
    bool blockCompression = false;  // BC1 to BC7 textures.
    bool fragmentStores = false;  // Fragment shaders may write storage images, of the less common formats too.
    VkPhysicalDeviceProperties properties{};
    VmaAllocator allocator = VK_NULL_HANDLE;
    // Compiled pipelines, kept on disk per GPU and driver so only the first launch pays for compilation.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    std::atomic_uint validationWarnings = 0;
    std::atomic_uint validationErrors = 0;

    VkFormat depthFormat() const;
    // Writes the pipeline cache if it grew since the last save. Failures are ignored: it is only a cache.
    void savePipelineCache() const;
    // Notes in a command buffer that the GPU reached a named part, for the message of a lost device. The name must
    // outlive the device.
    void mark(VkCommandBuffer command, const char* name) const;
    // What the driver tells about a lost device; empty when it cannot tell.
    std::string lossReport() const;
    void submitAndWait(const std::function<void(VkCommandBuffer)>& record) const;

private:
    Device() = default;
    void loadPipelineCache();
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    mutable size_t savedPipelineBytes_ = 0;
    bool faults_ = false;       // VK_EXT_device_fault
    bool checkpoints_ = false;  // VK_NV_device_diagnostic_checkpoints
};

} // namespace engine::render

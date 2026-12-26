#include "render/vulkan/device.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace engine::render {
namespace {

constexpr const char* validationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL reportValidation(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    auto& device = *static_cast<Device*>(user);
    if (severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++device.validationErrors;
    } else {
        ++device.validationWarnings;
    }
    std::fprintf(stderr, "[vulkan validation] %s\n", data->pMessage);
    return VK_FALSE;
}

bool hasValidationLayer() {
    uint32_t count = 0;
    check(vkEnumerateInstanceLayerProperties(&count, nullptr), "enumerate instance layers");
    std::vector<VkLayerProperties> layers(count);
    check(vkEnumerateInstanceLayerProperties(&count, layers.data()), "read instance layers");
    return std::ranges::any_of(layers, [](const auto& layer) {
        return std::strcmp(layer.layerName, validationLayer) == 0;
    });
}

// The device whose loss check() reports.
std::atomic<const Device*> reporting = nullptr;

bool hasExtension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
        "enumerate device extensions");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()),
        "read device extensions");
    return std::ranges::any_of(extensions, [&](const auto& extension) {
        return std::strcmp(extension.extensionName, name) == 0;
    });
}

struct QueueFamilies {
    uint32_t graphics;
    uint32_t present;
};

std::optional<QueueFamilies> findQueueFamilies(VkPhysicalDevice physical, VkSurfaceKHR surface) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;
    for (uint32_t index = 0; index < count; ++index) {
        if (families[index].queueCount == 0) {
            continue;
        }
        constexpr auto requiredQueue = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        const bool canDraw = (families[index].queueFlags & requiredQueue) == requiredQueue;
        VkBool32 canPresent = surface == VK_NULL_HANDLE;
        if (surface != VK_NULL_HANDLE) {
            check(vkGetPhysicalDeviceSurfaceSupportKHR(physical, index, surface, &canPresent),
                "query surface support");
        }
        if (canDraw && canPresent) {
            return QueueFamilies{index, index};
        }
        if (canDraw && !graphics) {
            graphics = index;
        }
        if (canPresent && !present) {
            present = index;
        }
    }
    if (graphics && present) {
        return QueueFamilies{*graphics, *present};
    }
    return std::nullopt;
}

bool supportsFeatures(VkPhysicalDevice physical) {
    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.pNext = &features13;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &features12;
    vkGetPhysicalDeviceFeatures2(physical, &features);
    return features13.dynamicRendering && features13.synchronization2 && features13.maintenance4
        && features13.shaderDemoteToHelperInvocation
        && features12.timelineSemaphore && features12.runtimeDescriptorArray
        && features12.shaderSampledImageArrayNonUniformIndexing
        && features.features.multiDrawIndirect && features.features.independentBlend
        && features.features.drawIndirectFirstInstance;
}

int deviceScore(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 0;
    default: return 1;
    }
}

uint64_t checksum(std::span<const char> data) {
    uint64_t hash = 14695981039346656037ULL;
    for (const char byte : data) { hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL; }
    return hash;
}

// One file per GPU, driver and cache format.
std::filesystem::path pipelineCachePath(const VkPhysicalDeviceProperties& properties) {
    const auto folder = cacheFolder();
    if (folder.empty()) { return {}; }
    std::string name = "pipelines-";
    constexpr const char* digits = "0123456789abcdef";
    for (const uint8_t byte : properties.pipelineCacheUUID) {
        name += digits[byte >> 4U];
        name += digits[byte & 15U];
    }
    return folder / (name + ".bin");
}

} // namespace

std::filesystem::path cacheFolder() {
    const auto variable = [](const char* name) {
        std::string value;
        size_t size = 0;
        if (getenv_s(&size, nullptr, 0, name) == 0 && size > 1) {
            value.resize(size);
            if (getenv_s(&size, value.data(), value.size(), name) != 0) { return std::string(); }
            value.resize(size - 1);
        }
        return value;
    };
    const auto chosen = variable("HUMANFORGE_PIPELINE_CACHE");
    if (!chosen.empty()) { return chosen == "off" ? std::filesystem::path() : std::filesystem::path(chosen); }
    const auto local = variable("LOCALAPPDATA");
    return local.empty() ? std::filesystem::path() : std::filesystem::path(local) / "HumanForge";
}

void check(VkResult result, std::string_view operation) {
    if (result != VK_SUCCESS) {
        auto message = std::string(operation) + " failed (VkResult " + std::to_string(result) + ")";
        const Device* device = result == VK_ERROR_DEVICE_LOST ? reporting.load() : nullptr;
        if (device != nullptr) { message += ". The GPU stopped responding or was reset." + device->lossReport(); }
        throw std::runtime_error(message);
    }
}

Device::Device(const DeviceConfig& config) : Device() {
    check(volkInitialize(), "load Vulkan");
    if (volkGetInstanceVersion() < VK_API_VERSION_1_3) {
        throw std::runtime_error("Vulkan loader 1.3 or newer is required");
    }
    if (config.validation && !hasValidationLayer()) {
        throw std::runtime_error("VK_LAYER_KHRONOS_validation is unavailable. Set VK_LAYER_PATH to its manifest directory.");
    }

    std::vector<const char*> extensions(config.extensions.begin(), config.extensions.end());
    VkDebugUtilsMessengerCreateInfoEXT debug{};
    debug.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
        | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
        | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debug.pfnUserCallback = reportValidation;
    debug.pUserData = this;
    constexpr VkValidationFeatureEnableEXT synchronizationValidation =
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT validationFeatures{};
    validationFeatures.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    validationFeatures.pNext = &debug;
    validationFeatures.enabledValidationFeatureCount = 1;
    validationFeatures.pEnabledValidationFeatures = &synchronizationValidation;
    if (config.validation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Engine";
    app.pEngineName = "Engine";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &app;
    instanceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    if (config.validation) {
        instanceInfo.pNext = &validationFeatures;
        instanceInfo.enabledLayerCount = 1;
        instanceInfo.ppEnabledLayerNames = &validationLayer;
    }
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "create Vulkan instance");
    volkLoadInstance(instance);
    if (config.validation) {
        check(vkCreateDebugUtilsMessengerEXT(instance, &debug, nullptr, &messenger_),
            "create validation messenger");
    }
    if (config.createSurface) {
        surface = config.createSurface(instance);
    }

    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate physical devices");
    std::vector<VkPhysicalDevice> candidates(count);
    check(vkEnumeratePhysicalDevices(instance, &count, candidates.data()), "read physical devices");
    int bestScore = -1;
    for (const VkPhysicalDevice candidate : candidates) {
        VkPhysicalDeviceProperties candidateProperties{};
        vkGetPhysicalDeviceProperties(candidate, &candidateProperties);
        if (candidateProperties.apiVersion < VK_API_VERSION_1_3
            || (surface != VK_NULL_HANDLE && !hasExtension(candidate, VK_KHR_SWAPCHAIN_EXTENSION_NAME))
            || !supportsFeatures(candidate)) {
            continue;
        }
        const auto families = findQueueFamilies(candidate, surface);
        if (families && deviceScore(candidateProperties.deviceType) > bestScore) {
            bestScore = deviceScore(candidateProperties.deviceType);
            physical = candidate;
            properties = candidateProperties;
            graphicsFamily = families->graphics;
            presentFamily = families->present;
        }
    }
    if (physical == VK_NULL_HANDLE) {
        throw std::runtime_error("No Vulkan 1.3 device supports dynamic rendering, synchronization2, timelines, sampled-image descriptor indexing, and the requested queues");
    }

    constexpr float priority = 1.0F;
    std::array<VkDeviceQueueCreateInfo, 2> queues{};
    for (auto& queue : queues) {
        queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
    }
    queues[0].queueFamilyIndex = graphicsFamily;
    queues[1].queueFamilyIndex = presentFamily;

    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    features13.maintenance4 = VK_TRUE;
    features13.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.pNext = &features13;
    features12.timelineSemaphore = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;

    std::vector<const char*> wanted;
    if (surface != VK_NULL_HANDLE) { wanted.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME); }
    // Only to tell why a device was lost.
    VkPhysicalDeviceFaultFeaturesEXT faultFeatures{};
    faultFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
    if (hasExtension(physical, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{};
        query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        query.pNext = &faultFeatures;
        vkGetPhysicalDeviceFeatures2(physical, &query);
        faultFeatures.deviceFaultVendorBinary = VK_FALSE;
        faults_ = faultFeatures.deviceFault != 0;
        if (faults_) {
            wanted.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
            features13.pNext = &faultFeatures;
        }
    }
    checkpoints_ = hasExtension(physical, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    if (checkpoints_) { wanted.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME); }
    VkPhysicalDeviceFeatures available{};
    vkGetPhysicalDeviceFeatures(physical, &available);
    VkPhysicalDeviceFeatures enabled{};
    enabled.fillModeNonSolid = available.fillModeNonSolid;
    enabled.multiDrawIndirect = VK_TRUE;
    enabled.independentBlend = VK_TRUE;
    enabled.drawIndirectFirstInstance = VK_TRUE;
    enabled.samplerAnisotropy = available.samplerAnisotropy;
    anisotropy = enabled.samplerAnisotropy != 0;
    enabled.textureCompressionBC = available.textureCompressionBC;
    blockCompression = enabled.textureCompressionBC != 0;
    enabled.shaderStorageImageExtendedFormats = available.shaderStorageImageExtendedFormats;
    enabled.fragmentStoresAndAtomics = available.fragmentStoresAndAtomics;
    fragmentStores = enabled.fragmentStoresAndAtomics != 0 && enabled.shaderStorageImageExtendedFormats != 0;
    wireframe = enabled.fillModeNonSolid != 0;
    uint32_t queueCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &queueCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueProperties(queueCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &queueCount, queueProperties.data());
    timestampBits = queueProperties.at(graphicsFamily).timestampValidBits;

    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.pNext = &features12;
    deviceInfo.queueCreateInfoCount = graphicsFamily == presentFamily ? 1U : 2U;
    deviceInfo.pQueueCreateInfos = queues.data();
    deviceInfo.enabledExtensionCount = static_cast<uint32_t>(wanted.size());
    deviceInfo.ppEnabledExtensionNames = wanted.data();
    deviceInfo.pEnabledFeatures = &enabled;
    check(vkCreateDevice(physical, &deviceInfo, nullptr, &logical), "create Vulkan device");
    volkLoadDevice(logical);
    faults_ = faults_ && vkGetDeviceFaultInfoEXT != nullptr;
    checkpoints_ = checkpoints_ && vkCmdSetCheckpointNV != nullptr && vkGetQueueCheckpointData2NV != nullptr;
    reporting = this;
    vkGetDeviceQueue(logical, graphicsFamily, 0, &graphicsQueue);
    vkGetDeviceQueue(logical, presentFamily, 0, &presentQueue);

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    allocatorInfo.instance = instance;
    allocatorInfo.physicalDevice = physical;
    allocatorInfo.device = logical;
    allocatorInfo.pVulkanFunctions = &functions;
    check(vmaCreateAllocator(&allocatorInfo, &allocator), "create Vulkan memory allocator");
    loadPipelineCache();
}

void Device::loadPipelineCache() {
    std::vector<char> data;
    if (const auto path = pipelineCachePath(properties); !path.empty()) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const auto size = input ? static_cast<std::streamoff>(input.tellg()) : std::streamoff{0};
        uint64_t stored = 0;
        if (size > static_cast<std::streamoff>(sizeof(stored)) && size < (std::streamoff{512} << 20)) {
            data.resize(static_cast<size_t>(size) - sizeof(stored));
            input.seekg(0);
            input.read(reinterpret_cast<char*>(&stored), sizeof(stored));
            input.read(data.data(), static_cast<std::streamsize>(data.size()));
            // Drivers trust the payload, so a truncated or damaged file must never reach them.
            if (!input || stored != checksum(data)) { data.clear(); }
        }
    }
    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = data.size();
    info.pInitialData = data.data();
    if (vkCreatePipelineCache(logical, &info, nullptr, &pipelineCache) != VK_SUCCESS) {
        info.initialDataSize = 0;
        check(vkCreatePipelineCache(logical, &info, nullptr, &pipelineCache), "create pipeline cache");
    }
    vkGetPipelineCacheData(logical, pipelineCache, &savedPipelineBytes_, nullptr);
}

void Device::savePipelineCache() const {
    size_t size = 0;
    if (pipelineCache == VK_NULL_HANDLE
        || vkGetPipelineCacheData(logical, pipelineCache, &size, nullptr) != VK_SUCCESS || size <= savedPipelineBytes_) {
        return;
    }
    const auto path = pipelineCachePath(properties);
    std::vector<char> data(size);
    if (path.empty() || vkGetPipelineCacheData(logical, pipelineCache, &size, data.data()) != VK_SUCCESS) { return; }
    data.resize(size);
    // Write beside the target and rename, so engines running side by side never read half a file.
    auto temporary = path;
    temporary += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())
        ^ reinterpret_cast<uintptr_t>(this)) + ".tmp";
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        const uint64_t sum = checksum(data);
        output.write(reinterpret_cast<const char*>(&sum), sizeof(sum));
        output.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!output) {
            output.close();
            std::filesystem::remove(temporary, error);
            return;
        }
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        return;
    }
    savedPipelineBytes_ = size;
}

void Device::mark(VkCommandBuffer command, const char* name) const {
    if (checkpoints_) { vkCmdSetCheckpointNV(command, name); }
}

std::string Device::lossReport() const {
    std::string report;
    if (checkpoints_) {
        uint32_t count = 0;
        vkGetQueueCheckpointData2NV(graphicsQueue, &count, nullptr);
        std::vector<VkCheckpointData2NV> reached(count, {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_2_NV, nullptr, 0, nullptr});
        vkGetQueueCheckpointData2NV(graphicsQueue, &count, reached.data());
        for (const auto& point : std::span(reached).first(std::min<size_t>(count, reached.size()))) {
            if (point.pCheckpointMarker == nullptr) { continue; }
            report += std::string(point.stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT ? " Started: " : " Finished: ")
                + static_cast<const char*>(point.pCheckpointMarker) + ".";
        }
    }
    if (faults_) {
        VkDeviceFaultCountsEXT counts{};
        counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
        if (vkGetDeviceFaultInfoEXT(logical, &counts, nullptr) < 0) { return report; }
        std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
        counts.vendorBinarySize = 0;
        VkDeviceFaultInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
        info.pAddressInfos = addresses.data();
        info.pVendorInfos = vendor.data();
        if (vkGetDeviceFaultInfoEXT(logical, &counts, &info) < 0) { return report; }
        report += std::string(" Driver: ") + info.description + ".";
        std::array<char, 400> line{};
        for (const auto& address : std::span(addresses).first(std::min<size_t>(counts.addressInfoCount, 8))) {
            std::snprintf(line.data(), line.size(), " Address %llx, kind %d.",
                static_cast<unsigned long long>(address.reportedAddress), static_cast<int>(address.addressType));
            report += line.data();
        }
        for (const auto& fault : std::span(vendor).first(std::min<size_t>(counts.vendorInfoCount, 8))) {
            std::snprintf(line.data(), line.size(), " %s (%llx, %llx).", fault.description,
                static_cast<unsigned long long>(fault.vendorFaultCode), static_cast<unsigned long long>(fault.vendorFaultData));
            report += line.data();
        }
    }
    return report;
}

Device::~Device() {
    const Device* self = this;
    reporting.compare_exchange_strong(self, nullptr);
    if (allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator);
    }
    if (logical != VK_NULL_HANDLE) {
        savePipelineCache();
        vkDestroyPipelineCache(logical, pipelineCache, nullptr);
        vkDestroyDevice(logical, nullptr);
    }
    if (surface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance, surface, nullptr);
    }
    if (messenger_ != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(instance, messenger_, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
    }
}

VkFormat Device::depthFormat() const {
    for (const VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties formatProperties{};
        vkGetPhysicalDeviceFormatProperties(physical, format, &formatProperties);
        constexpr auto required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((formatProperties.optimalTilingFeatures & required) == required) {
            return format;
        }
    }
    throw std::runtime_error("No supported depth attachment format");
}

void Device::submitAndWait(const std::function<void(VkCommandBuffer)>& record) const {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily;
    check(vkCreateCommandPool(logical, &poolInfo, nullptr, &pool), "create upload command pool");

    VkFence fence = VK_NULL_HANDLE;
    try {
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo commandInfo{};
        commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandInfo.commandPool = pool;
        commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(logical, &commandInfo, &command), "allocate upload command buffer");

        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(command, &begin), "begin upload commands");
        record(command);
        check(vkEndCommandBuffer(command), "end upload commands");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(logical, &fenceInfo, nullptr, &fence), "create upload fence");
        VkCommandBufferSubmitInfo commandSubmit{};
        commandSubmit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        commandSubmit.commandBuffer = command;
        VkSubmitInfo2 submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &commandSubmit;
        check(vkQueueSubmit2(graphicsQueue, 1, &submit, fence), "submit upload");
        check(vkWaitForFences(logical, 1, &fence, VK_TRUE, std::numeric_limits<uint64_t>::max()),
            "wait for upload");
    } catch (...) {
        vkDestroyFence(logical, fence, nullptr);
        vkDestroyCommandPool(logical, pool, nullptr);
        throw;
    }
    vkDestroyFence(logical, fence, nullptr);
    vkDestroyCommandPool(logical, pool, nullptr);
}

} // namespace engine::render

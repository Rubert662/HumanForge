#include "render/vulkan/resources.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace engine::render {

ShaderModule::ShaderModule(const Device& device, const std::filesystem::path& path) : device_(device) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(stream.tellg());
    if (size <= 0 || size > 8 * 1024 * 1024 || size % static_cast<std::streamoff>(sizeof(uint32_t)) != 0) {
        throw std::runtime_error("Invalid SPIR-V file: " + path.string());
    }
    std::vector<uint32_t> words(static_cast<size_t>(size) / sizeof(uint32_t));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(words.data()), size) || words.front() != 0x07230203U) {
        throw std::runtime_error("Cannot read SPIR-V file: " + path.string());
    }
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = static_cast<size_t>(size);
    info.pCode = words.data();
    check(vkCreateShaderModule(device_.logical, &info, nullptr, &handle), "create shader module");
}

ShaderModule::~ShaderModule() {
    vkDestroyShaderModule(device_.logical, handle, nullptr);
}

Buffer::Buffer(const Device& device, VkDeviceSize size, VkBufferUsageFlags usage,
    VmaAllocationCreateFlags allocationFlags) : device_(device), size_(static_cast<size_t>(size)) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = allocationFlags;
    VmaAllocationInfo result{};
    check(vmaCreateBuffer(device_.allocator, &info, &allocationInfo, &handle, &allocation_, &result),
        "allocate Vulkan buffer");
    mapped_ = result.pMappedData;
}

Buffer::~Buffer() {
    vmaDestroyBuffer(device_.allocator, handle, allocation_);
}

void Buffer::write(std::span<const std::byte> source, size_t offset) {
    if (mapped_ == nullptr || offset + source.size() > size_) {
        throw std::runtime_error("Upload exceeds the mapped Vulkan buffer");
    }
    std::memcpy(static_cast<std::byte*>(mapped_) + offset, source.data(), source.size());
    check(vmaFlushAllocation(device_.allocator, allocation_, offset, source.size()), "flush upload buffer");
}

std::span<std::byte> Buffer::mapped() {
    if (mapped_ == nullptr) { throw std::runtime_error("Cannot fill an unmapped Vulkan buffer"); }
    return {static_cast<std::byte*>(mapped_), size_};
}

void Buffer::flush() {
    check(vmaFlushAllocation(device_.allocator, allocation_, 0, VK_WHOLE_SIZE), "flush upload buffer");
}

std::span<const std::byte> Buffer::read() {
    if (mapped_ == nullptr) {
        throw std::runtime_error("Cannot read an unmapped Vulkan buffer");
    }
    check(vmaInvalidateAllocation(device_.allocator, allocation_, 0, VK_WHOLE_SIZE),
        "invalidate readback buffer");
    return {static_cast<const std::byte*>(mapped_), size_};
}

VkImageView createImageView(const Device& device, VkImage image, VkFormat format,
    VkImageAspectFlags aspect, uint32_t levels, VkImageViewType type, uint32_t baseMip) {
    VkImageViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = image;
    info.viewType = type;
    info.format = format;
    info.subresourceRange = {aspect, baseMip, levels, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    check(vkCreateImageView(device.logical, &info, nullptr, &view), "create Vulkan image view");
    return view;
}

Image::Image(const Device& device, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
    VkImageAspectFlags aspect, uint32_t levels)
    : Image(device, VK_IMAGE_TYPE_2D, {extent.width, extent.height, 1}, format, usage, aspect, levels) {}

namespace {

VkImageCreateInfo describe(VkImageType type, VkExtent3D extent, VkFormat format, VkImageUsageFlags usage, uint32_t levels) {
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = type;
    info.format = format;
    info.extent = extent;
    info.mipLevels = levels;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    return info;
}

} // namespace

void Image::create(const VkImageCreateInfo& info, VmaAllocationCreateFlags flags) {
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.flags = flags;
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    check(vmaCreateImage(device_.allocator, &info, &allocationInfo, &handle, &allocation_, nullptr),
        "allocate Vulkan image");
}

Image::Image(const Device& device, VkImageType type, VkExtent3D extent, VkFormat format, VkImageUsageFlags usage,
    VkImageAspectFlags aspect, uint32_t levels) : device_(device) {
    create(describe(type, extent, format, usage, levels), 0);
    try {
        const auto viewType = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
        view = createImageView(device_, handle, format, aspect, levels, viewType);
    } catch (...) {
        vmaDestroyImage(device_.allocator, handle, allocation_);
        throw;
    }
}

Image::Image(const Device& device, VkExtent2D extent, VkFormat format, VkSampleCountFlagBits samples) : device_(device) {
    auto info = describe(VK_IMAGE_TYPE_2D, {extent.width, extent.height, 1}, format,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, 1);
    info.samples = samples;
    create(info, 0);
    try {
        view = createImageView(device_, handle, format, VK_IMAGE_ASPECT_COLOR_BIT);
    } catch (...) {
        vmaDestroyImage(device_.allocator, handle, allocation_);
        throw;
    }
}

Image::Image(const Device& device, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
    VkImageAspectFlags aspect, uint32_t levels, const Image* backing) : device_(device) {
    const auto info = describe(VK_IMAGE_TYPE_2D, {extent.width, extent.height, 1}, format, usage, levels);
    if (backing && backing->allocation_ != VK_NULL_HANDLE) {
        VkDeviceImageMemoryRequirements query{};
        query.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS;
        query.pCreateInfo = &info;
        VkMemoryRequirements2 needs{};
        needs.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        vkGetDeviceImageMemoryRequirements(device_.logical, &query, &needs);
        VmaAllocationInfo memory{};
        vmaGetAllocationInfo(device_.allocator, backing->allocation_, &memory);
        if (needs.memoryRequirements.size <= memory.size && memory.offset % needs.memoryRequirements.alignment == 0
            && (needs.memoryRequirements.memoryTypeBits & (1U << memory.memoryType)) != 0) {
            check(vmaCreateAliasingImage2(device_.allocator, backing->allocation_, 0, &info, &handle), "alias Vulkan image");
        }
    }
    if (handle == VK_NULL_HANDLE) { create(info, VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT); }
    try {
        view = createImageView(device_, handle, format, aspect, levels, VK_IMAGE_VIEW_TYPE_2D);
    } catch (...) {
        vmaDestroyImage(device_.allocator, handle, allocation_);
        throw;
    }
}

Image::~Image() {
    vkDestroyImageView(device_.logical, view, nullptr);
    vmaDestroyImage(device_.allocator, handle, allocation_);
}

VkSemaphore createBinarySemaphore(const Device& device) {
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    check(vkCreateSemaphore(device.logical, &info, nullptr, &semaphore), "create binary semaphore");
    return semaphore;
}

void imageBarrier(VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect,
    VkImageLayout before, VkImageLayout after, VkPipelineStageFlags2 sourceStage,
    VkAccessFlags2 sourceAccess, VkPipelineStageFlags2 destinationStage,
    VkAccessFlags2 destinationAccess, uint32_t baseMip, uint32_t levels) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = sourceStage;
    barrier.srcAccessMask = sourceAccess;
    barrier.dstStageMask = destinationStage;
    barrier.dstAccessMask = destinationAccess;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, baseMip, levels, 0, 1};
    VkDependencyInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    info.imageMemoryBarrierCount = 1;
    info.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(command, &info);
}

void bufferBarrier(VkCommandBuffer command, VkBuffer buffer, VkPipelineStageFlags2 sourceStage,
    VkAccessFlags2 sourceAccess, VkPipelineStageFlags2 destinationStage,
    VkAccessFlags2 destinationAccess, VkDeviceSize offset, VkDeviceSize size) {
    VkBufferMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barrier.srcStageMask = sourceStage;
    barrier.srcAccessMask = sourceAccess;
    barrier.dstStageMask = destinationStage;
    barrier.dstAccessMask = destinationAccess;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = offset;
    barrier.size = size;
    VkDependencyInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    info.bufferMemoryBarrierCount = 1;
    info.pBufferMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(command, &info);
}

} // namespace engine::render

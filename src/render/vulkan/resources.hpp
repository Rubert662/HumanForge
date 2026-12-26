#pragma once

#include "render/vulkan/device.hpp"

#include <cstddef>
#include <filesystem>
#include <span>

namespace engine::render {

class ShaderModule {
public:
    ShaderModule(const Device& device, const std::filesystem::path& path);
    ~ShaderModule();
    ShaderModule(const ShaderModule&) = delete;
    ShaderModule& operator=(const ShaderModule&) = delete;
    VkShaderModule handle = VK_NULL_HANDLE;

private:
    const Device& device_;
};

class Buffer {
public:
    Buffer(const Device& device, VkDeviceSize size, VkBufferUsageFlags usage,
        VmaAllocationCreateFlags allocationFlags = 0);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void write(std::span<const std::byte> source, size_t offset = 0);
    // The mapped memory itself, to fill in place (write only, from any thread). Call flush() afterwards.
    std::span<std::byte> mapped();
    void flush();
    size_t size() const { return size_; }
    std::span<const std::byte> read();
    VkBuffer handle = VK_NULL_HANDLE;

private:
    const Device& device_;
    size_t size_;
    VmaAllocation allocation_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
};

class Image {
public:
    Image(const Device& device, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
        VkImageAspectFlags aspect, uint32_t levels = 1);
    // Reuses the memory of `backing` (null: allocates memory that later images can reuse). Only one of the
    // images sharing it holds valid contents at a time, and the backing image must outlive the others.
    Image(const Device& device, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
        VkImageAspectFlags aspect, uint32_t levels, const Image* backing);
    // Multisampled, to draw into and resolve from within one pass.
    Image(const Device& device, VkExtent2D extent, VkFormat format, VkSampleCountFlagBits samples);
    Image(const Device& device, VkImageType type, VkExtent3D extent, VkFormat format, VkImageUsageFlags usage,
        VkImageAspectFlags aspect, uint32_t levels = 1);
    ~Image();
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    VkImage handle = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;

private:
    void create(const VkImageCreateInfo& info, VmaAllocationCreateFlags flags);
    const Device& device_;
    VmaAllocation allocation_ = VK_NULL_HANDLE;
};

VkImageView createImageView(const Device& device, VkImage image, VkFormat format,
    VkImageAspectFlags aspect, uint32_t levels = 1, VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D, uint32_t baseMip = 0);
VkSemaphore createBinarySemaphore(const Device& device);
void imageBarrier(VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect,
    VkImageLayout before, VkImageLayout after, VkPipelineStageFlags2 sourceStage,
    VkAccessFlags2 sourceAccess, VkPipelineStageFlags2 destinationStage,
    VkAccessFlags2 destinationAccess, uint32_t baseMip = 0, uint32_t levels = 1);
void bufferBarrier(VkCommandBuffer command, VkBuffer buffer, VkPipelineStageFlags2 sourceStage,
    VkAccessFlags2 sourceAccess, VkPipelineStageFlags2 destinationStage,
    VkAccessFlags2 destinationAccess, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

} // namespace engine::render

#pragma once

#include "render/vulkan/device.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>

#include <filesystem>
#include <future>
#include <vector>

namespace engine::render {

struct PostConstants {
    glm::vec4 controls;
    glm::vec4 grade;
    glm::vec4 lutMinAndStrength;
    glm::vec4 lutMax;
    uint32_t debug;
    uint32_t includeUi;
    uint32_t antiAliasing;
};

inline constexpr uint32_t meteringPushOffset = 80;
static_assert(sizeof(PostConstants) <= meteringPushOffset);

struct MeteringConstants {
    float lowPercentile;
    float highPercentile;
    float compensation;   // Stops.
    float minimumStops;
    float maximumStops;
    float adaptationSeconds;  // Zero: no adaptation, the frame's own metered value.
    float adaptToLight;       // Per second, toward lower exposure.
    float adaptToDark;        // Per second, toward higher exposure.
    float skyShare;           // How much sky counts, 0 to 1.
};
static_assert(sizeof(MeteringConstants) + 80 <= 128);

struct UiConstants {
    glm::vec2 extent;
    uint32_t image;
    uint32_t fill;
    glm::vec4 shape;  // Or the body of a sheet of liquid glass, whose light and tint follow.
    glm::vec4 light;
    glm::vec4 tint;
};

// Half float: the interface is mixed in linear light, where dark translucent panels band in eight bits.
inline constexpr VkFormat overlayFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
inline constexpr VkSampleCountFlagBits overlaySamples = VK_SAMPLE_COUNT_4_BIT;  // For interfaces with curved edges.

class PostPipeline {
public:
    PostPipeline(const Device& device, VkFormat target, VkDescriptorSetLayout frameLayout,
        VkDescriptorSetLayout bloomDescriptors, const std::filesystem::path& shaders);
    ~PostPipeline();
    PostPipeline(const PostPipeline&) = delete;
    PostPipeline& operator=(const PostPipeline&) = delete;

    enum class Water { none, basin, regional };

    // Compiles the large cloud and water pipelines the first time a scene needs them. Drivers can take more than
    // a minute over them, so unless told to wait this goes on beside the frames, which do without them until then.
    void prepare(bool withClouds, Water water, bool wait);

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline resolveHdr = VK_NULL_HANDLE;
    VkPipeline resolveHdrBasin = VK_NULL_HANDLE;  // Null until prepare() is asked for this kind of water.
    VkPipeline resolveHdrRegional = VK_NULL_HANDLE;
    VkPipeline waterField = VK_NULL_HANDLE;  // Only for regional water.
    VkPipeline graphics = VK_NULL_HANDLE;
    VkPipeline compose = VK_NULL_HANDLE;
    VkPipeline temporal = VK_NULL_HANDLE;
    VkPipeline compute = VK_NULL_HANDLE;
    VkPipeline sky = VK_NULL_HANDLE;
    VkPipeline clouds = VK_NULL_HANDLE;  // Like the water's, null until prepared.
    VkPipeline simulateParticles = VK_NULL_HANDLE;
    VkPipeline drawParticles = VK_NULL_HANDLE;
    VkPipelineLayout bloomLayout = VK_NULL_HANDLE;
    VkPipeline bloom = VK_NULL_HANDLE;
    VkPipelineLayout overlayLayout = VK_NULL_HANDLE;
    VkPipeline overlay = VK_NULL_HANDLE;
    VkPipeline smoothOverlay = VK_NULL_HANDLE;    // Multisampled.
    VkPipeline glassOverlay = VK_NULL_HANDLE;     // Multisampled, and goes beneath what is there.
    VkPipeline composeBackdrop = VK_NULL_HANDLE;  // The finished scene without the interface, for glass.

private:
    explicit PostPipeline(const Device& device) : device_(device) {}
    const Device& device_;
    std::filesystem::path shaders_;
    struct Compiling {
        VkPipeline* target;
        std::future<VkPipeline> pipeline;
    };
    std::vector<Compiling> compiling_;
};

} // namespace engine::render

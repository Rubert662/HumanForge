#include "render/frame/renderer.hpp"

#include "render/frame/ambient.hpp"
#include "render/frame/reflections.hpp"
#include "render/frame/volumetrics.hpp"
#include "render/frame/bloom.hpp"
#include "render/frame/environment.hpp"
#include "core/frame_log.hpp"
#include "render/frame/grass.hpp"
#include "render/frame/cloud_noise.hpp"
#include "atmosphere/convection.hpp"
#include "render/frame/level_builder.hpp"
#include "render/frame/live_probes.hpp"
#include "render/frame/texture_compressor.hpp"
#include "render/frame/dynamic_resolution.hpp"
#include "render/frame/lights.hpp"
#include "render/frame/mesh_pipeline.hpp"
#include "render/frame/occlusion.hpp"
#include "render/frame/post_pipeline.hpp"
#include "core/jobs.hpp"
#include "render/frame/scene_draws.hpp"
#include "render/frame/shadows.hpp"
#include "render/frame/fabric_detail.hpp"
#include "render/frame/skin_detail.hpp"
#include "render/frame/skinning.hpp"
#include "render/frame/swapchain.hpp"
#include "render/vulkan/texture_table.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/matrix.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/packing.hpp>

#include <immintrin.h>

#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <unordered_set>

namespace engine::render {
namespace {

constexpr uint32_t framesInFlight = 2;
constexpr size_t occlusionMinimum = 256;  // Fewer visible objects are not worth testing for occlusion.
constexpr VkFormat offscreenFormat = VK_FORMAT_R8G8B8A8_SRGB;
constexpr VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint64_t waitForever = std::numeric_limits<uint64_t>::max();
constexpr uint32_t timestampCount = 13;
constexpr VkExtent2D skyExtent{128, 64};
constexpr auto uploadMapping = VMA_ALLOCATION_CREATE_MAPPED_BIT
    | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
constexpr auto readbackMapping = VMA_ALLOCATION_CREATE_MAPPED_BIT
    | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;

// Bradford chromatic adaptation that treats a light of the given color temperature and tint as white:
// 6500 K with no tint is the identity, lower temperatures cool the image, higher ones warm it.
glm::mat3 whiteBalanceMatrix(float temperature, float tint) {
    // CIE 1960 uv of the Planckian locus (Krystek's approximation) and its normal, for the tint offset.
    const auto locus = [](float kelvin) {
        const float t = kelvin;
        const float u = (0.860117757F + 1.54118254e-4F * t + 1.28641212e-7F * t * t)
            / (1.0F + 8.42420235e-4F * t + 7.08145163e-7F * t * t);
        const float v = (0.317398726F + 4.22806245e-5F * t + 4.20481691e-8F * t * t)
            / (1.0F - 2.89741816e-5F * t + 1.61456053e-7F * t * t);
        return glm::vec2(u, v);
    };
    const auto whiteXyz = [&locus](float kelvin, float offset) {
        auto uv = locus(kelvin);
        const auto tangent = locus(kelvin + 10.0F) - locus(kelvin - 10.0F);
        auto normal = glm::normalize(glm::vec2(-tangent.y, tangent.x));
        if (normal.y < 0.0F) { normal = -normal; }
        uv += normal * offset;
        const float d = 2.0F * uv.x - 8.0F * uv.y + 4.0F;
        const float x = 3.0F * uv.x / d;
        const float y = 2.0F * uv.y / d;
        return glm::vec3(x / y, 1.0F, (1.0F - x - y) / y);
    };
    // Column-major: glm::mat3(column0, column1, column2).
    const glm::mat3 bradford = glm::transpose(glm::mat3(0.8951F, 0.2664F, -0.1614F, -0.7502F, 1.7135F, 0.0367F,
        0.0389F, -0.0685F, 1.0296F));
    const glm::mat3 rgbToXyz = glm::transpose(glm::mat3(0.4124564F, 0.3575761F, 0.1804375F, 0.2126729F, 0.7151522F,
        0.0721750F, 0.0193339F, 0.1191920F, 0.9503041F));
    const auto source = bradford * whiteXyz(temperature, tint * 0.02F);
    const auto target = bradford * whiteXyz(6500.0F, 0.0F);
    const glm::mat3 scale(glm::vec3(target.x / source.x, 0.0F, 0.0F), glm::vec3(0.0F, target.y / source.y, 0.0F),
        glm::vec3(0.0F, 0.0F, target.z / source.z));
    return glm::inverse(rgbToXyz) * glm::inverse(bradford) * scale * bradford * rgbToXyz;
}

struct FrameUniform {
    glm::mat4 viewProjection;
    glm::vec4 toLight;
    glm::vec4 radiance;
    glm::vec4 clip;
    glm::mat4 inverseViewProjection;
    glm::vec4 cameraPosition;
    Cascades cascades;
    std::array<glm::vec4, 9> irradiance;
    std::array<glm::uvec4, 2> environmentSlots;
    glm::mat4 historyViewProjection;
    glm::vec4 atmosphere;
    glm::vec4 windHistory;
    glm::vec4 emitter;
    glm::vec4 particleColor;
    glm::vec4 lightSlices;
    glm::vec4 waterMinimum;
    glm::vec4 waterMaximum;
    glm::vec4 waterExtinction;
    glm::vec4 waterScatter;
    std::array<glm::vec4, water::columns * water::rows / 4> waterHeights;
    glm::vec4 waterSplash;
    glm::vec4 waterSplashControls;
    glm::uvec4 waterProbe;
    std::array<glm::vec4, water::maxFloorPoints> waterFloor;
    std::array<glm::mat4, spotShadowCount> spotShadowMatrices;
    glm::vec4 indirectSettings;
    glm::vec4 waterOptics;
    glm::vec4 glazingCenter;
    glm::vec4 glazingAcross;
    glm::vec4 glazingUp;
    glm::vec4 probeMinimum; // w: probes enabled.
    glm::vec4 probeSpacing; // w: probe intensity.
    glm::uvec4 probeCounts;
    glm::uvec4 probeSlots;  // Irradiance and visibility slots, probes per row, skin micro-detail slot.
    glm::mat4 temporalHistory; // Current stable clip space to previous stable clip space.
    glm::vec4 temporalJitter;  // This frame's jitter in UV units, history valid.
    struct ReflectionBox {
        glm::vec4 position;  // w: enabled.
        glm::vec4 minimum;   // w: metres over which it fades out around the box.
        glm::vec4 maximum;
        std::array<glm::uvec4, 2> slots;
        std::array<glm::vec4, 9> irradiance;
    };
    std::array<ReflectionBox, maximumReflections> reflections;
    glm::vec4 gradeTone;  // Tone mapper, black point, contrast, vibrance.
    glm::vec4 gradeCurve; // GT toe, shoulder, linear start, linear length.
    glm::vec4 gradeLift;  // w: lift/gamma/gain differ from neutral.
    glm::vec4 gradeGamma;
    glm::vec4 gradeGain;
    glm::mat4 gradeBalance; // White balance in linear sRGB (upper 3x3).
    std::array<glm::vec4, water::maxTrails> trailAxes{};
    std::array<glm::vec4, water::maxTrails> trailShapes{};
    glm::vec4 chartGrid{};
    glm::vec4 cloudVolume{}; // Simulated cloud box width, depth, height (m); w: blend toward the newer state.
    glm::vec4 cloudWind{};   // Wind carrying the clouds: xy at the ground, zw at the tropopause (m/s).
    glm::vec4 cloudClock{};  // x: seconds between states, y: tropopause height (m), z: cloud clock (s).
    std::array<glm::mat4, farShadowCount> farShadowMatrices{};
    glm::vec4 farShadow{};   // xy: metres per texel of the far sun maps, z: whether they are in use,
                             // w: how far simplified surfaces may be off per metre of distance.
    glm::vec4 bounce{};      // x: strength, y: reach in metres, z: whether the ambient passes ran.
    glm::vec4 screenReflections{};  // x: strength, y: reach in metres, z: image heights per unit of slope.
    glm::vec4 volume{};      // Lit fog. x: share of light lost per metre, y: anisotropy, z: height, w: falloff.
    glm::vec4 volumeTint{};  // w: reach in metres.
    glm::vec4 hazeTint{};    // w: how much of the distance haze's colour it makes up.
    glm::vec4 hazeShape{};   // x: share by which the haze thins out per metre of height.
    glm::vec4 transport{};
    glm::vec4 finish{};
    glm::vec4 weather{};     // Wetness, puddles, rain, seconds.
    glm::vec4 skySun{};      // The living sky, see frame.glsl.
    glm::vec4 skyGlow{};
    glm::vec4 skyEdge{};
    glm::vec4 cloudSun{};
    glm::vec4 breeze{};
    glm::vec4 before{};
};

// Halton (2, 3) points give an even spread of sub-pixel offsets over `count` frames.
glm::vec2 temporalOffset(uint32_t index, uint32_t count) {
    const auto halton = [](uint32_t i, uint32_t base) {
        float fraction = 1.0F;
        float result = 0.0F;
        for (; i > 0; i /= base) {
            fraction /= static_cast<float>(base);
            result += fraction * static_cast<float>(i % base);
        }
        return result;
    };
    return {halton(index % count + 1, 2) - 0.5F, halton(index % count + 1, 3) - 0.5F};
}

bool equalExtent(VkExtent2D a, VkExtent2D b) {
    return a.width == b.width && a.height == b.height;
}

VkDeviceSize colorBytes(VkExtent2D extent) {
    return static_cast<VkDeviceSize>(extent.width) * extent.height * 4;
}

// Probe captures read back the RGBA16F radiance target, twice the size of an 8-bit color image.
VkDeviceSize readbackBytes(VkExtent2D extent, bool probe) {
    return colorBytes(extent) * (probe ? 2 : 1);
}

struct SkyInputs {
    glm::vec3 irradiance;
    float sunElevation;
    float cameraAltitude;
    bool operator==(const SkyInputs&) const = default;
};

// What a cached shadow map shows: its projection and which still casters, where.
struct RecordedShadowMap {
    glm::mat4 projection{1.0F};
    SceneDraws::Layer casters;
    bool ready = false;

    bool matches(const glm::mat4& matrix, const SceneDraws::Layer& layer) const {
        return ready && projection == matrix && casters.stillKey == layer.stillKey && casters.stillCount == layer.stillCount;
    }
};

// One shadow map to redraw: the passes over its casters. Maps with animated casters keep a still layer.
struct ShadowWork {
    uint32_t map;
    std::optional<size_t> all;
    std::optional<size_t> still;
    std::optional<size_t> animated;
};

class Frame {
public:
    Frame(const Device& device, bool windowed) : Frame(device) {
        uniform = std::make_unique<Buffer>(device_, sizeof(FrameUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            uploadMapping);
        static_assert(sizeof(glm::vec2) == 2 * sizeof(float));
        chart = std::make_unique<Buffer>(device_, 4 * sizeof(glm::vec2), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            uploadMapping);
        exposure = std::make_unique<Buffer>(device_, 2 * sizeof(float),  // The gain, and how it changed since the last frame.
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        particles = std::make_unique<Buffer>(device_, 128 * 2 * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        indirect = std::make_unique<Buffer>(device_, sizeof(VkDrawIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        sky = std::make_unique<Image>(device_, skyExtent, hdrFormat,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = device_.graphicsFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        check(vkCreateCommandPool(device_.logical, &poolInfo, nullptr, &pool), "create frame command pool");
        VkCommandBufferAllocateInfo commands{};
        commands.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commands.commandPool = pool;
        commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commands.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_.logical, &commands, &command), "allocate frame command buffer");
        if (windowed) {
            imageAvailable = createBinarySemaphore(device_);
        }
        if (device_.timestampBits != 0) {
            VkQueryPoolCreateInfo query{};
            query.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            query.queryType = VK_QUERY_TYPE_TIMESTAMP;
            query.queryCount = timestampCount;
            check(vkCreateQueryPool(device_.logical, &query, nullptr, &timestamps), "create frame timestamp queries");
        }
    }

    ~Frame() {
        vkDestroySemaphore(device_.logical, imageAvailable, nullptr);
        vkDestroyCommandPool(device_.logical, pool, nullptr);
        vkDestroyQueryPool(device_.logical, timestamps, nullptr);
    }

    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;
    bool matches(VkExtent2D extent) const { return equalExtent(extent_, extent); }

    // Prepares the targets for an output size and the share of it the scene is drawn at. Returns whether the
    // views changed. Other shares reuse the full-size images' memory, so switching between them is cheap.
    bool ensureTargets(VkExtent2D extent, float scale, VkFormat depthFormat, bool offscreen, bool copy) {
        constexpr auto attachment = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const bool resized = !equalExtent(extent, extent_);
        if (resized) {
            scaled.clear();
            temporal = std::make_unique<Image>(device_, extent, hdrFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT);
            temporalReady = false;
            overlay = std::make_unique<Image>(device_, extent, overlayFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT);
            overlayCoverage.reset();
            backdrop.reset();
            samplesBackdrop.reset();
            cloudExtent = {(extent.width + 1) / 2, (extent.height + 1) / 2};
            cloud = std::make_unique<Image>(device_, cloudExtent, hdrFormat,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            cloudReady = false;
            if (offscreen) {
                color = std::make_unique<Image>(device_, extent, offscreenFormat,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT);
            }
            readback.reset();
            extent_ = extent;
        }
        const auto share = [scale](uint32_t size) {
            return std::clamp(static_cast<uint32_t>(std::lround(static_cast<float>(size) * scale)), 1U, size);
        };
        const VkExtent2D inner{share(extent.width), share(extent.height)};
        const bool changed = resized || !equalExtent(inner, renderExtent);
        if (changed) {
            const auto find = [&](VkExtent2D wanted) -> ScaledTargets& {
                for (const auto& set : scaled) {
                    if (equalExtent(set->extent, wanted)) { return *set; }
                }
                const auto* backing = scaled.empty() ? nullptr : scaled.front().get();
                auto set = std::make_unique<ScaledTargets>();
                set->extent = wanted;
                const auto make = [&](std::unique_ptr<Image> ScaledTargets::* target, VkFormat format, VkImageUsageFlags usage,
                    VkImageAspectFlags aspect) {
                    (*set).*target = std::make_unique<Image>(device_, wanted, format, usage, aspect, 1,
                        backing ? (backing->*target).get() : nullptr);
                };
                make(&ScaledTargets::hdr, hdrFormat, attachment | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
                make(&ScaledTargets::normal, MeshPipeline::surfaceFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT);
                make(&ScaledTargets::filmic, hdrFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT);
                make(&ScaledTargets::motion, MeshPipeline::motionFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT);
                make(&ScaledTargets::depth, depthFormat,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
                scaled.push_back(std::move(set));
                return *scaled.back();
            };
            static_cast<void>(find(extent));  // First, as the others live in its memory.
            targets = &find(inner);
            renderExtent = inner;
            hdr = targets->hdr.get();
            normal = targets->normal.get();
            filmic = targets->filmic.get();
            motion = targets->motion.get();
            depth = targets->depth.get();
            bloom = targets->bloom.get();
            // The recreated views can have the same handle values. Rebind by lifetime.
            resolveInputs.reset();
            samplesOverlay.reset();
            boundAmbient.reset();
            boundGloss = nullptr;
            composesTemporal = false;
        }
        if (copy && !readback) {
            readback = std::make_unique<Buffer>(device_, readbackBytes(extent, true) + sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                readbackMapping);
        }
        return changed;
    }

    // As for bloom below.
    AmbientTargets& ensureAmbient(VkDescriptorSetLayout layout, VkSampler sampler) {
        auto& full = *scaled.front();
        if (!full.ambient) { full.ambient = std::make_unique<AmbientTargets>(device_, layout, sampler, full.extent); }
        if (!targets->ambient) {
            targets->ambient = std::make_unique<AmbientTargets>(device_, layout, sampler, targets->extent, full.ambient.get());
        }
        return *targets->ambient;
    }

    ReflectionTargets& ensureReflections(VkDescriptorSetLayout layout, VkSampler linear, VkSampler point) {
        auto& full = *scaled.front();
        if (!full.reflections) { full.reflections = std::make_unique<ReflectionTargets>(device_, layout, linear, point, full.extent); }
        if (!targets->reflections) {
            targets->reflections = std::make_unique<ReflectionTargets>(device_, layout, linear, point, targets->extent, full.reflections.get());
        }
        return *targets->reflections;
    }

    // The bloom images, made when the view first needs them.
    void ensureBloom(VkDescriptorSetLayout layout, VkSampler sampler) {
        if (bloom) { return; }
        auto& full = *scaled.front();
        if (!full.bloom) { full.bloom = std::make_unique<BloomTargets>(device_, layout, sampler, full.extent); }
        if (!targets->bloom) {
            targets->bloom = std::make_unique<BloomTargets>(device_, layout, sampler, targets->extent, full.bloom.get());
        }
        bloom = targets->bloom.get();
    }

    // For interfaces that need them: samples for smooth edges, and the scene to blur behind glass.
    void ensureOverlay(bool smooth, bool glass, VkDescriptorSetLayout layout, VkSampler sampler) {
        if (smooth && !overlayCoverage) { overlayCoverage = std::make_unique<Image>(device_, extent_, overlayFormat, overlaySamples); }
        if (glass && !backdrop) { backdrop = std::make_unique<BloomTargets>(device_, layout, sampler, extent_); }
    }

    void uploadUi(const ui::DrawList& list) {
        const auto vertexBytes = std::as_bytes(std::span(list.vertices));
        const auto indexBytes = std::as_bytes(std::span(list.indices));
        if (vertexBytes.size() > uiVertexCapacity) {
            uiVertexCapacity = std::max(vertexBytes.size(), uiVertexCapacity * 2);
            uiVertices = std::make_unique<Buffer>(device_, uiVertexCapacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, uploadMapping);
        }
        if (indexBytes.size() > uiIndexCapacity) {
            uiIndexCapacity = std::max(indexBytes.size(), uiIndexCapacity * 2);
            uiIndices = std::make_unique<Buffer>(device_, uiIndexCapacity, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, uploadMapping);
        }
        uiVertices->write(vertexBytes);
        uiIndices->write(indexBytes);
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkQueryPool timestamps = VK_NULL_HANDLE;
    uint64_t submitted = 0;
    std::optional<FrameTiming> timing;
    // What is drawn at the scene's own resolution, one set per size in use; the first has the output's.
    struct ScaledTargets {
        VkExtent2D extent{};
        std::unique_ptr<Image> depth;
        std::unique_ptr<Image> hdr;
        std::unique_ptr<Image> normal;
        std::unique_ptr<Image> filmic;
        std::unique_ptr<Image> motion;
        std::unique_ptr<BloomTargets> bloom;
        std::unique_ptr<AmbientTargets> ambient;
        std::unique_ptr<ReflectionTargets> reflections;
    };
    std::vector<std::unique_ptr<ScaledTargets>> scaled;
    ScaledTargets* targets = nullptr;  // The set of this frame, also by name:
    VkExtent2D renderExtent{};
    Image* depth = nullptr;
    Image* hdr = nullptr;
    Image* normal = nullptr;
    Image* filmic = nullptr;
    Image* motion = nullptr;  // Where objects that moved were, as an offset across the screen.
    BloomTargets* bloom = nullptr;
    std::unique_ptr<Image> color;
    std::unique_ptr<Image> overlay;
    std::unique_ptr<Image> overlayCoverage;
    std::unique_ptr<BloomTargets> backdrop;
    std::optional<bool> samplesBackdrop;
    std::optional<int> resolveInputs;  // Which of the resolved HDR and bloom images the descriptors name.
    std::optional<bool> samplesOverlay;
    const ReflectionTargets* boundGloss = nullptr;
    VkImageView boundAir = VK_NULL_HANDLE;
    std::optional<bool> boundAmbient;  // Whether the descriptors name the ambient images.
    std::unique_ptr<Buffer> readback;
    std::unique_ptr<Buffer> uniform;
    // This frame's objects, the visible objects of each pass, the passes' indirect draws, and the materials.
    std::unique_ptr<Buffer> instances;
    std::unique_ptr<Buffer> visibleInstances;
    std::unique_ptr<Buffer> drawCommands;
    std::unique_ptr<Buffer> motions;     // The objects that moved and where they were.
    std::unique_ptr<Buffer> lights;      // The local lights in view and the grid that lists them.
    std::unique_ptr<Buffer> lightCells;
    std::unique_ptr<Buffer> testedEntries;  // What the occlusion pass needs to know of the camera's draws.
    std::unique_ptr<Buffer> testedBounds;
    std::unique_ptr<Buffer> materials;
    uint64_t materialVersion = 0;
    std::vector<std::unique_ptr<Buffer>> staging;  // Of the uploads this frame recorded.
    std::unique_ptr<Buffer> chart;
    std::shared_ptr<const int> boundChart;
    std::unique_ptr<Buffer> exposure;
    std::unique_ptr<Buffer> particles;
    std::unique_ptr<Buffer> indirect;
    std::unique_ptr<Image> sky;
    std::optional<SkyInputs> skyInputs;
    bool skyReady = false;
    bool samplesSky = false;
    bool samplesCloudVolume = false;
    uint64_t boundCloudField = ~uint64_t(0);
    std::unique_ptr<Image> cloud;
    VkExtent2D cloudExtent{};
    bool cloudReady = false;
    std::unique_ptr<Image> temporal; // Temporal anti-aliasing output, read as history by the next frame.
    bool temporalReady = false;
    bool composesTemporal = false;   // Whether the compose pass reads `temporal` instead of `filmic`.
    std::array<std::unique_ptr<Image>, shadowMapCount> shadows;
    std::array<RecordedShadowMap, shadowMapCount> recordedShadows;
    // Maps that an animated caster reaches keep their still casters here, copied in before the animated
    // ones are drawn on top each frame.
    std::array<std::unique_ptr<Image>, shadowMapCount> staticShadows;
    std::array<RecordedShadowMap, shadowMapCount> recordedStatic;
    std::array<uint32_t, shadowMapCount> shadowSizes{};
    uint32_t updatedShadowMaps = 0;
    std::unique_ptr<Buffer> uiVertices;
    std::unique_ptr<Buffer> uiIndices;
    size_t uiVertexCapacity = 0;
    size_t uiIndexCapacity = 0;

private:
    explicit Frame(const Device& device) : device_(device) {}
    const Device& device_;
    VkExtent2D extent_{};
};

std::unique_ptr<Buffer> uploadBuffer(const Device& device, std::span<const std::byte> data,
    VkBufferUsageFlags usage, VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
    Buffer staging(device, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, uploadMapping);
    // Buffer's mapped contents are available to commands submitted after the flush.
    auto buffer = std::make_unique<Buffer>(device, data.size(), usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const VkBufferCopy region{0, 0, data.size()};
    staging.write(data);
    device.submitAndWait([&](VkCommandBuffer command) {
        vkCmdCopyBuffer(command, staging.handle, buffer->handle, 1, &region);
        bufferBarrier(command, buffer->handle, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            stage, access);
    });
    return buffer;
}

// The same with the next frame's uploads: waiting for the queue would hold up a game in play for as long as the card is busy.
std::unique_ptr<Buffer> queueBuffer(const Device& device, UploadQueue& queue, std::span<const std::byte> data,
    VkBufferUsageFlags usage, VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
    auto staging = std::make_unique<Buffer>(device, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, uploadMapping);
    auto buffer = std::make_unique<Buffer>(device, data.size(), usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    staging->write(data);
    queue.add(std::move(staging), [from = staging->handle, to = buffer->handle, size = data.size(), stage, access](VkCommandBuffer command) {
        const VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(command, from, to, 1, &region);
        bufferBarrier(command, to, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, stage, access);
    });
    return buffer;
}

std::unique_ptr<Image> uploadTexture(const Device& device, VkImageType type, VkExtent3D extent,
    std::span<const std::byte> pixels, VkFormat format, bool mipmapped, VkPipelineStageFlags2 sampleStage,
    UploadQueue* queue = nullptr) {
    auto staging = std::make_unique<Buffer>(device, pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, uploadMapping);
    staging->write(pixels);
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(device.physical, format, &properties);
    constexpr auto blitSupport = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const uint32_t levels = mipmapped && (properties.optimalTilingFeatures & blitSupport) == blitSupport
        ? static_cast<uint32_t>(std::bit_width(std::max({extent.width, extent.height, extent.depth}))) : 1U;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (levels > 1) { usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT; }
    auto texture = std::make_unique<Image>(device, type, extent, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, levels);
    const auto record = [from = staging->handle, to = texture->handle, extent, levels, sampleStage](VkCommandBuffer command) {
        constexpr auto writes = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT;
        imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            writes, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0, levels);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = extent;
        vkCmdCopyBufferToImage(command, from, to,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        int32_t width = static_cast<int32_t>(extent.width);
        int32_t height = static_cast<int32_t>(extent.height);
        int32_t depth = static_cast<int32_t>(extent.depth);
        for (uint32_t level = 1; level < levels; ++level) {
            const int32_t halfWidth = std::max(1, width / 2);
            const int32_t halfHeight = std::max(1, height / 2);
            const int32_t halfDepth = std::max(1, depth / 2);
            imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, writes, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, level - 1);
            VkImageBlit2 blit{};
            blit.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
            blit.srcOffsets[1] = {width, height, depth};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
            blit.dstOffsets[1] = {halfWidth, halfHeight, halfDepth};
            VkBlitImageInfo2 info{};
            info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
            info.srcImage = to;
            info.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            info.dstImage = to;
            info.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            info.regionCount = 1;
            info.pRegions = &blit;
            info.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(command, &info);
            imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                sampleStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, level - 1);
            width = halfWidth;
            height = halfHeight;
            depth = halfDepth;
        }
        imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, writes, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            sampleStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, levels - 1);
    };
    if (queue) {
        queue->add(std::move(staging), record);
    } else {
        device.submitAndWait(record);
    }
    return texture;
}

std::unique_ptr<Image> uploadTexture(const Device& device, VkExtent2D extent,
    std::span<const std::byte> pixels, VkFormat format = VK_FORMAT_R8G8B8A8_SRGB, bool mipmapped = false,
    UploadQueue* queue = nullptr) {
    return uploadTexture(device, VK_IMAGE_TYPE_2D, {extent.width, extent.height, 1}, pixels, format, mipmapped,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, queue);
}

// Every level comes ready-made, so this only copies.
std::unique_ptr<Image> uploadCompressed(const Device& device, const assets::CompressedImage& source, VkFormat format,
    UploadQueue& queue) {
    auto staging = std::make_unique<Buffer>(device, source.blocks.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, uploadMapping);
    staging->write(source.blocks);
    const auto levels = static_cast<uint32_t>(source.levels.size());
    auto texture = std::make_unique<Image>(device, VkExtent2D{source.levels[0].width, source.levels[0].height}, format,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, levels);
    std::vector<VkBufferImageCopy> regions;
    for (uint32_t level = 0; level < levels; ++level) {
        VkBufferImageCopy region{};
        region.bufferOffset = source.levels[level].offset;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        region.imageExtent = {source.levels[level].width, source.levels[level].height, 1};
        regions.push_back(region);
    }
    const VkBuffer from = staging->handle;
    queue.add(std::move(staging), [from, to = texture->handle, levels, regions = std::move(regions)](VkCommandBuffer command) {
        imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0, levels);
        vkCmdCopyBufferToImage(command, from, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels, regions.data());
        imageBarrier(command, to, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, levels);
    });
    return texture;
}

struct CubeVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec3 color;
    glm::vec4 tangent;
    bool checkered;
};

struct Cube {
    std::array<CubeVertex, 24> vertices{};
    std::array<uint32_t, 36> indices{};

    Cube() {
        struct Face {
            glm::vec3 normal;
            glm::vec3 across;
            glm::vec3 color;
            bool checkered;
        };
        const std::array<Face, 6> faces{{
            {{0, 0, 1}, {1, 0, 0}, {0.06F, 0.64F, 0.93F}, true},
            {{0, 0, -1}, {-1, 0, 0}, {0.14F, 0.31F, 0.90F}, true},
            {{1, 0, 0}, {0, 0, -1}, {1.0F, 0.34F, 0.07F}, false},
            {{-1, 0, 0}, {0, 0, 1}, {0.72F, 0.21F, 0.24F}, false},
            {{0, 1, 0}, {1, 0, 0}, {0.28F, 0.85F, 0.48F}, true},
            {{0, -1, 0}, {1, 0, 0}, {0.74F, 0.67F, 0.15F}, false},
        }};
        constexpr std::array<uint32_t, 6> triangles{0, 1, 2, 0, 2, 3};
        const std::array<glm::vec2, 4> corners{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
        for (size_t faceIndex = 0; faceIndex < faces.size(); ++faceIndex) {
            const Face& face = faces[faceIndex];
            const glm::vec3 up = glm::cross(face.normal, face.across);
            const size_t base = faceIndex * corners.size();
            for (size_t corner = 0; corner < corners.size(); ++corner) {
                const auto uv = corners[corner];
                const auto position = face.normal + face.across * (2.0F * uv.x - 1.0F)
                    + up * (2.0F * uv.y - 1.0F);
                vertices[base + corner] = {position * 0.7F, face.normal, uv, face.color,
                    glm::vec4(face.across, 1.0F), face.checkered};
            }
            for (size_t index = 0; index < triangles.size(); ++index) {
                indices[faceIndex * triangles.size() + index] = static_cast<uint32_t>(base) + triangles[index];
            }
        }
    }
};

// A box in a mesh's space. Empty ones have their corners swapped.
struct Box {
    glm::vec3 minimum{std::numeric_limits<float>::max()};
    glm::vec3 maximum{std::numeric_limits<float>::lowest()};

    void add(glm::vec3 point) {
        minimum = glm::min(minimum, point);
        maximum = glm::max(maximum, point);
    }
};

// Around a skinned mesh in a pose. Every vertex ends up between the places its joints alone would take it to, so inside
// the boxes of what each joint moves, taken along by that joint.
Box poseBounds(std::span<const Box> joints, std::span<const glm::mat4> palette, std::span<const glm::vec4> morphOffsets,
    std::span<const glm::vec4> clothOffsets) {
    // The largest along each axis. There may be a hundred thousand.
    const auto largest = [](std::span<const glm::vec4> offsets) {
        const __m128 sign = _mm_set1_ps(-0.0F);
        std::array<__m128, 4> most{_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
        for (size_t i = 0; i < offsets.size(); ++i) {
            most[i % 4] = _mm_max_ps(_mm_andnot_ps(sign, _mm_loadu_ps(&offsets[i].x)), most[i % 4]);
        }
        glm::vec4 result;
        _mm_storeu_ps(&result.x, _mm_max_ps(_mm_max_ps(most[0], most[1]), _mm_max_ps(most[2], most[3])));
        return glm::vec3(result);
    };
    const auto morphed = largest(morphOffsets);
    Box result;
    for (size_t joint = 0; joint < std::min(joints.size(), palette.size()); ++joint) {
        const auto& box = joints[joint];
        if (box.minimum.x > box.maximum.x) { continue; }
        const auto& matrix = palette[joint];
        const glm::vec3 center(matrix * glm::vec4((box.minimum + box.maximum) * 0.5F, 1.0F));
        const auto half = (box.maximum - box.minimum) * 0.5F + morphed;
        const auto extent = glm::abs(glm::vec3(matrix[0])) * half.x + glm::abs(glm::vec3(matrix[1])) * half.y
            + glm::abs(glm::vec3(matrix[2])) * half.z;
        result.add(center - extent);
        result.add(center + extent);
    }
    // Rounded weights do not quite add up to one.
    const auto slack = largest(clothOffsets) + 0.01F * glm::length(result.maximum - result.minimum);
    result.minimum -= slack;
    result.maximum += slack;
    return result;
}

struct GpuGeometry {
    std::shared_ptr<const assets::Mesh> mesh;
    std::shared_ptr<const assets::Material> overrideMaterial;
    uint32_t draw = 0;             // Index into SceneDraws::meshes.
    std::unique_ptr<Buffer> skin;  // Skinned meshes: packed joints and weights per vertex.
    std::vector<Box> joints;       // And what each joint moves, at rest.
    uint32_t vertexCount = 0;
    GeometryPool::Place place;
    uint32_t firstMaterial = 0;
    uint64_t serial = nextSerial();  // The skinner knows it by this: an address is used again once a mesh is gone.
    static uint64_t nextSerial() { static uint64_t last = 0; return ++last; }
    const void* name() const { return reinterpret_cast<const void*>(static_cast<uintptr_t>(serial)); }
};

constexpr size_t smallestDetailedMesh = 48;  // Triangles; smaller meshes get no coarser levels.

struct MeshLevels {
    std::array<DrawMesh::Level, maximumLevels> levels{};
    uint32_t count = 0;
    std::array<GeometryPool::Place, maximumLevels> places{};
};

struct UiCommand {
    VkRect2D scissor;
    uint32_t start;
    uint32_t count;
    uint32_t texture;
    ui::Fill fill;
    glm::vec4 shape;
    glm::vec4 light;
    glm::vec4 tint;
    bool look;
    std::array<int, 4> box;  // The pixels it can touch.
};

VkClearColorValue background(VkFormat format) {
    if (format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_B8G8R8A8_UNORM) {
        return {{0.12F, 0.16F, 0.21F, 1.0F}};
    }
    return {{0.013F, 0.022F, 0.036F, 1.0F}};
}

} // namespace

struct Renderer::State {
    explicit State(RendererConfig config)
        : State(std::move(config), InitialState{}) {
        VkSemaphoreTypeCreateInfo timelineType{};
        timelineType.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timelineType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo timelineInfo{};
        timelineInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        timelineInfo.pNext = &timelineType;
        check(vkCreateSemaphore(device.logical, &timelineInfo, nullptr, &timeline), "create frame timeline");

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &sampler), "create mesh sampler");
        samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &pointSampler), "create post depth sampler");
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &linearSampler), "create HDR sampler");
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &bloomSampler), "create bloom sampler");
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &environmentSampler), "create environment sampler");
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &cloudSampler), "create volume sampler");
        samplerInfo.anisotropyEnable = device.anisotropy ? VK_TRUE : VK_FALSE;
        samplerInfo.maxAnisotropy = device.anisotropy ? std::min(8.0F, device.properties.limits.maxSamplerAnisotropy) : 1.0F;
        check(vkCreateSampler(device.logical, &samplerInfo, nullptr, &materialSampler), "create filtered material sampler");

        constexpr std::array white{std::byte{255}, std::byte{255}, std::byte{255}, std::byte{255}};
        fallback = uploadTexture(device, {1, 1}, white);
        lutFallback = uploadTexture(device, VK_IMAGE_TYPE_3D, {1, 1, 1}, white, VK_FORMAT_R8G8B8A8_UNORM,
            false, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        textures = std::make_unique<TextureTable>(device, framesInFlight,
            VkDescriptorImageInfo{sampler, fallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        std::array<std::byte, 8 * 8 * 4> pixels{};
        for (size_t y = 0; y < 8; ++y) {
            for (size_t x = 0; x < 8; ++x) {
                const auto gray = ((x + y) % 2 == 0) ? std::byte{240} : std::byte{125};
                const size_t pixel = 4 * (8 * y + x);
                pixels[pixel] = pixels[pixel + 1] = pixels[pixel + 2] = gray;
                pixels[pixel + 3] = std::byte{255};
            }
        }
        checker = uploadTexture(device, {8, 8}, pixels);
        const uint32_t slot = textures->add({sampler, checker->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        const Cube cube;
        auto cubeData = std::make_shared<assets::Mesh>();
        cubeData->materials.emplace_back();
        std::vector<glm::vec3> cubePositions;
        std::vector<VertexAttributes> cubeAttributes;
        materialTable.resize(2);  // Entry 0 is the plain default, entry 1 the builtin cube's checker.
        materialTable[1].albedo = slot;
        for (const auto& vertex : cube.vertices) {
            cubeData->vertices.push_back({vertex.position, vertex.normal, vertex.uv,
                glm::vec4(1.0F), vertex.tangent, 0});
            cubePositions.push_back(vertex.position);
            cubeAttributes.push_back(packAttributes(vertex.normal, vertex.uv, glm::vec4(vertex.color, 1.0F),
                vertex.tangent, vertex.checkered ? 1U : 0U));
        }
        cubeData->indices.assign(cube.indices.begin(), cube.indices.end());
        materialCube = std::move(cubeData);
        uploads = std::make_unique<UploadQueue>(device);
        pool = std::make_unique<GeometryPool>(device, *uploads);
        GeometryPool::Place builtinPlace;
        auto builtin = pool->add(cubePositions, cubeAttributes, cube.indices, builtinPlace);
        builtin.half = glm::vec3(0.7F);
        builtin.serial = ++meshSerial;
        draws.meshes.push_back(builtin);
        poolMeshes = 1;
        meshes.emplace(GeometryKey{nullptr, nullptr},
            GpuGeometry{nullptr, nullptr, 0, nullptr, {}, static_cast<uint32_t>(cube.vertices.size())});
        waterHeights = std::make_unique<Image>(device, VkExtent2D{512, 512 * 9}, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        waterBreakers = std::make_unique<Image>(device, VkExtent2D{512, 512 * 4}, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        for (uint32_t index = 0; index < framesInFlight; ++index) {
            frames[index] = std::make_unique<Frame>(device, windowed());
            textures->bindWaterField(index, waterHeights->view, waterBreakers->view, linearSampler);
            const auto& frame = *frames[index];
            textures->bindUniform(index, frame.uniform->handle);
            textures->bindChart(index, frame.chart->handle);
            textures->bindParticles(index, frame.particles->handle, frame.indirect->handle);
            textures->bindSkyOutput(index, frame.sky->view);
            // Water can sample the weather volume even when the mirror ray
            // leaves the viewport. Keep a valid 3D descriptor in clear scenes.
            textures->bindCloudNoise(index, {cloudSampler, lutFallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            textures->bindCloudField(index, {cloudSampler, lutFallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            textures->bindSkyInput(index, {linearSampler, fallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            std::array<uint32_t, shadowMapCount> sizes{};
            sizes.fill(idleShadowResolution);
            std::fill_n(sizes.begin(), cascadeCount, 1024U);
            ensureShadowMaps(index, sizes);
        }
        shadow = std::make_unique<ShadowPipeline>(device, depthFormat, textures->layout(), shaders);
        const auto brdfPixels = integrateBrdf(48);
        brdf = uploadTexture(device, {48, 48}, std::as_bytes(std::span(brdfPixels)), hdrFormat);
        brdfSlot = textures->add({linearSampler, brdf->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        std::array<std::vector<std::byte>, std::tuple_size_v<decltype(fabricDetail)>> detail;  // Skin, then the weaves.
        core::JobSystem::shared().parallelFor(detail.size(), [&](size_t index) {
            detail[index] = index == 0 ? makeSkinDetail() : makeFabricDetail(static_cast<assets::Material::Weave>(index));
        });
        skinDetail = uploadTexture(device, {skinDetailSize, skinDetailSize}, detail[0], VK_FORMAT_R8G8B8A8_UNORM, true);
        skinDetailSlot = textures->add({materialSampler, skinDetail->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        for (size_t weave = 1; weave < fabricDetail.size(); ++weave) {
            fabricDetail[weave] = uploadTexture(device, {fabricDetailSize, fabricDetailSize}, detail[weave],
                VK_FORMAT_R8G8B8A8_UNORM, true);
            fabricDetailSlots[weave] = textures->add({materialSampler, fabricDetail[weave]->view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        }
    }

    ~State() {
        vkDeviceWaitIdle(device.logical);
        vkDestroySampler(device.logical, sampler, nullptr);
        vkDestroySampler(device.logical, pointSampler, nullptr);
        vkDestroySampler(device.logical, linearSampler, nullptr);
        vkDestroySampler(device.logical, bloomSampler, nullptr);
        vkDestroySampler(device.logical, environmentSampler, nullptr);
        vkDestroySampler(device.logical, materialSampler, nullptr);
        vkDestroySampler(device.logical, cloudSampler, nullptr);
        vkDestroySemaphore(device.logical, timeline, nullptr);
    }

    bool windowed() const { return device.surface != VK_NULL_HANDLE; }

    void waitFor(uint64_t value) const {
        if (value == 0) {
            return;
        }
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait.semaphoreCount = 1;
        wait.pSemaphores = &timeline;
        wait.pValues = &value;
        check(vkWaitSemaphores(device.logical, &wait, waitForever), "wait for frame slot");
    }

    bool ensureSwapchain(VkExtent2D framebuffer) {
        if (swapchain && !recreate && equalExtent(framebuffer, swapchainRequest)) {
            return swapchain->handle != VK_NULL_HANDLE;
        }
        check(vkDeviceWaitIdle(device.logical), "wait for swapchain recreation");
        const auto previous = swapchain ? swapchain->handle : VK_NULL_HANDLE;
        auto replacement = std::make_unique<Swapchain>(device, framebuffer, previous);
        if (replacement->handle == VK_NULL_HANDLE) {
            return false;
        }
        swapchain = std::move(replacement);
        swapchainRequest = framebuffer;
        recreate = false;
        return true;
    }

    void collectTiming(Frame& frame) {
        if (!frame.timing) {
            return;
        }
        if (frame.timestamps != VK_NULL_HANDLE) {
            std::array<uint64_t, timestampCount> stamps{};
            check(vkGetQueryPoolResults(device.logical, frame.timestamps, 0, timestampCount, sizeof(stamps), stamps.data(),
                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "read GPU frame timestamp queries");
            const uint64_t mask = device.timestampBits == 64 ? waitForever : (uint64_t{1} << device.timestampBits) - 1;
            const auto delta = (stamps.back() - stamps.front()) & mask;
            frame.timing->gpuMs = static_cast<double>(delta) * device.properties.limits.timestampPeriod / 1.0e6;
            for (size_t i = 0; i < frame.timing->passes.size(); ++i) {
                const auto segment = (stamps[i + 1] - stamps[i]) & mask;
                frame.timing->passes[i] = static_cast<double>(segment) * device.properties.limits.timestampPeriod / 1.0e6;
            }
        }
        history.push_back(*frame.timing);
        if (history.size() > 120) {
            history.pop_front();
        }
        frame.timing.reset();
    }

    enum class TextureKind : uint8_t { color, data, overlay, normal };

    uint32_t textureSlot(const std::shared_ptr<assets::Image>& image, TextureKind kind = TextureKind::color) {
        if (!image) {
            return 0;
        }
        auto& cache = uploadedTextures[static_cast<size_t>(kind)];
        const bool overlayTexture = kind == TextureKind::overlay;
        if (const auto found = cache.find(image.get()); found != cache.end()) {
            return found->second.slot;
        }
        const engine::core::FrameSpan taken("texture", std::to_string(image->width) + "x" + std::to_string(image->height));
        auto gpuImage = uploadTexture(device, {image->width, image->height}, image->rgba,
            kind == TextureKind::color ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, !overlayTexture || image->shrinks, uploads.get());
        const uint32_t slot = textures->add({overlayTexture ? image->shrinks ? bloomSampler : linearSampler : materialSampler,
            gpuImage->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        cache.emplace(image.get(), UploadedTexture{image, std::move(gpuImage), slot});
        // Small ones, often palettes with a color per texel, are worth more whole.
        if (device.blockCompression && !overlayTexture && std::min(image->width, image->height) >= 128) {
            textureCompressor.request(image, kind == TextureKind::color ? assets::TextureUse::color
                : kind == TextureKind::normal ? assets::TextureUse::normal : assets::TextureUse::data);
        }
        return slot;
    }

    // Swaps in textures compressed since the last frame.
    void adoptTextures(bool wait) {
        Retired retired{drawnFrames, {}, {}, {}};
        for (auto& [image, use, compressed] : textureCompressor.take(wait, 2)) {
            if (image->once) {  // Compared and packed: only the picture on the card is drawn from now on.
                for (auto& cache : uploadedTextures) {
                    if (const auto at = cache.find(image.get()); at != cache.end()) { std::vector<std::byte>().swap(at->second.source->rgba); break; }
                }
            }
            if (compressed.levels.empty()) { continue; }
            const auto kind = use == assets::TextureUse::color ? TextureKind::color
                : use == assets::TextureUse::normal ? TextureKind::normal : TextureKind::data;
            auto& cache = uploadedTextures[static_cast<size_t>(kind)];
            const auto found = cache.find(image.get());
            if (found == cache.end()) { continue; }  // Released meanwhile.
            auto gpuImage = uploadCompressed(device, compressed, kind == TextureKind::color ? VK_FORMAT_BC7_SRGB_BLOCK
                : kind == TextureKind::normal ? VK_FORMAT_BC5_UNORM_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK, *uploads);
            textures->replace(found->second.slot, {materialSampler, gpuImage->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            retired.images.push_back(std::exchange(found->second.image, std::move(gpuImage)));
        }
        if (!retired.images.empty()) { graveyard.push_back(std::move(retired)); }
    }

    VkImageView colorLutView(const std::shared_ptr<const assets::ColorLut>& source) {
        if (!source) { return lutFallback->view; }
        if (source != lutSource) {
            std::vector<uint16_t> samples;
            samples.reserve(4 * source->samples.size());
            for (const auto& sample : source->samples) {
                samples.push_back(glm::packHalf1x16(sample.x));
                samples.push_back(glm::packHalf1x16(sample.y));
                samples.push_back(glm::packHalf1x16(sample.z));
                samples.push_back(glm::packHalf1x16(1.0F));
            }
            const uint32_t size = source->size;
            // The upload waits on the graphics queue before the previous grading volume can be released.
            lutTexture = uploadTexture(device, VK_IMAGE_TYPE_3D, {size, size, size}, std::as_bytes(std::span(samples)),
                hdrFormat, false, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            lutSource = source;
        }
        return lutTexture->view;
    }

    struct GpuEnvironment {
        std::shared_ptr<const assets::Environment> source;
        std::array<std::unique_ptr<Image>, iblLevels> images;
        std::array<glm::vec4, 9> irradiance;
        std::array<glm::uvec4, 2> slots;
        std::unique_ptr<Image> panorama;
    };

    struct GpuProbes {
        std::shared_ptr<const assets::ProbeVolume> source;
        std::unique_ptr<Image> irradiance;
        std::unique_ptr<Image> visibility;
        glm::vec4 weights{0.0F};
        uint32_t irradianceSlot = 0;
        uint32_t visibilitySlot = 0;
    };

    struct GpuReflection {
        std::shared_ptr<const assets::ReflectionCapture> source;
        std::vector<ReflectionLevels> layers; // Prefiltered once per layer.
        glm::vec4 weights{-1.0F};
        std::array<std::unique_ptr<Image>, iblLevels> images;
        std::array<uint32_t, iblLevels> slots{};
        std::array<glm::vec4, 9> irradiance{};
    };

    // Uploads a reflection capture's roughness levels with its layers summed at the given weights. As with
    // probes, a weight change (a light switch) re-uploads after the GPU is idle.
    const GpuReflection& reflectionCapture(GpuReflection& reflection, const std::shared_ptr<const assets::ReflectionCapture>& source,
        glm::vec4 weights) {
        if (reflection.source != source) {
            reflection.layers.clear();
            const size_t pixels = static_cast<size_t>(source->width) * source->height;
            for (uint32_t layer = 0; layer < source->layers; ++layer) {
                reflection.layers.push_back(prefilterReflection(source->width, source->height,
                    std::span(source->radiance).subspan(layer * pixels, pixels)));
            }
            reflection.weights = glm::vec4(-1.0F);
        } else if (reflection.weights == weights) {
            return reflection;
        }
        const bool replace = reflection.images[0] != nullptr;
        if (replace) { check(vkDeviceWaitIdle(device.logical), "wait before replacing reflections"); }
        reflection.irradiance = {};
        for (size_t level = 0; level < iblLevels; ++level) {
            const auto size = reflection.layers[0].sizes[level];
            std::vector<uint16_t> packed;
            packed.reserve(static_cast<size_t>(size.x) * size.y * 4);
            for (size_t pixel = 0; pixel < static_cast<size_t>(size.x) * size.y; ++pixel) {
                glm::vec3 value(0.0F);
                for (size_t layer = 0; layer < reflection.layers.size(); ++layer) {
                    value += reflection.layers[layer].levels[level][pixel] * weights[static_cast<glm::length_t>(layer)];
                }
                value = glm::clamp(value, glm::vec3(0.0F), glm::vec3(64000.0F));
                packed.insert(packed.end(), {glm::packHalf1x16(value.x), glm::packHalf1x16(value.y),
                    glm::packHalf1x16(value.z), glm::packHalf1x16(1.0F)});
            }
            auto image = uploadTexture(device, {size.x, size.y}, std::as_bytes(std::span(packed)), hdrFormat);
            const VkDescriptorImageInfo info{environmentSampler, image->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            if (replace) {
                textures->replace(reflection.slots[level], info);
            } else {
                reflection.slots[level] = textures->add(info);
            }
            reflection.images[level] = std::move(image);
        }
        for (size_t layer = 0; layer < reflection.layers.size(); ++layer) {
            for (size_t c = 0; c < 9; ++c) {
                reflection.irradiance[c] += reflection.layers[layer].irradiance[c] * weights[static_cast<glm::length_t>(layer)];
            }
        }
        reflection.source = source;
        reflection.weights = weights;
        return reflection;
    }

    // The texels of a probe volume's two textures, with its layers summed at the given weights.
    static LiveProbes::Texels packProbes(const assets::ProbeVolume& volume, glm::vec4 weights) {
        const uint32_t count = volume.count();
        const uint32_t rows = (count + probesPerRow - 1) / probesPerRow;
        constexpr uint32_t coefficients = assets::probeShCoefficients;
        constexpr uint32_t tile = assets::probeVisibilitySize;
        const uint32_t layers = std::min(volume.layers, assets::maximumProbeLayers);
        LiveProbes::Texels result;
        auto& irradiance = result.irradiance;
        auto& visibility = result.visibility;
        irradiance.resize(static_cast<size_t>(probeTexels * probesPerRow) * rows * 4);
        visibility.resize(static_cast<size_t>(tile * probesPerRow) * rows * tile * 4);
        const size_t irradianceWidth = probeTexels * probesPerRow;
        const size_t visibilityWidth = tile * probesPerRow;
        for (uint32_t probe = 0; probe < count; ++probe) {
            const size_t column = probe % probesPerRow;
            const size_t row = probe / probesPerRow;
            for (uint32_t i = 0; i < coefficients; ++i) {
                glm::vec3 value(0.0F);
                for (uint32_t layer = 0; layer < layers; ++layer) {
                    value += volume.irradiance[(static_cast<size_t>(layer) * count + probe) * coefficients + i]
                        * weights[static_cast<glm::length_t>(layer)];
                }
                auto* texel = &irradiance[(row * irradianceWidth + column * probeTexels) * 4 + size_t{i} * 3];
                texel[0] = glm::packHalf1x16(value.x);
                texel[1] = glm::packHalf1x16(value.y);
                texel[2] = glm::packHalf1x16(value.z);
            }
            irradiance[(row * irradianceWidth + (column + 1) * probeTexels) * 4 - 1] = glm::packHalf1x16(volume.valid[probe] ? 1.0F : 0.0F);
            for (uint32_t y = 0; y < tile; ++y) {
                for (uint32_t x = 0; x < tile; ++x) {
                    const auto& value = volume.visibility[(probe * tile + y) * tile + x];
                    auto* texel = &visibility[((row * tile + y) * visibilityWidth + column * tile + x) * 4];
                    texel[0] = glm::packHalf1x16(value.x);
                    texel[1] = glm::packHalf1x16(value.y);
                }
            }
        }
        return result;
    }

    // Uploads a probe volume summed up, so the shader reads one set of coefficients. Weights change only when a
    // light group is switched; that re-uploads after the GPU is idle.
    const GpuProbes& probeVolume(const std::shared_ptr<const assets::ProbeVolume>& source, glm::vec4 weights) {
        if (probes.source == source && probes.weights == weights) { return probes; }
        const auto texels = packProbes(*source, weights);
        const uint32_t rows = (source->count() + probesPerRow - 1) / probesPerRow;
        auto irradianceImage = uploadTexture(device, {probeTexels * probesPerRow, rows},
            std::as_bytes(std::span(texels.irradiance)), hdrFormat);
        auto visibilityImage = uploadTexture(device, {assets::probeVisibilitySize * probesPerRow, rows * assets::probeVisibilitySize},
            std::as_bytes(std::span(texels.visibility)), hdrFormat);
        const VkDescriptorImageInfo irradianceInfo{pointSampler, irradianceImage->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo visibilityInfo{pointSampler, visibilityImage->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        if (probes.irradiance) {
            check(vkDeviceWaitIdle(device.logical), "wait before replacing light probes");
            textures->replace(probes.irradianceSlot, irradianceInfo);
            textures->replace(probes.visibilitySlot, visibilityInfo);
        } else {
            probes.irradianceSlot = textures->add(irradianceInfo);
            probes.visibilitySlot = textures->add(visibilityInfo);
        }
        probes.irradiance = std::move(irradianceImage);
        probes.visibility = std::move(visibilityImage);
        probes.source = source;
        probes.weights = weights;
        return probes;
    }

    // Makes the live probes of the scene, unless they exist.
    void ensureLiveProbes(const SceneLight& light) {
        if (liveProbes && liveProbes->volume() == *light.liveProbes && liveStart == light.probes) { return; }
        LiveProbes::Texels start;
        if (light.probes) { start = packProbes(*light.probes, light.probeWeights); }
        auto created = std::make_unique<LiveProbes>(device, *uploads, textures->layout(), depthFormat, pointSampler, shaders,
            framesInFlight, *light.liveProbes, start);
        const VkDescriptorImageInfo irradiance{pointSampler, created->irradiance(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo visibility{pointSampler, created->visibility(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        if (liveProbes) {
            check(vkDeviceWaitIdle(device.logical), "wait before replacing live probes");
            textures->replace(liveSlots.x, irradiance);
            textures->replace(liveSlots.y, visibility);
        } else {
            liveSlots = {textures->add(irradiance), textures->add(visibility)};
        }
        liveProbes = std::move(created);
        probeScene = 0;
        liveStart = light.probes;
    }

    // A hash of the still objects in and around a probe volume: what they are, where, and how they shine.
    uint64_t surroundings(std::span<const DrawObject> objects, const LiveVolume& volume) const {
        constexpr size_t chunk = 1024;
        const auto half = volume.spacing * glm::vec3(volume.counts - 1U) * 0.5F;
        const auto center = volume.minimum + half;
        std::vector<uint64_t> keys((objects.size() + chunk - 1) / chunk);
        core::JobSystem::shared().parallelFor(keys.size(), [&](size_t index) {
            for (size_t i = index * chunk; i < std::min(objects.size(), (index + 1) * chunk); ++i) {
                const auto& object = objects[i];
                if (!object.visible || !object.solid || (object.palette && !object.palette->empty())) { continue; }
                const auto& mesh = draws.meshes[draws.items[i].mesh];
                if (mesh.half.x >= 0.0F) {
                    const auto place = glm::vec3(object.model * glm::vec4(mesh.center, 1.0F));
                    const auto extent = glm::abs(glm::vec3(object.model[0])) * mesh.half.x
                        + glm::abs(glm::vec3(object.model[1])) * mesh.half.y + glm::abs(glm::vec3(object.model[2])) * mesh.half.z;
                    if (glm::any(glm::greaterThan(glm::abs(place - center), extent + half + 2.0F))) { continue; }
                }
                // Rough steps of brightness: a flickering lamp is no reason to draw everything again.
                const float glow = object.emission > 0.0F ? std::round(std::log2(object.emission) * 2.0F) : -1000.0F;
                const auto look = std::bit_cast<std::array<uint32_t, 4>>(glm::vec4(object.tint, glow));
                uint64_t serial = mesh.serial;
                for (const auto word : look) { serial = serial * 0x100000001B3ULL ^ word; }
                keys[index] += placementKey(serial, object.model);
            }
        });
        return std::accumulate(keys.begin(), keys.end(), uint64_t{1});
    }

    // The first coefficient of a baked volume's light at a place, as shaders/probes/captures.comp reads the live one.
    static glm::vec3 averageLight(const assets::ProbeVolume& volume, glm::vec4 weights, glm::vec3 position) {
        const auto counts = glm::ivec3(volume.counts);
        const auto inside = glm::clamp((position - volume.minimum) / volume.spacing, glm::vec3(0.0F), glm::vec3(counts - 1));
        const auto base = glm::max(glm::min(glm::ivec3(inside), counts - 2), glm::ivec3(0));
        const auto share = inside - glm::vec3(base);
        glm::vec4 sum(0.0F);
        for (int i = 0; i < 8; ++i) {
            const glm::ivec3 offset(i & 1, (i >> 1) & 1, (i >> 2) & 1);
            const auto cell = glm::min(base + offset, counts - 1);
            const auto probe = static_cast<size_t>(cell.x + counts.x * (cell.y + counts.y * cell.z));
            if (volume.valid[probe] == 0) { continue; }
            const auto near = glm::mix(1.0F - share, share, glm::vec3(offset));
            glm::vec3 value(0.0F);
            for (uint32_t layer = 0; layer < std::min(volume.layers, assets::maximumProbeLayers); ++layer) {
                value += volume.irradiance[(size_t{layer} * volume.count() + probe) * assets::probeShCoefficients]
                    * weights[static_cast<glm::length_t>(layer)];
            }
            sum += glm::vec4(value, 1.0F) * (near.x * near.y * near.z);
        }
        return sum.w > 0.0F ? glm::vec3(sum) / sum.w : glm::vec3(0.0F);
    }

    static bool reaches(const LocalLight& light, const LiveVolume& volume) {
        const auto end = volume.minimum + volume.spacing * glm::vec3(volume.counts - 1U);
        const glm::vec3 position = light.positionRange;
        return glm::distance(position, glm::clamp(position, volume.minimum, end)) < light.positionRange.w + 2.0F;
    }

    // Hands the live probes the frame's lights, wherever the camera looks.
    void lightProbes(const SceneLight& light, const ShadowFrame& shadowFrame, uint32_t skySlot, float skyLight, bool settle) {
        std::vector<LocalLight> near;
        for (uint32_t i = 0; i < light.local.size(); ++i) {
            if (!reaches(light.local[i], *light.liveProbes)) { continue; }
            auto& added = near.emplace_back(light.local[i]);
            const auto slot = std::ranges::find(shadowFrame.spotLights, i + 1);
            added.cone.z = slot == shadowFrame.spotLights.end() ? 0.0F
                : static_cast<float>(slot - shadowFrame.spotLights.begin() + 1);
            added.shadow.w = shadowStrengths[i];
        }
        uint64_t captures = light.reflections.size();
        for (const auto& local : light.reflections) {
            const auto words = std::bit_cast<std::array<uint32_t, 7>>(std::pair{local.position, local.weights});
            captures = captures * 31 + reinterpret_cast<uintptr_t>(local.capture.get());
            for (const auto word : words) { captures = (captures ^ word) * 0x100000001B3ULL; }
        }
        liveProbes->light(frameIndex, {near, shadowFrame.probeMatrix, shadowFrame.probeTexel, glm::normalize(light.toLight),
            light.radiance, skySlot, skyLight, captures, settle});
    }

    const GpuEnvironment& environment(const std::shared_ptr<const assets::Environment>& source, bool excludeSun) {
        auto& environments = environmentCache[excludeSun && source ? 1 : 0];
        if (const auto found = environments.find(source.get()); found != environments.end()) {
            return found->second;
        }
        GpuEnvironment gpu{source, {}, {}, {}, {}};
        auto prepared = prepareEnvironment(source.get(), excludeSun);
        gpu.irradiance = prepared.irradiance;
        gpu.slots[1].y = brdfSlot;
        for (glm::length_t level = 0; level < static_cast<glm::length_t>(iblLevels); ++level) {
            const auto i = static_cast<size_t>(level);
            gpu.images[i] = uploadTexture(device, {prepared.width, prepared.height},
                std::as_bytes(std::span(prepared.levels[i])), hdrFormat);
            const auto slot = textures->add({environmentSampler, gpu.images[i]->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            gpu.slots[i / 4][level % 4] = slot;
        }
        if (source) {
            const auto pixels = packEnvironment(*source);
            gpu.panorama = uploadTexture(device, {source->width, source->height},
                std::as_bytes(std::span(pixels)), hdrFormat, true);
            gpu.slots[1].z = textures->add({environmentSampler, gpu.panorama->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        } else {
            gpu.slots[1].z = gpu.slots[0].x;
        }
        return environments.emplace(source.get(), std::move(gpu)).first->second;
    }

    // Uploads the levels of detail that finished since the last frame, and gives them to every use of the
    // mesh. Captures wait for all of them, so that they do not depend on timing.
    void adoptLevels(bool wait) {
        for (const auto& [mesh, levels] : levelBuilder.take(wait, 2)) {
            const auto found = meshLevels.find(mesh.get());
            if (found == meshLevels.end()) { continue; }  // Released meanwhile.
            auto& uploaded = found->second;
            for (const auto& level : levels) {
                if (uploaded.count == maximumLevels) { break; }
                auto& target = uploaded.levels[uploaded.count];
                target = pool->addLevel(level.indices, uploaded.places[uploaded.count++]);
                target.error = level.error;
            }
            for (const auto& [key, gpu] : meshes) {
                if (key.mesh == mesh.get()) { applyLevels(draws.meshes[gpu.draw], uploaded); }
            }
        }
    }

    void applyLevels(DrawMesh& mesh, const MeshLevels& levels) {
        if (levels.count == 0) { return; }
        mesh.levels = levels.levels;
        mesh.levelCount = levels.count;
        mesh.serial = ++meshSerial;  // Cached shadow maps were drawn without them.
    }

    // What the card needs of a mesh, worked out from the mesh alone, so any thread can do it.
    struct Prepared {
        MeshBounds bounds{glm::vec3(std::numeric_limits<float>::max()), glm::vec3(std::numeric_limits<float>::lowest())};
        glm::vec3 extent{0.0F};
        std::vector<glm::vec3> positions;
        std::vector<VertexAttributes> attributes;
        std::vector<uint32_t> weights;
        std::vector<Box> joints;
        std::vector<float> metresPerUv;  // Per material, zero where nothing asks for it.
        bool thin = false;               // Has parts that need a least width on the screen.
    };

    // Finds rods, wires and rails by their shape: for each connected part, how much it holds under its surface gives the radius a rod
    // would have, and a rod of that radius has to be about as long as the part. Returns the code of common/thin.glsl per vertex.
    static std::vector<uint8_t> measureThin(const assets::Mesh& mesh) {
        const size_t count = mesh.vertices.size();
        std::vector<uint32_t> parent(count);
        std::iota(parent.begin(), parent.end(), 0U);
        const auto root = [&](uint32_t at) {
            while (parent[at] != at) { at = parent[at] = parent[parent[at]]; }
            return at;
        };
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const uint32_t a = root(mesh.indices[i]);
            parent[root(mesh.indices[i + 1])] = a;
            parent[root(mesh.indices[i + 2])] = a;
        }
        struct Part { glm::vec3 low{1e9F}, high{-1e9F}, sum{0.0F}; float area = 0.0F, volume = 0.0F; uint32_t vertices = 0; };
        std::unordered_map<uint32_t, Part> parts;
        for (uint32_t i = 0; i < count; ++i) {
            auto& part = parts[root(i)];
            const auto& at = mesh.vertices[i].position;
            part.low = glm::min(part.low, at);
            part.high = glm::max(part.high, at);
            part.sum += at;
            ++part.vertices;
        }
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            auto& part = parts[root(mesh.indices[i])];
            const glm::vec3 middle = part.sum / static_cast<float>(part.vertices);
            const glm::vec3 a = mesh.vertices[mesh.indices[i]].position - middle, b = mesh.vertices[mesh.indices[i + 1]].position - middle,
                c = mesh.vertices[mesh.indices[i + 2]].position - middle;
            const glm::vec3 face = glm::cross(b - a, c - a) * 0.5F;
            part.area += glm::length(face);
            part.volume += glm::dot(face, a + b + c) / 3.0F;
        }
        std::vector<uint8_t> codes;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& part = parts[root(i)];
            const float radius = std::abs(part.volume) / std::max(part.area, 1e-9F), size = glm::length(part.high - part.low);
            if (radius < 0.0004F || radius > 0.03F || size < 10.0F * radius || part.area > 12.0F * radius * size) { continue; }
            const auto& own = mesh.materials[mesh.vertices[i].material];
            if (own.surface != assets::Material::Surface::standard || own.alphaCutoff != 0.0F) { continue; }
            if (codes.empty()) { codes.resize(count); }
            codes[i] = static_cast<uint8_t>(std::clamp(std::lround(std::log2(radius / 0.0004F) * 40.0F), 1L, 255L));
        }
        return codes;
    }
    struct Preparing {
        std::shared_ptr<const assets::Mesh> mesh;
        std::shared_ptr<const assets::Material> material;
        uint32_t firstMaterial = 0;
        std::future<Prepared> result;
    };

    static Prepared prepare(const assets::Mesh& mesh, const assets::Material* replacement, uint32_t firstMaterial, bool hurry) {
        Prepared out;
        // Skin micro detail and fabric yarn relief tile in UV space; measure each such material's metres per UV
        // unit (the median over its triangles) so one tile spans the same physical size on every character.
        std::vector<std::vector<float>> uvScales(mesh.materials.size());
        std::vector<uint8_t> wanted;
        for (const auto& own : mesh.materials) {
            const auto& material = replacement ? *replacement : own;
            wanted.push_back(material.surface == assets::Material::Surface::skin || material.weave != assets::Material::Weave::none);
        }
        for (size_t index = 0; std::ranges::find(wanted, 1) != wanted.end() && index + 2 < mesh.indices.size(); index += 3) {
            const auto& a = mesh.vertices.at(mesh.indices[index]);
            if (a.material >= uvScales.size() || !wanted[a.material]) { continue; }
            const auto& b = mesh.vertices.at(mesh.indices[index + 1]);
            const auto& c = mesh.vertices.at(mesh.indices[index + 2]);
            const float area = glm::length(glm::cross(b.position - a.position, c.position - a.position));
            const glm::vec2 e1 = b.uv - a.uv;
            const glm::vec2 e2 = c.uv - a.uv;
            const float uvArea = std::abs(e1.x * e2.y - e1.y * e2.x);
            if (area > 1e-12F && uvArea > 1e-12F) { uvScales[a.material].push_back(std::sqrt(area / uvArea)); }
        }
        for (auto& scales : uvScales) {
            if (scales.empty()) { out.metresPerUv.push_back(0.0F); continue; }
            std::nth_element(scales.begin(), scales.begin() + static_cast<std::ptrdiff_t>(scales.size() / 2), scales.end());
            out.metresPerUv.push_back(scales[scales.size() / 2]);
        }
        const size_t count = mesh.vertices.size();
        const bool skinned = mesh.skeleton != nullptr;
        out.positions.resize(count);
        out.attributes.resize(count);
        for (const auto& vertex : mesh.vertices) {
            out.bounds.minimum = glm::min(out.bounds.minimum, vertex.position);
            out.bounds.maximum = glm::max(out.bounds.maximum, vertex.position);
            if (vertex.material >= mesh.materials.size()) { throw std::runtime_error("A vertex names a missing material"); }
        }
        out.extent = out.bounds.maximum - out.bounds.minimum;
        constexpr size_t share = 4096, lanes = 7;
        const size_t parts = (count + share - 1) / share;
        const bool centred = skinned && mesh.centres.size() == count;
        if (skinned) { out.weights.resize(count * (centred ? lanes + 3 : lanes)); }
        std::vector<std::vector<Box>> joints(skinned ? parts : 0);
        const auto thin = skinned ? std::vector<uint8_t>{} : measureThin(mesh);
        out.thin = !thin.empty();
        const auto work = [&](size_t part) {
            for (size_t index = part * share; index < std::min(count, (part + 1) * share); ++index) {
                const auto& vertex = mesh.vertices[index];
                out.positions[index] = vertex.position;
                out.attributes[index] = packAttributes(vertex.normal, vertex.uv, vertex.color, vertex.tangent,
                    (firstMaterial + vertex.material) | (mesh.materials[vertex.material].surface == assets::Material::Surface::foliage
                        ? 1U << 30U : 0U) | (thin.empty() ? 0U : uint32_t{thin[index]} << 22U));  // The vertex stage sways these, see common/wind.glsl.
                if (!skinned) { continue; }
                uint32_t* packed = out.weights.data() + index * lanes;
                packed[0] = uint32_t(vertex.joints.x) | (uint32_t(vertex.joints.y) << 16U);
                packed[1] = uint32_t(vertex.joints.z) | (uint32_t(vertex.joints.w) << 16U);
                packed[6] = vertex.morph;
                for (int lane = 0; lane < 4; ++lane) {
                    packed[2 + lane] = std::bit_cast<uint32_t>(vertex.weights[lane]);
                    if (vertex.weights[lane] <= 0.0F) { continue; }
                    const size_t joint = vertex.joints[lane];
                    if (joint >= joints[part].size()) { joints[part].resize(joint + 1); }
                    joints[part][joint].add(vertex.position);
                }
                if (centred) {
                    for (int lane = 0; lane < 3; ++lane) { out.weights[count * lanes + index * 3 + static_cast<size_t>(lane)] = std::bit_cast<uint32_t>(mesh.centres[index][lane]); }
                }
            }
        };
        if (hurry) {
            core::JobSystem::shared().parallelFor(parts, work);
        } else {
            for (size_t part = 0; part < parts; ++part) { work(part); }
        }
        for (const auto& some : joints) {
            if (some.size() > out.joints.size()) { out.joints.resize(some.size()); }
            for (size_t joint = 0; joint < some.size(); ++joint) {
                out.joints[joint].minimum = glm::min(out.joints[joint].minimum, some[joint].minimum);
                out.joints[joint].maximum = glm::max(out.joints[joint].maximum, some[joint].maximum);
            }
        }
        if (skinned) {
            // Animated limbs leave the bind pose's box. Instances get one around their pose; this one is for the rest.
            const glm::vec3 grow(0.5F * std::max({out.extent.x, out.extent.y, out.extent.z}));
            out.bounds.minimum -= grow;
            out.bounds.maximum += grow;
        }
        return out;
    }

    // Whether something that has not been drawn yet may be now. What it needs goes to the card a little every frame, its pictures
    // first, so that a newcomer never holds up a frame; until everything is there it stays out of sight.
    bool admit(const DrawObject& object) {
        if (!object.mesh || meshes.contains({object.mesh.get(), object.material.get()})) { return true; }
        constexpr size_t frameShare = 16ULL * 1024 * 1024;
        const auto send = [&](const std::shared_ptr<assets::Image>& image, TextureKind kind) {
            if (!image || uploadedTextures[static_cast<size_t>(kind)].contains(image.get())) { return true; }
            if (admitted >= frameShare) { return false; }
            admitted += image->rgba.size();
            textureSlot(image, kind);
            return true;
        };
        const auto sendAll = [&](const assets::Material& material) {
            return send(material.albedo, TextureKind::color) && send(material.normal, TextureKind::normal)
                && send(material.roughnessMap, TextureKind::data) && send(material.metallicMap, TextureKind::data)
                && send(material.occlusion, TextureKind::data) && send(material.emissiveMap, TextureKind::color)
                && send(material.surfaceLayers[0], TextureKind::color) && send(material.surfaceLayers[1], TextureKind::data)
                && send(material.surfaceLayers[2], TextureKind::data);
        };
        if (object.material) {
            if (!sendAll(*object.material)) { return false; }
        } else {
            for (const auto& material : object.mesh->materials) { if (!sendAll(material)) { return false; } }
        }
        if (object.mesh->vertices.size() > 4000) {
            const GeometryKey key{object.mesh.get(), object.material.get()};
            const auto begun = preparing.find(key);
            if (begun == preparing.end()) {
                const uint32_t first = reserveMaterials(object.mesh->materials.size());
                preparing.emplace(key, Preparing{object.mesh, object.material, first,
                    std::async(std::launch::async, [mesh = object.mesh, material = object.material, first] {
                        core::lowerThreadPriority();
                        return prepare(*mesh, material.get(), first, false);
                    })});
                return false;
            }
            if (begun->second.result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) { return false; }
        }
        if (admitted >= frameShare) { return false; }
        admitted += object.mesh->vertices.size() * sizeof(assets::Vertex);
        return true;
    }

    const GpuGeometry& geometry(const DrawObject& object) {
        if (!object.mesh && !object.material) { return meshes.at({nullptr, nullptr}); }
        const auto& source = object.mesh ? object.mesh : materialCube;
        const GeometryKey key{source.get(), object.material.get()};
        if (const auto found = meshes.find(key); found != meshes.end()) {
            return found->second;
        }
        const auto& mesh = *source;
        const engine::core::FrameSpan whole("geometry", std::to_string(mesh.vertices.size()) + " vertices");
        const auto begun = preparing.find(key);
        const uint32_t firstMaterial = begun != preparing.end() ? begun->second.firstMaterial : reserveMaterials(mesh.materials.size());
        bool masked = false;
        Prepared ready = [&] {
            if (begun == preparing.end()) { return prepare(mesh, object.material.get(), firstMaterial, true); }
            Prepared done = begun->second.result.get();
            preparing.erase(begun);
            return done;
        }();
        size_t materialIndex = 0;
        uint32_t materialEntry = firstMaterial;
        for (const auto& original : mesh.materials) {
            const auto& material = object.material ? *object.material : original;
            float skinTiles = 0.0F;
            const float metresPerUv = ready.metresPerUv.at(materialIndex++);
            const bool skin = material.surface == assets::Material::Surface::skin;
            if (skin) { skinTiles = metresPerUv / skinDetailTileMetres; }
            // Fabric: detail.x carries the weave tile's slot instead of a parallax map, and the flags' upper
            // bits its strength (bits 8-15, in 64ths) and tiles per UV unit (bits 16-31, a half float).
            const bool fabric = !skin && metresPerUv > 0.0F && material.weave != assets::Material::Weave::none
                && material.surface == assets::Material::Surface::standard;
            const uint32_t fabricBits = fabric
                ? 32U | (static_cast<uint32_t>(std::lround(std::clamp(material.weaveDetail, 0.0F, 3.98F) * 64.0F)) << 8U)
                    | (glm::packHalf2x16({metresPerUv / material.weaveTile, 0.0F}) << 16U)
                : 0U;
            const auto roughness = textureSlot(material.roughnessMap, TextureKind::data);
            const auto metal = textureSlot(material.metallicMap, TextureKind::data);
            const auto ao = textureSlot(material.occlusion, TextureKind::data);
            const bool packedRoughness = material.gltfMetalRough || (material.polyHavenArm
                && (roughness == metal || roughness == ao));
            const bool packedMetal = material.gltfMetalRough || (material.polyHavenArm
                && (metal == roughness || metal == ao));
            const bool retro = !fabric && material.retroreflection > 0.0F && material.surface == assets::Material::Surface::standard;
            const uint32_t flags = (material.directXNormals ? 1U : 0U) | (retro ? 1024U : 0U)
                | (packedRoughness ? 2U : 0U) | (packedMetal ? 4U : 0U)
                | (material.surface == assets::Material::Surface::skin ? 8U : 0U)
                | (material.surface == assets::Material::Surface::hair ? 16U : 0U)
                | (material.surface == assets::Material::Surface::glass ? 64U : 0U)
                | (material.surface == assets::Material::Surface::foliage ? 256U : 0U) | fabricBits
                | (material.surface == assets::Material::Surface::eye && material.armHeightScale <= 0.0F ? 512U : 0U)
                | (!fabric && material.armHeightScale > 0.0F
                    ? 128U | (glm::packHalf2x16({material.armHeightScale, 0.0F}) << 16U) : 0U);
            // detail.z: emissive map; detail.w: clearcoat and dielectric F0 as half floats.
            const bool hair = material.surface == assets::Material::Surface::hair;
            const float cutoff = hair ? -1.0F : material.alphaCutoff;
            masked = masked || cutoff != 0.0F;
            materialTable[materialEntry++] = {material.baseColor,
                {material.normalScale, material.occlusionStrength, cutoff, material.baseColor.a},
                {material.roughness, material.metallic}, textureSlot(material.albedo),
                textureSlot(material.surfaceLayers[0]) | (textureSlot(material.surfaceLayers[1], TextureKind::data) << 10U)
                    | (textureSlot(material.surfaceLayers[2], TextureKind::data) << 20U),
                {textureSlot(material.normal, TextureKind::normal), roughness, metal, ao},
                {fabric ? fabricDetailSlots.at(static_cast<size_t>(material.weave)) : textureSlot(material.displacement, TextureKind::data),
                    flags, textureSlot(material.emissiveMap),
                    glm::packHalf2x16({material.clearcoat, material.dielectricF0})},
                // Skin has no sheen lobe: its sheen slots carry the micro-detail tiling and strength instead.
                {glm::packHalf2x16({material.emissive.x, material.emissive.y}),
                    glm::packHalf2x16({material.emissive.z, retro ? material.retroreflection : material.sheenRoughness}),  // Retroreflective film has no sheen.
                    skinTiles > 0.0F ? glm::packHalf2x16({skinTiles, material.skinDetail})
                        : material.surface == assets::Material::Surface::eye ? glm::packHalf2x16({material.eyeIris, 0.0F})
                                     : glm::packHalf2x16({material.sheenColor.x, material.sheenColor.y}),
                    glm::packHalf2x16({skinTiles > 0.0F ? material.skinSweat : material.sheenColor.z, material.clearcoatRoughness})}};
        }
        std::unique_ptr<Buffer> skinWeights;
        if (!ready.weights.empty()) {
            skinWeights = queueBuffer(device, *uploads, std::as_bytes(std::span(ready.weights)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        GeometryPool::Place place;
        const engine::core::FrameSpan pooled("pool");
        auto uploaded = pool->add(ready.positions, ready.attributes, mesh.indices, place);
        uploaded.source.masked = masked || ready.thin;  // Their depth pass, too, has to know what a vertex is made of.
        uploaded.serial = ++meshSerial;
        if (!mesh.vertices.empty()) {
            uploaded.center = (ready.bounds.minimum + ready.bounds.maximum) * 0.5F;
            uploaded.half = (ready.bounds.maximum - ready.bounds.minimum) * 0.5F;
            uploaded.shape = ready.extent * 0.5F;
        }
        if (const auto found = meshLevels.find(source.get()); found != meshLevels.end()) {
            applyLevels(uploaded, found->second);
        } else if (mesh.indices.size() / 3 >= smallestDetailedMesh) {
            meshLevels.emplace(source.get(), MeshLevels{});
            levelBuilder.request(source);
        }
        uint32_t draw = poolMeshes;
        if (freeDraws.empty()) {
            ++poolMeshes;
            draws.meshes.push_back(uploaded);
        } else {
            draw = freeDraws.back();
            freeDraws.pop_back();
            draws.meshes[draw] = uploaded;
        }
        return meshes.emplace(key, GpuGeometry{source, object.material, draw, std::move(skinWeights),
            std::move(ready.joints), static_cast<uint32_t>(mesh.vertices.size()), place, firstMaterial}).first->second;
    }

    // Consecutive entries of the material table, a released mesh's if it had as many.
    uint32_t reserveMaterials(size_t count) {
        ++materialVersion;
        if (auto& released = freeMaterials[count]; !released.empty()) {
            const uint32_t first = released.back();
            released.pop_back();
            return first;
        }
        const auto first = static_cast<uint32_t>(materialTable.size());
        materialTable.resize(materialTable.size() + count);
        return first;
    }

    // Forgets meshes nobody draws any more. The frames in flight may still, so their memory follows later.
    // Gives back the slots of textures that only this cache still holds.
    void retireUnused(auto& cache, auto& retired) {
        std::erase_if(cache, [&](auto& entry) {
            auto& texture = entry.second;
            if (texture.source.use_count() > 1) { return false; }
            textures->remove(texture.slot);
            retired.images.push_back(std::move(texture.image));
            return true;
        });
    }

    // An interface drops pictures as it goes: gradients of another size, glyphs of fonts it has outgrown.
    void releaseOverlayTextures() {
        auto& cache = uploadedTextures[static_cast<size_t>(TextureKind::overlay)];
        if (std::ranges::none_of(cache, [](const auto& entry) { return entry.second.source.use_count() == 1; })) { return; }
        uploads->flush();
        Retired retired{drawnFrames, {}, {}, {}};
        retireUnused(cache, retired);
        graveyard.push_back(std::move(retired));
    }

    void release(std::vector<std::shared_ptr<const assets::Mesh>> released) {
        if (released.empty()) { return; }
        uploads->flush();
        Retired retired{drawnFrames, {}, {}, {}};
        std::unordered_set<const assets::Mesh*> gone;
        for (const auto& mesh : released) { gone.insert(mesh.get()); }
        for (auto& slot : objectSlots) {
            if (gone.contains(slot.mesh)) { slot = {}; }
        }
        for (auto at = meshes.begin(); at != meshes.end();) {
            auto& gpu = at->second;
            if (!gone.contains(gpu.mesh.get())) {
                ++at;
                continue;
            }
            retired.places.push_back(gpu.place);
            if (gpu.skin) { retired.buffers.push_back(std::move(gpu.skin)); }
            draws.meshes[gpu.draw] = {};
            freeDraws.push_back(gpu.draw);
            freeMaterials[gpu.mesh->materials.size()].push_back(gpu.firstMaterial);
            at = meshes.erase(at);
        }
        std::erase_if(preparing, [&](const auto& entry) {
            if (!gone.contains(entry.first.mesh)) { return false; }
            freeMaterials[entry.second.mesh->materials.size()].push_back(entry.second.firstMaterial);
            return true;
        });
        for (const auto* mesh : gone) {
            if (const auto found = meshLevels.find(mesh); found != meshLevels.end()) {
                const auto& places = found->second.places;
                retired.places.insert(retired.places.end(), places.begin(), places.begin() + found->second.count);
                meshLevels.erase(found);
            }
        }
        released.clear();
        for (auto& cache : uploadedTextures) { retireUnused(cache, retired); }
        graveyard.push_back(std::move(retired));
    }

    void bury() {
        ++drawnFrames;
        while (!graveyard.empty() && graveyard.front().frame + framesInFlight < drawnFrames) {
            for (const auto& place : graveyard.front().places) { pool->free(place); }
            graveyard.pop_front();
        }
    }

    void reload(std::filesystem::path replacement) {
        std::array<std::unique_ptr<MeshPipeline>, viewCount> staged;
        const VkFormat format = pipelineFormat == VK_FORMAT_UNDEFINED ? offscreenFormat : pipelineFormat;
        const auto errors = device.validationErrors.load();
        auto stagedPost = std::make_unique<PostPipeline>(device, format, textures->layout(), bloomDescriptors.handle, replacement);
        stagedPost->prepare(post && post->clouds != VK_NULL_HANDLE, PostPipeline::Water::none, true);
        if (post && post->resolveHdrBasin != VK_NULL_HANDLE) { stagedPost->prepare(false, PostPipeline::Water::basin, true); }
        if (post && post->resolveHdrRegional != VK_NULL_HANDLE) {
            stagedPost->prepare(false, PostPipeline::Water::regional, true);
        }
        auto stagedShadow = std::make_unique<ShadowPipeline>(device, depthFormat, textures->layout(), replacement);
        for (uint32_t index = 0; index < staged.size(); ++index) {
            if (index != static_cast<uint32_t>(View::wireframe) || device.wireframe) {
                staged[index] = std::make_unique<MeshPipeline>(device, hdrFormat, depthFormat, textures->layout(),
                    replacement, index);
            }
        }
        if (device.validationErrors.load() != errors) {
            throw std::runtime_error("Replacement shaders failed Vulkan validation");
        }
        check(vkDeviceWaitIdle(device.logical), "wait for shader reload");
        shaders = std::move(replacement);
        pipelines = std::move(staged);
        glossyPipeline.reset();
        grassPass.reset();
        screenReflections.reset();  // Made anew when next needed, as is the ambient pass.
        volumetrics.reset();
        for (const auto& each : frames) { each->boundAir = nullptr; }
        post = std::move(stagedPost);
        shadow = std::move(stagedShadow);
        pipelineFormat = format;
        for (const auto& frame : frames) {
            frame->skyInputs.reset();
            for (auto& map : frame->recordedShadows) { map.ready = false; }
            for (auto& map : frame->recordedStatic) { map.ready = false; }
        }
        previousCloud = nullptr;
    }

    RenderedFrame draw(VkExtent2D extent, const CameraView& camera, const SceneLight& light,
        std::span<const DrawObject> objects, View viewMode, bool copy, const ColorSettings& colorSettings) {
        const auto started = std::chrono::steady_clock::now();
        if (extent.width == 0 || extent.height == 0) {
            return {};
        }
        if (copy && windowed()) {
            throw std::runtime_error("Frame readback requires an offscreen renderer");
        }
        if (viewMode == View::wireframe && !device.wireframe) {
            throw std::runtime_error("Wireframe view requires fillModeNonSolid");
        }
        const auto maxDimension = device.properties.limits.maxImageDimension2D;
        if (extent.width > maxDimension || extent.height > maxDimension) {
            throw std::runtime_error("Requested frame exceeds the GPU image dimension limit");
        }
        const auto* lut = viewMode == View::color && colorSettings.lutStrength > 0.0F
            ? colorSettings.colorLut.get() : nullptr;
        const auto lutView = lut ? colorLutView(colorSettings.colorLut) : lutFallback->view;
        if (windowed() && !ensureSwapchain(extent)) {
            return {};
        }

        const bool settled = copy && light.liveProbes && viewMode == View::color && !colorSettings.temporal;
        if (settled) {
            // A capture shows probes that have seen everything. Their light settles within its own frame.
            settling = true;
            const struct Done {
                bool& flag;
                ~Done() { flag = false; }
            } done{settling};
            do { draw(extent, camera, light, objects, View::albedo, false, colorSettings); } while (!liveProbes->drawnAll());
        }
        const VkFormat colorFormat = windowed() ? swapchain->format.format : offscreenFormat;
        if (!post || pipelineFormat != colorFormat) {
            post = std::make_unique<PostPipeline>(device, colorFormat, textures->layout(), bloomDescriptors.handle, shaders);
            pipelineFormat = colorFormat;
        }
        reflectsScreen = viewMode == View::color && light.screenReflections > 0.0F && device.fragmentStores;
        auto& pipeline = reflectsScreen ? glossyPipeline : pipelines.at(static_cast<size_t>(viewMode));
        if (!pipeline) {
            pipeline = std::make_unique<MeshPipeline>(device, hdrFormat, depthFormat, textures->layout(),
                shaders, static_cast<uint32_t>(viewMode), reflectsScreen);
        }
        Frame& frame = *frames[frameIndex];
        // Time spent blocked on the GPU or the swapchain is not frame cost; frame pacing needs it separated.
        const auto blockStarted = std::chrono::steady_clock::now();
        blockedMs = 0.0;
        waitFor(frame.submitted);
        blockedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - blockStarted).count();
        engine::core::frameMark("waitGpu");
        collectTiming(frame);
        // Skinned instances get this slot's freshly skinned vertex copy; the compute pass runs first.
        std::vector<ComputeDispatch> computeWork;
        frame.staging.clear();
        bury();
        engine::core::frameMark("bury");
        fillInstances(frame, objects, (copy && !colorSettings.live) || settling);
        engine::core::frameMark("instances");
        const bool still = copy && !colorSettings.live;
        adoptLevels(still || settling);
        engine::core::frameMark("levels");
        adoptTextures(still || settling);
        engine::core::frameMark("textures");
        probesThisFrame = light.liveProbes.has_value();
        draws.faces.clear();
        draws.surrounds.clear();
        if (probesThisFrame) {
            ensureLiveProbes(light);
            // Looking through all objects takes a while; a few frames late is soon enough.
            if (settling || still || probeScene == 0 || drawnFrames % 4 == 0) { probeScene = surroundings(objects, *light.liveProbes); }
            liveProbes->plan(probeScene, camera.position, draws.faces, probePoints);
            // Less than half a texel of a face.
            for (const auto& point : probePoints) { draws.surrounds.push_back({point, 0.5F / static_cast<float>(LiveProbes::faceSize), LiveProbes::reach}); }
        }
        engine::core::frameMark("probes");
        if (!skinnedObjects.empty()) {
            if (!skinner) { skinner = std::make_unique<Skinner>(device, shaders, framesInFlight); }
            skinner->beginFrame(frameIndex);
            for (const auto index : skinnedObjects) {
                const auto& object = objects[index];
                const auto& gpu = *objectSlots[index].gpu;
                auto mesh = draws.meshes[gpu.draw];
                const auto vertices = skinner->skin(object.instance, gpu.name(), mesh.source.positions, mesh.source.attributes,
                    static_cast<uint32_t>(mesh.vertexOffset), gpu.skin->handle, gpu.vertexCount, *object.palette,
                    object.clothOffsets, object.clothFirst, object.morphOffsets);
                mesh.source.positions = mesh.source.attributes = vertices;
                mesh.source.attributeOffset = gpu.vertexCount * sizeof(glm::vec3);
                mesh.vertexOffset = 0;
                mesh.source.previous = skinner->previous(object.instance, gpu.name());
                const auto bounds = poseBounds(gpu.joints, *object.palette, object.morphOffsets, object.clothOffsets);
                if (bounds.minimum.x <= bounds.maximum.x) {
                    mesh.center = (bounds.minimum + bounds.maximum) * 0.5F;
                    mesh.half = (bounds.maximum - bounds.minimum) * 0.5F;
                }
                if (mesh.source.previous && draws.items[index].motion == 0) { noteMotion(index); }
                draws.items[index].mesh = static_cast<uint32_t>(draws.meshes.size());
                draws.items[index].animated = true;
                draws.meshes.push_back(mesh);
            }
            const auto work = skinner->dispatches();
            computeWork.assign(work.begin(), work.end());
        }
        GpuSimulationFrame simulationFrame{};
        if (simulation) {
            simulationFrame = simulation->prepare(frameIndex, colorSettings.time);
            computeWork.insert(computeWork.end(), simulationFrame.dispatches.begin(), simulationFrame.dispatches.end());
        }
        // Where everything is now, for the next frame.
        for (const auto& list : displaced) {
            for (const auto i : list) {
                lastPlaces[i].model = objects[i].model;
                lastPlaces[i].instance = objects[i].instance;
            }
        }
        addExtras(frame, simulationFrame.meshes);
        engine::core::frameMark("skinning");
        textures->bindColorLut(frameIndex, {linearSampler, lutView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        uint32_t imageIndex = 0;
        if (windowed()) {
            const auto acquireStarted = std::chrono::steady_clock::now();
            const auto acquire = vkAcquireNextImageKHR(device.logical, swapchain->handle, waitForever,
                frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
            blockedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - acquireStarted).count();
            engine::core::frameMark("acquire");
            if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
                recreate = true;
                return {};
            }
            if (acquire == VK_SUBOPTIMAL_KHR) {
                recreate = true;
            } else {
                check(acquire, "acquire swapchain image");
            }
            extent = swapchain->extent;
        }
        if (!frame.matches(extent) && frame.cloudReady) {
            check(vkDeviceWaitIdle(device.logical), "wait before resizing cloud history");
            previousCloud = nullptr;
        }
                float renderScale = std::clamp(colorSettings.renderScale, 0.5F, 1.0F);
        if (colorSettings.gpuBudgetMs > 0.0F && !still) {
            renderScale = dynamicResolution.share();
            if (const auto newest = lastMeasured(); newest.first != measuredFrame) {
                measuredFrame = newest.first;
                renderScale = dynamicResolution.update(newest.second, colorSettings.gpuBudgetMs);
            }
        }
        if (viewMode != View::color) { renderScale = 1.0F; }
        engine::core::FrameLog::get().note("scale", renderScale);
        engine::core::FrameLog::get().note("eye", colorSettings.adaptationSeconds);
        engine::core::FrameLog::get().note("gpu", lastMeasured().second);
        if (frame.ensureTargets(extent, renderScale, depthFormat, !windowed(), copy)) {
            textures->bindPost(frameIndex, {{
                {linearSampler, frame.hdr->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {pointSampler, frame.normal->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {pointSampler, frame.depth->view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL}
            }}, frame.exposure->handle);
            textures->bindFilmic(frameIndex, {linearSampler, frame.filmic->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        }
        const bool useResolve = viewMode == View::color;
        const bool useBloom = colorSettings.bloom > 0.0F && useResolve;
        if (useResolve) { frame.ensureBloom(bloomDescriptors.handle, bloomSampler); }
        if (const auto inputs = (useResolve ? 1 : 0) + (useBloom ? 1 : 0); frame.resolveInputs != inputs) {
            textures->bindBloom(frameIndex,
                {linearSampler, useResolve ? frame.bloom->resolved().view : fallback->view,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {bloomSampler, useBloom ? frame.bloom->sampledPyramid() : fallback->view,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.resolveInputs = inputs;
        }
        // Probe faces and other views show the surfaces alone. Occlusion needs a radius and a strength.
        const bool occludes = light.contactOcclusionRadius > 0.0F && colorSettings.ao != 0.0F;
        ambientThisFrame = !useResolve ? 0 : light.bounceIntensity > 0.0F ? 2 : occludes ? 1 : 0;
        if (ambientThisFrame != 0) {
            if (!ambient) { ambient = std::make_unique<Ambient>(device, textures->layout(), shaders); }
            frame.ensureAmbient(ambient->layout(), pointSampler);
        }
        if (reflectsScreen) {
            if (!screenReflections) {
                screenReflections = std::make_unique<Reflections>(device, textures->layout(), hdrFormat, shaders);
            }
            const auto& targets = frame.ensureReflections(screenReflections->layout(), bloomSampler, pointSampler);
            if (std::exchange(frame.boundGloss, &targets) != &targets) { textures->bindGloss(frameIndex, targets.gloss()); }
        }
        foggyAir = viewMode == View::color && light.volume.density > 0.0F;
        if (foggyAir && !volumetrics) {
            volumetrics = std::make_unique<Volumetrics>(device, textures->layout(), linearSampler, shaders);
        }
        if (volumetrics && !foggyAir) { volumetrics->forget(); }
        const VkImageView air = foggyAir ? volumetrics->view() : lutFallback->view;
        if (std::exchange(frame.boundAir, air) != air) {
            textures->bindAir(frameIndex, {linearSampler, air,
                foggyAir ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        }
        if (frame.boundAmbient != (ambientThisFrame != 0)) {
            const auto* made = ambientThisFrame != 0 ? frame.targets->ambient.get() : nullptr;
            textures->bindAmbient(frameIndex,
                {pointSampler, made ? made->result() : fallback->view,
                    made ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {pointSampler, made ? made->depth() : fallback->view,
                    made ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.boundAmbient = ambientThisFrame != 0;
        }
        const VkImage image = windowed() ? swapchain->images[imageIndex].image : frame.color->handle;
        const VkImageView view = windowed() ? swapchain->images[imageIndex].view : frame.color->view;
        const VkSemaphore present = windowed() ? swapchain->images[imageIndex].readyToPresent : VK_NULL_HANDLE;

        const VkExtent2D inner = frame.renderExtent;
        const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
        auto projection = glm::perspectiveRH_ZO(glm::radians(camera.fovYDegrees), aspect, camera.nearPlane, camera.farPlane);
        projection[1][1] *= -1.0F;
        const auto cameraView = glm::lookAtRH(camera.position, camera.target, camera.up);
        // Keep the camera origin out of the inverse. A translated inverse loses
        // significant bits through cancellation at large world coordinates.
        const glm::mat4 rotation{glm::mat3(cameraView)};
        const auto steadyViewProjection = projection * rotation;
        const bool temporal = colorSettings.temporal && viewMode == View::color;
        glm::vec2 jitter{0.0F};
        if (temporal) {
            // Shift the whole image by a sub-pixel offset; the temporal pass averages the offsets away.
            // Smaller pictures need more of them to cover every output pixel.
            const float missing = static_cast<float>(extent.width) / static_cast<float>(inner.width);
            jitter = temporalOffset(temporalFrame++, static_cast<uint32_t>(std::ceil(8.0F * missing * missing))) * 2.0F
                / glm::vec2(inner.width, inner.height);
            // Right-handed clip.w is -view.z, so subtract to shift UV by +jitter/2.
            projection[2][0] -= jitter.x;
            projection[2][1] -= jitter.y;
        }
        const auto viewProjection = projection * cameraView;
        const bool temporalHistory = temporal && previousTemporal && previousTemporal != &frame
            && previousTemporal->temporalReady && previousTemporal->matches(extent);
        textures->bindTemporal(frameIndex,
            {linearSampler, temporalHistory ? previousTemporal->temporal->view : fallback->view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {linearSampler, frame.filmic->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {pointSampler, temporal ? frame.motion->view : fallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {pointSampler, temporalHistory ? previousTemporal->depth->view : fallback->view,
                temporalHistory ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        if (frame.composesTemporal != temporal) {
            textures->bindFilmic(frameIndex, {linearSampler, temporal ? frame.temporal->view : frame.filmic->view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.composesTemporal = temporal;
        }
        engine::core::frameMark("targets");
        const auto lightDirection = glm::normalize(light.toLight);
        const auto viewingDirection = glm::normalize(camera.target - camera.position);
        const bool cloudLayer = colorSettings.clouds && viewMode == View::color;
        const bool wantsClouds = cloudLayer && colorSettings.cloudCoverage > 0.0F;
        post->prepare(wantsClouds, PostPipeline::Water::none, copy);
        const bool clouds = wantsClouds && post->clouds != VK_NULL_HANDLE;
        const bool skyVisible = colorSettings.sky || colorSettings.proceduralSky || cloudLayer;
        const bool panoramaVisible = colorSettings.sky && !colorSettings.proceduralSky && light.environment;
        const bool skyUsed = viewMode == View::color && (skyVisible || colorSettings.fogDensity > 0.0F);
        // Eight-meter altitude bands keep the view LUT stable during small camera movements.
        const float skyAltitude = std::clamp(0.8F + std::round(camera.position.y / 8.0F) * 0.008F, 0.01F, 99.0F);
        const SkyInputs skyInputs{light.radiance, lightDirection.y, skyAltitude};
        const bool rebuildSky = skyUsed && frame.skyInputs != skyInputs;
        if (frame.samplesSky != skyUsed) {
            textures->bindSkyInput(frameIndex,
                {linearSampler, skyUsed ? frame.sky->view : fallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.samplesSky = skyUsed;
        }
        if (clouds && !cloudNoise) {
            const auto pixels = makeCloudNoise();
            cloudNoise = uploadTexture(device, VK_IMAGE_TYPE_3D, {cloudVolumeSize, cloudVolumeSize, cloudVolumeSize},
                pixels, VK_FORMAT_R8G8B8A8_UNORM, false,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        }
        if (colorSettings.convection != convection) {
            // Another world's atmosphere: its states start afresh.
            convection = colorSettings.convection;
            cloudPrevious = {};
            cloudCurrent = {};
            cloudFieldVersion = 0;
            ++cloudUploads;
        }
        if (convection && clouds) {
            convection->advance(colorSettings.time, lightDirection);
            if (convection->latest(cloudPrevious, cloudCurrent) && cloudCurrent.version != cloudFieldVersion
                && cloudPrevious.cells.size() == cloudCurrent.cells.size()) {
                // Lower half of the layers: previous and newer extinction side by
                // side, the newer rain and updraught speed. Upper half: previous
                // and newer optical depth toward the sun, then up and down
                // (newer). One RGBA16F texel each.
                const size_t cells = cloudCurrent.cells.size();
                std::vector<uint16_t> texels(cells * 8);
                for (size_t k = 0; k < cells; ++k) {
                    texels[4 * k] = glm::packHalf1x16(cloudPrevious.cells[k].x);
                    texels[4 * k + 1] = glm::packHalf1x16(cloudCurrent.cells[k].x);
                    texels[4 * k + 2] = glm::packHalf1x16(cloudCurrent.cells[k].y);
                    texels[4 * k + 3] = glm::packHalf1x16(cloudCurrent.cells[k].z);
                    uint16_t* depths = texels.data() + 4 * (cells + k);
                    depths[0] = glm::packHalf1x16(std::min(cloudPrevious.light[k].x, 6e4F));
                    depths[1] = glm::packHalf1x16(std::min(cloudCurrent.light[k].x, 6e4F));
                    depths[2] = glm::packHalf1x16(std::min(cloudCurrent.light[k].y, 6e4F));
                    depths[3] = glm::packHalf1x16(std::min(cloudCurrent.light[k].z, 6e4F));
                }
                cloudFieldSlot = (cloudFieldSlot + 1) % static_cast<uint32_t>(cloudFields.size());
                cloudFields[cloudFieldSlot] = uploadTexture(device, VK_IMAGE_TYPE_3D,
                    {atmosphere::Convection::nx, atmosphere::Convection::ny, 2 * atmosphere::Convection::nz},
                    std::as_bytes(std::span(texels)), VK_FORMAT_R16G16B16A16_SFLOAT, false,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
                cloudFieldVersion = cloudCurrent.version;
                ++cloudUploads;
            }
        }
        const bool cloudFieldReady = clouds && convection && cloudFieldVersion > 0 && cloudFields[cloudFieldSlot];
        if (cloudFieldReady && frame.boundCloudField != cloudUploads) {
            textures->bindCloudField(frameIndex, {cloudSampler, cloudFields[cloudFieldSlot]->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.boundCloudField = cloudUploads;
        }
        if (cloudNoise && !frame.samplesCloudVolume) {
            // Only the current frame's descriptors are safe to update.
            textures->bindCloudNoise(frameIndex, {cloudSampler, cloudNoise->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.samplesCloudVolume = true;
        }
        const auto* waterSurface = colorSettings.water;
        const bool splash = waterSurface && waterSurface->splash().age < 0.56F;
        const bool particles = (colorSettings.particleStrength > 0.0F || splash) && viewMode == View::color;
        const glm::vec3 cloudShape{colorSettings.cloudCoverage, colorSettings.cloudBase, colorSettings.cloudTop};
        const bool useHistory = clouds && previousCloud && previousCloud != &frame
            && equalExtent(previousCloud->cloudExtent, frame.cloudExtent)
            && glm::length(previousEye - camera.position) < 3.0F
            && glm::dot(previousDirection, viewingDirection) > 0.93F
            && previousCloudSun == lightDirection && previousCloudLight == light.radiance
            && previousCloudShape == cloudShape && std::abs(previousCloudTime - colorSettings.time) < 0.35F;
        const auto historyView = useHistory ? previousCloud->cloud->view : fallback->view;
        textures->bindClouds(frameIndex, {{
            {VK_NULL_HANDLE, frame.cloud->view, VK_IMAGE_LAYOUT_GENERAL},
            {linearSampler, historyView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {linearSampler, clouds ? frame.cloud->view : fallback->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
        }});
        releaseOverlayTextures();
        std::vector<UiCommand> overlayDraws;
        if (colorSettings.overlay && !colorSettings.overlay->draws.empty()) {
            frame.uploadUi(*colorSettings.overlay);
            const int width = static_cast<int>(extent.width);
            const int height = static_cast<int>(extent.height);
            for (const auto& draw : colorSettings.overlay->draws) {
                const auto& rect = draw.bounds;
                const int left = std::clamp(rect[0], 0, width);
                const int top = std::clamp(rect[1], 0, height);
                const int right = std::clamp(rect[2], left, width);
                const int bottom = std::clamp(rect[3], top, height);
                if (right > left && bottom > top && draw.count > 0) {
                    overlayDraws.push_back({{{left, top},
                        {static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top)}},
                        draw.start, draw.count, textureSlot(draw.texture, TextureKind::overlay),
                        draw.fill, draw.fill == ui::Fill::liquid ? draw.liquid.body : draw.shape, draw.liquid.light, draw.liquid.tint, draw.look, draw.box});
                }
            }
        }
        const bool useOverlay = !overlayDraws.empty();
        if (frame.samplesOverlay != useOverlay) {
            textures->bindOverlay(frameIndex, {linearSampler, useOverlay ? frame.overlay->view : fallback->view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.samplesOverlay = useOverlay;
        }
        smoothOverlay = useOverlay && colorSettings.overlay->smooth;
        const bool glass = useOverlay && colorSettings.overlay->glass;
        frame.ensureOverlay(smoothOverlay, glass, bloomDescriptors.handle, bloomSampler);
        if (frame.samplesBackdrop != glass) {
            textures->bindBackdrop(frameIndex, {bloomSampler, glass ? frame.backdrop->sampledPyramid() : fallback->view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            frame.samplesBackdrop = glass;
        }
        ShadowFrame shadowFrame;
        shadowSlots.assign(shadowFrame, light.local, light.localIds, camera.position, shadowStrengths);
        clusters.build(light.local, shadowStrengths, {cameraView, {projection[0][0], projection[1][1]}, camera.nearPlane,
            camera.farPlane, 2.0F / glm::vec2(static_cast<float>(inner.width), static_cast<float>(inner.height))},
            camera.position, lightsInView);
        // A light out of view needs no shadow now; its maps wait for its return.
        for (auto& holder : shadowFrame.spotLights) {
            if (holder != 0 && !lightsInView[holder - 1]
                && !(light.liveProbes && reaches(light.local[holder - 1], *light.liveProbes))) { holder = 0; }
        }
        const DetailView detail{camera.position, colorSettings.detailError > 0.0F && viewMode != View::probe
                ? 0.5F * static_cast<float>(extent.height) / std::tan(glm::radians(camera.fovYDegrees) * 0.5F) / colorSettings.detailError
                : 0.0F, viewMode == View::color ? colorSettings.detailFade : 0.0F};
        SunGrid loose;  // A single picture has no frame before it to agree with, and must come out alike every time.
        draws.cull(viewProjection, detail, ShadowPlan(camera, lightDirection, aspect, light.shadowResolution,
            viewMode == View::probe ? 0.0F : light.shadowDistance, still ? loose : sunGrid, light.liveProbes ? &*light.liveProbes : nullptr), shadowFrame);
        {
            std::array<uint32_t, shadowMapCount> sizes{};
            std::fill_n(sizes.begin(), cascadeCount, light.shadowResolution);
            for (uint32_t slot = 0; slot < spotShadowCount; ++slot) {
                sizes[cascadeCount + slot] = shadowFrame.spotLights[slot] ? light.localShadowResolution
                    // Keep a released slot's map until another light needs it, so toggling lights stays cheap.
                    : std::max(idleShadowResolution, std::min(frame.shadowSizes[cascadeCount + slot],
                        light.localShadowResolution));
            }
            sizes[probeShadow] = probesThisFrame ? probeShadowResolution : std::max(idleShadowResolution, frame.shadowSizes[probeShadow]);
            for (uint32_t map = firstFarShadow; map < probeShadow; ++map) {
                sizes[map] = shadowFrame.farShadows ? farShadowResolution : std::max(idleShadowResolution, frame.shadowSizes[map]);
            }
            ensureShadowMaps(frameIndex, sizes);
        }
        draws.beginPasses();
        const auto cameraPass = draws.requestCamera();
        overlayPass = draws.requestOverlay();
        latePass = draws.requestLate();
        motionPass = draws.requestMotion();
        planShadows(frame, shadowFrame, still ? glm::vec4(0.0F) : glm::vec4(camera.position, 1.0F));
        facePasses.clear();
        for (size_t face = 0; face < draws.faces.size(); ++face) { facePasses.push_back(draws.requestFace(face, LiveProbes::faceSize)); }
        draws.buildPasses();
        tested = {};
        if (colorSettings.occlusion && viewMode == View::color && pipeline->prepass != VK_NULL_HANDLE
            && draws.pass(cameraPass).visible.size() >= occlusionMinimum) {
            tested = draws.test(cameraPass);
        }
        uploadPasses(frame, shadowFrame);
        if (tested.commandCount != 0) {
            if (!occlusion) { occlusion = std::make_unique<Occlusion>(device, shaders, framesInFlight); }
            const auto firstCommand = draws.pass(cameraPass).groups.front().firstCommand;
            occlusion->prepare(frameIndex, extent, frame.depth->view, pointSampler, draws.items.size(),
                {frame.instances->handle, frame.visibleInstances->handle, frame.drawCommands->handle,
                    frame.testedEntries->handle, frame.testedBounds->handle, tested.firstEntry, tested.entryCount,
                    firstCommand + tested.early, firstCommand + tested.late});
        }
        occlusionView = viewProjection;
        blendLate = viewMode == View::color && (!draws.pass(latePass).commands.empty() || !draws.pass(overlayPass).commands.empty());
        const auto& sky = environment(light.environment, light.excludeEnvironmentSun);
        const auto& indirect = light.indirectEnvironment ? environment(light.indirectEnvironment, false) : sky;
        auto environmentSlots = indirect.slots;
        environmentSlots[1].z = sky.slots[1].z; // Background and water fallback use the visible environment.
        environmentSlots[1].w = sky.slots[0].y; // Prefiltered sky used by the procedural atmosphere.
        grassInView = false;
        if (colorSettings.grass && colorSettings.grass->field && viewMode == View::color) {
            if (!grassPass) {
                grassPass = std::make_unique<GrassPass>(device, hdrFormat, MeshPipeline::surfaceFormat, MeshPipeline::motionFormat, depthFormat, textures->layout(), shaders, framesInFlight);
            }
            grassInView = grassPass->prepare(frameIndex, *colorSettings.grass, camera.position, viewProjection);
        }
        FrameUniform uniform{viewProjection,
            glm::vec4(lightDirection, 0.0F), glm::vec4(light.radiance, 0.0F),
            {camera.nearPlane, camera.farPlane, skyAltitude, previousCloudTime}, glm::mat4(glm::inverse(glm::dmat4(projection * rotation))),
            glm::vec4(camera.position, panoramaVisible ? 2.0F : (skyVisible ? 1.0F : 0.0F)), shadowFrame.cascades,
            indirect.irradiance, environmentSlots,
            previousViewProjection, glm::vec4(clouds ? 1.0F : 0.0F, cloudShape.x, cloudShape.y, cloudShape.z),
            {colorSettings.time, 1.35F, useHistory ? 1.0F : 0.0F, colorSettings.fogDensity},
            glm::vec4(colorSettings.emitter, particles ? colorSettings.particleStrength : 0.0F),
            glm::vec4(colorSettings.particleColor, 1.0F), {},
            glm::vec4(0.0F), glm::vec4(0.0F), glm::vec4(0.0F), glm::vec4(0.0F), {}, glm::vec4(0.0F), glm::vec4(0.0F), {}, {}, shadowFrame.spotMatrices,
            {light.indirectIntensity, light.contactOcclusionRadius, light.contactShadowStrength, light.realism.historyRejection}, glm::vec4(0.0F),
            colorSettings.glazingCenter, colorSettings.glazingAcross, colorSettings.glazingUp};
        uniform.farShadowMatrices = shadowFrame.farMatrices;
        uniform.screenReflections = {reflectsScreen ? light.screenReflections : 0.0F, light.screenReflectionDistance,
            std::abs(projection[1][1]) * 0.5F, 0.0F};
        if (foggyAir) {
            uniform.volume = {light.volume.density, light.volume.anisotropy, light.volume.height, light.volume.falloff};
            uniform.volumeTint = glm::vec4(light.volume.color, std::min(light.volume.distance, camera.farPlane));
        }
        uniform.hazeTint = colorSettings.fogTint;
        uniform.hazeShape.x = colorSettings.fogFalloff;
        const auto& realism = light.realism;
        layeredGlass = realism.glassLayers > 0.5F;
        uniform.transport = {realism.probeLeakReduction, realism.sunContact, realism.contactReach, realism.horizonScatter};
        uniform.finish = {realism.glassReflection, realism.glassAbsorption, realism.roughDiffuse, realism.cavitySpecular};
        if (colorSettings.skySun.w > 0.0F && viewMode != View::probe && !light.environment) {
            // Told apart in small steps of the sun, so that most frames keep the light they have.
            const auto near = [](glm::vec3 v, float step) { return glm::round(v / step) * step; };
            const SkyInput input{near(glm::vec3(colorSettings.skySun), 0.001F), colorSettings.skySun.w,
                near(colorSettings.nightZenith, 0.00005F), near(colorSettings.nightHorizon, 0.00005F), colorSettings.groundColor,
                near(light.radiance * std::max(lightDirection.y, 0.0F), 0.005F), std::round(colorSettings.cloudCoverage * 200.0F) / 200.0F};
            if (!skyMade || !(skyMadeFor == input)) { skyMade = skyLight(input); skyMadeFor = input; }
            uniform.irradiance = skyMade->irradiance;
            for (auto& part : uniform.irradiance) { part *= glm::vec4(colorSettings.skyTint, 1.0F); }
            uniform.skySun = colorSettings.skySun;
            uniform.skyGlow = glm::vec4(colorSettings.nightZenith, clouds ? glm::smoothstep(0.25F, 0.85F, colorSettings.cloudCoverage) : 0.0F);
            uniform.skyEdge = glm::vec4(colorSettings.nightHorizon, 0.0F);
            uniform.cloudSun = glm::vec4(skyMade->cloudSun, 0.0F);
        }
        uniform.weather = glm::vec4(viewMode == View::probe ? glm::vec3(0.0F) : colorSettings.weather, colorSettings.time);
        uniform.bounce = {light.bounceIntensity, light.bounceDistance, ambientThisFrame != 0 ? 1.0F : 0.0F, 0.0F};
        uniform.farShadow = {shadowFrame.farTexels[0], shadowFrame.farTexels[1], shadowFrame.farShadows ? 1.0F : 0.0F,
            detail.distancePerError > 0.0F ? (1.0F + detail.fade) / detail.distancePerError : 0.0F};
        if (cloudFieldReady && cloudCurrent.cells.size()) {
            using atmosphere::Convection;
            const double shown = convection->display(colorSettings.time);
            const float blend = static_cast<float>(std::clamp((shown - cloudPrevious.time) / Convection::step, 0.0, 1.0));
            const auto& climate = convection->climate();
            uniform.cloudVolume = {Convection::sizeX, Convection::sizeZ, Convection::height, blend};
            uniform.cloudWind = {climate.windLow, climate.windHigh};
            // z: cloud clock (simulated seconds since the world started), which
            // carries the sub-grid billows with the simulated field.
            uniform.cloudClock = {Convection::step, climate.tropopause,
                static_cast<float>(shown - convection->display(0.0)), static_cast<float>(drawnFrames & 3U)};
        }
        else {
            // A noise layer: xy the wind for foliage, zw how fast the layer's own coordinates run (against the wind).
            const auto& travel = colorSettings.cloudTravel; const bool blown = travel.z != 0.0F || travel.w != 0.0F;
            uniform.cloudWind = blown ? glm::vec4(travel.z, travel.w, -travel.z, -travel.w) : glm::vec4(0.0F, 0.0F, 1.35F, 0.0F);
            uniform.cloudVolume = {0.0F, colorSettings.cirrus, 0.0F, 0.0F};
            uniform.cloudClock = {blown ? -travel.x : colorSettings.time * 1.35F, blown ? -travel.y : 0.0F, colorSettings.cloudChange.x, colorSettings.cloudChange.y};
        }
        {
            // What sways also needs to know where it stood one frame ago. How far the gusts have come is added up, not worked
            // out from the wind of the moment: that would throw them across the whole field whenever the wind changed a little.
            const auto& travel = colorSettings.cloudTravel;
            const bool blown = travel.z != 0.0F || travel.w != 0.0F;
            const float since = colorSettings.time - previousCloudTime, passed = since > 0.0F && since < 0.35F ? since : 0.0F;
            const glm::vec2 wind{uniform.cloudWind};
            const float speed = glm::length(wind);
            const glm::vec2 pace = speed > 0.01F ? wind * (0.35F + 1.6F / std::max(speed, 4.0F)) : glm::vec2(1.28F, 0.96F);
            if (previousCloudTime == 0.0F || since < 0.0F || since > 60.0F) { gustsCame = blown ? glm::vec2(travel) * 0.5F : pace * colorSettings.time; }
            else { gustsCame += pace * since; }
            uniform.breeze = {gustsCame, gustsCame - pace * passed};
            uniform.before = {colorSettings.time - passed, 2.0F * std::tan(glm::radians(camera.fovYDegrees) * 0.5F) / static_cast<float>(inner.height), 0.0F, 0.0F};
        }
        waterFieldThisFrame = false;
        if (const auto* surface = colorSettings.water; surface && viewMode == View::color) {
            size_t trailIndex = 0;
            for (const auto& trail : surface->trails) {
                const float speed = glm::length(trail.forward);
                if (trail.strength <= 0 || speed < .001F || trail.halfWidth <= 0 || trail.length <= 0) { continue; }
                uniform.trailAxes[trailIndex] = glm::vec4(trail.bow, trail.forward / speed);
                uniform.trailShapes[trailIndex++] = {trail.halfWidth, trail.length, trail.strength, 0};
            }
            const float wake = surface->wakeAmplitude();
            if (splash || wake > 0.0F) {
                const auto& burst = surface->splash();
                uniform.waterSplash = glm::vec4(burst.position, burst.age);
                uniform.waterSplashControls.x = splash ? burst.strength : 0.0F;
            }
            const auto& basin = surface->basin();
            uniform.waterMinimum = glm::vec4(basin.minimum, 1.0F);
            uniform.waterMaximum = glm::vec4(basin.maximum, basin.ior);
            uniform.waterExtinction = glm::vec4(basin.extinction, colorSettings.caustics ? 1.0F : 0.0F);
            uniform.waterScatter = glm::vec4(basin.scatter, 0.0F);
            uniform.waterOptics = {basin.opticsWallInset, basin.swell, surface->elapsed(), wake};
            const auto probe = colorSettings.waterProbe
                ? environment(colorSettings.waterProbe, false).slots[1].z : sky.slots[1].z;
            const auto surfaceProbe = colorSettings.waterSurfaceProbe
                ? environment(colorSettings.waterSurfaceProbe, false).slots[1].z : sky.slots[1].z;
            uniform.waterProbe = {probe, static_cast<uint32_t>(basin.floor.size()), surfaceProbe, 0};
            for (size_t i = 0; i < basin.floor.size(); ++i) {
                uniform.waterFloor[i] = {basin.floor[i].x, basin.floor[i].y, 0.0F, 0.0F};
            }
            const auto& heights = surface->heights();
            for (const float height : heights) {
                uniform.waterScatter.w = std::max(uniform.waterScatter.w, std::abs(height));
            }
            uniform.waterScatter.w += 1.3F * basin.swell + wake + .13F * static_cast<float>(trailIndex);
            if (!basin.chart.empty()) {
                // Chart and profile are mutually exclusive. Reuse the profile
                // slot for the break origin and simulation-clock surge age.
                if (surface->surf) {
                    const float age = surface->elapsed()-surface->surgeStart;
                    uniform.waterFloor[0] = {surface->shoreZ,age,1.F,0.F};
                    uniform.waterScatter.w += 4.F + (age >= 0.F && age < 30.F ? 9.F : 0.F);
                }
                uniform.waterSplashControls = glm::vec4(uniform.waterSplashControls.x,
                    surface->suspension.x, surface->suspension.y, surface->particleTime());
                uniform.chartGrid = glm::vec4(basin.chartOrigin, 1.0F / basin.chartSpacing,
                    static_cast<float>(surface->chartSide()));
                // This slot has retired. Rebind only on growth and avoid flushing
                // the unchanged depth map on every frame of a static coastline.
                if(surface->regional()){
                    uniform.waterFloor[1]={surface->wind.x,surface->wind.y,surface->range,1.F};
                    uniform.waterScatter.w+=surface->range+1.0F+3.5F*basin.swell;
                    uniform.waterFloor[2]={basin.reachOrigin.x,basin.reachOrigin.y,
                        float(basin.reachWidth),float(basin.reachHeight)};
                    uniform.waterFloor[3].x=basin.reachStep;
                    uniform.waterFloor[3].y=surface->live()?1.f:0.f;
                    uniform.waterFloor[3].z=float(basin.reachChannels);
                    waterFieldThisFrame=true;
                }
                if(frame.boundChart!=surface->chartKey){
                    const auto bytes=std::as_bytes(std::span(basin.chart));
                    frame.chart=std::make_unique<Buffer>(device,bytes.size()*(surface->regional()?3U:1U)
                        +(basin.reach.size()+basin.swellField.size())*sizeof(glm::vec2),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,uploadMapping);
                    textures->bindChart(frameIndex,frame.chart->handle);
                    frame.chart->write(bytes);
                    if(surface->regional()){
                        frame.chart->write(std::as_bytes(std::span(basin.currents)),bytes.size());
                        frame.chart->write(std::as_bytes(std::span(basin.stages)),2*bytes.size());
                        if(!surface->live() && !basin.reach.empty()) frame.chart->write(std::as_bytes(std::span(basin.reach)),3*bytes.size());
                        if(!basin.swellField.empty()) frame.chart->write(std::as_bytes(std::span(basin.swellField)),
                            3*bytes.size()+basin.reach.size()*sizeof(glm::vec2));
                    }
                    frame.boundChart=surface->chartKey;
                }
                if(surface->live()){
                    // Only this frame's retired slot is writable.
                    frame.chart->write(std::as_bytes(std::span(basin.reach)),3*basin.chart.size()*sizeof(glm::vec2));
                }
            }
            for (size_t i = 0; i < uniform.waterHeights.size(); ++i) {
                uniform.waterHeights[i] = {heights[i * 4], heights[i * 4 + 1], heights[i * 4 + 2], heights[i * 4 + 3]};
            }
        }
        uniform.lightSlices = glm::vec4(clusters.depthSlices, 1.0F / static_cast<float>(inner.width),
            1.0F / static_cast<float>(inner.height));
        if (probesThisFrame) {
            const auto& volume = *light.liveProbes;
            uniform.probeMinimum = glm::vec4(volume.minimum, 1.0F);
            uniform.probeSpacing = glm::vec4(volume.spacing, light.probeIntensity);
            uniform.probeCounts = glm::uvec4(volume.counts, liveProbes->captureRow());
            uniform.probeSlots = glm::uvec4(liveSlots, probesPerRow, 0U);
            const bool procedural = skyUsed && skyVisible && !panoramaVisible;
            lightProbes(light, shadowFrame, !procedural && light.environment ? sky.slots[0].z : 0U,
                procedural || light.environment ? 1.0F : 0.0F, settled);
        } else if (light.probes) {
            const auto& gpuProbes = probeVolume(light.probes, light.probeWeights);
            const auto& volume = *light.probes;
            uniform.probeMinimum = glm::vec4(volume.minimum, 1.0F);
            uniform.probeSpacing = glm::vec4(volume.spacing, light.probeIntensity);
            uniform.probeCounts = glm::uvec4(volume.counts, 0U);
            uniform.probeSlots = glm::uvec4(gpuProbes.irradianceSlot, gpuProbes.visibilitySlot, probesPerRow, 0U);
        }
        uniform.probeSlots.w = skinDetailSlot;
        for (size_t i = 0; i < light.reflections.size() && i < reflections.size() && viewMode != View::probe; ++i) {
            const auto& local = light.reflections[i];
            const auto& made = reflectionCapture(reflections[i], local.capture, local.weights);
            auto& box = uniform.reflections[i];
            box.position = glm::vec4(local.position, 1.0F);
            box.minimum = glm::vec4(local.minimum, local.fade);
            box.maximum = glm::vec4(local.maximum, 0.0F);
            for (size_t level = 0; level < iblLevels; ++level) {
                box.slots[level / 4][static_cast<glm::length_t>(level % 4)] = made.slots[level];
            }
            box.irradiance = made.irradiance;
            if (probesThisFrame) {
                const auto before = light.probes ? averageLight(*light.probes, light.probeWeights, local.position)
                    : glm::vec3(made.irradiance[0]) / std::max(light.probeIntensity, 1e-3F);
                for (glm::length_t c = 0; c < 3; ++c) { box.irradiance[static_cast<size_t>(c)].w = before[c]; }
            }
        }
        const bool neutralWhite = colorSettings.temperature == 6500.0F && colorSettings.tint == 0.0F;
        uniform.gradeBalance = neutralWhite ? glm::mat4(1.0F)
            : glm::mat4(whiteBalanceMatrix(colorSettings.temperature, colorSettings.tint));
        uniform.gradeTone = {static_cast<float>(colorSettings.toneMapper), colorSettings.blackPoint,
            colorSettings.contrast, colorSettings.vibrance};
        uniform.gradeCurve = colorSettings.toneCurve;
        const bool neutralLgg = colorSettings.lift == glm::vec3(0.0F) && colorSettings.gamma == glm::vec3(1.0F)
            && colorSettings.gain == glm::vec3(1.0F);
        uniform.gradeLift = glm::vec4(colorSettings.lift, neutralLgg ? 0.0F : 1.0F);
        uniform.gradeGamma = glm::vec4(colorSettings.gamma, 0.0F);
        uniform.gradeGain = glm::vec4(colorSettings.gain, 0.0F);
        // Compose the two stable cameras in double precision before uploading.
        // With a stationary camera this is identity, independent of the sample pattern.
        const glm::dvec3 delta = glm::dvec3(camera.position) - glm::dvec3(previousTemporalEye);
        uniform.temporalHistory = glm::mat4(glm::translate(glm::dmat4(previousSteadyViewProjection), delta)
            * glm::inverse(glm::dmat4(steadyViewProjection)));
        // w: one plus a frame index while temporal accumulation runs, so screen-space effects can vary their
        // noise per frame and let TAA average it; zero for single frames, which stay deterministic.
        uniform.temporalJitter = glm::vec4(jitter * 0.5F, temporalHistory ? 1.0F : 0.0F,
            temporal ? static_cast<float>(1U + temporalFrame % 64U) : 0.0F);
        frame.uniform->write(std::as_bytes(std::span(&uniform, 1)));
        const PostConstants controls{{colorSettings.exposure, colorSettings.autoExposure ? 1.0F : 0.0F,
            colorSettings.bloom, colorSettings.ao}, glm::vec4(colorSettings.whiteBalance, colorSettings.saturation),
            lut ? glm::vec4(lut->domainMin, colorSettings.lutStrength) : glm::vec4(0.0F),
            lut ? glm::vec4(lut->domainMax, 0.0F) : glm::vec4(1.0F),
            static_cast<uint32_t>(viewMode), glass ? 2U : useOverlay ? 1U : 0U, temporal ? 2U : colorSettings.antiAliasing ? 1U : 0U};
        const MeteringConstants metering{colorSettings.exposureLowPercentile, colorSettings.exposureHighPercentile,
            colorSettings.exposureCompensation, colorSettings.minimumExposureStops, colorSettings.maximumExposureStops,
            colorSettings.adaptationSeconds, colorSettings.adaptToLight, colorSettings.adaptToDark, colorSettings.skyShare};
        recordTemporal = temporal;
        waterThisFrame = uniform.waterMinimum.w > 0.5F && viewMode == View::color;
        const bool regionalWater = waterFieldThisFrame;
        post->prepare(false, regionalWater ? PostPipeline::Water::regional
            : waterThisFrame ? PostPipeline::Water::basin : PostPipeline::Water::none, copy);
        resolveWater = regionalWater ? post->resolveHdrRegional : post->resolveHdrBasin;
        waterFieldThisFrame = regionalWater && post->waterField != VK_NULL_HANDLE;
        // Regional water reads its surface from the field pass of the same frame.
        waterThisFrame = waterThisFrame && resolveWater != VK_NULL_HANDLE && waterFieldThisFrame == regionalWater;
        drawCalls = 0;
        drawnTriangles = 0;
        const auto recordStarted = std::chrono::steady_clock::now();
        record(frame, extent, *pipeline, draws.pass(cameraPass), image, view,
            textures->commit(frameIndex), copy, controls, metering,
            shadowFrame, rebuildSky, clouds, particles, overlayDraws, computeWork);
        engine::core::frameMark("record");
        const double recordMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - recordStarted).count();
        submit(frame, present);
        for (uint32_t index = 0; index < shadowMapCount; ++index) {
            if (frame.updatedShadowMaps & (1U << index)) { frame.recordedShadows[index].ready = true; }
        }
        if (rebuildSky) {
            frame.skyReady = true;
            frame.skyInputs = skyInputs;
        }
        if (clouds) {
            frame.cloudReady = true;
        }
        previousCloud = clouds ? &frame : nullptr;
        previousCloudShape = cloudShape;
        previousCloudSun = lightDirection;
        previousCloudLight = light.radiance;
        previousCloudTime = colorSettings.time;
        previousEye = camera.position;
        previousDirection = viewingDirection;
        previousViewProjection = viewProjection;
        previousSteadyViewProjection = steadyViewProjection;
        previousTemporalEye = camera.position;
        previousTemporal = temporal ? &frame : nullptr;
        frame.temporalReady = temporal;
        frame.timing = FrameTiming{nextTimeline,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count() - blockedMs,
            -1.0, {}, useHistory, blockedMs, static_cast<float>(inner.width) / static_cast<float>(extent.width), recordMs, drawCalls, drawnTriangles};
        frameIndex = (frameIndex + 1) % framesInFlight;

        RenderedFrame result{true, extent, {}};
        if (windowed()) {
            VkPresentInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            info.waitSemaphoreCount = 1;
            info.pWaitSemaphores = &present;
            info.swapchainCount = 1;
            info.pSwapchains = &swapchain->handle;
            info.pImageIndices = &imageIndex;
            const auto presentStarted = std::chrono::steady_clock::now();
            const auto status = vkQueuePresentKHR(device.presentQueue, &info);
            blockedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - presentStarted).count();
            if (status == VK_ERROR_OUT_OF_DATE_KHR || status == VK_SUBOPTIMAL_KHR) {
                recreate = true;
                result.rendered = status != VK_ERROR_OUT_OF_DATE_KHR;
            } else {
                check(status, "present swapchain image");
            }
        } else if (copy) {
            waitFor(frame.submitted);
            collectTiming(frame);
            const auto bytes = frame.readback->read();
            const auto pixelBytes = static_cast<size_t>(readbackBytes(extent, viewMode == View::probe));
            const auto pixels = bytes.first(pixelBytes);
            result.rgba.assign(pixels.begin(), pixels.end());
            if (colorSettings.autoExposure && viewMode == View::color) {
                float gain;
                std::memcpy(&gain, bytes.data() + pixelBytes, sizeof(gain));
                result.meteredGain = gain;
            }
        }
        return result;
    }

    // Draws a pass over the scene: opaque meshes with one pipeline, cutouts with the other.
    void drawPass(const Frame& frame, const SceneDraws::Pass& pass, VkPipeline opaque, VkPipeline masked,
        uint32_t skipCommands = 0) const {
        const auto cmd = frame.command;
        VkPipeline bound = VK_NULL_HANDLE;
        for (const auto& group : pass.groups) {
            const auto& source = group.source;
            if (const auto wanted = source.masked ? masked : opaque; wanted != bound) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wanted);
                bound = wanted;
            }
            const std::array buffers{source.positions, source.attributes};
            const std::array offsets{source.positionOffset, source.attributeOffset};
            vkCmdBindVertexBuffers(cmd, 0, static_cast<uint32_t>(buffers.size()), buffers.data(), offsets.data());
            vkCmdBindIndexBuffer(cmd, source.indices, source.indexOffset, source.indexType);
            vkCmdDrawIndexedIndirect(cmd, frame.drawCommands->handle,
                (group.firstCommand + skipCommands) * sizeof(VkDrawIndexedIndirectCommand), group.commandCount,
                sizeof(VkDrawIndexedIndirectCommand));
        }
        if (skipCommands != 0 && skipCommands == tested.late) { return; }  // Counted with the early draw.
        drawCalls += static_cast<uint32_t>(pass.commands.size());
        drawnTriangles += pass.triangles;
    }

    // Makes sure a per-frame buffer holds at least size bytes. The frame must not be in flight.
    bool reserve(std::unique_ptr<Buffer>& buffer, size_t size, VkBufferUsageFlags usage) const {
        if (buffer && buffer->size() >= size) { return false; }
        buffer = std::make_unique<Buffer>(device, std::max<size_t>(size + size / 2, 4096), usage, uploadMapping);
        return true;
    }

    static void place(Frame& frame, size_t index, const glm::mat4& model, glm::vec4 tintAndEmission) {
        const auto rows = glm::transpose(model);
        const GpuInstance instance{{rows[0], rows[1], rows[2]}, tintAndEmission};
        std::memcpy(frame.instances->mapped().data() + index * sizeof(instance), &instance, sizeof(instance));
    }

    // Writes the frame's objects for the shaders, lists them for culling, uploads geometry seen for the first
    // time and notes which objects are skinned.
    void fillInstances(Frame& frame, std::span<const DrawObject> objects, bool complete) {
        draws.meshes.resize(poolMeshes);
        draws.items.resize(objects.size());
        objectSlots.resize(objects.size());
        skinnedObjects.clear();
        motions.clear();
        extras.clear();
        extraTints.clear();
        reserve(frame.instances, (objects.size() + lastExtras * 2 + 256) * sizeof(GpuInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        constexpr size_t chunk = 1024;
        const size_t chunks = (objects.size() + chunk - 1) / chunk;
        // Almost every object drew the same geometry last frame, so only the exceptions need a lookup.
        std::vector<std::vector<uint32_t>> changed(chunks);
        std::vector<std::vector<uint32_t>> skinned(chunks);
        std::vector<std::vector<uint32_t>> overlaid(chunks);
        std::vector<std::vector<uint32_t>> shrunk(chunks);
        std::vector<std::vector<uint32_t>> moved(chunks);
        displaced.resize(chunks);
        lastPlaces.resize(objects.size());
        core::JobSystem::shared().parallelFor(chunks, [&](size_t index) {
            displaced[index].clear();
            for (size_t i = index * chunk; i < std::min(objects.size(), (index + 1) * chunk); ++i) {
                const auto& object = objects[i];
                const auto& slot = objectSlots[i];
                auto& item = draws.items[i];
                item.visible = object.visible;
                const auto& last = lastPlaces[i];
                const bool elsewhere = last.model != object.model || last.instance != object.instance;
                if (elsewhere) { displaced[index].push_back(static_cast<uint32_t>(i)); }
                if (!object.visible) { continue; }
                const bool posed = object.palette && !object.palette->empty();
                const bool fullShadow = object.shadow >= 1.0F || (posed && object.shadow > 0.0F);
                item = {object.model, slot.draw, true, object.castsShadow && fullShadow, false, object.solid, 0,
                    strengthOf(object.late)};
                if (object.castsShadow && !fullShadow && object.shadow > 0.0F) { shrunk[index].push_back(static_cast<uint32_t>(i)); }
                if (strengthOf(object.overlay) != 0) { overlaid[index].push_back(static_cast<uint32_t>(i)); }
                place(frame, i, object.model, glm::vec4(object.tint, object.emission));
                if (elsewhere && last.instance == object.instance) { moved[index].push_back(static_cast<uint32_t>(i)); }
                if (!slot.gpu || slot.mesh != object.mesh.get() || slot.material != object.material.get()) {
                    changed[index].push_back(static_cast<uint32_t>(i));
                }
                if (posed) { skinned[index].push_back(static_cast<uint32_t>(i)); }
            }
        });
        admitted = 0;
        size_t newcomers = 0;
        for (const auto& list : changed) {
            for (const auto i : list) { newcomers += !meshes.contains({objects[i].mesh.get(), objects[i].material.get()}); }
        }
        complete = complete || newcomers > 64;  // A whole new scene: nobody is watching yet.
        for (const auto& list : changed) {
            for (const auto i : list) {
                // One that was in sight and only changed its mesh may not vanish meanwhile.
                const bool seen = objectSlots[i].gpu && lastPlaces[i].instance == objects[i].instance;
                if (!complete && seen && !objects[i].palette && !admit(objects[i])) { continue; }  // Goes on as it was.
                if (!complete && !seen && !admit(objects[i])) {
                    objectSlots[i] = {};
                    draws.items[i].visible = false;
                    continue;
                }
                const auto& gpu = geometry(objects[i]);
                objectSlots[i] = {objects[i].mesh.get(), objects[i].material.get(), &gpu, gpu.draw};
                draws.items[i].mesh = gpu.draw;
            }
        }
        for (const auto& list : overlaid) {
            for (const auto i : list) {
                if (!draws.items[i].visible) { continue; }
                // The mesh blended over the object's own goes in as one more item.
                DrawObject other;
                other.mesh = objects[i].overlayMesh;
                other.material = objects[i].material;
                extras.push_back({objects[i].model, geometry(other).draw, true, false, false,
                    false, strengthOf(objects[i].overlay), 0});
                extraTints.emplace_back(objects[i].tint, objects[i].emission);
            }
        }
        for (const auto& list : shrunk) {
            for (const auto i : list) {
                if (!draws.items[i].visible) { continue; }
                // A fading shadow shrinks toward the foot of its object, which needs no dither pattern in the
                // map. A smaller copy that only casts draws it.
                const auto mesh = draws.items[i].mesh;
                const auto& bounds = draws.meshes[mesh];
                const auto foot = bounds.center - glm::vec3(0.0F, std::max(bounds.half.y, 0.0F), 0.0F);
                auto model = objects[i].model;
                model[3] += glm::vec4(glm::mat3(model) * (foot * (1.0F - objects[i].shadow)), 0.0F);
                for (int axis = 0; axis < 3; ++axis) { model[axis] *= objects[i].shadow; }
                extras.push_back({model, mesh, true, true, false, false, 0, 0});
                extraTints.emplace_back(objects[i].tint, 0.0F);
            }
        }
        lastExtras = extras.size();
        if (reserve(frame.instances, (objects.size() + extras.size() + 256) * sizeof(GpuInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            core::JobSystem::shared().parallelFor(chunks, [&](size_t index) {
                for (size_t i = index * chunk; i < std::min(objects.size(), (index + 1) * chunk); ++i) {
                    if (objects[i].visible) { place(frame, i, objects[i].model, glm::vec4(objects[i].tint, objects[i].emission)); }
                }
            });
        }
        for (const auto& list : skinned) {
            for (const auto i : list) {
                if (objectSlots[i].gpu && objectSlots[i].gpu->skin) { skinnedObjects.push_back(i); }
            }
        }
        for (const auto& list : moved) {
            for (const auto i : list) { noteMotion(i); }
        }
    }

    // Lists an object that moved by itself with its place in the last frame.
    void noteMotion(uint32_t index) {
        const auto& last = lastPlaces[index];
        const auto rows = glm::transpose(last.model);
        motions.push_back({{index, 0, 0, 0}, {rows[0], rows[1], rows[2]}});
        draws.items[index].motion = static_cast<uint32_t>(motions.size());
    }

    // The newest measured frame and its GPU time.
    std::pair<uint64_t, double> lastMeasured() const {
        for (auto sample = history.rbegin(); sample != history.rend(); ++sample) {
            if (sample->gpuMs > 0.0) { return {sample->frame, sample->gpuMs}; }
        }
        return {0, 0.0};
    }

    static uint8_t strengthOf(float fade) { return static_cast<uint8_t>(std::lround(std::clamp(fade, 0.0F, 1.0F) * 255.0F)); }

    // Adds the fading meshes and the simulation's behind the objects.
    void addExtras(Frame& frame, std::span<const GpuMeshDraw> simulated) {
        for (size_t i = 0; i < extras.size(); ++i) {
            place(frame, draws.items.size(), extras[i].model, extraTints[i]);
            draws.items.push_back(extras[i]);
        }
        if (draws.items.size() + simulated.size() > frame.instances->size() / sizeof(GpuInstance)) {
            throw std::runtime_error("The GPU simulation draws too many meshes");
        }
        for (const auto& source : simulated) {
            DrawMesh mesh;
            mesh.source = {source.positions.buffer, source.attributes.buffer, source.indices.buffer,
                source.positions.offset, source.attributes.offset, source.indices.offset, source.indexType, VK_NULL_HANDLE, false};
            mesh.indexCount = source.indexCount;
            if (source.bounds) {
                mesh.center = (source.bounds->minimum + source.bounds->maximum) * 0.5F;
                mesh.half = (source.bounds->maximum - source.bounds->minimum) * 0.5F;
            }
            place(frame, draws.items.size(), source.model, source.tintAndEmission);
            draws.items.push_back({source.model, static_cast<uint32_t>(draws.meshes.size()), true, source.castsShadow, false});
            draws.meshes.push_back(mesh);
        }
        frame.instances->flush();
    }

    // Uploads the requested passes' draws, the lights and, when it grew, the material table.
    void uploadPasses(Frame& frame, const ShadowFrame& shadowFrame) {
        constexpr VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        reserve(frame.visibleInstances, draws.visibleCount() * sizeof(uint32_t), storage);
        reserve(frame.drawCommands, draws.commandCount() * sizeof(VkDrawIndexedIndirectCommand),
            storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        draws.write(frame.visibleInstances->mapped(), frame.drawCommands->mapped());
        frame.visibleInstances->flush();
        frame.drawCommands->flush();
        if (tested.commandCount != 0) {
            reserve(frame.testedEntries, tested.entryCount * sizeof(uint32_t), storage);
            reserve(frame.testedBounds, tested.commandCount * sizeof(SceneDraws::TestedBounds), storage);
            const auto typed = []<typename T>(Buffer& buffer, size_t count, T*) {
                return std::span(reinterpret_cast<T*>(buffer.mapped().data()), count);
            };
            draws.writeTested(typed(*frame.testedEntries, tested.entryCount, static_cast<uint32_t*>(nullptr)),
                typed(*frame.testedBounds, tested.commandCount, static_cast<SceneDraws::TestedBounds*>(nullptr)));
            frame.testedEntries->flush();
            frame.testedBounds->flush();
        }
        // The uploaded light's cone.z carries the one-based first shadow slot instead of its request flag.
        for (auto& local : clusters.lights) { local.cone.z = 0.0F; }
        for (uint32_t slot = 0; slot < spotShadowCount; ++slot) {
            if (shadowFrame.spotLights[slot] == 0) { continue; }
            const auto at = std::ranges::lower_bound(clusters.sources, shadowFrame.spotLights[slot] - 1) - clusters.sources.begin();
            // Kept for the live probes alone.
            if (at == std::ssize(clusters.sources) || clusters.sources[static_cast<size_t>(at)] != shadowFrame.spotLights[slot] - 1) { continue; }
            auto& first = clusters.lights[static_cast<size_t>(at)].cone.z;
            if (first == 0.0F) { first = static_cast<float>(slot + 1); }
        }
        reserve(frame.motions, motions.size() * sizeof(Motion), storage);
        if (!motions.empty()) { frame.motions->write(std::as_bytes(std::span(motions))); }
        textures->bindMotions(frameIndex, frame.motions->handle);
        reserve(frame.lights, clusters.lights.size() * sizeof(LocalLight), storage);
        reserve(frame.lightCells, clusters.cells.size() * sizeof(uint32_t), storage);
        if (!clusters.lights.empty()) { frame.lights->write(std::as_bytes(std::span(clusters.lights))); }
        frame.lightCells->write(std::as_bytes(std::span(clusters.cells)));
        if (frame.materialVersion != materialVersion) {
            reserve(frame.materials, materialTable.size() * sizeof(GpuMaterial), storage);
            frame.materials->write(std::as_bytes(std::span(materialTable)));
            frame.materialVersion = materialVersion;
        }
        textures->bindScene(frameIndex, {frame.instances->handle, frame.visibleInstances->handle, frame.materials->handle,
            frame.lights->handle, frame.lightCells->handle});
    }

    // Recreates the frame's shadow maps whose size changed. The frame must not be in flight.
    void ensureShadowMaps(uint32_t index, const std::array<uint32_t, shadowMapCount>& sizes) {
        auto& frame = *frames[index];
        if (frame.shadowSizes == sizes) { return; }
        std::array<VkDescriptorImageInfo, shadowMapCount> descriptors{};
        for (uint32_t layer = 0; layer < shadowMapCount; ++layer) {
            auto& target = frame.shadows[layer];
            if (!target || frame.shadowSizes[layer] != sizes[layer]) {
                target = std::make_unique<Image>(device, VkExtent2D{sizes[layer], sizes[layer]}, depthFormat,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
                frame.recordedShadows[layer] = {};
                frame.staticShadows[layer].reset();
                frame.recordedStatic[layer] = {};
            }
            descriptors[layer] = {pointSampler, target->view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        }
        frame.shadowSizes = sizes;
        textures->bindShadows(index, descriptors);
    }

    // Picks the shadow maps to redraw and requests the passes over their casters. GPU simulation may write new
    // vertices into an otherwise identical buffer, so it disables caching. Skinning does the same, but only
    // for the maps an animated caster reaches; those keep a still-caster layer and redraw just the animated
    // casters over a copy of it.
    // The far maps redraw only every few frames, unless the camera (position, w 1) has left their middle; a
    // frame that keeps one also keeps the matrix it was drawn with.
    void planShadows(Frame& frame, ShadowFrame& shadows, glm::vec4 camera) {
        shadowWork.clear();
        frame.updatedShadowMaps = 0;
        for (uint32_t index = 0; index < shadowMapCount; ++index) {
            const bool spot = index >= cascadeCount && index < firstFarShadow;
            auto& previous = frame.recordedShadows[index];
            if (spot && !shadows.spotLights[index - cascadeCount] && previous.ready) { continue; }
            if (index == probeShadow && !probesThisFrame && previous.ready) { continue; }
            if (index >= firstFarShadow && index < probeShadow) {
                if (!shadows.farShadows && previous.ready) { continue; }
                const uint32_t map = index - firstFarShadow;
                // Every frame in flight has its own maps and they refresh in consecutive frames.
                const bool due = (nextTimeline / framesInFlight + map * 4U) % (8U << map) == 0;
                if (previous.ready && camera.w != 0.0F && !due) {
                    const auto place = glm::abs(glm::vec3(previous.projection * camera));
                    if (std::max(place.x, place.y) < 0.15F) {
                        shadows.farMatrices[map] = previous.projection;
                        continue;
                    }
                }
            }
            const auto& projection = shadows.matrix(index);
            const auto& casters = draws.layer(index);
            const bool animatedHere = casters.animatedCount > 0;
            if (!simulation && !animatedHere && previous.matches(projection, casters)) { continue; }
            previous = {projection, casters, false};
            ShadowWork work{index, {}, {}, {}};
            if (animatedHere && !simulation) {
                auto& still = frame.staticShadows[index];
                auto& recorded = frame.recordedStatic[index];
                if (!still) {
                    const uint32_t size = frame.shadowSizes[index];
                    still = std::make_unique<Image>(device, VkExtent2D{size, size}, depthFormat,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
                    recorded = {};
                }
                if (!recorded.matches(projection, casters)) {
                    work.still = draws.requestShadow(index, SceneDraws::Casters::still, projection, frame.shadowSizes[index]);
                    recorded = {projection, casters, true};  // This frame's resources are reused only after it completes.
                }
                work.animated = draws.requestShadow(index, SceneDraws::Casters::animated, projection, frame.shadowSizes[index]);
            } else {
                work.all = draws.requestShadow(index, SceneDraws::Casters::all, projection, frame.shadowSizes[index]);
            }
            // Maps with animated casters must be redrawn next frame, so they are never marked ready.
            if (!animatedHere) { frame.updatedShadowMaps |= 1U << index; }
            shadowWork.push_back(work);
        }
    }

    void recordShadows(const Frame& frame, const ShadowFrame& shadows, VkDescriptorSet descriptorSet) const {
        const auto cmd = frame.command;
        constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto depthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        // Draws one pass of a map's casters into target, clearing it first or keeping it.
        const auto draw = [&](const Image& target, uint32_t size, const glm::mat4& projection, bool clear, size_t pass) {
            const VkViewport viewport{0.0F, 0.0F, static_cast<float>(size), static_cast<float>(size), 0.0F, 1.0F};
            const VkRect2D area{{0, 0}, {size, size}};
            VkRenderingAttachmentInfo attachment{};
            attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            attachment.imageView = target.view;
            attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            attachment.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachment.clearValue.depthStencil = {1.0F, 0};
            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.layerCount = 1;
            rendering.renderArea = area;
            rendering.pDepthAttachment = &attachment;
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &area);
            vkCmdPushConstants(cmd, shadow->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(projection), &projection);
            drawPass(frame, draws.pass(pass), shadow->handle, shadow->masked);
            vkCmdEndRendering(cmd);
        };
        const auto toAttachment = [&](const Image& target) {
            imageBarrier(cmd, target.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                depthStages, depthAccess);
        };
        for (const auto& work : shadowWork) {
            const auto index = work.map;
            const auto& projection = shadows.matrix(index);
            const auto& target = *frame.shadows[index];
            const uint32_t size = frame.shadowSizes[index];
            if (work.animated) {
                const auto& still = *frame.staticShadows[index];
                if (work.still) {
                    toAttachment(still);
                    draw(still, size, projection, true, *work.still);
                    imageBarrier(cmd, still.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                }
                imageBarrier(cmd, target.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                region.dstSubresource = region.srcSubresource;
                region.extent = {size, size, 1};
                vkCmdCopyImage(cmd, still.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target.handle,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                imageBarrier(cmd, target.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, depthStages, depthAccess);
                draw(target, size, projection, false, *work.animated);
            } else {
                toAttachment(target);
                draw(target, size, projection, true, *work.all);
            }
            imageBarrier(cmd, target.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
    }

    void timestamp(const Frame& frame, uint32_t index) const {
        if (frame.timestamps != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(frame.command, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, frame.timestamps, index);
        }
        // What begins here, should the device be lost.
        constexpr std::array<const char*, timestampCount> parts{"simulation", "shadows", "sky", "probes", "particles", "fog",
            "depth", "clouds", "reflections", "ambient light", "resolve and bloom", "post", "end of the frame"};
        device.mark(frame.command, parts[index]);
    }

    // The part of the screen that some of the interface's draws can touch, with a margin.
    static VkRect2D areaOf(std::span<const UiCommand> draws, VkExtent2D extent, int margin = 0) {
        const int width = static_cast<int>(extent.width), height = static_cast<int>(extent.height);
        std::array<int, 4> box{width, height, 0, 0};
        for (const auto& draw : draws) {
            if (draw.box[0] >= draw.box[2] || draw.box[1] >= draw.box[3]) { continue; }
            box = {std::min(box[0], draw.box[0]), std::min(box[1], draw.box[1]), std::max(box[2], draw.box[2]), std::max(box[3], draw.box[3])};
        }
        const int left = std::clamp(box[0] - margin, 0, width - 1), top = std::clamp(box[1] - margin, 0, height - 1);
        const int right = std::clamp(box[2] + margin, left + 1, width), bottom = std::clamp(box[3] + margin, top + 1, height);
        return {{left, top}, {static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top)}};
    }

    // Where glass can look, and so where it needs the scene blurred. A level of the blur reaches a few of its texels around.
    static VkRect2D glassArea(std::span<const UiCommand> draws, VkExtent2D extent) {
        std::vector<UiCommand> sheets;
        float reach = 0.0F;
        for (const auto& draw : draws) {
            const bool liquid = draw.fill == ui::Fill::liquid;
            if (!liquid && draw.fill != ui::Fill::glass) { continue; }
            const float level = std::ceil(std::max(std::log2(std::max(liquid ? draw.shape.w : draw.shape.x, 0.01F) / 0.75F) - 1.0F, 0.0F)) + 1.0F;
            reach = std::max(reach, 10.0F * std::exp2(level + 1.0F) + (liquid ? 2.4F * draw.light.x : 0.0F));
            sheets.push_back(draw);
        }
        return areaOf(sheets, extent, static_cast<int>(std::min(reach, 4096.0F)));
    }

    // The finished scene without the interface, or with as much of it as has been drawn, blurred in steps for glass to show.
    // Only the area is made; with the interface, the rest keeps what the last call left.
    void recordBackdrop(const Frame& frame, VkDescriptorSet descriptorSet, PostConstants controls,
        bool withUi, const VkRect2D& area) const {
        const auto cmd = frame.command;
        const auto& sharp = frame.backdrop->resolved();
        imageBarrier(cmd, sharp.handle, VK_IMAGE_ASPECT_COLOR_BIT, withUi ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
        VkRenderingAttachmentInfo color{};
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = sharp.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering.renderArea = area;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        controls.includeUi = withUi ? 1 : 0;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->composeBackdrop);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->layout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdSetScissor(cmd, 0, 1, &area);
        vkCmdPushConstants(cmd, post->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(controls), &controls);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, sharp.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        const BloomTargets::Part part{area, withUi};
        frame.backdrop->downsample(cmd, post->bloom, post->bloomLayout, false, &part);
    }

    void recordOverlay(const Frame& frame, VkExtent2D extent, VkDescriptorSet descriptorSet,
        std::span<const UiCommand> overlayDraws, const PostConstants& controls) const {
        const auto cmd = frame.command;
        if (smoothOverlay) {
            imageBarrier(cmd, frame.overlayCoverage->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
        }
        imageBarrier(cmd, frame.overlay->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
        VkRenderingAttachmentInfo color{};
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = frame.overlay->view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (smoothOverlay) {
            color.imageView = frame.overlayCoverage->view;
            color.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            color.resolveImageView = frame.overlay->view;
            color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkRenderingInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering.renderArea = {{0, 0}, extent};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        // Liquid glass looks at the interface beneath it: the drawing pauses for each picture of that.
        if (smoothOverlay && std::ranges::any_of(overlayDraws, &UiCommand::look)) { color.storeOp = VK_ATTACHMENT_STORE_OP_STORE; }
        VkPipeline bound = VK_NULL_HANDLE;
        const auto start = [&] {
            vkCmdBeginRendering(cmd, &rendering);
            bound = VK_NULL_HANDLE;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->overlayLayout, 0, 1,
                &descriptorSet, 0, nullptr);
            constexpr VkDeviceSize zero = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &frame.uiVertices->handle, &zero);
            vkCmdBindIndexBuffer(cmd, frame.uiIndices->handle, 0, VK_INDEX_TYPE_UINT32);
        };
        start();
        const glm::vec2 size{static_cast<float>(extent.width), static_cast<float>(extent.height)};
        const auto common = [](const VkRect2D& a, const VkRect2D& b) {
            const int left = std::max(a.offset.x, b.offset.x), top = std::max(a.offset.y, b.offset.y);
            const int right = std::min(a.offset.x + static_cast<int>(a.extent.width), b.offset.x + static_cast<int>(b.extent.width));
            const int bottom = std::min(a.offset.y + static_cast<int>(a.extent.height), b.offset.y + static_cast<int>(b.extent.height));
            return VkRect2D{{left, top}, {static_cast<uint32_t>(std::max(right - left, 0)), static_cast<uint32_t>(std::max(bottom - top, 0))}};
        };
        size_t pictured = 0;  // Draws in the last picture taken for liquid glass.
        for (size_t index = 0; index < overlayDraws.size(); ++index) {
            const auto& batch = overlayDraws[index];
            if (batch.look) {
                vkCmdEndRendering(cmd);
                imageBarrier(cmd, frame.overlay->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                recordBackdrop(frame, descriptorSet, controls, true, areaOf(overlayDraws.subspan(pictured, index - pictured), extent));
                pictured = index;
                imageBarrier(cmd, frame.overlay->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                        | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
                if (smoothOverlay) {
                    imageBarrier(cmd, frame.overlayCoverage->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
                }
                color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                // Until the next picture only these pixels change.
                size_t next = index + 1;
                while (next < overlayDraws.size() && !overlayDraws[next].look) { ++next; }
                rendering.renderArea = areaOf(overlayDraws.subspan(index, next - index), extent);
                start();
            }
            const auto pipeline = batch.fill == ui::Fill::glass ? post->glassOverlay
                : smoothOverlay ? post->smoothOverlay : post->overlay;
            if (pipeline != bound) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                bound = pipeline;
            }
            const UiConstants constants{size, batch.texture, static_cast<uint32_t>(batch.fill), batch.shape, batch.light, batch.tint};
            const auto scissor = common(batch.scissor, rendering.renderArea);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdPushConstants(cmd, post->overlayLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(constants), &constants);
            vkCmdDrawIndexed(cmd, batch.count, 1, batch.start, 0, 0);
        }
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, frame.overlay->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // Records where the surface of each pixel was last frame, for objects that moved by themselves. The
    // temporal pass works out the rest from the camera alone.
    void recordMotion(const Frame& frame, VkRenderingInfo rendering, VkRenderingAttachmentInfo depth, const MeshPipeline& pipeline) const {
        const auto cmd = frame.command;
        constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, frame.motion->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        auto target = *rendering.pColorAttachments;
        target.imageView = frame.motion->view;
        target.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // What sways in the wind is in it already.
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &target;
        rendering.pDepthAttachment = &depth;
        vkCmdBeginRendering(cmd, &rendering);
        const auto& moved = draws.pass(motionPass);
        if (!moved.groups.empty()) { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.motion); }
        for (const auto& group : moved.groups) {
            const auto& source = group.source;
            const std::array buffers{source.positions, source.previous ? source.previous : source.positions, source.attributes};
            const std::array offsets{source.positionOffset, source.previous ? VkDeviceSize{0} : source.positionOffset, source.attributeOffset};
            vkCmdBindVertexBuffers(cmd, 0, static_cast<uint32_t>(buffers.size()), buffers.data(), offsets.data());
            vkCmdBindIndexBuffer(cmd, source.indices, source.indexOffset, source.indexType);
            vkCmdDrawIndexedIndirect(cmd, frame.drawCommands->handle,
                group.firstCommand * sizeof(VkDrawIndexedIndirectCommand), group.commandCount, sizeof(VkDrawIndexedIndirectCommand));
        }
        drawCalls += static_cast<uint32_t>(moved.commands.size());
        drawnTriangles += moved.triangles;
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, frame.motion->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // Blends objects near their draw distance over the finished scene: what shows through them, the sky
    // included, only exists now.
    void recordLate(const Frame& frame, VkRenderingInfo rendering, VkRenderingAttachmentInfo depth,
        const MeshPipeline& pipeline, VkDescriptorSet descriptorSet) const {
        const auto cmd = frame.command;
        constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto depthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        constexpr auto readers = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, depthStages, depthAccess);
        imageBarrier(cmd, frame.bloom->resolved().handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        auto color = *rendering.pColorAttachments;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = &depth;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout, 0, 1, &descriptorSet, 0, nullptr);
        const auto& fading = draws.pass(latePass);
        if (layeredGlass) {
            drawPass(frame, fading, pipeline.lateLayers, pipeline.lateLayers);
        } else {
            drawPass(frame, fading, pipeline.late.depth, pipeline.late.maskedDepth);
            drawPass(frame, fading, pipeline.late.color, pipeline.late.color);
        }
        drawPass(frame, draws.pass(overlayPass), pipeline.overlaySky, pipeline.overlaySky);
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    void record(Frame& frame, VkExtent2D extent, const MeshPipeline& pipeline,
        const SceneDraws::Pass& scene, VkImage image, VkImageView view,
        VkDescriptorSet descriptorSet,
        bool copy, const PostConstants& controls, const MeteringConstants& metering,
        const ShadowFrame& shadows, bool rebuildSky, bool clouds, bool particles,
        std::span<const UiCommand> overlayDraws, std::span<const ComputeDispatch> simulationDispatches) const {
        check(vkResetCommandPool(device.logical, frame.pool, 0), "reset frame command pool");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        const auto cmd = frame.command;
        check(vkBeginCommandBuffer(cmd, &begin), "begin frame commands");
        if (frame.timestamps != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd, frame.timestamps, 0, timestampCount);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, frame.timestamps, 0);
        }
        device.mark(cmd, "simulation");
        frame.staging = uploads->record(cmd);
        if (!skinnedObjects.empty()) {
            // The frame before may still read the vertices that skinning now overwrites as its last positions.
            VkMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            VkDependencyInfo dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }
        for (const auto& dispatch : simulationDispatches) {
            dispatchCompute(cmd, dispatch);
        }
        timestamp(frame, 1);
        recordShadows(frame, shadows, descriptorSet);
        timestamp(frame, 2);
        if (rebuildSky) {
            constexpr auto readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            imageBarrier(cmd, frame.sky->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                frame.skyReady ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, frame.skyReady ? readers : VK_PIPELINE_STAGE_2_NONE,
                frame.skyReady ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->sky);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdDispatch(cmd, (skyExtent.width + 7) / 8, (skyExtent.height + 7) / 8, 1);
            imageBarrier(cmd, frame.sky->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        timestamp(frame, 3);
        if (probesThisFrame) {
            liveProbes->record(cmd, descriptorSet, frameIndex, [&](size_t face, VkPipeline pipelineHandle) {
                drawPass(frame, draws.pass(facePasses[face]), pipelineHandle, pipelineHandle);
            });
        }
        timestamp(frame, 4);
        if (particles) {
            const std::array outputs{
                ComputeOutput{{frame.particles->handle}, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                ComputeOutput{{frame.indirect->handle}, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT}
            };
            dispatchCompute(cmd, {post->simulateParticles, post->layout, std::span(&descriptorSet, 1), {2, 1, 1}, outputs});
        }
        timestamp(frame, 5);
        if (foggyAir) { volumetrics->record(cmd, descriptorSet, recordTemporal); }
        timestamp(frame, 6);
        for (const auto attachment : {frame.hdr->handle, frame.normal->handle, frame.motion->handle}) {
            imageBarrier(cmd, attachment, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        }
        // The frame before may still be reading this depth as its history: wait for that read.
        imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo color{};
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = frame.hdr->view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = background(hdrFormat);
        // Marks pixels without an opaque surface. Probe captures expect one there.
        if (controls.debug == static_cast<uint32_t>(View::color)) { color.clearValue.color.float32[3] = -1.0F; }
        if (reflectsScreen) { frame.targets->reflections->begin(cmd); }
        auto normal = color;
        normal.imageView = frame.normal->view;
        normal.clearValue.color = {};
        auto motion = color;
        motion.imageView = frame.motion->view;
        motion.clearValue.color = {{100.0F, 100.0F, 0.0F, 0.0F}};  // Far off the screen: did not move.
        const std::array attachments{color, normal, motion};
        VkRenderingAttachmentInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth.imageView = frame.depth->view;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {1.0F, 0};
        VkRenderingInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        // The scene has its own resolution; from the temporal pass on it is the output's.
        const VkExtent2D inner = frame.renderExtent;
        rendering.renderArea = {{0, 0}, inner};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = static_cast<uint32_t>(attachments.size());
        rendering.pColorAttachments = attachments.data();
        rendering.pDepthAttachment = &depth;

        const auto viewportOf = [](VkExtent2D size) {
            return VkViewport{0.0F, 0.0F, static_cast<float>(size.width), static_cast<float>(size.height), 0.0F, 1.0F};
        };
        const auto viewport = viewportOf(inner);
        const VkRect2D scissor{{0, 0}, inner};
        if (pipeline.prepass != VK_NULL_HANDLE) {
            // Depth first, so the lighting shader below runs only for the visible surface of each pixel.
            auto depthOnly = rendering;
            depthOnly.colorAttachmentCount = 0;
            depthOnly.pColorAttachments = nullptr;
            if (tested.commandCount != 0) { occlusion->recordEarly(cmd, frameIndex); }
            vkCmdBeginRendering(cmd, &depthOnly);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout, 0, 1,
                &descriptorSet, 0, nullptr);
            drawPass(frame, scene, pipeline.prepass, pipeline.maskedPrepass, tested.early);
            vkCmdEndRendering(cmd);
            constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (tested.commandCount != 0) {
                // What the first part left uncovered decides which of the rest to add.
                imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                device.mark(cmd, "occlusion");
                occlusion->recordLate(cmd, frameIndex, occlusionView);
                device.mark(cmd, "late depth");
                imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE, depthStages,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
                vkCmdBeginRendering(cmd, &depthOnly);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout, 0, 1, &descriptorSet, 0, nullptr);
                drawPass(frame, scene, pipeline.prepass, pipeline.maskedPrepass, tested.late);
                vkCmdEndRendering(cmd);
                imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            }
        }
        const bool grass = grassInView && pipeline.prepass != VK_NULL_HANDLE;
        if (grass) {
            device.mark(cmd, "grass growing");
            grassPass->grow(cmd, descriptorSet, frameIndex);
            device.mark(cmd, "grass depth");
            auto depthOnly = rendering;
            depthOnly.colorAttachmentCount = 0;
            depthOnly.pColorAttachments = nullptr;
            vkCmdBeginRendering(cmd, &depthOnly);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            grassPass->record(cmd, descriptorSet, frameIndex, true);
            vkCmdEndRendering(cmd);
            constexpr auto stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                stages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, stages,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            drawnTriangles += grassPass->triangles();
        }
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        if (grass) {
            device.mark(cmd, "grass");
            grassPass->record(cmd, descriptorSet, frameIndex, false);
        }
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout, 0, 1,
            &descriptorSet, 0, nullptr);
        device.mark(cmd, "surfaces");
        drawPass(frame, scene, pipeline.handle, pipeline.handle, tested.early);
        if (tested.commandCount != 0) { drawPass(frame, scene, pipeline.handle, pipeline.handle, tested.late); }
        if (pipeline.overlay.color != VK_NULL_HANDLE) {
            const auto& fading = draws.pass(overlayPass);
            drawPass(frame, fading, pipeline.overlay.depth, pipeline.overlay.maskedDepth);
            drawPass(frame, fading, pipeline.overlay.color, pipeline.overlay.color);
        }
        vkCmdEndRendering(cmd);
        if (recordTemporal) { recordMotion(frame, rendering, depth, pipeline); }

        if (particles) {
            imageBarrier(cmd, frame.hdr->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            constexpr auto depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &color;
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->drawParticles);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdDrawIndirect(cmd, frame.indirect->handle, 0, 1, sizeof(VkDrawIndirectCommand));
            vkCmdEndRendering(cmd);
        }
        imageBarrier(cmd, frame.depth->handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        timestamp(frame, 7);
        if (clouds) {
            imageBarrier(cmd, frame.cloud->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                frame.cloudReady ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, frame.cloudReady
                    ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
                frame.cloudReady ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->clouds);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdDispatch(cmd, (frame.cloudExtent.width + 7) / 8, (frame.cloudExtent.height + 7) / 8, 1);
            imageBarrier(cmd, frame.cloud->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        timestamp(frame, 8);
        if (waterFieldThisFrame || !waterFieldInitialized) {
            // Evaluate the water surface once per texel around the camera instead of dozens of times per
            // pixel in the march. Last frame's water reads came earlier in queue order.
            for (const auto* field : {waterHeights.get(), waterBreakers.get()})
                imageBarrier(cmd, field->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                    waterFieldInitialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    waterFieldInitialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
                    waterFieldInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            waterFieldInitialized = true;
            if (waterFieldThisFrame) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->waterField);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->layout, 0, 1, &descriptorSet, 0, nullptr);
                vkCmdDispatch(cmd, 512 / 8, 512 / 8, 9);
            }
            for (const auto* field : {waterHeights.get(), waterBreakers.get()})
                imageBarrier(cmd, field->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }

        for (const auto attachment : {frame.hdr->handle, frame.normal->handle}) {
            imageBarrier(cmd, attachment, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        if (reflectsScreen) { screenReflections->record(cmd, descriptorSet, *frame.targets->reflections, *frame.hdr); }
        timestamp(frame, 9);
        if (ambientThisFrame != 0) { ambient->record(cmd, descriptorSet, *frame.targets->ambient, ambientThisFrame == 2); }
        timestamp(frame, 10);
        if (controls.debug == static_cast<uint32_t>(View::color)) {
            const auto& resolved = frame.bloom->resolved();
            imageBarrier(cmd, resolved.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            auto resolvedAttachment = color;
            resolvedAttachment.imageView = resolved.view;
            resolvedAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            auto resolve = rendering;
            resolve.colorAttachmentCount = 1;
            resolve.pColorAttachments = &resolvedAttachment;
            resolve.pDepthAttachment = nullptr;
            vkCmdBeginRendering(cmd, &resolve);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, waterThisFrame ? resolveWater : post->resolveHdr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdPushConstants(cmd, post->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(controls), &controls);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            if (blendLate) { recordLate(frame, resolve, depth, pipeline, descriptorSet); }
            imageBarrier(cmd, resolved.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            if (controls.controls.z > 0.0F) { frame.bloom->downsample(cmd, post->bloom, post->bloomLayout); }
        }
        timestamp(frame, 11);
        const bool measureExposure = controls.controls.y > 0.5F && controls.debug == static_cast<uint32_t>(View::color);
        if (measureExposure) {
            // Eye adaptation starts from the last metered exposure, which lives in another frame slot's buffer:
            // carry it into this slot's buffer first. Queue order makes the earlier slot's write visible here.
            const bool adapt = metering.adaptationSeconds > 0.0F && adaptedExposure != VK_NULL_HANDLE;
            // The following frame may still be copying out of this slot's buffer (frames in flight overlap),
            // so wait for earlier copies and reads before writing it here.
            bufferBarrier(cmd, frame.exposure->handle,
                VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE);
            if (adapt && adaptedExposure != frame.exposure->handle) {
                bufferBarrier(cmd, adaptedExposure, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                const VkBufferCopy carried{0, 0, sizeof(float)};
                vkCmdCopyBuffer(cmd, adaptedExposure, frame.exposure->handle, 1, &carried);
                bufferBarrier(cmd, frame.exposure->handle, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
            MeteringConstants pushed = metering;
            if (!adapt) {
                pushed.adaptationSeconds = 0.0F;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->compute);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdPushConstants(cmd, post->layout, VK_SHADER_STAGE_COMPUTE_BIT, meteringPushOffset, sizeof(pushed), &pushed);
            vkCmdDispatch(cmd, 1, 1, 1);
            bufferBarrier(cmd, frame.exposure->handle, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                    | (copy ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_NONE),
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | (copy ? VK_ACCESS_2_TRANSFER_READ_BIT : VK_ACCESS_2_NONE));
            adaptedExposure = frame.exposure->handle;
        }

        imageBarrier(cmd, frame.filmic->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        color.imageView = frame.filmic->view;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = nullptr;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->graphics);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->layout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdPushConstants(cmd, post->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(controls), &controls);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, frame.filmic->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        const auto outputViewport = viewportOf(extent);
        const VkRect2D outputScissor{{0, 0}, extent};
        vkCmdSetViewport(cmd, 0, 1, &outputViewport);
        vkCmdSetScissor(cmd, 0, 1, &outputScissor);
        rendering.renderArea = outputScissor;
        if (recordTemporal) {
            // The other frame may still be reading this image as its history: wait for that read.
            imageBarrier(cmd, frame.temporal->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            color.imageView = frame.temporal->view;
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->temporal);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            imageBarrier(cmd, frame.temporal->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        if (!overlayDraws.empty()) {
            if (frame.samplesBackdrop.value_or(false)) {
                // What the scene will look like on screen, which the glass then shows blurred.
                // The pass has the interface's image bound, although it leaves it out.
                imageBarrier(cmd, frame.overlay->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                recordBackdrop(frame, descriptorSet, controls, false, glassArea(overlayDraws, extent));
            }
            recordOverlay(frame, extent, descriptorSet, overlayDraws, controls);
            vkCmdSetScissor(cmd, 0, 1, &outputScissor);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->layout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdPushConstants(cmd, post->layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(controls), &controls);
        }
        imageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            windowed() ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        color.imageView = view;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post->compose);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        if (windowed()) {
            imageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
        } else if (copy && controls.debug == static_cast<uint32_t>(View::probe)) {
            imageBarrier(cmd, frame.hdr->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                    | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyImageToBuffer(cmd, frame.hdr->handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                frame.readback->handle, 1, &region);
            bufferBarrier(cmd, frame.readback->handle, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        } else if (copy) {
            imageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, frame.readback->handle, 1, &region);
            if (measureExposure) {
                const VkBufferCopy gain{0, colorBytes(extent), sizeof(float)};
                vkCmdCopyBuffer(cmd, frame.exposure->handle, frame.readback->handle, 1, &gain);
            }
            bufferBarrier(cmd, frame.readback->handle, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        }
        timestamp(frame, 12);
        check(vkEndCommandBuffer(cmd), "end frame commands");
    }

    void submit(Frame& frame, VkSemaphore present) {
        VkCommandBufferSubmitInfo command{};
        command.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        command.commandBuffer = frame.command;
        VkSemaphoreSubmitInfo acquire{};
        acquire.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        acquire.semaphore = frame.imageAvailable;
        acquire.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        std::array<VkSemaphoreSubmitInfo, 2> signals{};
        for (auto& signal : signals) {
            signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }
        signals[0].semaphore = timeline;
        signals[0].value = ++nextTimeline;
        signals[1].semaphore = present;
        VkSubmitInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        info.waitSemaphoreInfoCount = windowed() ? 1U : 0U;
        info.pWaitSemaphoreInfos = &acquire;
        info.commandBufferInfoCount = 1;
        info.pCommandBufferInfos = &command;
        info.signalSemaphoreInfoCount = windowed() ? 2U : 1U;
        info.pSignalSemaphoreInfos = signals.data();
        check(vkQueueSubmit2(device.graphicsQueue, 1, &info, VK_NULL_HANDLE), "submit graphics frame");
        frame.submitted = nextTimeline;
    }

    Device device;
    std::deque<FrameTiming> history;
    double blockedMs = 0.0;  // The last frame's time waiting on the GPU or the swapchain.

private:
    struct InitialState {};
    State(RendererConfig config, InitialState)
        : device({config.validation, config.extensions, config.createSurface}),
          bloomDescriptors(device), shaders(std::move(config.shaders)), depthFormat(device.depthFormat()),
          simulation(config.createSimulation ? config.createSimulation(device, shaders, framesInFlight) : nullptr) {}

    BloomLayout bloomDescriptors;
    std::filesystem::path shaders;
    VkFormat depthFormat;
    std::unique_ptr<GpuSimulation> simulation;
    std::unique_ptr<Skinner> skinner;
    std::unique_ptr<Occlusion> occlusion;
    std::unique_ptr<Ambient> ambient;
    std::unique_ptr<Reflections> screenReflections;
    std::unique_ptr<GrassPass> grassPass;
    bool grassInView = false;
    std::unique_ptr<MeshPipeline> glossyPipeline;  // For View::color with screen-space reflections.
    std::unique_ptr<Volumetrics> volumetrics;
    bool foggyAir = false;
    bool reflectsScreen = false;
    std::unique_ptr<LiveProbes> liveProbes;
    std::shared_ptr<const assets::ProbeVolume> liveStart;  // The bake they started from.
    glm::uvec2 liveSlots{0};                               // Of their textures.
    std::vector<glm::vec3> probePoints;
    std::vector<size_t> facePasses;
    uint64_t probeScene = 0;  // surroundings(), when last looked at.
    bool probesThisFrame = false;
    bool settling = false;
    std::optional<SkyLight> skyMade;  // Light of the living sky and what it was worked out for.
    SkyInput skyMadeFor{};
    SunGrid sunGrid;
    int ambientThisFrame = 0;  // 0: none, 1: occlusion, 2: bounced light too.
    ShadowSlots shadowSlots;
    // An object that moved by itself and where it was: shaders/mesh/motion.vert declares the same layout.
    struct Motion {
        glm::uvec4 item;
        std::array<glm::vec4, 3> rows;
    };
    std::vector<Motion> motions;
    struct Place {
        glm::mat4 model{1.0F};
        uint64_t instance = ~uint64_t{0};
    };
    std::vector<Place> lastPlaces;  // Of every object, last frame.
    LightClusters clusters;
    std::vector<float> shadowStrengths;
    std::vector<uint8_t> lightsInView;
    SceneDraws::Tested tested;     // The camera's draws when the GPU tests them for occlusion.
    glm::mat4 occlusionView{1.0F};
    SceneDraws draws;
    uint32_t poolMeshes = 0;  // The first entries of draws.meshes are uploaded geometry; the rest last one frame.
    uint64_t meshSerial = 0;
    std::unique_ptr<UploadQueue> uploads;
    std::unique_ptr<GeometryPool> pool;
    std::vector<GpuMaterial> materialTable;
    uint64_t materialVersion = 1;
    std::unordered_map<size_t, std::vector<uint32_t>> freeMaterials;  // Released ranges by their length.
    std::vector<uint32_t> freeDraws;                                  // Released entries of draws.meshes.
    struct Retired {
        uint64_t frame = 0;
        std::vector<GeometryPool::Place> places;
        std::vector<std::unique_ptr<Image>> images;
        std::vector<std::unique_ptr<Buffer>> buffers;
    };
    std::deque<Retired> graveyard;
    uint64_t drawnFrames = 0;
    struct ObjectSlot {
        const assets::Mesh* mesh = nullptr;
        const assets::Material* material = nullptr;
        const GpuGeometry* gpu = nullptr;
        uint32_t draw = 0;
    };
    std::vector<ObjectSlot> objectSlots;  // What each object drew last time.
    std::vector<uint32_t> skinnedObjects;
    std::vector<SceneDraws::Item> extras;      // Meshes blended over an object's own.
    std::vector<glm::vec4> extraTints;
    size_t lastExtras = 0;  // How many there were, to make room before counting.
    std::vector<std::vector<uint32_t>> displaced;  // Objects whose lastPlaces are out of date.
    size_t overlayPass = 0;
    bool smoothOverlay = false;  // Whether this frame's interface is multisampled.
    size_t latePass = 0;
    size_t motionPass = 0;
    DynamicResolution dynamicResolution;
    uint64_t measuredFrame = 0;
    bool blendLate = false;
    bool layeredGlass = false;
    static std::filesystem::path cacheFolder(const char* name) {
        const auto folder = render::cacheFolder();
        return folder.empty() ? folder : folder / name;
    }
    size_t admitted = 0;  // Bytes sent for newcomers this frame.
    LevelBuilder levelBuilder{cacheFolder("levels")};
    TextureCompressor textureCompressor{cacheFolder("textures")};
    std::unordered_map<const assets::Mesh*, MeshLevels> meshLevels;
    std::vector<ShadowWork> shadowWork;
    VkFormat pipelineFormat = VK_FORMAT_UNDEFINED;
    VkSemaphore timeline = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkSampler pointSampler = VK_NULL_HANDLE;
    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler bloomSampler = VK_NULL_HANDLE;
    VkSampler environmentSampler = VK_NULL_HANDLE;
    VkSampler materialSampler = VK_NULL_HANDLE;
    VkSampler cloudSampler = VK_NULL_HANDLE;
    std::unique_ptr<Image> cloudNoise;
    // Physically simulated clouds: the solver and a ring of uploaded
    // extinction volumes (frames in flight may still sample older ones).
    atmosphere::Convection* convection = nullptr;   // owned by the runtime
    std::array<std::unique_ptr<Image>, 3> cloudFields;
    // Cached water surface around the camera (post/water_field.comp): nine 512 x 512 height levels and four
    // breaker levels, each stacked as tiles of a vertical atlas. Kept in the general layout.
    std::unique_ptr<Image> waterHeights;
    std::unique_ptr<Image> waterBreakers;
    mutable bool waterFieldInitialized = false;
    bool waterFieldThisFrame = false;
    VkPipeline resolveWater = VK_NULL_HANDLE;
    bool waterThisFrame = false;
    mutable uint32_t drawCalls = 0;
    mutable uint64_t drawnTriangles = 0;
    uint32_t cloudFieldSlot = 0;
    uint64_t cloudFieldVersion = 0;   // source state uploaded last
    uint64_t cloudUploads = 0;        // renderer-wide upload serial for descriptor updates
    atmosphere::Convection::Field cloudPrevious, cloudCurrent;
    std::unique_ptr<Image> fallback;
    std::unique_ptr<Image> lutFallback;
    std::unique_ptr<Image> lutTexture;
    std::shared_ptr<const assets::ColorLut> lutSource;
    std::unique_ptr<Image> checker;
    std::unique_ptr<TextureTable> textures;
    std::shared_ptr<const assets::Mesh> materialCube;
    std::unique_ptr<Image> brdf;
    uint32_t brdfSlot = 0;
    std::unique_ptr<Image> skinDetail;  // Shared pore and micro-relief tile for skin materials.
    uint32_t skinDetailSlot = 0;
    // Yarn relief tiles for fabric materials, indexed by assets::Material::Weave (none has no tile).
    std::array<std::unique_ptr<Image>, 8> fabricDetail;
    std::array<uint32_t, 8> fabricDetailSlots{};
    struct GeometryKey {
        const assets::Mesh* mesh;
        const assets::Material* material;
        bool operator==(const GeometryKey&) const = default;
    };
    struct GeometryHash {
        size_t operator()(const GeometryKey& key) const {
            const auto mesh = std::hash<const assets::Mesh*>{}(key.mesh);
            return mesh ^ (std::hash<const assets::Material*>{}(key.material) << 1);
        }
    };
    struct UploadedTexture {
        std::shared_ptr<assets::Image> source;
        std::unique_ptr<Image> image;
        uint32_t slot;
    };
    std::unordered_map<GeometryKey, GpuGeometry, GeometryHash> meshes;
    std::unordered_map<GeometryKey, Preparing, GeometryHash> preparing;  // Newcomers other threads are getting ready.

    std::array<std::unordered_map<const assets::Image*, UploadedTexture>, 4> uploadedTextures;  // By TextureKind.
    std::array<std::unordered_map<const assets::Environment*, GpuEnvironment>, 2> environmentCache;
    std::array<std::unique_ptr<MeshPipeline>, viewCount> pipelines;
    GpuProbes probes;
    std::array<GpuReflection, maximumReflections> reflections;
    std::unique_ptr<PostPipeline> post;
    std::unique_ptr<ShadowPipeline> shadow;
    std::unique_ptr<Swapchain> swapchain;
    std::array<std::unique_ptr<Frame>, framesInFlight> frames;
    Frame* previousCloud = nullptr;
    Frame* previousTemporal = nullptr;
    glm::mat4 previousSteadyViewProjection{1.0F};
    glm::vec3 previousTemporalEye{0.0F};
    uint32_t temporalFrame = 0;
    bool recordTemporal = false;
    glm::mat4 previousViewProjection{1.0F};
    glm::vec3 previousEye{};
    glm::vec3 previousDirection{};
    glm::vec3 previousCloudShape{};
    glm::vec3 previousCloudSun{};
    glm::vec3 previousCloudLight{};
    glm::vec2 gustsCame{0.0F};
    float previousCloudTime{};
    VkExtent2D swapchainRequest{};
    bool recreate = false;
    uint64_t nextTimeline = 0;
    uint32_t frameIndex = 0;
    // The exposure buffer of the last frame that metered, for eye adaptation; mutable because record() is const.
    mutable VkBuffer adaptedExposure = VK_NULL_HANDLE;
};

Renderer::Renderer(RendererConfig config) : state_(std::make_unique<State>(std::move(config))) {}
Renderer::~Renderer() = default;

RenderedFrame Renderer::draw(VkExtent2D extent, float angle, bool readback, bool antiAliasing) {
    DrawObject cube;
    cube.model = glm::rotate(glm::mat4(1.0F), angle, glm::vec3(0, 1, 0));
    ColorSettings color;
    color.antiAliasing = antiAliasing;
    return drawScene(extent, {}, {}, std::span(&cube, 1), View::color, readback, color);
}

RenderedFrame Renderer::drawScene(VkExtent2D extent, const CameraView& camera, const SceneLight& light,
    std::span<const DrawObject> objects, View view, bool readback, const ColorSettings& color) {
    return state_->draw(extent, camera, light, objects, view, readback, color);
}

void Renderer::reloadShaders(std::filesystem::path replacement) {
    state_->reload(std::move(replacement));
}

std::vector<FrameTiming> Renderer::timings() const {
    return {state_->history.begin(), state_->history.end()};
}

double Renderer::lastBlockedMs() const {
    return state_->blockedMs;
}

double Renderer::lastGpuMs() const {
    return state_->lastMeasured().second;
}

void Renderer::release(std::vector<std::shared_ptr<const assets::Mesh>> meshes) { state_->release(std::move(meshes)); }

void Renderer::finishLevels() {
    state_->adoptLevels(true);
    state_->adoptTextures(true);
}

void Renderer::waitIdle() const {
    check(vkDeviceWaitIdle(state_->device.logical), "wait for renderer");
}

std::string_view Renderer::deviceName() const {
    return state_->device.properties.deviceName;
}

ValidationStats Renderer::validationStats() const {
    return {state_->device.validationWarnings.load(), state_->device.validationErrors.load()};
}

} // namespace engine::render

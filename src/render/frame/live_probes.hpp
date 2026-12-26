#pragma once

#include "render/frame/renderer.hpp"
#include "render/vulkan/resources.hpp"

#include <glm/mat4x4.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace engine::render {

class UploadQueue;

// Probe textures pack this many probes per row.
inline constexpr uint32_t probesPerRow = 128;
inline constexpr uint32_t probeTexels = 7;  // Of irradiance: 27 coefficients and whether the probe is valid.

// Light probes kept up to date with the scene. Drawing the surroundings of a probe is the slow part, so that
// happens only when something there changed, a few probes a frame. What they show (color, normal, distance) stays
// on the GPU and is lit anew with the present lights, many probes a frame, until the light has settled.
class LiveProbes {
public:
    static constexpr uint32_t drawnPerFrame = 4;
    static constexpr uint32_t faceSize = 32;
    static constexpr float reach = 100.0F;
    static constexpr uint32_t litPerFrame = 96;

    // The packed textures of a baked volume to begin with, or empty ones.
    struct Texels {
        std::vector<uint16_t> irradiance;
        std::vector<uint16_t> visibility;
    };
    LiveProbes(const Device& device, UploadQueue& uploads, VkDescriptorSetLayout frameLayout, VkFormat depth,
        VkSampler sampler, const std::filesystem::path& shaders, uint32_t frames, const LiveVolume& volume, const Texels& start);
    ~LiveProbes();
    LiveProbes(const LiveProbes&) = delete;
    LiveProbes& operator=(const LiveProbes&) = delete;

    const LiveVolume& volume() const { return volume_; }
    VkImageView irradiance() const { return irradiance_->view; }
    VkImageView visibility() const { return visibility_->view; }
    uint32_t captureRow() const { return rows_; }  // Of the irradiance: shaders/probes/captures.comp.

    // surroundings: a hash of everything the probes can see, apart from lights. Chooses the probes to draw this
    // frame, nearest to the eye first; faces receives the projection of each of their faces and
    // points their places.
    void plan(uint64_t surroundings, glm::vec3 eye, std::vector<glm::mat4>& faces, std::vector<glm::vec3>& points);
    bool drawnAll() const { return remaining_ == 0; }  // Counting this frame's.

    struct Lighting {
        std::span<const LocalLight> lights;  // With cone.z as the surface shader reads it.
        glm::mat4 sunMatrix{1.0F};
        float sunTexel = 0.0F;
        glm::vec3 sunDirection{0.0F};
        glm::vec3 sunRadiance{0.0F};
        uint32_t skySlot = 0;
        float skyLight = 0.0F;
        uint64_t captures = 0;  // A hash of the reflection captures in use.
        bool settle = false;  // Light every probe from scratch, several bounces deep, within this frame.
    };
    void light(uint32_t frame, const Lighting& lighting);

    // Draws one face: binds nothing but pipelines, vertices and indices.
    using DrawFace = std::function<void(size_t face, VkPipeline pipeline)>;
    void record(VkCommandBuffer command, VkDescriptorSet frameSet, uint32_t frame, const DrawFace& draw);

private:
    void createDescriptors(VkSampler sampler, uint32_t frames);
    void createPipelines(VkDescriptorSetLayout frameLayout, VkFormat depth, const std::filesystem::path& shaders);
    void destroy();
    void drawSurroundings(VkCommandBuffer command, VkDescriptorSet frameSet, const DrawFace& draw) const;

    const Device& device_;
    LiveVolume volume_;
    uint32_t count_ = 0;
    uint32_t rows_ = 0;
    VkExtent2D irradianceExtent_{};
    VkExtent2D visibilityExtent_{};
    std::unique_ptr<Image> irradiance_;
    std::unique_ptr<Image> visibility_;
    std::array<std::unique_ptr<Image>, 3> captures_;
    std::unique_ptr<Image> depth_;
    std::unique_ptr<Buffer> cells_;
    std::unique_ptr<Buffer> irradianceTexels_;
    std::unique_ptr<Buffer> visibilityTexels_;
    std::unique_ptr<Buffer> states_;
    std::vector<std::unique_ptr<Buffer>> lights_;  // One per frame in flight.
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;
    VkPipelineLayout captureLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout computeLayout_ = VK_NULL_HANDLE;
    VkPipeline capture_ = VK_NULL_HANDLE;
    VkPipeline store_ = VK_NULL_HANDLE;
    VkPipeline relight_ = VK_NULL_HANDLE;
    VkPipeline capturesChange_ = VK_NULL_HANDLE;

    bool fresh_ = true;  // The textures hold nothing yet.
    uint64_t surroundings_ = 0;
    uint32_t version_ = 0;
    uint32_t remaining_ = 0;
    std::vector<uint32_t> drawn_;  // The version each probe was last drawn at.
    std::vector<uint32_t> drawing_;
    std::vector<glm::mat4> faces_;
    Lighting lighting_;
    uint32_t lightCount_ = 0;
    uint64_t lightHash_ = 0;
    float unsettled_ = 0.0F;  // Seconds of lighting left until nothing changes anymore.
    uint32_t next_ = 0;
    std::chrono::steady_clock::time_point last_{};
    float elapsed_ = 0.0F;
};

} // namespace engine::render

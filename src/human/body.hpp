#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::human {

// What a body is like. The first block mixes whole bodies; `more` holds named sliders from -1 to 1, such as
// "nose/nose-hump" ("name.l" and "name.r" move one side only). Everyone here is grown up: the youngest shape is 25.
struct Shape {
    float male = 1.0F;       // 0 female, 1 male.
    float years = 30.0F;     // 18 to 85.
    float muscle = 0.5F;     // 0 to 1.
    float weight = 0.5F;     // 0 to 1.
    float proportions = 0.5F;
    float height = 1.78F;    // Metres, barefoot.
    float cup = 0.5F, firmness = 0.5F;
    std::array<float, 3> stock{0.15F, 0.15F, 0.70F};  // African, Asian, European; adds up to one.
    std::map<std::string, float> more;
    // Muscle by group, on top of `muscle`: 0.5 is in proportion. And how clearly it shows: 0 smooth, 1 cut.
    enum Group : uint8_t { chest, shoulders, arms, forearms, back, neck, abs, glutes, legs, calves, groupCount };
    std::array<float, groupCount> group{0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F};
    float definition = 0.45F;
    float appeal = 0.0F;     // How far the creator has moved a face toward what most people find attractive; the shape itself is in `more`.
    bool operator==(const Shape&) const = default;
};

// A shaped body in its rest pose: metres, y up from the soles, facing +z, its left at +x.
struct Body {
    std::vector<glm::vec3> base;     // The coarse cage, with its joint markers.
    std::vector<glm::vec3> fine;     // One subdivision step on.
    std::vector<glm::vec3> normal;   // Per fine vertex.
    std::vector<glm::vec3> centre;   // What each fine vertex turns about where bones meet.
    std::vector<glm::vec3> joint;    // By rig joint.
    float scale = 1.0F;              // From the atlas's own metres to these.
    float female = 0.0F;
};

// The shared data every body is made from: topology, shapes, rig and weights. Read only once made.
class Atlas {
public:
    explicit Atlas(const std::filesystem::path& file);
    ~Atlas();
    Atlas(const Atlas&) = delete;
    Atlas& operator=(const Atlas&) = delete;

    Body build(const Shape& shape) const;
    // An ordinary standing body, 1.78 m. Places on a person (marks.hpp) are told on it.
    const Body& plain() const { return plain_; }
    // The offsets one named shape gives the fine vertices of a body, for expressions and pose shapes.
    std::vector<std::pair<uint32_t, glm::vec3>> offsets(std::string_view shape, float scale) const;

    // The normals of the fine vertices, were they in other places.
    void normals(std::span<const glm::vec3> fine, std::vector<glm::vec3>& out) const;

    struct Slider { std::string name; bool sided = false; std::array<int32_t, 4> of{-1, -1, -1, -1}; };
    std::span<const Slider> sliders() const { return sliders_; }
    std::span<const std::string> shapes() const { return shapes_; }
    std::span<const std::string> joints() const { return joints_; }
    std::span<const int32_t> parents() const { return parents_; }
    int joint(std::string_view name) const;

    // A bone, a tendon or the border of a muscle, drawn along the plain body's surface at x > 0; finer than the mesh.
    struct Form { bool bone = false; float width = 0, height = 0; std::vector<glm::vec3> points; glm::vec3 low{0}, high{0}; };
    std::span<const Form> forms() const { return forms_; }

    enum Part : uint8_t { skin, leftEye, rightEye, upperTeeth, lowerTeeth, tongue };
    // Drawn corners: a fine vertex with its place in the texture. Quads name corners.
    std::span<const uint32_t> cornerVertex, corners, fineQuads;
    std::span<const glm::vec2> cornerUv;
    std::span<const uint8_t> quadPart, cornerPart, quadSheet;  // Sheet: 0 the head's texture, 1 the body's.
    std::span<const uint8_t> skinJoint;     // Four a fine vertex.
    std::span<const float> skinWeight;
    std::span<const uint8_t> open;          // How much of the sky a fine vertex sees past the body itself, 0 to 255.
    std::span<const uint16_t> lashUp, lashLow;  // Base vertices, left eye then right: root, bend, tip of each column.

private:
    struct Data;
    void swell(const Shape& shape, Body& body) const;
    void weigh(const Shape& shape, std::vector<std::pair<uint32_t, float>>& out) const;
    std::unique_ptr<Data> data_;
    Body plain_;
    std::vector<std::string> reliefs_;
    std::vector<Form> forms_;
    std::array<std::vector<float>, 2> formed_;   // What the forms raise each fine vertex by: muscles, bones. As wide as the mesh can carry.
    std::vector<std::string> shapes_, joints_;
    std::vector<int32_t> parents_;
    std::vector<Slider> sliders_;
    std::unordered_map<std::string, uint32_t> shapeIndex_, sliderIndex_;
};

} // namespace engine::human

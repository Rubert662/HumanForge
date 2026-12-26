#pragma once

#include "assets/assets.hpp"
#include "human/body.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <string>
#include <vector>

namespace engine::human {

// Trainers built round this person's own feet.
struct Shoe {
    glm::vec3 fabric{0.42F, 0.41F, 0.38F}, overlay{0.55F, 0.53F, 0.49F}, mark{0.03F, 0.035F, 0.045F}, foam{0.66F, 0.64F, 0.58F}, outsole{0.05F, 0.05F, 0.052F}, lace{0.62F, 0.60F, 0.55F}, lining{0.10F, 0.10F, 0.105F};
    float dirt = 0.35F;
    uint32_t seed = 1;
    bool operator==(const Shoe&) const = default;
};
inline constexpr float shoeSole = 0.028F;  // How far a sole reaches below the bare foot.
Shoe readShoe(const nlohmann::json& from);
void addShoes(const Atlas& atlas, const Body& body, const Shoe& shoe, assets::Mesh& mesh, std::vector<uint8_t>* hidden = nullptr);

// A sports watch on the left wrist, and a rope chain round the neck, lying on what is there.
void addWatch(const Atlas& atlas, const Body& body, glm::vec3 strap, assets::Mesh& mesh);
void addChain(const Atlas& atlas, const Body& body, glm::vec3 metal, float drop, assets::Mesh& mesh);

// A hat fitted to this head: "style" cap, beanie, bucket, sun, visor or band. Its cloth is painted grey and takes its colour as a tint; `trim` is
// the thread of the mark, the ribbon or the stripes. Hair knows the kind (HairLook::hat) and lies flat beneath.
enum class HatKind : uint8_t { none, cap, beanie, bucket, sun, visor, band };
struct Hat { HatKind kind = HatKind::cap; glm::vec3 trim{0.55F, 0.53F, 0.48F}; std::string mark, weave = "twill"; float worn = 0.5F, slouch = 0.5F; uint32_t seed = 1; };
Hat readHat(const nlohmann::json& from);
void addHat(const Atlas& atlas, const Body& body, const Hat& hat, assets::Mesh& mesh);
// How high its rim sits on the plain body, by degrees round the head from the front.
inline float hatLine(float around, float kind) {
    const float c = std::cos(around * 0.01745329F), front = 0.5F + 0.5F * c, side = 1 - c * c;
    const int k = int(kind + 0.5F);
    if (k == 2) { return 1.692F + 0.022F * front - 0.012F * side - 0.012F * (1 - front); }      // Over the tops of the ears.
    if (k == 6) { return 1.690F + 0.030F * front + 0.004F * side - 0.010F * (1 - front); }
    return 1.678F + 0.040F * front + 0.006F * side - 0.004F * (1 - front);
}

} // namespace engine::human

#pragma once

#include "assets/assets.hpp"
#include "human/body.hpp"
#include "human/figure.hpp"

#include <nlohmann/json.hpp>

#include <functional>

namespace engine::human {

// One piece of clothing, said on the plain body (metres, see marks.hpp), so it can be cut for anybody.
struct Garment {
    std::string name;
    enum class Kind : uint8_t { top, bottoms, sock } kind = Kind::top;
    // Tops. The neck: how low in front and behind, and its half width at the shoulder.
    float neckFront = 1.415F, neckBack = 1.478F, neckHalf = 0.082F;
    float sleeve = -1.0F;       // Down the arm from the shoulder joint. Below zero there is none: the edge runs over the shoulder at `strap`.
    float strap = 0.128F;
    float armhole = 1.265F;     // How low the hole under the arm goes.
    float hem = 0.90F;
    float racer = 0.0F;         // How much the back runs together between the shoulder blades: 0 a vest's back, 1 a racer's.
    bool whole = false;         // A bodysuit or a swimsuit: the top goes on down between the legs, cut along `brief`.
    float collar = 0.0F;        // How far a turned-down collar falls, in metres: .042 a shirt's, .034 a polo's. 0: none.
    bool pocket = false;        // A patch pocket on the chest.
    float placket = 0.0F;       // Buttons down the front, to this depth from the neck. 9: all the way.
    // Bottoms.
    float waist = 1.010F, leg = 0.62F;
    float brief = 0.0F;         // Cut along the crease of the leg instead of round it: how high at the side. 0: not at all.
    float seat = 0.7F;          // And how much of the seat it covers: 1 all of it.
    float yoke = 0.0F;          // A flat band this deep along the waist, or under the chest of a short top.
    float scoop = 2.4F;         // How square the neck is cut in front: 2 a V's softness, 4 a deep U.
    float slant = 0.0F;         // Legs cut this much higher at the side than between the legs.
    float dip = 0.0F;           // The waist's edge lower in the middle of the front than at the sides.
    // Room: more cloth than body round the chest or hips, and round each arm or leg. Negative stretches. `hang`: 1 falls straight from the widest place, 0 follows the body.
    float ease = 0.08F, limbEase = 0.10F, hang = 0.6F, flare = 0.0F;
    bool band = true;           // Elastic round the waist of bottoms.
    float thick = 0.0011F, hemThick = 0.0022F, bend = 0.25F, sway = 0.0F;
    // Cloth.
    std::string weave = "jersey", pattern = "plain", print;
    std::string relief;         // What the cloth is made with that the eye can see: corduroy, waffle, cable, mesh, terry, quilt, ribbed, slub.
    int number = -1;            // On the back.
    bool piping = false;        // Edges in the second colour.
    float crease = 1.0F;        // How much it wrinkles.
    std::array<glm::vec3, 4> colour{glm::vec3(0.55F), glm::vec3(0.3F), glm::vec3(0.2F), glm::vec3(0.1F)};  // Linear.
    float rough = 0.85F, sheen = 0.05F, worn = 0.3F, weaveTile = 0.0064F, weaveDetail = 1.0F;
    uint32_t seed = 1;
};
Garment readGarment(const nlohmann::json& from);

// What a sewn garment has to tell whoever paints it: where each corner of each triangle lies on the texture and on the cloth.
struct Cloth {
    struct Corner { glm::vec2 uv{0}, lie{0}; glm::vec3 at{0}; float seam = 0, arm = 0, leg = 0; glm::vec2 beyond{0}; };   // at: on the plain body. beyond: where it would lie on the sleeve's panel, or the trunk's.
    std::vector<Corner> corners;
    std::vector<uint8_t> panel;   // By triangle.
    float metres = 1;             // What the whole texture spans.
};
// The same cut in any cloth and colour, as fine as asked for.
assets::Material paintCloth(const Atlas& atlas, const Garment& garment, const Cloth& cloth, uint32_t textureSize = 2048);

// Cuts, sews and drapes garments on one body, innermost first.
class Tailor {
public:
    // `stance`: the pose the clothes are to hang in, each driver against its parent; arms by the sides when left out.
    Tailor(const Atlas& atlas, const Body& body, const Rig& rig, const std::array<glm::quat, driverCount>* stance = nullptr);
    ~Tailor();
    // Adds the garment to a mesh with this body's skeleton, as a material of its own.
    void add(const Garment& garment, assets::Mesh& mesh, uint32_t textureSize = 2048);
    // Only cut and draped, with an empty material. False when nothing of it lies on this body. `progress`: 0 to 1.
    bool sew(const Garment& garment, assets::Mesh& mesh, Cloth& cloth, const std::function<void(float)>& progress = {});
    // Lets what a mesh already holds, shoes say, carry the clothes that come after: its vertices from `first` on.
    void lay(const assets::Mesh& mesh, size_t first, bool cloth = false);
    // Puts on a garment that was sewn before: `hidden` as this class gave it then.
    void wear(const assets::Mesh& mesh, const std::vector<uint8_t>& hidden);
    // Fine vertices under cloth: bit 0 where nobody sees them, bit 1 where they no longer hold cloth away, above that how
    // far they draw back from it (`sunk`), so that nothing comes through when the body moves.
    std::vector<uint8_t>& hidden();

private:
    struct Data;
    std::unique_ptr<Data> data_;
};

// Takes the skin that clothes hide out of a figure.
inline constexpr float sinkStep = 0.00065F;
inline uint32_t sunk(uint8_t flags) { return (flags >> 2U) & 15U; }
inline constexpr uint8_t clothGone = 64;   // Other cloth there is not seen either; skin may be, from below.
// Adds what one garment hides to what the others do.
inline void cover(std::vector<uint8_t>& all, const std::vector<uint8_t>& one) {
    all.resize(std::max(all.size(), one.size()), 0);
    for (size_t i = 0; i < one.size(); ++i) { all[i] = uint8_t(((all[i] | one[i]) & (1U | clothGone)) | (std::min(sunk(all[i]) + sunk(one[i]), 15U) << 2U)); }
}
void hideSkin(const Atlas& atlas, const std::vector<uint8_t>& hidden, assets::Mesh& figure);

} // namespace engine::human

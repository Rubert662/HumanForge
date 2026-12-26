#pragma once

#include "assets/assets.hpp"
#include "human/body.hpp"
#include "human/figure.hpp"

namespace engine::human {

// How somebody wears their hair. Lengths in metres, colours linear.
struct HairLook {
    glm::vec3 colour{0.050F, 0.030F, 0.019F}, beardColour{0.050F, 0.029F, 0.018F};
    float grey = 0.0F, beardGrey = 0.0F;     // Share of hairs without colour.
    float top = 0.030F, sides = 0.009F, nape = 0.005F;
    float fade = 0.5F;                       // How far up the sides the clippers went.
    float lift = 0.55F;                      // 0 lies flat, 1 stands up.
    float sweep = 0.25F;                     // To the person's left (+) or right, at the front.
    float ahead = 0.75F;                     // Over the forehead (1), or back (-1).
    float curl = 0.15F, messy = 0.4F, clump = 0.5F;
    float dense = 1.0F, recede = 0.0F;
    float beard = 0.0024F;                   // Length on the chin; cheeks less.
    float beardDense = 0.8F;
    float brows = 1.0F, lashes = 1.0F;
    float browArch = 0.0F, browThick = 0.0F, browLift = 0.0F;   // -1..1: straight to arched, thin to thick, low to high.
    float browSoft = 0.0F;   // 1: many fine hairs over tinted skin, as groomed brows; 0: single coarse hairs.
    float hairline = 0.0F;   // -1..1: low to high on the forehead.
    float chest = 0.0F;      // Hair on the chest and belly.
    float arms = 0.6F;                       // Hair of forearms and shins.
    // Long hair: `style` other than crop takes the place of top, sides, nape, fade and lift.
    enum Style : uint8_t { crop, loose, tail, bun, braid, tails, braids, half, locs, boxBraids, styleCount };
    float style = 0;                         // One of the above; a float, so that dials, files and undo treat it like the rest.
    float length = 0.45F;                    // From the root to the tip.
    float part = 0.0F;                       // Where it is parted: metres to the person's left.
    float bangs = 0.0F;                      // Curtain bangs that frame the face; `fringe` falls straight over the forehead instead.
    float fringe = 0.0F;
    float away = 0.0F;                       // Loose hair swept back from the face, clear of the cheeks.
    float layers = 0.4F;                     // How much shorter the hair on top is cut.
    float wave = 0.25F, waveSize = 0.085F;
    float volume = 0.5F;
    float tie = 0.6F;                        // How high it is tied: 0 in the neck, 1 on the crown.
    float frontL = 0.35F, frontR = 0.35F;    // Share that falls ahead of each shoulder.
    glm::vec3 tips{0.050F, 0.030F, 0.019F};  // Another colour toward the tips, and in single locks.
    float tipped = 0.0F, streaks = 0.0F;
    float hat = 0;                           // What presses it down (HatKind in gear.hpp); set from what is worn, never kept in files.
    uint32_t seed = 1;
    bool operator==(const HairLook&) const = default;
};

// Long hair swings: past the head its vertices go by how far down the strand they are, one step each two centimetres. In Vertex::morph such a
// step is told as a number past the body's own vertices.
inline constexpr uint32_t hairSteps = 48;
inline constexpr float hairStep = 0.02F;

// Grows hair, beard, brows, lashes and the hair of arms and legs on a body, into its mesh. Adds one material.
void growHair(const Atlas& atlas, const Body& body, const HairLook& look, assets::Mesh& mesh, uint32_t every = 1, const Rig* rig = nullptr);   // rig: long hair then falls over shoulders with the arms down. every: keep one strand in so many, each wider, for people far off.

} // namespace engine::human

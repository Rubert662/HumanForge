#pragma once

#include "assets/assets.hpp"
#include "human/body.hpp"

#include <array>
#include <memory>

namespace engine::human {

// What somebody's skin is like. Colours are linear.
struct SkinLook {
    glm::vec3 tone{0.50F, 0.295F, 0.200F};
    float flush = 0.5F;       // How much blood shows.
    float freckles = 0.15F;
    float moles = 0.4F;
    float years = 30.0F;      // Lines, and blotches of age.
    float sun = 0.4F;         // Weathered: deeper lines, uneven colour.
    float veins = 0.5F;
    float oil = 0.45F;
    glm::vec3 hair{0.030F, 0.020F, 0.014F};
    float stubble = 0.6F;     // Shaved follicles where a beard would grow.
    float roots = 0.8F;       // The same on the scalp.
    float browArch = 0.0F, browThick = 0.0F, browLift = 0.0F, browSoft = 0.0F, hairline = 0.0F;   // As in HairLook.
    float recede = 0.0F, fade = 0.0F;   // As the hair is cut.
    float burn = 0.25F;       // Sunburn: nose, cheeks, neck, the tops of the shoulders and the forearms.
    float cut = 0.3F;         // How clearly muscles stand apart, and bones and tendons show: cutOf() a shape.
    float lean = 0.5F;
    float grime = 0.15F;      // Dust and sweat dried on.
    // Makeup, each from none to plenty.
    float base = 0.0F;        // Evens the skin out.
    float lipstick = 0.0F, gloss = 0.0F, blush = 0.0F, shadow = 0.0F, liner = 0.0F, polish = 0.0F;
    glm::vec3 lipColour{0.34F, 0.075F, 0.080F}, blushColour{0.55F, 0.16F, 0.15F}, shadowColour{0.16F, 0.075F, 0.055F}, polishColour{0.30F, 0.012F, 0.022F};
    uint32_t seed = 1;
    bool operator==(const SkinLook&) const = default;
};

// Two sheets, head and body: colour (sRGB), normals, and surface (R how open to the sky, G roughness, B how much fine relief the engine adds).
struct SkinMaps {
    struct Sheet { std::shared_ptr<assets::Image> colour, normal, surface; };
    std::array<Sheet, 2> sheet;
    SkinLook look;                                  // What they were painted from.
};
// Sets cut and lean from what a body is like, in steps, so that a small change doesn't paint everything again.
void matchSkin(const Shape& shape, SkinLook& look);
SkinMaps paintSkin(const Atlas& atlas, const SkinLook& look, uint32_t headSize = 4096, uint32_t bodySize = 4096, const SkinMaps* before = nullptr);  // A sheet that would come out the same is taken from `before`.

} // namespace engine::human

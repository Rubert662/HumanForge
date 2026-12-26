#pragma once

namespace engine::world {
// Neutral defaults preserve existing scenes.
struct Realism {
    float probeLeakReduction = 0;
    float sunContact = 0.23F;
    float contactReach = 1;
    float glassReflection = 0;
    float glassAbsorption = 0;
    float glassLayers = 0;  // 1: panes blend over one another, for smoke and flame made of glass meshes.
    float roughDiffuse = 0;
    float cavitySpecular = 0;
    float horizonScatter = 0;
    float bloomStrength = 0.15F;
    float historyRejection = 0;
    bool operator==(const Realism&) const = default;
};

struct RealismControl {
    const char* name;
    float Realism::*member;
    float low, high;
};
inline constexpr RealismControl realismControls[] = {
    {"probeLeakReduction", &Realism::probeLeakReduction, 0, 1},
    {"sunContact", &Realism::sunContact, 0, 1},
    {"contactReach", &Realism::contactReach, 0.25F, 3},
    {"glassReflection", &Realism::glassReflection, 0, 1},
    {"glassAbsorption", &Realism::glassAbsorption, 0, 3},
    {"glassLayers", &Realism::glassLayers, 0, 1},
    {"roughDiffuse", &Realism::roughDiffuse, 0, 1},
    {"cavitySpecular", &Realism::cavitySpecular, 0, 1},
    {"horizonScatter", &Realism::horizonScatter, 0, 1},
    {"bloomStrength", &Realism::bloomStrength, 0, 2},
    {"historyRejection", &Realism::historyRejection, 0, 1}
};
} // namespace engine::world

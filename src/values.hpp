#pragma once
// Every number of a person by name, so that a hand on the body, a dial, undo and a file all speak of the same thing.
#include "human/person.hpp"
#include <map>
#include <string>
#include <string_view>

namespace forge {
namespace eh = engine::human;
using glm::vec2; using glm::vec3; using glm::quat;

struct Range { float low = 0, high = 1; };

// "shape.muscle", "group.chest", "face.nose/nose-hump", "skin.sun", "hair.top", "eyes.pupil". Null: there is no such thing.
inline float* value(eh::Person& p, std::string_view name) {
    static const std::map<std::string_view, float eh::Shape::*> shape{{"male", &eh::Shape::male}, {"years", &eh::Shape::years}, {"muscle", &eh::Shape::muscle}, {"weight", &eh::Shape::weight}, {"proportions", &eh::Shape::proportions}, {"height", &eh::Shape::height}, {"cup", &eh::Shape::cup}, {"firmness", &eh::Shape::firmness}, {"definition", &eh::Shape::definition}, {"appeal", &eh::Shape::appeal}};
    static const std::map<std::string_view, float eh::SkinLook::*> skin{{"flush", &eh::SkinLook::flush}, {"base", &eh::SkinLook::base}, {"lipstick", &eh::SkinLook::lipstick}, {"gloss", &eh::SkinLook::gloss}, {"blush", &eh::SkinLook::blush}, {"shadow", &eh::SkinLook::shadow}, {"liner", &eh::SkinLook::liner}, {"polish", &eh::SkinLook::polish}, {"freckles", &eh::SkinLook::freckles}, {"moles", &eh::SkinLook::moles}, {"years", &eh::SkinLook::years}, {"sun", &eh::SkinLook::sun}, {"veins", &eh::SkinLook::veins}, {"oil", &eh::SkinLook::oil}, {"stubble", &eh::SkinLook::stubble}, {"roots", &eh::SkinLook::roots}, {"recede", &eh::SkinLook::recede}, {"burn", &eh::SkinLook::burn}, {"grime", &eh::SkinLook::grime}};
    static const std::map<std::string_view, float eh::HairLook::*> hair{{"style", &eh::HairLook::style}, {"length", &eh::HairLook::length}, {"part", &eh::HairLook::part}, {"away", &eh::HairLook::away}, {"bangs", &eh::HairLook::bangs}, {"fringe", &eh::HairLook::fringe}, {"layers", &eh::HairLook::layers}, {"wave", &eh::HairLook::wave}, {"waveSize", &eh::HairLook::waveSize}, {"volume", &eh::HairLook::volume}, {"tie", &eh::HairLook::tie}, {"frontL", &eh::HairLook::frontL}, {"frontR", &eh::HairLook::frontR}, {"tipped", &eh::HairLook::tipped}, {"streaks", &eh::HairLook::streaks}, {"grey", &eh::HairLook::grey}, {"beardGrey", &eh::HairLook::beardGrey}, {"top", &eh::HairLook::top}, {"sides", &eh::HairLook::sides}, {"nape", &eh::HairLook::nape}, {"fade", &eh::HairLook::fade}, {"lift", &eh::HairLook::lift}, {"sweep", &eh::HairLook::sweep}, {"ahead", &eh::HairLook::ahead}, {"curl", &eh::HairLook::curl}, {"messy", &eh::HairLook::messy}, {"clump", &eh::HairLook::clump}, {"dense", &eh::HairLook::dense}, {"recede", &eh::HairLook::recede}, {"beard", &eh::HairLook::beard}, {"beardDense", &eh::HairLook::beardDense}, {"brows", &eh::HairLook::brows}, {"lashes", &eh::HairLook::lashes}, {"browArch", &eh::HairLook::browArch}, {"browThick", &eh::HairLook::browThick}, {"browLift", &eh::HairLook::browLift}, {"browSoft", &eh::HairLook::browSoft}, {"hairline", &eh::HairLook::hairline}, {"arms", &eh::HairLook::arms}};
    static const std::map<std::string_view, size_t> group{{"chest", 0}, {"shoulders", 1}, {"arms", 2}, {"forearms", 3}, {"back", 4}, {"neck", 5}, {"abs", 6}, {"glutes", 7}, {"legs", 8}, {"calves", 9}};
    static const std::map<std::string_view, size_t> stock{{"african", 0}, {"asian", 1}, {"european", 2}};
    const auto dot = name.find('.'); if (dot == std::string_view::npos) { return nullptr; } const auto part = name.substr(0, dot), rest = name.substr(dot + 1);
    const auto in = [&](const auto& table, auto& of) -> float* { const auto f = table.find(rest); return f == table.end() ? nullptr : &(of.*(f->second)); };
    if (part == "shape") { return in(shape, p.shape); } if (part == "skin") { return in(skin, p.skin); } if (part == "hair") { return in(hair, p.hair); }
    if (part == "group") { const auto f = group.find(rest); return f == group.end() ? nullptr : &p.shape.group[f->second]; } if (part == "stock") { const auto f = stock.find(rest); return f == stock.end() ? nullptr : &p.shape.stock[f->second]; }
    if (part == "face") { return &p.shape.more[std::string(rest)]; } if (part == "eyes") { return rest == "pupil" ? &p.eyes.pupil : rest == "red" ? &p.eyes.red : nullptr; } return nullptr;
}

inline Range range(std::string_view name) {
    static const std::map<std::string_view, Range> other{{"shape.years", {18, 85}}, {"shape.appeal", {-1, 1}}, {"skin.years", {18, 85}}, {"shape.height", {1.45F, 2.10F}}, {"hair.top", {0.001F, 0.075F}}, {"hair.style", {0, 9}}, {"hair.length", {0.10F, 0.85F}}, {"hair.part", {-0.045F, 0.045F}}, {"hair.waveSize", {0.03F, 0.16F}}, {"hair.sides", {0.001F, 0.040F}}, {"hair.nape", {0.001F, 0.040F}}, {"hair.beard", {0, 0.045F}}, {"hair.sweep", {-1, 1}}, {"hair.ahead", {-1, 1}}, {"hair.beardDense", {0, 1.6F}}, {"hair.brows", {0, 2.4F}}, {"hair.lashes", {0.4F, 1.6F}}, {"hair.browArch", {-1, 1}}, {"hair.browThick", {-1, 1}}, {"hair.browLift", {-1, 1}}, {"hair.hairline", {-1, 1}}, {"hair.arms", {0, 1.8F}}, {"eyes.pupil", {0.22F, 0.60F}}};
    if (const auto f = other.find(name); f != other.end()) { return f->second; } return name.starts_with("face.") ? Range{-1, 1} : Range{0, 1};
}

// What the hand finds on a body. Pulling away from it and pulling up each move something.
struct Pull { const char* name; float amount; };
struct Region { const char* id; const char* label; Pull out[2]; Pull up[2]; int chain; };   // chain: 0 trunk, 1 left arm, 2 right arm, 3 left leg, 4 right leg, 5 head; for the ring.
enum Where : int { nowhere = -1, forehead, browRidge, eyesAt, noseAt, cheeks, mouthAt, jawAt, chinAt, earsAt, skull, neckAt, traps, shouldersAt, chestAt, back, waistAt, hipsAt, upperArm, forearm, handAt, thigh, calf, foot, whereCount };
inline const Region& region(int w) {
    static const Region all[whereCount]{
        {"forehead", "Forehead", {{"face.forehead/forehead-trans-z", 1}, {}}, {{"face.forehead/forehead-scale-vert", 1}, {}}, 5}, {"brow", "Brow", {{"face.eyebrows/eyebrows-trans-z", 1}, {}}, {{"face.eyebrows/eyebrows-trans-y", 1}, {}}, 5},
        {"eyes", "Eyes", {{"face.eyes/eye-scale", 1}, {}}, {{"face.eyes/eye-trans-y", 1}, {}}, 5}, {"nose", "Nose", {{"face.nose/nose-width2", 1}, {"face.nose/nose-flaring", 0.5F}}, {{"face.nose/nose-point-y", 1}, {}}, 5},
        {"cheeks", "Cheeks", {{"face.cheek/cheek-volume", 1}, {}}, {{"face.cheek/cheek-trans-y", 1}, {}}, 5}, {"mouth", "Mouth", {{"face.mouth/mouth-scale-horiz", 1}, {}}, {{"face.mouth/mouth-trans-y", 1}, {}}, 5},
        {"jaw", "Jaw", {{"face.chin/chin-bones", 1}, {"face.chin/chin-width", 0.6F}}, {{"face.chin/chin-jaw-drop", -1}, {}}, 5}, {"chin", "Chin", {{"face.chin/chin-prominent", 1}, {}}, {{"face.chin/chin-height", -1}, {}}, 5},
        {"ears", "Ears", {{"face.ears/ear-wing", 1}, {}}, {{"face.ears/ear-scale", 1}, {}}, 5}, {"skull", "Head", {{"face.head/head-scale-horiz", 1}, {}}, {{"face.head/head-scale-vert", 1}, {}}, 5},
        {"neck", "Neck", {{"group.neck", 1}, {}}, {{"face.neck/neck-scale-vert", 1}, {}}, 0}, {"traps", "Trapezius", {{"group.back", 0.6F}, {"group.neck", 0.6F}}, {{"shape.muscle", 0.5F}, {}}, 0},
        {"shoulders", "Shoulders", {{"group.shoulders", 1}, {}}, {{"shape.proportions", 0.6F}, {}}, 0}, {"chest", "Chest", {{"group.chest", 1}, {}}, {{"shape.muscle", 0.6F}, {}}, 0}, {"back", "Back", {{"group.back", 1}, {}}, {{"shape.muscle", 0.6F}, {}}, 0},
        {"waist", "Waist", {{"shape.weight", 0.8F}, {}}, {{"group.abs", 0.8F}, {"shape.definition", 0.5F}}, 0}, {"hips", "Hips", {{"group.glutes", 0.8F}, {"shape.weight", 0.3F}}, {{"shape.proportions", 0.5F}, {}}, 0},
        {"upperarm", "Upper arm", {{"group.arms", 1}, {}}, {{"shape.muscle", 0.4F}, {}}, 1}, {"forearm", "Forearm", {{"group.forearms", 1}, {}}, {{"shape.definition", 0.6F}, {}}, 1}, {"hand", "Hand", {{"group.forearms", 0.4F}, {}}, {{}, {}}, 1},
        {"thigh", "Thigh", {{"group.legs", 1}, {}}, {{"shape.height", 0.35F}, {}}, 3}, {"calf", "Calf", {{"group.calves", 1}, {}}, {{"shape.height", 0.35F}, {}}, 3}, {"foot", "Foot", {{}, {}}, {{}, {}}, 3}};
    return all[std::clamp(w, 0, int(whereCount) - 1)];
}

// By a place on the plain body.
inline int where(vec3 p, vec3 normal) {
    const float x = std::abs(p.x);
    if (p.y > 1.545F) {
        if (x > 0.0735F && p.y > 1.60F && p.y < 1.70F && p.z < 0.06F) { return earsAt; } if (p.z < 0.060F || p.y > 1.745F) { return p.y < 1.585F && p.z < 0.05F ? neckAt : skull; }
        if (p.y > 1.697F) { return forehead; } if (p.y > 1.678F) { return browRidge; } if (p.y > 1.655F && x > 0.013F && x < 0.055F) { return eyesAt; }
        if (x < 0.021F && p.y > 1.614F) { return noseAt; } if (p.y > 1.578F && p.y < 1.614F && x < 0.030F) { return mouthAt; } if (p.y < 1.580F && x < 0.026F) { return chinAt; } return p.y > 1.612F ? cheeks : jawAt;
    }
    if (p.y > 1.47F && x < 0.075F) { return neckAt; } if (x > 0.20F + 0.35F * std::max(0.0F, 1.40F - p.y) * 0.0F && p.y < 1.40F && x > 0.205F && p.y > 0.80F) { return p.y > 1.235F ? upperArm : p.y > 1.105F ? forearm : handAt; }
    if (p.y > 1.43F) { return x > 0.135F ? shouldersAt : traps; } if (p.y > 1.18F) { return x > 0.165F ? shouldersAt : normal.z > 0 ? chestAt : back; } if (p.y > 1.01F) { return waistAt; } if (p.y > 0.86F) { return hipsAt; } return p.y > 0.53F ? thigh : p.y > 0.11F ? calf : foot;
}
} // namespace forge

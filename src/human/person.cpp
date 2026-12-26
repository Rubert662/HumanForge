#include "human/person.hpp"

#include "human/marks.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <execution>
#include <numeric>

namespace engine::human {
namespace {

using Json = nlohmann::json;
template <class T> void take(const Json& from, const char* name, T& into) {
    if (!from.contains(name)) { return; }
    if constexpr (std::is_same_v<T, glm::vec3>) { const auto& v = from.at(name); into = {v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>()}; }
    else { from.at(name).get_to(into); }
}
template <class T> Json give(const T& v) { return Json(v); }
Json give(const glm::vec3& v) { return Json::array({v.x, v.y, v.z}); }

} // namespace

Person readPerson(const Json& from) {
    Person p;
    p.name = from.value("name", "");
    const Json none = Json::object();
    const auto part = [&](const char* name) -> const Json& { return from.contains(name) ? from.at(name) : none; };
    { const auto& j = part("shape"); auto& v = p.shape; take(j, "male", v.male); take(j, "years", v.years); take(j, "muscle", v.muscle); take(j, "weight", v.weight); take(j, "proportions", v.proportions); take(j, "height", v.height); take(j, "cup", v.cup); take(j, "firmness", v.firmness); take(j, "stock", v.stock); take(j, "group", v.group); take(j, "definition", v.definition); take(j, "appeal", v.appeal); take(j, "more", v.more); }
    { const auto& j = part("skin"); auto& v = p.skin; take(j, "tone", v.tone); take(j, "base", v.base); take(j, "lipstick", v.lipstick); take(j, "gloss", v.gloss); take(j, "blush", v.blush); take(j, "shadow", v.shadow); take(j, "liner", v.liner); take(j, "polish", v.polish); take(j, "lipColour", v.lipColour); take(j, "blushColour", v.blushColour); take(j, "shadowColour", v.shadowColour); take(j, "polishColour", v.polishColour); take(j, "flush", v.flush); take(j, "freckles", v.freckles); take(j, "moles", v.moles); take(j, "years", v.years); take(j, "sun", v.sun); take(j, "veins", v.veins); take(j, "oil", v.oil); take(j, "hair", v.hair); take(j, "stubble", v.stubble); take(j, "roots", v.roots); take(j, "burn", v.burn); take(j, "grime", v.grime); take(j, "recede", v.recede); take(j, "seed", v.seed); } matchSkin(p.shape, p.skin);
    { const auto& j = part("hair"); auto& v = p.hair; take(j, "style", v.style); take(j, "length", v.length); take(j, "part", v.part); take(j, "away", v.away); take(j, "bangs", v.bangs); take(j, "fringe", v.fringe); take(j, "layers", v.layers); take(j, "wave", v.wave); take(j, "waveSize", v.waveSize); take(j, "volume", v.volume); take(j, "tie", v.tie); take(j, "frontL", v.frontL); take(j, "frontR", v.frontR); take(j, "tips", v.tips); take(j, "tipped", v.tipped); take(j, "streaks", v.streaks); take(j, "colour", v.colour); take(j, "beardColour", v.beardColour); take(j, "grey", v.grey); take(j, "beardGrey", v.beardGrey); take(j, "top", v.top); take(j, "sides", v.sides); take(j, "nape", v.nape); take(j, "fade", v.fade); take(j, "lift", v.lift); take(j, "sweep", v.sweep); take(j, "ahead", v.ahead); take(j, "curl", v.curl); take(j, "messy", v.messy); take(j, "clump", v.clump); take(j, "dense", v.dense); take(j, "recede", v.recede); take(j, "beard", v.beard); take(j, "beardDense", v.beardDense); take(j, "brows", v.brows); take(j, "lashes", v.lashes); take(j, "browArch", v.browArch); take(j, "browThick", v.browThick); take(j, "browLift", v.browLift); take(j, "browSoft", v.browSoft); take(j, "hairline", v.hairline); take(j, "arms", v.arms); take(j, "chest", v.chest); take(j, "seed", v.seed); }
    { const auto& j = part("eyes"); auto& v = p.eyes; take(j, "iris", v.iris); take(j, "inner", v.inner); take(j, "pupil", v.pupil); take(j, "red", v.red); take(j, "seed", v.seed); }
    p.skin.fade = p.hair.top < 0.040F ? p.hair.fade : 0.0F;
    p.skin.browArch = p.hair.browArch; p.skin.browThick = p.hair.browThick; p.skin.browLift = p.hair.browLift; p.skin.browSoft = p.hair.browSoft; p.skin.hairline = p.hair.hairline;
    if (from.contains("wear")) { p.wear = from.at("wear"); }
    return p;
}

Json writePerson(const Person& p) {
    Json out{{"name", p.name}, {"wear", p.wear}};
    { const auto& v = p.shape; out["shape"] = {{"male", give(v.male)}, {"years", give(v.years)}, {"muscle", give(v.muscle)}, {"weight", give(v.weight)}, {"proportions", give(v.proportions)}, {"height", give(v.height)}, {"cup", give(v.cup)}, {"firmness", give(v.firmness)}, {"stock", give(v.stock)}, {"group", give(v.group)}, {"definition", give(v.definition)}, {"appeal", give(v.appeal)}, {"more", give(v.more)}}; }
    { const auto& v = p.skin; out["skin"] = {{"tone", give(v.tone)}, {"base", give(v.base)}, {"lipstick", give(v.lipstick)}, {"gloss", give(v.gloss)}, {"blush", give(v.blush)}, {"shadow", give(v.shadow)}, {"liner", give(v.liner)}, {"polish", give(v.polish)}, {"lipColour", give(v.lipColour)}, {"blushColour", give(v.blushColour)}, {"shadowColour", give(v.shadowColour)}, {"polishColour", give(v.polishColour)}, {"flush", give(v.flush)}, {"freckles", give(v.freckles)}, {"moles", give(v.moles)}, {"years", give(v.years)}, {"sun", give(v.sun)}, {"veins", give(v.veins)}, {"oil", give(v.oil)}, {"hair", give(v.hair)}, {"stubble", give(v.stubble)}, {"roots", give(v.roots)}, {"burn", give(v.burn)}, {"grime", give(v.grime)}, {"recede", give(v.recede)}, {"seed", give(v.seed)}}; }
    { const auto& v = p.hair; out["hair"] = {{"colour", give(v.colour)}, {"style", give(v.style)}, {"length", give(v.length)}, {"part", give(v.part)}, {"away", give(v.away)}, {"bangs", give(v.bangs)}, {"fringe", give(v.fringe)}, {"layers", give(v.layers)}, {"wave", give(v.wave)}, {"waveSize", give(v.waveSize)}, {"volume", give(v.volume)}, {"tie", give(v.tie)}, {"frontL", give(v.frontL)}, {"frontR", give(v.frontR)}, {"tips", give(v.tips)}, {"tipped", give(v.tipped)}, {"streaks", give(v.streaks)}, {"beardColour", give(v.beardColour)}, {"grey", give(v.grey)}, {"beardGrey", give(v.beardGrey)}, {"top", give(v.top)}, {"sides", give(v.sides)}, {"nape", give(v.nape)}, {"fade", give(v.fade)}, {"lift", give(v.lift)}, {"sweep", give(v.sweep)}, {"ahead", give(v.ahead)}, {"curl", give(v.curl)}, {"messy", give(v.messy)}, {"clump", give(v.clump)}, {"dense", give(v.dense)}, {"recede", give(v.recede)}, {"beard", give(v.beard)}, {"beardDense", give(v.beardDense)}, {"brows", give(v.brows)}, {"lashes", give(v.lashes)}, {"browArch", give(v.browArch)}, {"browThick", give(v.browThick)}, {"browLift", give(v.browLift)}, {"browSoft", give(v.browSoft)}, {"hairline", give(v.hairline)}, {"arms", give(v.arms)}, {"chest", give(v.chest)}, {"seed", give(v.seed)}}; }
    { const auto& v = p.eyes; out["eyes"] = {{"iris", give(v.iris)}, {"inner", give(v.inner)}, {"pupil", give(v.pupil)}, {"red", give(v.red)}, {"seed", give(v.seed)}}; }
    return out;
}

// Mapped straight from the front by angle; the iris is 0.146 of the picture across its radius, as eyes are made in figure.cpp.
std::shared_ptr<assets::Image> paintEye(const EyeLook& look, uint32_t size) {
    using glm::vec3;
    using marks::ease;
    using marks::noise;
    auto image = std::make_shared<assets::Image>();
    image->width = image->height = size;
    image->rgba.resize(size_t(size) * size * 4);
    const float s = float(look.seed) * 7.3F;
    const auto srgb = [](float v) { return uint8_t(marks::srgb(v) * 255 + 0.5F); };
    std::vector<uint32_t> rows(size); std::iota(rows.begin(), rows.end(), 0U); std::for_each(std::execution::par, rows.begin(), rows.end(), [&](uint32_t y) {
        for (uint32_t x = 0; x < size; ++x) {
            const glm::vec2 p = (glm::vec2(x, y) + 0.5F) / float(size) - 0.5F;
            const float r = glm::length(p) / 0.146F, a = std::atan2(p.y, p.x), pi2 = glm::two_pi<float>();
            const vec3 dir(std::cos(a), std::sin(a), 0);
            // Fibres run out from the pupil; they part round small pits and meet a ragged ring a third of the way.
            const float bend = 0.10F * noise(vec3(dir.x * 3, dir.y * 3, r * 2.5F + s), 1);
            const vec3 turned(std::cos(a + bend) * 1.0F, std::sin(a + bend), 0);
            const float fine = noise(vec3(turned.x * 34, turned.y * 34, r * 1.6F + s), 2), broad = noise(vec3(turned.x * 11, turned.y * 11, r * 1.1F + s), 3), hair = noise(vec3(turned.x * 70, turned.y * 70, r * 3 + s), 4);
            const float ring = 0.58F + 0.05F * noise(vec3(dir.x * 6, dir.y * 6, s), 5);
            const float fibre = std::clamp(0.72F + 0.55F * fine + 0.35F * broad + 0.22F * hair, 0.15F, 1.7F);
            const float pit = ease(0.22F, 0.0F, marks::spots(vec3(turned.x * 3.2F * (0.4F + r), turned.y * 3.2F * (0.4F + r), s), 6).near) * ease(0.5F, 0.65F, r) * 0.5F;
            vec3 iris = glm::mix(look.inner, look.iris, ease(ring - 0.10F, ring + 0.10F, r + 0.06F * fine)) * fibre * (1 - pit);
            iris *= 1 + 0.35F * std::exp(-std::pow((r - ring) / 0.045F, 2.0F));
            iris *= 0.55F * glm::mix(1.0F, 0.16F, ease(0.74F, 1.0F, r));                                   // The dark rim.
            iris *= glm::mix(0.35F, 1.0F, ease(look.pupil, look.pupil + 0.09F, r));
            const float pupil = ease(look.pupil + 0.025F, look.pupil - 0.015F, r + 0.012F * fine);
            iris = glm::mix(iris, vec3(0.0015F), pupil);
            // The white: never white; yellower and redder toward the corners, with branching veins.
            const float out = ease(1.0F, 2.6F, r), wander = 0.25F * noise(vec3(p * 22.0F, s), 7) + 0.10F * noise(vec3(p * 70.0F, s), 8);
            float vein = 0;
            for (int k = 0; k < 2; ++k) {
                const float n = k == 0 ? 7.0F : 15.0F, c = (a + wander * (k == 0 ? 1.0F : 1.6F)) / pi2 * n, near = std::abs(c - std::round(c)) / n * pi2 * r, own = marks::unit(marks::hash(int(std::round(c)), k, 3, look.seed));
                vein = std::max(vein, std::exp(-std::pow(near / (k == 0 ? 0.030F : 0.016F), 2.0F)) * ease(1.25F + 0.7F * own, 2.3F, r) * (0.35F + 0.65F * own));
            }
            vec3 white = vec3(0.290F, 0.246F, 0.218F) * glm::pow(vec3(0.97F, 0.80F, 0.74F), vec3(out * (0.6F + 1.3F * look.red))) * (0.97F + 0.05F * noise(vec3(p * 60.0F, s), 9));
            white = glm::mix(white, vec3(0.42F, 0.10F, 0.08F), std::clamp(vein * (0.12F + look.red * 1.25F), 0.0F, 0.80F));
            white *= glm::mix(vec3(0.60F, 0.60F, 0.64F), vec3(1), ease(1.0F, 1.18F, r));           // The limbus is soft and a little blue.
            const vec3 c = glm::mix(iris, white, ease(0.955F, 1.055F, r));
            auto* q = reinterpret_cast<uint8_t*>(&image->rgba[(size_t(y) * size + x) * 4]);
            for (int k = 0; k < 3; ++k) { q[k] = srgb(c[k]); }
            q[3] = 255;
        }
    });
    return image;
}

} // namespace engine::human

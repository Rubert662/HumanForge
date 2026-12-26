#pragma once

#include "human/body.hpp"
#include "human/hair.hpp"
#include "human/skin.hpp"

#include <nlohmann/json.hpp>

namespace engine::human {

struct EyeLook {
    glm::vec3 iris{0.085F, 0.050F, 0.024F}, inner{0.16F, 0.090F, 0.035F};  // Linear; round the pupil it may be another colour.
    float pupil = 0.36F;   // Of the iris.
    float red = 0.35F;     // Veins of the white.
    uint32_t seed = 1;
    bool operator==(const EyeLook&) const = default;
};
std::shared_ptr<assets::Image> paintEye(const EyeLook& look, uint32_t size = 1024);

// Everything that makes one person, as it is saved and shared between a game and the tool that makes people.
struct Person {
    std::string name;
    Shape shape;
    SkinLook skin;
    HairLook hair;
    EyeLook eyes;
    nlohmann::json wear = nlohmann::json::object();  // By garment slot; whoever dresses people reads it.
};
Person readPerson(const nlohmann::json& from);
nlohmann::json writePerson(const Person& person);

} // namespace engine::human

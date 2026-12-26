#pragma once
// What somebody wears, piece by piece. Each garment is sewn once for a body and kept, in memory and on disk, so putting it on again, taking it off or
// dyeing it costs next to nothing. Only what lies under a garment and bears it makes it hang differently.
#include "human/body.hpp"
#include "human/figure.hpp"
#include "human/garment.hpp"
#include "human/kept.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace engine::human {

struct Piece {
    std::string name, kind;
    std::shared_ptr<const Kept> cut, coat;   // The sewn mesh, and the materials painted for it: none when they came with the mesh. No cut: not sewn yet.
    std::shared_ptr<const assets::Mesh> under;   // Cloth over it: `cut` without what that hides, and drawn in a little.
    glm::vec3 tint{1};                       // Plain cloth is painted without its colour, which goes on top.
    bool rough = false;                      // Only a quick coat of paint so far.
};

class Wardrobe {
public:
    using Json = nlohmann::json;
    // `folders`: where finished pieces are looked for; new ones go into the last.
    void open(Json garments, std::vector<std::filesystem::path> folders);
    ~Wardrobe();

    // Somebody's "wear" is a list of names, or of objects with a "name" and whatever is different about theirs.
    static std::string nameOf(const Json& worn) { return worn.is_string() ? worn.get<std::string>() : worn.value("name", ""); }
    Json spec(const Json& worn) const;       // The garment with those differences; null when there is no such garment.
    std::string kindOf(const std::string& name) const { const auto g = spec(name); return g.is_object() ? g.value("kind", "top") : ""; }
    static int layer(const std::string& kind);
    static glm::vec3 tintOf(const Json& spec);   // As Piece::tint.
    const Json& garments() const { return garments_; }

    struct Wish {
        bool sew = true;                     // False: only what is ready; the rest comes back without a cut.
        bool fine = true;                    // False: a quick coat will do where there is no fine one yet.
        uint32_t most = 2048;                // Texels across a garment: one of a crowd needs half.
        std::string only;                    // Sew nothing but this one.
        std::function<void(const std::string& name, float share)> progress;
    };
    // Innermost first.
    std::vector<Piece> dress(const Atlas& atlas, const Body& body, const Rig& rig, const Json& wear, const std::array<glm::quat, driverCount>* stance, const Wish& wish) const;

    // One piece as a mesh of its own, or all of them as one. `dyed`: with the colour in the material.
    static std::shared_ptr<assets::Mesh> mesh(const Piece& piece, std::shared_ptr<const assets::Skeleton> skeleton, bool dyed);
    static std::shared_ptr<assets::Mesh> together(const std::vector<Piece>& pieces, std::shared_ptr<const assets::Skeleton> skeleton);
    static std::vector<uint8_t> hidden(const std::vector<Piece>& pieces);   // The skin nobody sees under them.
    static float sole(const std::vector<Piece>& pieces);

private:
    std::shared_ptr<const Kept> find(const std::string& key) const;
    std::shared_ptr<const Kept> put(const std::string& key, Kept what, bool onDisk) const;
    Json garments_ = Json::array();
    std::vector<std::filesystem::path> folders_;
    mutable std::mutex door_;
    mutable std::map<std::string, std::shared_ptr<const Kept>> near_;
    mutable std::deque<std::pair<std::string, std::shared_ptr<const assets::Mesh>>> under_;
    mutable std::deque<std::string> order_;  // The oldest first.
    mutable std::vector<std::future<void>> writing_;
};

} // namespace engine::human

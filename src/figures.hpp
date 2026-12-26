#pragma once
// The people made from one body (engine human/): who has which shape, and their meshes, made off to the side and handed over when asked for.
#include "human/figure.hpp"
#include "human/garment.hpp"
#include "human/gear.hpp"
#include "human/kept.hpp"
#include "human/outfit.hpp"
#include "human/person.hpp"
#include "human/shapes.hpp"
#include "human/soft.hpp"
#include "stride.hpp"
#include <atomic>
#include <deque>
#include <future>
#include <mutex>
#include <set>

namespace studio {
namespace eh = engine::human;

class Figures {
public:
    using MeshPtr = std::shared_ptr<const engine::assets::Mesh>;
// One person as they are now. Parts are "body", "hair", "hair far" and "wear"; the tool that makes people has "wear:NAME" for each garment instead.
    // rows: the body vertex of each blend shape row, by part; roots: where each hair vertex grows; grown: the hair before any of it was hidden; hidden: skin under clothes; stale: parts made for an earlier shape and moved along.
    struct Made { eh::Person person; eh::Paint paint; std::shared_ptr<eh::Body> body; std::shared_ptr<eh::Rig> rig; std::map<std::string, MeshPtr> parts, grown; std::map<std::string, std::vector<uint32_t>> rows, roots; std::vector<eh::Piece> pieces; std::set<std::string> stale; std::vector<uint8_t> hidden; eh::HairLook hairOf; bool one = false; std::shared_ptr<const eh::Moves> moves; Skeleton23 bones; };

    // Only the body everyone is made from and the wardrobe, for the tool that makes people.
    void open(const std::filesystem::path& folder, const std::filesystem::path& garments, const std::filesystem::path& keep) { atlas_ = std::make_unique<eh::Atlas>(folder / "body.human"); json all; std::ifstream(garments) >> all; wardrobe_.open(std::move(all), {keep}); whole_ = true; }
    const eh::Atlas& atlas() const { return *atlas_; }
    const eh::Wardrobe& wardrobe() const { return wardrobe_; }
    std::string kindOf(const std::string& garment) const { return wardrobe_.kindOf(garment); }
    float hatOf(const nlohmann::json& wear) const { for (const auto& w : wear) { if (const auto g = wardrobe_.spec(w); g.is_object() && g.value("kind", "") == "hat") { return float(eh::readHat(g).kind); } } return 0; }

    // ---- For the tool: each step remakes only what it is about, and the rest stays the very same meshes. ----
    using Progress = std::function<void(const std::string&, float)>;
    // The body itself, at once; hair and clothes move along with the skin until their own turn comes. Clothes that are ready are put on.
    Made shaped(const Made* last, const eh::Person& recipe, const eh::Paint& paint) const {
        const bool same = last && last->person.shape == recipe.shape; Made m; if (same) { m = *last; m.person = recipe; m.paint = paint; } else { m = body(recipe, paint); if (last) { m.hairOf = last->hairOf; for (const char* part : {"hair"}) { if (last->grown.contains(part)) { m.grown[part] = moved(m, *last, part, last->grown.at(part)); m.roots[part] = last->roots.at(part); m.stale.insert(part); } } } }
        outfit(m, last, {.sew = false, .fine = false, .only = {}, .progress = {}}); return m;
    }
    // One garment that is not ready yet.
    Made sewn(const Made& from, const eh::Person& recipe, const std::string& name, const Progress& progress) const { Made m = from; m.person.wear = recipe.wear; outfit(m, &from, {.sew = true, .fine = false, .only = name, .progress = progress}); return m; }
    // Its fine coat of paint.
    Made coated(const Made& from, const std::string& name, const Progress& progress) const { Made m = from; outfit(m, &from, {.sew = true, .fine = true, .only = name, .progress = progress}); return m; }
    Made haired(const Made& from, const eh::HairLook& look) const { Made m = from; m.person.hair = look; hair(m); m.stale.erase("hair"); tuck(m); return m; }
    // What is still to be done for a person to be as the recipe says: a garment to sew, one to paint. Empty: nothing.
    static std::string unsewn(const Made& m) { for (const auto& p : m.pieces) { if (!p.cut) { return p.name; } } return ""; }
    static std::string unpainted(const Made& m) { for (const auto& p : m.pieces) { if (p.cut && p.rough) { return p.name; } } return ""; }
    // Sews a garment nobody has on yet, so that it is there when asked for. Returns whether there was anything to do.
    void prepare(const Made& on, json wear, const std::string& name) const { wardrobe_.dress(*atlas_, *on.body, *on.rig, wear, nullptr, {.sew = true, .fine = true, .only = name, .progress = {}}); }
private:
    Made body(const eh::Person& recipe, const eh::Paint& paint) const {
        Made m; m.person = recipe; m.paint = paint; m.body = std::make_shared<eh::Body>(atlas_->build(recipe.shape)); m.rig = std::make_shared<eh::Rig>(*atlas_, *m.body); m.moves = std::make_shared<eh::Moves>(eh::moves(*atlas_, *m.body)); m.bones.slope = 0.13F;
        const auto rest = m.rig->rest(); const auto parents = eh::Rig::parents(); for (size_t j = 0; j < jointCount; ++j) { m.bones.at[j] = rest[j]; m.bones.parent[j] = parents[j]; } return m;
    }
    void hair(Made& m) const { for (const auto& [part, every] : {std::pair{"hair", m.one ? 2U : 1U}, std::pair{"hair far", 9U}}) { if (whole_ && every > 1) { continue; } auto mesh = std::make_shared<engine::assets::Mesh>(); mesh->skeleton = m.rig->skeleton; auto look = m.person.hair; look.hat = hatOf(m.person.wear); if (every > 1) { look.arms = 0; look.chest = 0; } eh::growHair(*atlas_, *m.body, look, *mesh, every, m.rig.get()); auto& roots = m.roots[part]; roots.resize(mesh->vertices.size()); for (size_t i = 0; i < roots.size(); ++i) { roots[i] = mesh->vertices[i].morph; } m.rows[part] = eh::addShapes(*atlas_, *m.body, *m.moves, *mesh, whole_); m.parts[part] = m.grown[part] = std::move(mesh); } m.hairOf = m.person.hair; }
    // No hair where the skin it grows on is hidden: it would come through the cloth.
    void tuck(Made& m) const {
        for (const char* part : {"hair", "hair far"}) { const auto g = m.grown.find(part); if (g == m.grown.end()) { continue; } m.parts[part] = g->second; if (m.hidden.empty()) { continue; } const auto f = m.parts.find(part); const auto r = m.roots.find(part); if (f == m.parts.end() || !f->second || r == m.roots.end()) { continue; } auto mesh = std::make_shared<engine::assets::Mesh>(*f->second); auto& at = mesh->indices; size_t kept = 0; const size_t all = at.size(); for (size_t i = 0; i + 2 < at.size(); i += 3) { const uint32_t root = r->second[at[i]]; if (root < m.hidden.size() && ((m.hidden[root] & 1U) || eh::sunk(m.hidden[root]) > 0)) { continue; } for (size_t k = 0; k < 3; ++k) { at[kept++] = at[i + k]; } } at.resize(kept); if (kept != all) { f->second = std::move(mesh); } }
    }
    // A part made for another shape, moved by as much as the skin it lies on. `out`: a little looser where there is more of the body than before.
    MeshPtr moved(Made& m, const Made& last, const std::string& part, const MeshPtr& mesh, bool out = false) const {
        const auto rows = last.rows.find(part); if (!mesh || (rows == last.rows.end() && !out)) { return nullptr; } auto to = std::make_shared<engine::assets::Mesh>(*mesh); to->skeleton = m.rig->skeleton;
        for (size_t i = 0; i < to->vertices.size(); ++i) { auto& v = to->vertices[i]; if (!out) { if (v.morph >= rows->second.size()) { v.morph = UINT32_MAX; continue; } v.morph = rows->second[v.morph]; } if (v.morph >= m.body->fine.size()) { continue; } const vec3 by = m.body->fine[v.morph] - last.body->fine[v.morph]; const float grown = glm::dot(by, v.normal); v.position += by + v.normal * (out && std::abs(grown) > 0.0002F ? 0.0012F + 0.25F * std::max(0.0F, grown) : 0.0F); if (i < to->centres.size()) { to->centres[i] += m.body->centre[v.morph] - last.body->centre[v.morph]; } }
        m.rows[part] = eh::addShapes(*atlas_, *m.body, *m.moves, *to, whole_); return to;
    }
    // How far out the arms must hang to pass the hips and what is worn on them.
    static float clearance(const Made& m) {
        const auto& at = m.bones.at; const vec3 s = at[jLArm], e = at[jLFore]; const float bend = (e.x - s.x) / std::max(s.y - e.y, 0.05F), arm = glm::distance(s, e) + glm::distance(e, at[jLHand]); float most = 0;
        for (const auto& [name, mesh] : m.parts) {
            if (!mesh || !(name == "wear" || name == "body" || name.starts_with("wear:"))) { continue; } const float thick = name == "body" ? 0.036F : 0.040F;
            for (const auto& v : mesh->vertices) { const float down = s.y - 0.015F - v.position.y, x = std::abs(v.position.x), z = v.position.z - s.z; if (down < 0.50F * arm || down > 1.22F * arm || z < -0.05F || z > 0.13F || x > s.x + 0.55F * bend * down) { continue; } most = std::max(most, (x + thick - s.x) / down); }
        }
        return std::min(std::atan(most), 0.34F);
    }
    // The skin that shows under these clothes.
    void bare(Made& m, const std::string& suffix, const std::vector<uint8_t>& hidden) const { auto mesh = eh::figure(*atlas_, *m.body, *m.rig, m.paint); if (!hidden.empty()) { eh::hideSkin(*atlas_, hidden, *mesh); } m.rows["body" + suffix] = eh::addShapes(*atlas_, *m.body, *m.moves, *mesh, whole_); m.parts["body" + suffix] = std::move(mesh); }
    void outfit(Made& m, const Made* last, const eh::Wardrobe::Wish& wish) const {
        const bool same = last && last->body == m.body; auto pieces = wardrobe_.dress(*atlas_, *m.body, *m.rig, m.person.wear, nullptr, wish); std::map<std::string, MeshPtr> parts; std::set<std::string> stale; std::vector<uint8_t> hidden;
        const auto before = [&](const std::string& name) -> const eh::Piece* { if (last) { for (const auto& p : last->pieces) { if (p.name == name) { return &p; } } } return nullptr; }; const auto hide = [&](const eh::Piece& p) { if (p.cut) { eh::cover(hidden, p.cut->hidden); } };
        for (auto& p : pieces) {
            const std::string part = "wear:" + p.name; const auto* old = before(p.name); const auto there = last ? last->parts.find(part) : std::map<std::string, MeshPtr>::const_iterator{}; const bool had = last && there != last->parts.end() && there->second;
            if (p.cut) { if (same && had && old && old->cut == p.cut && old->under == p.under && old->coat == p.coat) { parts[part] = there->second; } else { auto mesh = eh::Wardrobe::mesh(p, m.rig->skeleton, false); eh::followSkin(*m.body, *mesh); m.rows[part] = eh::addShapes(*atlas_, *m.body, *m.moves, *mesh, true); parts[part] = std::move(mesh); } hide(p); }
            else if (had) { if (same) { parts[part] = there->second; } else { parts[part] = moved(m, *last, part, there->second); } stale.insert(part); if (old) { hide(*old); } }
        }
        std::erase_if(m.parts, [](const auto& e) { return e.first.starts_with("wear:"); }); std::erase_if(m.stale, [](const auto& e) { return e.starts_with("wear:"); }); m.parts.insert(parts.begin(), parts.end()); m.stale.insert(stale.begin(), stale.end()); const float sole = eh::Wardrobe::sole(pieces); m.pieces = std::move(pieces); m.bones.sole = sole;
        const bool skin = !same || !m.parts.contains("body") || hidden != m.hidden || last->paint.maps.sheet[0].colour != m.paint.maps.sheet[0].colour || last->paint.eyeColour != m.paint.eyeColour; const bool more = !same || hidden != m.hidden; m.hidden = std::move(hidden); if (skin) { bare(m, "", m.hidden); } if (more || !m.parts.contains("hair")) { tuck(m); } m.bones.wide = clearance(m);
    }
    std::unique_ptr<eh::Atlas> atlas_;
    eh::Wardrobe wardrobe_; bool whole_ = false;   // whole_: every vertex of every mesh may be moved while it is shown.
};
} // namespace studio

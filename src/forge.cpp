// HumanForge: makes people by hand. A person stands on a turntable; a ring of light lies round them where the pointer is, and says
// how much they measure there. Take hold and pull, and they change. What is made here is saved as the same recipe the games read.
//
// While something is being changed the meshes stay as they are: the graphics card moves every vertex to where it now belongs
// (engine human/live.hpp). Once the hand lets go they are made afresh in the background, hair first, then clothes, and swapped in.
#include "core/jobs.hpp"
#include "figures.hpp"
#include "human/live.hpp"
#include "human/shapes.hpp"
#include "platform/keys.hpp"
#include "platform/window.hpp"
#include "platform/frame_pacer.hpp"
#include "render/frame/renderer.hpp"
#include "ui/overlay.hpp"
#include "assets/animation.hpp"
#include <iostream>
#include <cstdlib>
#include "values.hpp"
#include "world/scene.hpp"
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <random>
#include <set>
#include <sstream>

namespace forge {
using engine::world::Entity; using engine::world::World; using studio::jointCount; using studio::saturate; using studio::smooth;
using json = nlohmann::json;
std::filesystem::path root;

constexpr int ringSteps = 96;
constexpr const char* underwear = "compression shorts"; constexpr const char* undertop = "sports bra";

// How the room is lit. Colours are linear; places are round the person, in metres.
struct Lamp { vec3 at, colour; float power, size, inner, outer; };
struct Setting { const char* id; const char* label; Lamp key, rim, fill; float ambient; vec3 room; float exposure; };
const std::array<Setting, 5> settings{{
    {"studio", "Studio", {{-1.7F, 2.7F, 2.3F}, {1.0F, 0.93F, 0.84F}, 62, 0.42F, 24, 40}, {{1.9F, 2.5F, -2.1F}, {0.80F, 0.88F, 1.0F}, 70, 0.30F, 24, 40}, {{2.6F, 1.5F, 1.9F}, {0.72F, 0.80F, 1.0F}, 9, 0.60F, 30, 50}, 0.30F, {0.020F, 0.020F, 0.022F}, 1.0F},
    {"noon", "Noon sun", {{-1.3F, 5.2F, 2.0F}, {1.0F, 0.95F, 0.86F}, 300, 0.05F, 16, 28}, {{1.8F, 2.6F, -2.4F}, {0.62F, 0.78F, 1.0F}, 24, 0.50F, 24, 44}, {{2.6F, 0.4F, 1.6F}, {1.0F, 0.80F, 0.58F}, 11, 0.70F, 34, 60}, 0.85F, {0.16F, 0.19F, 0.23F}, 0.92F},
    {"golden", "Last sun", {{-3.6F, 1.95F, 1.7F}, {1.0F, 0.60F, 0.28F}, 175, 0.08F, 16, 30}, {{2.6F, 2.2F, -2.6F}, {1.0F, 0.52F, 0.26F}, 60, 0.16F, 20, 36}, {{2.3F, 2.2F, 2.2F}, {0.44F, 0.56F, 0.92F}, 11, 0.70F, 34, 60}, 0.38F, {0.085F, 0.052F, 0.040F}, 1.05F},
    {"night", "Street at night", {{-1.0F, 3.9F, 1.1F}, {1.0F, 0.55F, 0.22F}, 74, 0.10F, 28, 46}, {{2.3F, 1.7F, -1.9F}, {0.32F, 0.55F, 1.0F}, 46, 0.18F, 24, 40}, {{2.6F, 1.1F, 2.2F}, {0.30F, 0.42F, 0.80F}, 4, 0.60F, 34, 60}, 0.07F, {0.008F, 0.009F, 0.013F}, 1.25F},
    {"cloud", "Overcast", {{-0.5F, 4.4F, 1.9F}, {0.90F, 0.95F, 1.0F}, 58, 1.60F, 40, 66}, {{0.9F, 3.6F, -2.0F}, {0.88F, 0.94F, 1.0F}, 26, 1.40F, 40, 66}, {{2.4F, 1.8F, 2.4F}, {0.86F, 0.92F, 1.0F}, 12, 1.20F, 40, 66}, 1.10F, {0.21F, 0.23F, 0.25F}, 0.95F},
}};

class Forge final {
public:
    Forge() {
        const auto content = root / "content/human"; if (!std::filesystem::exists(content / "body.human")) { throw std::runtime_error("content/human/body.human is missing"); }
        const char* target = std::getenv("HUMANFORGE_EXPORT");
        game_ = target && *target ? std::filesystem::path(target) : root / "exports";
        if (!target || !*target) {
            std::filesystem::create_directories(game_);
            if (!std::filesystem::exists(game_ / "people.json")) { std::ofstream(game_ / "people.json") << "[]"; }
        }
        figures_.open(content, std::filesystem::exists(game_ / "garments.json") ? game_ / "garments.json" : content / "garments.json", root / "kept");
        const json people = read(game_ / "people.json"); if (people.is_array() && !people.empty()) { now_ = kept_ = eh::readPerson(people[0]); } else {
            now_.name = "Alex";
            now_.wear = json::array({"grey tee", "black shorts", "sand trainers"});
            kept_ = now_;
        }
        for (const auto& g : figures_.wardrobe().garments()) { const auto kind = g.value("kind", "top"); if (kind == "fabric") { fabrics_.push_back(g.at("name")); continue; } catalogue_.push_back({{"name", g.at("name")}, {"kind", kind}, {"rail", g.value("rail", kind == "top" ? "Tops" : kind == "bottoms" ? "Bottoms" : kind == "shoes" || kind == "sock" ? "Shoes" : "Extras")}}); } wake(); ring_ = ringMesh();
    }
    ~Forge() { stop_ = true; if (making_.valid()) { making_.wait(); } if (preparing_.valid()) { preparing_.wait(); } if (painting_.valid()) { painting_.wait(); } if (shaping_.valid()) { shaping_.wait(); } }

    std::string_view uiKeys() const { return "ZYCRSPFH1234567890\r\x18\x06\x1d"; }

    void tick(float dt, const engine::platform::Controls& controls, World& world) {
        was_ = in_; in_ = controls; time_ += dt;
        if (!begun_) { begin(world); }
        hands(dt); gather(world); follow(dt); figure(dt); look(world, dt); hover(world); light(world, dt);
    }
    void present(engine::world::Scene& scene) {
        const Setting& s = settings[size_t(setting_)]; const float k = 1 - std::exp(-3.0F * 0.016F); ambient_ = glm::mix(ambient_, s.ambient, k); room_ = glm::mix(room_, s.room, k); exposure_ = glm::mix(exposure_, s.exposure, k);
        scene.effects.fogTint = room_; scene.exposure.multiplier = exposure_; scene.indirectIntensity = ambient_;
    }

    // ---- Drawing the person ----
    bool poses(Entity e) const { return e == band_ || !partOf(e).empty(); }
    void pose(Entity e, const engine::assets::Skeleton& skeleton, float share, engine::assets::Pose& pose) const {
        if (e == band_) { for (size_t i = 0; i < ringSteps; ++i) { pose.translation[i] = hoop_[i]; pose.rotation[i] = hoopTurn_[i]; } return; }
        if (!shown_) { return; } std::array<quat, jointCount> turns; for (size_t j = 0; j < jointCount; ++j) { turns[j] = glm::slerp(before_.turn[j], bones_.turn[j], share); }
        shown_->rig->pose(turns, touch_, pose.rotation); const auto live = live_ ? live_->joints() : std::span<const vec3>{};
        if (!live.empty()) { for (size_t i = 0; i < skeleton.nodes.size(); ++i) { const int p = skeleton.nodes[i].parent; pose.translation[i] = p < 0 ? live[i] : live[i] - live[size_t(p)]; } }
        pose.translation[size_t(studio::jHips)] = glm::mix(before_.hips, bones_.hips, share);
    }
    bool shapes(Entity e, const engine::assets::Mesh& mesh, float share, std::vector<float>& weights) const {
        if (!shown_ || e == band_ || weights.size() != eh::flexCount) { return false; } std::array<quat, jointCount> turns; for (size_t j = 0; j < jointCount; ++j) { turns[j] = glm::slerp(before_.turn[j], bones_.turn[j], share); }
        (void)mesh; eh::flex(*shown_->rig, turns, touch_, mien_, 0.5F - 0.5F * std::cos(breath_ * 6.2831853F), weights); soft_.put(eh::Soft::give(shown_->person.shape, shown_->person.hair), share, weights); return true;
    }
    void bend(Entity e, const engine::assets::Mesh&, std::span<glm::vec4> rows) const {
        if (!shown_ || !live_) { return; } const auto f = shown_->rows.find(std::string(partOf(e))); if (f != shown_->rows.end()) { live_->add(f->second, rows); }
    }
    std::string_view partOf(Entity e) const { for (const auto& [part, t] : things_) { if (t.entity == e) { return part; } } return {}; }
    std::shared_ptr<const engine::assets::Mesh> mesh(std::string_view name) {
        if (name == "ring") { return ring_; } for (const auto& [part, t] : things_) { if (t.asset == name) { return t.mesh; } } return {};
    }
    std::vector<std::shared_ptr<const engine::assets::Mesh>> retire() { return std::exchange(old_, {}); }

    // ---- What the interface asks for ----
    bool handleUi(std::string_view action) {
        std::istringstream all{std::string(action)}; bool known = false;
        for (std::string one; std::getline(all, one, ';');) { known = act(one) || known; } return known;
    }
    json status() const {
        json v = json::object(); auto p = now_; for (const auto& name : watched_) { if (const float* f = value(p, name)) { v[name] = *f; } }
        json out{{"values", v}, {"name", now_.name}, {"mode", mode_}, {"setting", settings[size_t(setting_)].label}, {"settingId", settings[size_t(setting_)].id}, {"motion", motion_}, {"speed", speed_}, {"undo", past_.size()}, {"redo", next_.size()}, {"busy", busy()}, {"work", work()}, {"compare", compare_},
            {"girth", girth_}, {"region", over_ >= 0 ? region(over_).label : ""}, {"held", held_ >= 0}, {"tag", {tag_.x, tag_.y}}, {"height", now_.shape.height}, {"wear", wornNames()}, {"weeks", now_.shape == trained_ ? weeks_ : 0.0F}, {"row", row_}, {"pad", pad_}, {"beforeHeld", padBefore_}, {"tone", {now_.skin.tone.x, now_.skin.tone.y, now_.skin.tone.z}}, {"dye", {now_.hair.colour.x, now_.hair.colour.y, now_.hair.colour.z}}, {"iris", {now_.eyes.iris.x, now_.eyes.iris.y, now_.eyes.iris.z}}, {"note", note_}, {"noteAge", time_ - noteAt_}, {"zoom", near_}, {"locked", locks_}, {"mass", mass()}, {"shown", bool(shown_)}};
        out["ranges"] = json::object(); for (const auto& name : watched_) { const Range r = range(name); out["ranges"][name] = {r.low, r.high}; } out["garments"] = catalogue_; out["fabrics"] = fabricNames_; out["people"] = names_; out["styles"] = styleNames_; out["library"] = libraryNames_; out["bodies"] = bodyNames_; out["pictures"] = pictures_;
        const auto rgb = [](vec3 c) { return json::array({c.x, c.y, c.z}); }; out["colours"] = {{"hair", rgb(now_.hair.colour)}, {"tips", rgb(now_.hair.tips)}, {"beard", rgb(now_.hair.beardColour)}, {"skin", rgb(now_.skin.tone)}, {"lips", rgb(now_.skin.lipColour)}, {"cheeks", rgb(now_.skin.blushColour)}, {"lids", rgb(now_.skin.shadowColour)}, {"nails", rgb(now_.skin.polishColour)}, {"iris", rgb(now_.eyes.iris)}};
        json outfit = json::object(); for (const auto& w : now_.wear) { const auto name = eh::Wardrobe::nameOf(w); const auto spec = figures_.wardrobe().spec(w); if (!spec.is_object()) { continue; } json one{{"fit", w.is_object() ? w.value("fit", 0.0F) : 0.0F}, {"fabric", spec.contains("fabric") && spec.at("fabric").is_string() ? spec.at("fabric").get<std::string>() : std::string()}}; if (spec.contains("colour") && spec.at("colour").is_array() && !spec.at("colour").empty()) { one["colour"] = spec.at("colour")[0]; } const auto kind = spec.value("kind", ""); if ((kind == "top" || kind == "bottoms") && !spec.value("whole", false) && (kind == "top" || spec.value("brief", 0.0F) <= 0)) { one["long"] = w.is_object() ? w.value("long", 0.0F) : 0.0F; } if (kind == "top" && spec.value("sleeve", -1.0F) > 0) { one["sleeves"] = w.is_object() ? w.value("sleeves", 0.0F) : 0.0F; } outfit[name] = one; } out["outfit"] = outfit; return out;
    }

private:
    using Made = studio::Figures::Made; using MeshPtr = studio::Figures::MeshPtr; using MadePtr = std::shared_ptr<Made>;
    static json read(const std::filesystem::path& f) { std::ifstream in(f); if (!in) { return json{}; } try { return json::parse(in); } catch (const std::exception&) { return json{}; } }
    void say(std::string text) { note_ = std::move(text); noteAt_ = time_; }
    bool busy() const { return making_.valid() || painting_.valid() || shaping_.valid() || coming_ || outstanding_; }
    json wornNames() const { json out = json::array(); for (const auto& w : now_.wear) { out.push_back(eh::Wardrobe::nameOf(w)); } return out; }
    // What is being done, and how far along it is. Sewing tells by itself; the rest goes by how long it took the last times.
    struct Work { std::string label, garment; float expected = 1; std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now(); std::atomic<float> share{-1}; };
    using WorkPtr = std::shared_ptr<Work>;
    static float took(const Work& w) { return std::chrono::duration<float>(std::chrono::steady_clock::now() - w.since).count(); }
    WorkPtr starts(const std::string& label, const std::string& kind) { auto w = std::make_shared<Work>(); w->label = label; const auto f = cost_.find(kind); w->expected = f == cost_.end() ? 2.0F : f->second; kinds_[w.get()] = kind; return w; }
    void ends(WorkPtr& w) { if (!w) { return; } const auto k = kinds_.find(w.get()); if (k != kinds_.end()) { auto& c = cost_[k->second]; const float t = took(*w); c = c <= 0 ? t : glm::mix(c, t, 0.5F); kinds_.erase(k); } w = nullptr; }
    json work() const {
        json out = json::array(); for (const auto& w : {make_, coat0_}) { if (!w) { continue; } const float t = took(*w); if (t < 0.25F && w->expected < 0.5F) { continue; } const float real = w->share.load(), share = real >= 0 ? real : t < w->expected ? 0.95F * t / w->expected : 0.95F; const float left = real > 0.08F ? t / real * (1 - real) : std::max(0.0F, w->expected - t); out.push_back({{"label", w->label}, {"garment", w->garment}, {"share", share}, {"left", left}}); } return out;
    }
    // A rough guess at kilograms, from how much room the body takes.
    float mass() const { return shape_ ? volume_ * 1010.0F : 0; }

    void begin(World& world) {
        begun_ = true; for (const Entity e : world.entities()) { const auto& n = world.identity(e).name; if (n == "Eye") { eye_ = e; } else if (n == "Key") { lamp_[0] = e; } else if (n == "Rim") { lamp_[1] = e; } else if (n == "Fill") { lamp_[2] = e; } }
        band_ = world.spawn("Ring", engine::world::Kind::mesh); engine::world::Mesh m; m.asset = "game://ring"; m.castsShadow = false; world.setMesh(band_, m); for (auto& p : hoop_) { p = vec3(0, -5, 0); } for (auto& q : hoopTurn_) { q = quat(1, 0, 0, 0); } listPeople(); readPresets();
    }

    // ---- Making ----
    // Nobody stands here without at least shorts, a woman not without a top either, and nobody is drawn before they are dressed.
    eh::Person decent(eh::Person p) const { bool below = false, above = p.shape.male > 0.5F; for (const auto& g : p.wear) { const auto spec = figures_.wardrobe().spec(g); if (!spec.is_object()) { continue; } const auto kind = spec.value("kind", "top"); const bool whole = spec.value("whole", false); below = below || kind == "bottoms" || whole; above = above || kind == "top"; } if (!p.wear.is_array()) { p.wear = json::array(); } if (!above) { p.wear.push_back(undertop); } if (!below) { p.wear.insert(p.wear.begin(), underwear); } p.hair.hat = figures_.hatOf(p.wear); return p; }
    void wake() { changed_ = true; stirred_ = time_; paintWanted_ = 1; }
    void follow(float) {
        // The shape as it is asked for now, worked out beside the frame, newest wins.
        if (shaping_.valid() && shaping_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) { shape_ = shaping_.get(); if (live_ && shown_) { if (shapeOf_ == shown_->person.shape) { live_->settle(); } else { live_->become(*shape_); } fit(); } measureVolume(); }
        const eh::Shape wanted = compare_ ? kept_.shape : now_.shape; if (!shaping_.valid() && !(wanted == shapeOf_)) { shapeOf_ = wanted; shaping_ = std::async(std::launch::async, [this, wanted] { return std::make_shared<eh::Body>(figures_.atlas().build(wanted)); }); }
        // Skin. While somebody works on it a quick coat comes first; for anything else the old one stays until the fine one is dry, so nothing blurs in between.
        if (painting_.valid() && painting_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) { paint_ = painting_.get(); fresh_ = true; ends(coat0_); }
        eh::matchSkin(now_.shape, now_.skin);
        now_.skin.fade = now_.hair.top < 0.040F ? now_.hair.fade : 0.0F; now_.skin.recede = now_.hair.recede; now_.skin.browArch = now_.hair.browArch; now_.skin.browThick = now_.hair.browThick; now_.skin.browLift = now_.hair.browLift; now_.skin.browSoft = now_.hair.browSoft; now_.skin.hairline = now_.hair.hairline;
        if (!painting_.valid() && !(now_.skin == painted_ && now_.eyes == paintedEyes_ && coat_ >= 3) && held_ < 0 && !dialing_ && (!shown_ || time_ - stirred_ > 0.25F)) {
            if (!(now_.skin == painted_ && now_.eyes == paintedEyes_)) { const bool seen = !shown_ || !(now_.skin.tone == painted_.tone) || mode_ == "skin"; coat_ = seen ? 0 : 2; painted_ = now_.skin; paintedEyes_ = now_.eyes; }
            const uint32_t size = std::min(finest_, coat_ == 0 ? 1024U : 4096U); coat_ = coat_ == 0 && finest_ > 1024U ? 1 : 3; coat0_ = starts(size > 1024U ? "Painting the skin" : "Skin", "skin" + std::to_string(size));
            const bool sameEyes = paintedEyesKept_ == paintedEyes_; painting_ = std::async(std::launch::async, [this, sameEyes, skin = painted_, eyes = paintedEyes_, size, before = paint_.maps] { engine::core::lowerThreadPriority(); eh::Paint p; if (sameEyes && paint_.eyeColour) { p.eyeColour = paint_.eyeColour; } p.maps = eh::paintSkin(figures_.atlas(), skin, size, size, &before); if (!p.eyeColour) { p.eyeColour = eh::paintEye(eyes); } return p; }); paintedEyesKept_ = paintedEyes_;
        }
        // The meshes for keeps, one job at a time: the body, then what is worn, then hair, then fine cloth.
        if (making_.valid() && making_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) { ends(make_); try { coming_ = making_.get(); } catch (const std::exception& e) { std::ofstream(root / "failed.json") << eh::writePerson(now_).dump(1); std::ofstream(root / "failed.txt") << e.what(); if (past_.empty()) { throw; } now_ = past_.back(); past_.pop_back(); wake2(); say("That one could not be made"); } }
        if (preparing_.valid() && preparing_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) { preparing_.get(); ready_.insert(prepared_); prepared_.clear(); }
        outstanding_ = false; if (making_.valid() || coming_ || !paint_.eyeColour) { return; }
        const auto recipe = decent(now_); const bool settled = held_ < 0 && !dialing_ && time_ - stirred_ > 0.30F;
        const auto go = [&](auto&& job) { making_ = std::async(std::launch::async, [job]() -> MadePtr { return std::make_shared<Made>(job()); }); };
        const auto sewAll = [this](Made m, const eh::Person& to, const WorkPtr& w, float from, float share) { m.person.wear = to.wear; const auto all = figures_.wardrobe().dress(figures_.atlas(), *m.body, *m.rig, to.wear, nullptr, {.sew = false, .fine = false, .only = {}, .progress = {}}); std::vector<std::string> names; for (const auto& p : all) { if (!p.cut) { names.push_back(p.name); } } if (names.empty()) { return figures_.shaped(&m, m.person, m.paint); } for (size_t i = 0; i < names.size(); ++i) { m = figures_.sewn(m, to, names[i], [&](const std::string&, float s) { w->share = from + share * (float(i) + s) / float(names.size()); }); } return m; };
        if (!shown_) { make_ = starts("Getting dressed", "first"); fresh_ = changed_ = false; go([this, recipe, paint = paint_, w = make_, sewAll] { auto bare = recipe; bare.wear = json::array(); w->share = 0.02F; Made m = figures_.shaped(nullptr, bare, paint); w->share = 0.08F; m = sewAll(std::move(m), recipe, w, 0.08F, 0.80F); w->share = 0.90F; return figures_.haired(m, recipe.hair); }); return; }
        const bool shape = !(recipe.shape == shown_->person.shape), wear = recipe.wear != shown_->person.wear;
        if (fresh_ || (shape && settled)) { fresh_ = false; auto to = shape && settled ? recipe : shown_->person; to.wear = shown_->person.wear; to.skin = recipe.skin; to.hair = shown_->person.hair; make_ = starts("Body", "body"); go([this, to, paint = paint_, last = shown_] { return figures_.shaped(last.get(), to, paint); }); outstanding_ = true; return; }
        const std::string unsewn = shape ? "" : studio::Figures::unsewn(*shown_), rough = shape ? "" : studio::Figures::unpainted(*shown_); const bool hair = !(recipe.hair == shown_->hairOf) || shown_->stale.contains("hair");
        if (wear || (!unsewn.empty() && settled)) {
            // Something that is just now being sewn ahead of time is waited for.
            std::string name; for (const auto& g : recipe.wear) { const auto n = eh::Wardrobe::nameOf(g); bool on = false; for (const auto& o : shown_->person.wear) { on = on || o == g; } if (!on) { name = n; } } if (name.empty()) { name = unsewn; } outstanding_ = true; if (preparing_.valid() && prepared_ == name) { return; }
            make_ = starts(name.empty() ? "Clothes" : "Sewing: " + name, "wear"); make_->garment = name; go([this, recipe, last = shown_, w = make_, sewAll] { return sewAll(*last, recipe, w, 0, 1); }); return;
        }
        if (hair && settled) { outstanding_ = true; make_ = starts("Hair", "hair"); go([this, look = recipe.hair, last = shown_] { return figures_.haired(*last, look); }); return; }
        if (!rough.empty() && settled) { make_ = starts("Fine cloth: " + rough, "cloth"); go([this, rough, last = shown_] { engine::core::lowerThreadPriority(); return figures_.coated(*last, rough, {}); }); return; }
        // With nothing else to do, the rest of the rail is sewn for this body, so that it goes on at once.
        if (mode_ == "wear" && !shape && !hair && !preparing_.valid() && time_ - stirred_ > 1.0F) {
            if (!(readyFor_ == shown_->person.shape)) { ready_.clear(); readyFor_ = shown_->person.shape; } for (const auto& g : catalogue_) { const auto name = g.at("name").get<std::string>(), kind = g.at("kind").get<std::string>(); if (ready_.contains(name) || (!rail_.empty() && g.at("rail") != rail_)) { continue; }
                json over = json::array(); for (const auto& w : recipe.wear) { if (figures_.kindOf(eh::Wardrobe::nameOf(w)) != kind) { over.push_back(w); } } over.push_back(name); prepared_ = name; preparing_ = std::async(std::launch::async, [this, last = shown_, over, name] { engine::core::lowerThreadPriority(); figures_.prepare(*last, over, name); }); break; }
        }
    }
    struct Thing { Entity entity; MeshPtr mesh; std::string asset; vec3 tint{1}; };
    // Only what is really another mesh changes hands; everything else goes on being drawn as it was.
    void gather(World& world) {
        if (coming_) {
            shown_ = std::exchange(coming_, nullptr); live_ = std::make_unique<eh::Live>(figures_.atlas(), *shown_->body); if (shape_ && !(shapeOf_ == shown_->person.shape)) { live_->become(*shape_); } fit();
            for (auto i = things_.begin(); i != things_.end();) { const auto f = shown_->parts.find(i->first); if (f == shown_->parts.end() || !f->second) { old_.push_back(i->second.mesh); if (world.alive(i->second.entity)) { world.erase(i->second.entity); } i = things_.erase(i); } else { ++i; } }
            for (const auto& [part, mesh] : shown_->parts) { if (!mesh) { continue; } auto& t = things_[part]; if (t.mesh == mesh) { continue; } if (t.mesh) { old_.push_back(t.mesh); } t.mesh = mesh; t.asset = "part" + std::to_string(++version_); t.tint = vec3(-1); if (!world.alive(t.entity)) { t.entity = world.spawn(part, engine::world::Kind::mesh); } }
        }
        // Colours of plain cloth are light on the mesh, not in it: they follow the hand.
        for (auto& [part, t] : things_) { vec3 tint(1); if (part.starts_with("wear:")) { for (const auto& w : now_.wear) { if (eh::Wardrobe::nameOf(w) == part.substr(5)) { tint = eh::Wardrobe::tintOf(figures_.wardrobe().spec(w)); } } if (tint == vec3(1)) { for (const auto& p : shown_->pieces) { if (p.name == part.substr(5)) { tint = p.tint; } } } } if (tint == t.tint) { continue; } t.tint = tint; engine::world::Mesh m; m.asset = "game://" + t.asset; m.tint = tint; world.setMesh(t.entity, m); }
    }
    // The joints the gait is worked out on, where they stand in the live body.
    void fit() { skeleton_ = shown_->bones; if (live_) { const auto j = live_->joints(); if (!j.empty()) { const auto rest = shown_->rig->drivers(j); for (size_t k = 0; k < jointCount; ++k) { skeleton_.at[k] = rest[k]; } } } }
    void measureVolume() { const auto& a = figures_.atlas(); double v = 0; for (size_t q = 0; q < a.quadPart.size(); ++q) { if (a.quadPart[q] != eh::Atlas::skin) { continue; } const uint32_t* c = &a.fineQuads[4 * q]; const auto& f = shape_->fine; v += double(glm::dot(f[c[0]], glm::cross(f[c[1]], f[c[2]]))) + double(glm::dot(f[c[0]], glm::cross(f[c[2]], f[c[3]]))); } volume_ = float(std::abs(v) / 6); }

    // ---- Moving ----
    eh::Soft soft_; float lastSpin_ = 0, roomy_ = 0;
    void figure(float dt) {
        if (!shown_) { return; } before_ = bones_; const float want = motion_ == "walk" ? 1.45F : motion_ == "run" ? speed_ : 0.0F; gait_.speed += (want - gait_.speed) * (1 - std::exp(-2.5F * dt)); if (gait_.speed > 0.12F) { gait_.phase += studio::stepsPerMinute(std::max(gait_.speed, 0.4F)) * gait_.cadence / 120 * dt; gait_.phase -= std::floor(gait_.phase); }
        skeleton_.wide = shown_->bones.wide + (roomy_ - shown_->bones.wide) * (posed_ && !still_ ? std::exp(-6 * dt) : 0.0F); roomy_ = skeleton_.wide;   // Arms make way for wider clothes, they do not jump.
        const float moving = smooth(0.12F, 0.8F, gait_.speed); studio::Figure f = studio::standing(skeleton_, still_ ? 0.0F : time_, 0.3F); if (still_) { f.head = {0.02F, 0, 0}; f.chest.y = 0; f.pelvis.y = 0; } if (moving > 0) { f = moving >= 1 ? studio::stride(gait_, skeleton_) : studio::mix(f, studio::stride(gait_, skeleton_), moving); }
        show_ += ((motion_ == "flex" ? 1.0F : 0.0F) - show_) * (1 - std::exp(-4 * dt)); open_ += ((motion_ == "open" || mode_ == "body" ? 1.0F : 0.0F) - open_) * (1 - std::exp(-4 * dt)); const float o = open_ * (1 - moving);
        for (int e = 0; e < 2; ++e) { f.arm[e].abduct += 0.20F * o; f.arm[e].elbow *= 1 - 0.4F * o; if (show_ > 0.001F) { f.arm[e].abduct = glm::mix(f.arm[e].abduct, 1.45F, show_); f.arm[e].elbow = glm::mix(f.arm[e].elbow, 2.05F, show_); f.arm[e].swing = glm::mix(f.arm[e].swing, 0.10F, show_); f.arm[e].inward = glm::mix(f.arm[e].inward, -1.2F, show_); } }
        if (mode_ == "face" || mode_ == "skin" || mode_ == "hair") { f.head *= 0.15F; f.chest *= 0.3F; } bones_ = studio::solve(f, skeleton_); if (!posed_) { before_ = bones_; posed_ = true; }
        soft_.step(shown_->rig->rest(), bones_.turn, bones_.hips, gait_.speed, dt > 0 ? std::clamp((spin_ - lastSpin_) / dt, -6.0F, 6.0F) : 0.0F, dt, eh::Soft::give(shown_->person.shape, shown_->person.hair)); lastSpin_ = spin_;
        breath_ += dt * (0.24F + 0.075F * gait_.speed); breath_ -= std::floor(breath_); const float grip = 0.75F * show_; for (auto& h : touch_.curl) { h = {0.34F + grip * 0.88F, 0.17F + grip, 0.22F + grip, 0.27F + grip, 0.32F + grip}; for (auto& c : h) { c = std::min(c, 1.0F); } }
        nextBlink_ -= dt; if (nextBlink_ < -0.26F) { nextBlink_ = 2.2F + 3.5F * std::uniform_real_distribution<float>(0, 1)(dice_); } const float t = -nextBlink_, shut = t < 0 || still_ ? 0.0F : t < 0.08F ? smooth(0, 0.08F, t) : 1 - smooth(0.10F, 0.26F, t); { const float lids = 0.09F + 0.03F * std::sin(time_ * 0.21F); mien_[0] = std::max(shut, lids); mien_[1] = std::max(shut, lids + 0.015F); } { const float life = std::sin(time_ * 0.37F) * std::sin(time_ * 0.83F + 1), calm = 1 - moving; const auto put = [&](eh::Flex f, float v) { mien_[size_t(f) - eh::firstFace] = v; }; put(eh::Flex::squintL, 0.12F + 0.08F * life); put(eh::Flex::squintR, 0.17F + 0.07F * life); put(eh::Flex::frownL, 0.04F + 0.05F * std::max(life, 0.0F)); put(eh::Flex::frownR, 0.06F + 0.05F * std::max(life, 0.0F)); put(eh::Flex::smile, 0.07F * calm + 0.05F * std::max(life, 0.0F)); put(eh::Flex::press, 0.12F * calm + 0.05F * life); put(eh::Flex::sneerR, 0.05F); }
        const vec2 g = glm::clamp(vec2(std::remainder(yaw_ - spin_, 6.2831853F), pitch_) * 0.6F, vec2(-0.45F, -0.2F), vec2(0.45F, 0.3F)); touch_.gaze += (g - touch_.gaze) * (1 - std::exp(-9 * dt));
    }

    // ---- The hand ----
    struct Hand { vec2 at{0.5F}; bool down = false, over = false; float wheel = 0; } hand_, last_;
    void hands(float dt) {
        controller(dt); const vec2 move = hand_.at - last_.at; const bool press = hand_.down && !last_.down, release = !hand_.down && last_.down;
        if (press && !hand_.over) { if (over_ >= 0 && (mode_ == "body" || mode_ == "face")) { remember(); held_ = over_; side_ = overSide_; } else { turning_ = true; } }
        if (release) { if (held_ >= 0) { stirred_ = time_; } held_ = -1; turning_ = false; }
        if (turning_) { yaw_ -= move.x * 5.2F; pitch_ = std::clamp(pitch_ + move.y * 2.4F, -0.55F, 0.95F); } else if (!hand_.down) { const vec2 stick = in_.look; yaw_ -= stick.x * dt * 2.4F; pitch_ = std::clamp(pitch_ + stick.y * dt * 1.3F, -0.55F, 0.95F); near_ = saturate(near_ + in_.move.y * dt * 0.7F); }
        if (hand_.wheel != 0 && !hand_.over) { near_ = saturate(near_ + hand_.wheel * 0.075F); aimed_ = false; }
        if (held_ >= 0 && (move.x != 0 || move.y != 0)) {
            // Away from the middle of what is held grows it. The nearer the camera, the finer the hand.
            const Region& r = region(held_); const float fine = glm::mix(2.6F, 1.5F, near_), out = move.x * side_ * fine * 1.7F, up = -move.y * fine;
            for (const auto& p : r.out) { pull(p, out); } for (const auto& p : r.up) { pull(p, std::abs(up) > std::abs(out) * 0.4F ? up : 0.0F); } wake2();
        }
        last_ = hand_; hand_.wheel = 0;
    }
    // Bumpers change what is worked on, the cross picks a dial and turns it, the sticks turn the person and come nearer.
    void controller(float dt) {
        namespace k = engine::keys; const auto &p = in_.gamepads[0], &q = was_.gamepads[0]; const auto hit = [&](char c) { return p.held(c) && !q.held(c); }; static const std::array<const char*, 6> modes{"body", "face", "skin", "hair", "wear", "move"};
        if (!p.connected) { pad_ = false; return; } if (p.keys.any()) { pad_ = true; } if (glm::length(hand_.at - last_.at) > 0.002F) { pad_ = false; } int at = 0; for (int i = 0; i < 6; ++i) { if (mode_ == modes[size_t(i)]) { at = i; } }
        if (hit(k::padRightBumper)) { act("mode:" + std::string(modes[size_t((at + 1) % 6)])); row_ = 0; } if (hit(k::padLeftBumper)) { act("mode:" + std::string(modes[size_t((at + 5) % 6)])); row_ = 0; }
        const int rows = std::max(1, int(watched_.size())); if (hit(k::padDown)) { row_ = (row_ + 1) % rows; } if (hit(k::padUp)) { row_ = (row_ + rows - 1) % rows; }
        const int way = int(p.held(k::padRight)) - int(p.held(k::padLeft)); if (way != 0 && mode_ == "move") { speed_ = std::clamp(speed_ + float(way) * dt * 2.5F, 2.0F, 9.5F); } else if (way != 0 && row_ < int(watched_.size())) { if (float* v = value(now_, watched_[size_t(row_)])) { if (!dialing_) { remember(); dialing_ = padDial_ = true; } const Range r = range(watched_[size_t(row_)]); *v = std::clamp(*v + float(way) * dt * 0.4F * (r.high - r.low), r.low, r.high); wake2(); } } else if (way == 0 && padDial_) { padDial_ = false; act("let"); }
        if (hit(k::padB)) { act("undo"); } if (hit(k::padX)) { act("redo"); } if (hit(k::padA)) { act("random"); } if (hit(k::padStart)) { act("save"); } if (hit(k::padBack)) { act("light:next"); } padBefore_ = p.held(k::padY);
    }
    void pull(const Pull& p, float by) { if (!p.name || by == 0 || locks_.contains(p.name)) { return; } if (float* v = value(now_, p.name)) { const Range r = range(p.name); *v = std::clamp(*v + by * p.amount * (r.high - r.low), r.low, r.high); } }
    void wake2() { changed_ = true; stirred_ = time_; }
    void remember() { if (past_.empty() || eh::writePerson(past_.back()) != eh::writePerson(now_)) { past_.push_back(now_); if (past_.size() > 200) { past_.pop_front(); } } next_.clear(); }

    // ---- The eye ----
    void look(World& world, float dt) {
        const bool face = mode_ == "face" || mode_ == "skin" || mode_ == "hair"; if (!aimed_) { aimed_ = true; }
        const float tall = now_.shape.height / 1.78F, ease = 1 - std::exp(-5.0F * dt), high = glm::mix(mode_ == "photo" ? 0.94F : 0.68F, 1.625F, smooth(0.0F, 0.72F, near_)) * tall - (mode_ == "photo" ? 0.0F : 0.045F * near_); (void)face; level_ += (high - level_) * ease; const float far = glm::mix(4.7F, 0.78F, 1 - (1 - near_) * (1 - near_)); far_ += (far - far_) * ease; yawAt_ += (yaw_ - yawAt_) * (1 - std::exp(-14 * dt)); pitchAt_ += (pitch_ - pitchAt_) * (1 - std::exp(-14 * dt));
        const vec3 at(0, level_ + 0.028F, 0), way(std::sin(yawAt_) * std::cos(pitchAt_), std::sin(pitchAt_), std::cos(yawAt_) * std::cos(pitchAt_)); vec3 eye = at + way * far_; eye.y = std::max(eye.y, 0.06F); view_ = glm::quatLookAt(glm::normalize(at - eye), vec3(0, 1, 0));
        // The person stands a little to the left of the middle, clear of the dials.
        eyeAt_ = eye + view_ * vec3(0.135F * far_ * float(mode_ != "photo"), 0, 0); auto& t = world.transform(eye_); t.position = eyeAt_; t.rotation = view_;
        for (const auto& [part, thing] : things_) { if (world.alive(thing.entity)) { auto& b = world.transform(thing.entity); b.position = vec3(0, skeleton_.sole, 0); b.rotation = glm::angleAxis(spin_, vec3(0, 1, 0)); } }
    }
    static constexpr float lens = 34.0F;
    vec2 onScreen(vec3 p) const { const vec3 v = glm::inverse(view_) * (p - eyeAt_); const float k = 1.0F / (std::tan(glm::radians(lens) * 0.5F) * -v.z); return {0.5F + 0.5F * v.x * k / aspect_, 0.5F - 0.5F * v.y * k}; }

    // Which part the pointer is on, and the ring there.
    void hover(World& world) {
        auto& t = world.transform(band_); t.position = vec3(0, skeleton_.sole, 0); t.rotation = glm::angleAxis(spin_, vec3(0, 1, 0));
        const bool wants = shown_ && (mode_ == "body" || mode_ == "face") && motion_ != "run" && motion_ != "walk" && (!hand_.over || held_ >= 0) && !turning_; if (!wants) { over_ = held_ >= 0 ? held_ : -1; glow_ = std::max(0.0F, glow_ - 0.08F); if (glow_ == 0) { for (auto& p : hoop_) { p.y = -5; } } return; }
        skin(); const vec3 ray = view_ * glm::normalize(vec3((hand_.at.x - 0.5F) * 2 * aspect_ * std::tan(glm::radians(lens) * 0.5F), (0.5F - hand_.at.y) * 2 * std::tan(glm::radians(lens) * 0.5F), -1)); const quat facing = glm::angleAxis(spin_, vec3(0, 1, 0)); const vec3 from = glm::inverse(facing) * (eyeAt_ - vec3(0, skeleton_.sole, 0)), way = glm::inverse(facing) * ray;
        const auto& a = figures_.atlas(); const auto& plain = a.plain();
        if (held_ < 0) { float best = 1e9F; uint32_t hit = UINT32_MAX; for (uint32_t v = 0; v < placed_.size(); ++v) { const vec3 d = placed_[v] - from; const float along = glm::dot(d, way), off = glm::dot(d, d) - along * along; if (off < 0.011F * 0.011F * (0.35F + far_ * 0.35F) && along > 0.1F && along + 40 * off < best) { best = along + 40 * off; hit = v; } }
            if (hit == UINT32_MAX || a.cornerVertex.empty()) { over_ = -1; } else { over_ = where(plain.fine[hit], plain.normal[hit]); grip_ = hit; const vec2 middle = onScreen(facing * vec3(0, placed_[hit].y, 0) + vec3(0, skeleton_.sole, 0)); overSide_ = hand_.at.x >= middle.x ? 1.0F : -1.0F; } }
        if (over_ < 0) { glow_ = std::max(0.0F, glow_ - 0.08F); girth_ = 0; if (glow_ == 0) { for (auto& p : hoop_) { p.y = -5; } } return; }
        hoop(); glow_ = std::min(1.0F, glow_ + 0.12F); tag_ = onScreen(facing * (placed_[grip_]) + vec3(0, skeleton_.sole, 0));
    }
    // Every vertex where it stands, for the pointer.
    void skin() {
        const auto& a = figures_.atlas(); const auto& b = *(shape_ ? shape_ : std::shared_ptr<eh::Body>(shown_->body.get(), [](eh::Body*) {})); const auto& nodes = shown_->rig->skeleton->nodes; std::vector<quat> turns(nodes.size()), whole(nodes.size()); std::vector<vec3> at(nodes.size()); shown_->rig->pose(bones_.turn, touch_, turns);
        for (size_t i = 0; i < nodes.size(); ++i) { const int p = nodes[i].parent; if (p < 0) { whole[i] = turns[i]; at[i] = b.joint[i]; continue; } whole[i] = whole[size_t(p)] * turns[i]; at[i] = i == size_t(studio::jHips) ? bones_.hips : at[size_t(p)] + whole[size_t(p)] * (b.joint[i] - b.joint[size_t(p)]); }
        placed_.resize(b.fine.size()); constexpr size_t grain = 8192; engine::core::JobSystem::shared().parallelFor((placed_.size() + grain - 1) / grain, [&](size_t run) { for (size_t v = run * grain; v < std::min(placed_.size(), (run + 1) * grain); ++v) { vec3 p(0); for (size_t k = 0; k < 4; ++k) { const float w = a.skinWeight[4 * v + k]; if (w > 0) { const size_t j = a.skinJoint[4 * v + k]; p += (at[j] + whole[j] * (b.fine[v] - b.joint[j])) * w; } } placed_[v] = p; } });
        joints_ = std::move(at);
    }
    // The tape: how far it is round the part under the pointer, square to its bone.
    void hoop() {
        const auto& a = figures_.atlas(); const auto& plain = a.plain(); int chain = region(over_).chain; const bool left = plain.fine[grip_].x > 0; if (chain == 1 || chain == 3) { chain += left ? 0 : 1; }
        const auto joint = [&](const char* n) { return joints_[size_t(a.joint(std::string(chain == 1 || chain == 3 ? "l" : "r") + n))]; }; vec3 axis(0, 1, 0);
        if (chain == 1 || chain == 2) { axis = over_ == upperArm ? joint("fore") - joint("arm") : joint("hand") - joint("fore"); } else if (chain > 2 && chain < 5) { axis = over_ == thigh ? joint("calf") - joint("thigh") : joint("foot") - joint("calf"); } axis = glm::normalize(axis);
        const vec3 at = placed_[grip_]; const auto mine = [&](uint32_t v) { const vec3 p = plain.fine[v]; const float x = p.x; const bool arm = std::abs(x) > 0.205F && p.y > 0.80F && p.y < 1.40F, leg = p.y < 0.875F && !arm; return chain == 5 ? p.y > 1.545F && std::abs(x) < 0.080F : chain == 0 ? !arm && !leg : chain < 3 ? arm && (x > 0) == (chain == 1) : leg && (x > 0) == (chain == 3); };
        std::vector<vec3> cut; vec3 middle(0); for (uint32_t v = 0; v < placed_.size(); ++v) { if (std::abs(glm::dot(placed_[v] - at, axis)) < 0.008F && mine(v)) { cut.push_back(placed_[v] - axis * glm::dot(placed_[v] - at, axis)); middle += cut.back(); } } if (cut.size() < 12) { return; } middle /= float(cut.size());
        const vec3 e1 = glm::normalize(glm::cross(axis, std::abs(axis.y) > 0.6F ? vec3(1, 0, 0) : vec3(0, 1, 0))), e2 = glm::cross(e1, axis); std::array<float, ringSteps> reach{};
        // A tape lies on what stands out: at every angle, the farthest the skin reaches that way.
        for (int i = 0; i < ringSteps; ++i) { const float t = 6.2831853F * float(i) / ringSteps; const vec3 d = e1 * std::cos(t) + e2 * std::sin(t); float most = 0; for (const vec3& p : cut) { most = std::max(most, glm::dot(p - middle, d)); } reach[size_t(i)] = most; }
        float round = 0; for (const float r : reach) { round += r * 6.2831853F / ringSteps; } girth_ += (round * 100 - girth_) * (girth_ < 1 ? 1.0F : 0.35F);
        std::array<vec3, ringSteps> line{}; for (int i = 0; i < ringSteps; ++i) { const float t = 6.2831853F * float(i) / ringSteps, h = reach[size_t(i)] + 0.010F + 0.012F * smooth(0.10F, 0.5F, reach[size_t(i)]), dh = (reach[size_t((i + 1) % ringSteps)] - reach[size_t((i + ringSteps - 1) % ringSteps)]) * ringSteps / (2 * 6.2831853F); line[size_t(i)] = middle + (e1 * std::cos(t) + e2 * std::sin(t)) * h + (e2 * std::cos(t) - e1 * std::sin(t)) * dh; }
        const bool first = hoop_[0].y < -4; for (size_t i = 0; i < ringSteps; ++i) { hoop_[i] = first ? line[i] : glm::mix(hoop_[i], line[i], 0.38F); } for (size_t i = 0; i < ringSteps; ++i) { const vec3 z = glm::normalize(hoop_[(i + 1) % ringSteps] - hoop_[(i + ringSteps - 1) % ringSteps] + vec3(1e-6F)), x = glm::normalize(glm::cross(axis, z)), y = glm::cross(z, x); hoopTurn_[i] = glm::quat_cast(glm::mat3(x, y, z)); }
    }
    static std::shared_ptr<engine::assets::Mesh> ringMesh() {
        auto m = std::make_shared<engine::assets::Mesh>(); auto s = std::make_shared<engine::assets::Skeleton>(); engine::assets::Material light; light.baseColor = {0.02F, 0.02F, 0.02F, 1}; light.emissive = vec3(9.0F, 3.1F, 1.5F); light.roughness = 1; m->materials = {light};
        constexpr int sides = 6; for (int i = 0; i < ringSteps; ++i) { engine::assets::SkeletonNode n; n.name = "r" + std::to_string(i); s->nodes.push_back(n); s->paletteNodes.push_back(uint32_t(i)); s->inverseBind.push_back(glm::mat4(1)); for (int k = 0; k < sides; ++k) { const float t = 6.2831853F * float(k) / sides; engine::assets::Vertex v{}; v.normal = vec3(std::cos(t), std::sin(t), 0); v.position = v.normal * (i % 8 == 0 ? 0.0019F : 0.0010F); v.color = glm::vec4(1); v.tangent = glm::vec4(0, 0, 1, 1); v.joints[0] = uint16_t(i); v.weights[0] = 1; m->vertices.push_back(v); } }
        for (int i = 0; i < ringSteps; ++i) { for (int k = 0; k < sides; ++k) { const uint32_t p = uint32_t(i * sides + k), q = uint32_t(i * sides + (k + 1) % sides), r = uint32_t(((i + 1) % ringSteps) * sides + k), u = uint32_t(((i + 1) % ringSteps) * sides + (k + 1) % sides); for (const uint32_t x : {p, q, r, q, u, r}) { m->indices.push_back(x); } } } m->skeleton = std::move(s); return m;
    }

    void light(World& world, float dt) {
        const Setting& s = settings[size_t(setting_)]; const float k = 1 - std::exp(-3.2F * dt); const std::array<const Lamp*, 3> to{&s.key, &s.rim, &s.fill};
        for (size_t i = 0; i < 3; ++i) { if (!world.alive(lamp_[i])) { continue; } Lamp& l = lamps_[i]; if (!lit_) { l = *to[i]; } l.at = glm::mix(l.at, to[i]->at, k); l.colour = glm::mix(l.colour, to[i]->colour, k); l.power += (to[i]->power - l.power) * k; l.size += (to[i]->size - l.size) * k; l.inner += (to[i]->inner - l.inner) * k; l.outer += (to[i]->outer - l.outer) * k;
            const vec3 at = glm::angleAxis(lampTurn_, vec3(0, 1, 0)) * l.at; auto& t = world.transform(lamp_[i]); t.position = at; t.rotation = glm::quatLookAt(glm::normalize(vec3(0, glm::mix(1.0F, 1.5F, near_), 0) - at), vec3(0, 1, 0)); auto c = *world.light(lamp_[i]); c.color = l.colour; c.intensity = l.power; c.sourceRadius = l.size; c.innerDegrees = l.inner; c.outerDegrees = l.outer; world.setLight(lamp_[i], c); }
        lit_ = true;
    }

    // ---- Asked for by name ----
    json presets(const char* name) const { json j = read(root / "content" / "presets" / name); return j.is_array() ? j : json::array(); }
    void readPresets() {
        library_ = presets("people.json"); libraryNames_ = json::array(); for (const auto& e : library_) { libraryNames_.push_back({e.at("name"), e.at("shape").value("male", 1.0F) > 0.5F ? "m" : "w"}); } styles_ = presets("hair.json"); bodies_ = presets("bodies.json"); outfits_ = presets("outfits.json"); styleNames_ = bodyNames_ = pictures_ = fabricNames_ = json::array();
        for (const auto& e : styles_) { styleNames_.push_back({e.at("name"), e.at("for")}); } for (const auto& e : bodies_) { bodyNames_.push_back({e.at("name"), e.at("for")}); } for (const auto& e : fabrics_) { fabricNames_.push_back(e.is_object() ? e.at("name") : e); }
        std::error_code no; for (const auto& f : std::filesystem::directory_iterator(root / "content" / "ui" / "tiles", no)) { pictures_.push_back(f.path().stem().string()); }
    }
    static bool ofBody(const std::string& slider) { for (const char* k : {"torso/", "hip/", "buttocks/", "legs/", "arms/", "breast/", "stomach/", "pelvis/", "armslegs/", "measure/"}) { if (slider.starts_with(k)) { return true; } } return false; }
    bool style(const std::string& name) {
        for (const auto& e : styles_) { if (e.at("name") != name) { continue; } json j = eh::writePerson(now_); const json plain = eh::writePerson(eh::Person{}); for (const char* k : {"style", "length", "part", "bangs", "fringe", "layers", "wave", "waveSize", "volume", "tie", "frontL", "frontR", "top", "sides", "nape", "fade", "lift", "curl", "messy", "sweep", "ahead"}) { j["hair"][k] = plain.at("hair").at(k); } if (e.at("hair").value("style", 0) != 0) { j["hair"]["curl"] = 0.0F; j["hair"]["messy"] = 0.2F; } j["hair"].update(e.at("hair")); now_ = eh::readPerson(j); return true; } return false;
    }
    bool build(const std::string& name, bool man) {
        for (const auto& e : bodies_) { if (e.at("name") != name || (e.at("for") == "m") != man) { continue; } json j = eh::writePerson(now_); json more = json::object(); if (j["shape"].contains("more")) { for (const auto& [k, v] : j["shape"]["more"].items()) { if (!ofBody(k)) { more[k] = v; } } } more.update(e.at("shape").at("more")); j["shape"].update(e.at("shape")); j["shape"]["more"] = more; now_ = eh::readPerson(j); return true; } return false;
    }
    // One thing about one garment that is worn: "fit", "fabric" or "colour".
    bool alter(const std::string& name, const std::string& key, const json& to) {
        for (auto& w : now_.wear) { if (eh::Wardrobe::nameOf(w) != name) { continue; } if (!w.is_object()) { w = json{{"name", name}}; }
            if (key == "colour") { const auto spec = figures_.wardrobe().spec(w); json all = spec.contains("colour") ? spec.at("colour") : json::array(); if (all.empty()) { all.push_back(to); } else { all[0] = to; } if (spec.value("pattern", "") == "heather" && all.size() > 1) { all[1] = {to[0].get<float>() * 0.64F, to[1].get<float>() * 0.64F, to[2].get<float>() * 0.65F}; } w["colour"] = all; } else { w[key] = to; } return true; } return false;
    }
    bool act(const std::string& a) {
        if (a.starts_with("style:")) { remember(); if (!style(a.substr(6))) { return false; } wake2(); return true; }
        if (a.starts_with("build:")) { remember(); const auto n = a.substr(8); if (!build(n, a[6] == 'm')) { return false; } weeks_ = 0; wake2(); return true; }
        if (a.starts_with("tint:")) {                                                                    // tint:hair:R:G:B, tint:wear.jeans:R:G:B
            const auto c = a.find(':', 5); if (c == std::string::npos) { return false; } const std::string of = a.substr(5, c - 5); vec3 to(0); if (sscanf_s(a.c_str() + c + 1, "%f:%f:%f", &to.x, &to.y, &to.z) != 3) { return false; } to = glm::clamp(to, vec3(0.001F), vec3(0.95F)); if (!dialing_) { remember(); } dialing_ = true;
            if (of == "hair") { if (now_.hair.beardColour == now_.hair.colour) { now_.hair.beardColour = to; } now_.hair.colour = now_.skin.hair = to; } else if (of == "tips") { now_.hair.tips = to; } else if (of == "beard") { now_.hair.beardColour = to; } else if (of == "skin") { now_.skin.tone = to; } else if (of == "lips") { now_.skin.lipColour = to; } else if (of == "cheeks") { now_.skin.blushColour = to; } else if (of == "lids") { now_.skin.shadowColour = to; } else if (of == "nails") { now_.skin.polishColour = to; } else if (of == "iris") { now_.eyes.iris = to; now_.eyes.inner = to * vec3(1.9F, 1.6F, 1.3F); }
            else if (of.starts_with("wear.")) { if (!alter(of.substr(5), "colour", json::array({to.x, to.y, to.z}))) { return false; } } else { return false; } wake2(); return true;
        }
        if (a.starts_with("fit:") || a.starts_with("long:") || a.starts_with("sleeves:")) { const auto c = a.rfind(':'), c0 = a.find(':'); if (!dialing_) { remember(); } dialing_ = true; if (!alter(a.substr(c0 + 1, c - c0 - 1), a.substr(0, c0), std::round(std::clamp(float(std::atof(a.c_str() + c + 1)), -1.0F, 1.0F) * 10) / 10)) { return false; } wake2(); return true; }
        if (a.starts_with("fabric:")) { const auto c = a.rfind(':'); remember(); if (!alter(a.substr(7, c - 7), "fabric", a.substr(c + 1))) { return false; } wake2(); return true; }
        if (a == "random:clothes") { remember(); outfit(now_, now_.shape.male > 0.5F); wake2(); return true; } if (a == "random:face") { remember(); face(now_, now_.shape.male > 0.5F); wake2(); return true; } if (a == "random:hair") { remember(); haircut(now_.shape.male > 0.5F); wake2(); return true; }
        if (a == "random:woman") { random(0); return true; } if (a == "random:man") { random(1); return true; }
        const auto rest = [&](size_t n) { return a.substr(n); }; const auto number = [](const std::string& s) { return float(std::atof(s.c_str())); };
        if (a.starts_with("ptr:")) { int down = 0, over = 0; float x = 0, y = 0, w = 0, r = 1.78F; if (sscanf_s(a.c_str(), "ptr:%f:%f:%d:%f:%d:%f", &x, &y, &down, &w, &over, &r) == 6) { hand_.at = {x, y}; hand_.down = down != 0; hand_.wheel += w; hand_.over = over != 0; aspect_ = r; } return true; }
        if (a.starts_with("watch:")) { std::istringstream l(rest(6)); watched_.clear(); for (std::string n; std::getline(l, n, ',');) { watched_.push_back(n); } return true; }
        if (a.starts_with("set:") || a.starts_with("dial:")) { const bool dial = a[0] == 'd'; const auto c = a.rfind(':'); const std::string n = a.substr(dial ? 5 : 4, c - (dial ? 5 : 4)); float* v = value(now_, n); if (!v) { return false; } if (!dial || !dialing_) { remember(); } dialing_ = dial; const Range r = range(n); const float to = number(a.substr(c + 1)), before = *v; *v = std::clamp(dial ? r.low + to * (r.high - r.low) : to, r.low, r.high); if (n == "shape.years") { now_.skin.years = *v; } if (n.starts_with("stock.")) { auto& k = now_.shape.stock; const size_t own = size_t(v - k.data()); float others = 0; for (size_t i = 0; i < 3; ++i) { if (i != own) { others += k[i]; } } for (size_t i = 0; i < 3; ++i) { if (i != own) { k[i] = others > 1e-4F ? k[i] * (1 - *v) / others : (1 - *v) * 0.5F; } } } if (n == "shape.appeal") { charm(before, *v); } if (n == "hair.recede") { now_.skin.recede = *v; } wake2(); return true; }
        if (a.starts_with("cut:")) { std::array<float, 8> c{}; if (sscanf_s(a.c_str(), "cut:%f:%f:%f:%f:%f:%f:%f:%f", &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], &c[6], &c[7]) != 8) { return false; } remember(); auto& h = now_.hair; h.top = c[0]; h.sides = c[1]; h.nape = c[2]; h.fade = c[3]; h.lift = c[4]; h.curl = c[5]; h.messy = c[6]; h.sweep = c[7]; wake2(); return true; }
        if (a.starts_with("dice:")) { dice_.seed(uint32_t(number(rest(5)))); return true; }
        if (a == "let") { dialing_ = false; stirred_ = time_; return true; }
        if (a.starts_with("finest:")) { finest_ = uint32_t(std::clamp(int(number(rest(7))), 256, 4096)); return true; }
        if (a.starts_with("tone:") || a.starts_with("hairtone:") || a.starts_with("iris:")) { float x = 0, y = 0, z = 0; if (sscanf_s(a.substr(a.find(':') + 1).c_str(), "%f:%f:%f", &x, &y, &z) != 3) { return false; } remember(); const vec3 c(x, y, z); if (a[0] == 't') { now_.skin.tone = c; } else if (a[0] == 'h') { now_.hair.colour = now_.hair.beardColour = now_.skin.hair = c; } else { now_.eyes.iris = c; now_.eyes.inner = c * vec3(1.9F, 1.6F, 1.3F); } wake2(); return true; }
        if (a.starts_with("mode:")) { mode_ = rest(5); aimed_ = false; near_ = mode_ == "face" ? 0.80F : mode_ == "skin" ? 0.86F : mode_ == "hair" ? 0.74F : mode_ == "wear" ? 0.16F : mode_ == "photo" ? near_ : 0.06F; return true; }
        if (a.starts_with("light:")) { for (size_t i = 0; i < settings.size(); ++i) { if (rest(6) == settings[i].id) { setting_ = int(i); } } if (rest(6) == "next") { setting_ = (setting_ + 1) % int(settings.size()); } return true; } if (a.starts_with("lamp:")) { lampTurn_ = glm::radians(number(rest(5))); return true; }
        if (a.starts_with("still:")) { still_ = rest(6) == "1"; return true; }
        if (a.starts_with("motion:")) { motion_ = rest(7); return true; } if (a.starts_with("speed:")) { speed_ = std::clamp(number(rest(6)), 2.0F, 9.5F); return true; }
        if (a.starts_with("view:")) { float y = 0, p = 0, n = 0; if (sscanf_s(a.c_str(), "view:%f:%f:%f", &y, &p, &n) == 3) { yaw_ = glm::radians(y); pitch_ = glm::radians(p); near_ = n; } return true; }
        if (a == "undo" || a == "redo") { auto &from = a == "undo" ? past_ : next_, &to = a == "undo" ? next_ : past_; if (!from.empty()) { to.push_back(now_); now_ = from.back(); from.pop_back(); wake2(); } return true; }
        if (a == "keep") { kept_ = now_; say("Kept to compare with"); return true; } if (a.starts_with("compare:")) { compare_ = rest(8) == "1" && !kept_.name.empty(); return true; } if (a.starts_with("lock:")) { const auto n = rest(5); if (!locks_.erase(n)) { locks_.insert(n); } return true; }
        if (a.starts_with("rail:")) { rail_ = rest(5); return true; } if (a.starts_with("wear:")) { remember(); const auto n = rest(5); json w = json::array(); bool had = false; const std::string kind = figures_.kindOf(n); const auto spec = figures_.wardrobe().spec(json(n)); const bool swim = spec.is_object() && spec.value("whole", false) && spec.value("rail", "") == "Swim"; for (const auto& g : now_.wear) { const auto name = eh::Wardrobe::nameOf(g); if (name == n) { had = true; continue; } if (swim && figures_.kindOf(name) == "bottoms") { continue; } if (figures_.kindOf(name) != kind) { w.push_back(g); } } if (!had) { if (kind == "top") { w.push_back(n); } else { w.insert(w.begin(), n); } } now_.wear = w; return true; }
        if (a.starts_with("train:")) { train(number(rest(6))); return true; } if (a == "random") { random(-1); return true; }
        if (a == "save") { save(); return true; } if (a.starts_with("open:")) { open(rest(5)); return true; } if (a.starts_with("person:")) { for (const auto& e : library_) { if (e.at("name") == rest(7)) { remember(); now_ = kept_ = eh::readPerson(e); weeks_ = 0; wake2(); return true; } } return false; } if (a.starts_with("name:")) { remember(); now_.name = rest(5); return true; } if (a == "export") { send(); return true; } return false;
    }
    // Weeks of training from how they were when the dial was first touched: quick at first, then slower; a little fat goes.
    void train(float weeks) {
        if (!dialing_) { remember(); if (weeks_ == 0 || !(now_.shape == trained_)) { untrained_ = now_; } } dialing_ = true; weeks_ = std::clamp(weeks, -52.0F, 104.0F); const float gain = weeks_ >= 0 ? 1 - std::exp(-weeks_ / 34.0F) : -(1 - std::exp(weeks_ / 30.0F)); auto& s = now_.shape; const auto& u = untrained_.shape;
        s.muscle = std::clamp(u.muscle + gain * (gain > 0 ? 0.95F - u.muscle : u.muscle - 0.15F) * 0.8F, 0.0F, 1.0F); s.weight = std::clamp(u.weight - gain * (gain > 0 ? std::max(0.0F, u.weight - 0.42F) * 0.8F : 0.22F), 0.0F, 1.0F); s.definition = std::clamp(u.definition + gain * (gain > 0 ? 0.9F - u.definition : u.definition) * 0.7F, 0.0F, 1.0F); now_.skin.veins = std::clamp(untrained_.skin.veins + 0.5F * gain, 0.0F, 1.0F); trained_ = now_.shape; wake2();
    }
    std::string called(bool man) {
        static const std::array<const char*, 14> he{"Andre", "Tomas", "Kenji", "Luis", "Isaac", "Darnell", "Pavel", "Omar", "Wes", "Mateo", "Colin", "Ravi", "Joel", "Emeka"}, she{"Renee", "Marta", "Yuki", "Paloma", "Ruth", "Keisha", "Ingrid", "Leila", "Dana", "Sofia", "Nora", "Priya", "Joan", "Amara"};
        static const std::array<const char*, 14> last{"Whitlock", "Reyes", "Mori", "Hale", "Okafor", "Brandt", "Castillo", "Nash", "Lindqvist", "Farouk", "Boone", "Sandoval", "Pryce", "Iyer"}; return std::string((man ? he : she)[dice_() % 14]) + " " + last[dice_() % 14];
    }
    // ---- Somebody new ----
    float chance() { return std::uniform_real_distribution<float>(0, 1)(dice_); }
    float bell(float middle, float spread, float low, float high) { return std::clamp(middle + spread * std::normal_distribution<float>(0, 1)(dice_), low, high); }
    // A face of its own: one kind of skull, everything a little off the middle, and three or four things people would describe them by.
    void face(eh::Person& p, bool man) {
        std::set<std::string> known; for (const auto& s : figures_.atlas().sliders()) { known.insert(s.name); } json keep = json::object(); for (auto i = p.shape.more.begin(); i != p.shape.more.end();) { if (!ofBody(i->first)) { i = p.shape.more.erase(i); } else { ++i; } }
        const auto put = [&](const char* name, float v) { if (known.contains(name)) { auto& at = p.shape.more[name]; at = std::clamp(at + v, -0.95F, 0.95F); } };
        for (const auto& s : figures_.atlas().sliders()) { if (ofBody(s.name) || s.name.starts_with("breast") || s.name.starts_with("head/") || s.name.find("fat") != std::string::npos || s.name.starts_with("x/")) { continue; } const bool of = s.name.starts_with("nose/") || s.name.starts_with("mouth/") || s.name.starts_with("chin/") || s.name.starts_with("cheek/") || s.name.starts_with("eye") || s.name.starts_with("forehead/") || s.name.starts_with("ears/"); if (of && chance() < 0.7F) { p.shape.more[s.name] = bell(0, man ? 0.17F : 0.15F, -0.42F, 0.42F); } }
        if (!man) {
            // What faces that are found beautiful have in common, some of it in each: open eyes, a fine nose, full lips, a light jaw, high cheekbones.
            static const std::array<std::pair<const char*, float>, 20> fair{{{"eyes/eye-scale", 0.16F}, {"eyes/eye-height2", -0.14F}, {"eyes/eye-corner1-y", 0.30F}, {"nose/nose-scale-horiz", -0.42F}, {"nose/nose-width2", -0.42F}, {"nose/nose-width3", -0.35F}, {"nose/nose-flaring", -0.35F}, {"nose/nose-volume", -0.35F}, {"nose/nose-point-width", -0.40F}, {"nose/nose-point-y", 0.20F}, {"mouth/mouth-upperlip-volume", 0.24F}, {"mouth/mouth-lowerlip-volume", 0.26F}, {"mouth/mouth-upperlip-height", 0.12F}, {"mouth/mouth-lowerlip-height", 0.10F}, {"mouth/mouth-cupidsbow", 0.25F}, {"chin/chin-width", -0.42F}, {"chin/chin-bones", -0.30F}, {"chin/chin-height", -0.15F}, {"cheek/cheek-bones", 0.38F}, {"eyebrows/eyebrows-trans-z", -0.42F}}};
            const float whole = bell(0.85F, 0.22F, 0.35F, 1.2F); for (const auto& [name, v] : fair) { put(name, v * whole * (0.65F + 0.7F * chance())); }
        }
        else {
            // The same for men, plainer: a level, low brow close over the eye, some cheekbone and chin.
            static const std::array<std::pair<const char*, float>, 9> plain{{{"forehead/forehead-scale-vert", -0.28F}, {"eyebrows/eyebrows-trans-y", -0.18F}, {"eyebrows/eyebrows-trans-z", 0.10F}, {"cheek/cheek-bones", 0.25F}, {"chin/chin-prominent", 0.12F}, {"chin/chin-bones", 0.15F}, {"chin/chin-height", -0.15F}, {"nose/nose-volume", -0.10F}, {"mouth/mouth-lowerlip-volume", 0.12F}}};
            const float whole = bell(0.8F, 0.3F, 0.1F, 1.3F); for (const auto& [name, v] : plain) { put(name, v * whole * (0.6F + 0.8F * chance())); }
        }
        static const std::array<const char*, 7> skulls{"head/head-oval", "head/head-round", "head/head-square", "head/head-rectangular", "head/head-diamond", "head/head-triangular", "head/head-invertedtriangular"}; static const std::array<size_t, 5> soft{0, 0, 1, 4, 6}; const size_t skull = man ? size_t(chance() * 6.99F) : soft[size_t(chance() * 4.99F)]; put(skulls[skull], man ? 0.18F + 0.36F * chance() : 0.12F + 0.32F * chance()); if (man && chance() < 0.35F) { put(skulls[size_t(chance() * 6.99F)], 0.35F * chance()); }
        put("head/head-scale-vert", man ? bell(-0.05F, 0.15F, -0.35F, 0.25F) : bell(-0.10F, 0.14F, -0.40F, 0.20F)); put("head/head-scale-horiz", bell(man ? 0.0F : -0.10F, man ? 0.17F : 0.14F, -0.35F, man ? 0.35F : 0.15F)); put("head/head-scale-depth", bell(man ? 0.0F : -0.06F, 0.15F, -0.35F, 0.35F));
        // At rest a mouth is level or turns up a little; folds beside it come with the years.
        put("mouth/mouth-angles-y", man ? bell(0.16F, 0.14F, -0.10F, 0.45F) : bell(0.30F, 0.14F, 0.0F, 0.6F)); if (!man && now_.shape.years < 48) { put("mouth/mouth-laugh-lines-x", -0.30F); }
        struct Trait { std::array<std::pair<const char*, float>, 4> parts; };
        static const std::array<Trait, 15> traits{{
            {{{{"chin/chin-width", 1}, {"chin/chin-bones", 0.9F}, {"", 0}, {"", 0}}}}, {{{{"chin/chin-prominent", 1}, {"chin/chin-height", 0.4F}, {"", 0}, {"", 0}}}}, {{{{"chin/chin-height", 1}, {"chin/chin-jaw-drop", 0.5F}, {"", 0}, {"", 0}}}}, {{{{"cheek/cheek-bones", 1}, {"cheek/cheek-volume", -0.6F}, {"cheek/cheek-inner", -0.4F}, {"", 0}}}},
            {{{{"nose/nose-scale-vert", 0.8F}, {"nose/nose-hump", 0.7F}, {"nose/nose-point-y", -0.4F}, {"", 0}}}}, {{{{"nose/nose-width1", 0.6F}, {"nose/nose-width2", 1}, {"nose/nose-width3", 0.8F}, {"nose/nose-flaring", 0.6F}}}}, {{{{"nose/nose-point-y", 0.8F}, {"nose/nose-curve-bend", -0.6F}, {"nose/nose-point-width", 0.4F}, {"", 0}}}}, {{{{"nose/nose-volume", 0.9F}, {"nose/nose-scale-depth", 0.7F}, {"", 0}, {"", 0}}}},
            {{{{"mouth/mouth-upperlip-volume", 0.9F}, {"mouth/mouth-lowerlip-volume", 0.9F}, {"mouth/mouth-upperlip-height", 0.4F}, {"mouth/mouth-lowerlip-height", 0.4F}}}}, {{{{"mouth/mouth-scale-horiz", 1}, {"", 0}, {"", 0}, {"", 0}}}}, {{{{"eyes/eye-scale", 0.9F}, {"eyes/eye-height2", 0.5F}, {"", 0}, {"", 0}}}}, {{{{"eyes/eye-corner1-y", 0.8F}, {"eyes/eye-corner2-y", -0.3F}, {"eyes/eye-trans-x", 0.5F}, {"", 0}}}},
            {{{{"eyebrows/eyebrows-trans-z", 1}, {"eyebrows/eyebrows-trans-y", -0.6F}, {"eyes/eye-push2-x", 0.3F}, {"", 0}}}}, {{{{"forehead/forehead-scale-vert", 1}, {"forehead/forehead-trans-z", 0.6F}, {"", 0}, {"", 0}}}}, {{{{"ears/ear-scale", 0.7F}, {"ears/ear-wing", 0.8F}, {"", 0}, {"", 0}}}}}};
        std::array<size_t, 15> order{}; for (size_t i = 0; i < order.size(); ++i) { order[i] = i; } std::ranges::shuffle(order, dice_); const int many = 3 + int(chance() * 2.2F); for (int i = 0; i < many; ++i) { const float way = (chance() < 0.5F ? -1.0F : 1.0F) * (0.40F + 0.45F * chance()) * (man ? 0.62F : 0.46F); for (const auto& [name, amount] : traits[order[size_t(i)]].parts) { if (*name) { put(name, amount * way); } } }
        if (man) { put("chin/chin-width", 0.15F); put("eyebrows/eyebrows-trans-z", 0.15F); auto& ridge = p.shape.more["eyebrows/eyebrows-trans-z"]; ridge = std::min(ridge, 0.40F); auto& high = p.shape.more["eyebrows/eyebrows-trans-y"]; high = std::max(high, -0.45F); auto& fore = p.shape.more["forehead/forehead-trans-z"]; fore = std::min(fore, 0.45F);
            // No more of anything than a man one could meet.
            static const std::array<std::pair<const char*, float>, 8> most{{{"forehead/forehead-scale-vert", 0.15F}, {"chin/chin-height", 0.30F}, {"chin/chin-jaw-drop", 0.20F}, {"chin/chin-width", 0.65F}, {"ears/ear-scale", 0.40F}, {"ears/ear-wing", 0.35F}, {"eyebrows/eyebrows-trans-y", 0.15F}, {"mouth/mouth-scale-horiz", 0.50F}}}; for (const auto& [name, v] : most) { if (known.contains(name)) { auto& at = p.shape.more[name]; at = std::min(at, v); } } } else { put("chin/chin-width", -0.24F); put("neck/neck-scale-horiz", bell(-0.28F, 0.12F, -0.6F, 0.0F)); put("neck/neck-scale-vert", bell(0.14F, 0.12F, -0.15F, 0.4F)); put("mouth/mouth-lowerlip-volume", 0.10F);
            // However different, a woman's face stays one.
            static const std::array<std::pair<const char*, float>, 16> most{{{"eyebrows/eyebrows-trans-y", 0.05F}, {"mouth/mouth-scale-horiz", 0.15F}, {"ears/ear-wing", 0.0F}, {"head/head-scale-horiz", 0.20F}, {"chin/chin-width", -0.20F}, {"chin/chin-bones", 0.0F}, {"chin/chin-height", 0.15F}, {"nose/nose-scale-horiz", 0.0F}, {"nose/nose-width1", 0.1F}, {"nose/nose-width2", 0.05F}, {"nose/nose-width3", 0.05F}, {"nose/nose-volume", 0.05F}, {"nose/nose-hump", 0.25F}, {"eyebrows/eyebrows-trans-z", -0.25F}, {"forehead/forehead-scale-vert", 0.25F}, {"ears/ear-scale", 0.1F}}};
            for (const auto& [name, v] : most) { if (known.contains(name)) { auto& at = p.shape.more[name]; at = std::min(at, v); } } auto& open2 = p.shape.more["eyes/eye-scale"]; open2 = std::clamp(open2, -0.10F, 0.26F); }
        p.hair.browArch = bell(man ? -0.25F : 0.0F, man ? 0.5F : 0.35F, -1, man ? 1.0F : 0.7F); p.hair.browThick = man ? bell(0.0F, 0.35F, -0.8F, 0.6F) : bell(-0.40F, 0.35F, -0.95F, 0.3F); p.hair.browLift = bell(-0.30F, 0.32F, -0.9F, 0.25F); p.hair.browSoft = man ? 0.35F + 0.4F * chance() : 1.0F; p.hair.hairline = man ? bell(-0.60F, 0.26F, -1, 0.0F) : bell(-0.85F, 0.15F, -1, -0.45F);
        // A nose may hang or hook a little; both at once at their most is a caricature.
        { const auto within = [&](const char* n, float low, float high) { if (const auto f = p.shape.more.find(n); f != p.shape.more.end()) { f->second = std::clamp(f->second, low, high); } }; within("nose/nose-point-y", man ? -0.35F : -0.10F, 1); within("nose/nose-curve-bend", -1, man ? 0.35F : 0.15F); within("nose/nose-scale-vert", -1, 0.5F); }
       
    }
    // Toward or away from what most people find attractive: evenness, clear skin, and a little of what helps a man's or a woman's
    // face. Small enough that they stay themselves; it undoes itself on the way back.
    void charm(float was, float to) {
        static const std::vector<std::pair<const char*, float>> her{{"eyes/eye-scale", 0.12F}, {"eyes/eye-corner1-y", 0.16F}, {"nose/nose-scale-horiz", -0.20F}, {"nose/nose-width2", -0.20F}, {"nose/nose-volume", -0.20F}, {"nose/nose-point-width", -0.18F}, {"nose/nose-hump", -0.15F}, {"mouth/mouth-upperlip-volume", 0.22F}, {"mouth/mouth-lowerlip-volume", 0.22F}, {"mouth/mouth-angles-y", 0.14F}, {"chin/chin-width", -0.16F}, {"chin/chin-height", -0.10F}, {"cheek/cheek-bones", 0.26F}, {"eyebrows/eyebrows-trans-z", -0.12F}, {"ears/ear-wing", -0.25F}, {"forehead/forehead-scale-vert", -0.12F}},
            him{{"chin/chin-width", 0.14F}, {"chin/chin-bones", 0.24F}, {"chin/chin-prominent", 0.20F}, {"cheek/cheek-bones", 0.28F}, {"cheek/cheek-volume", -0.20F}, {"eyebrows/eyebrows-trans-y", -0.10F}, {"nose/nose-volume", -0.20F}, {"nose/nose-scale-horiz", -0.14F}, {"nose/nose-hump", -0.12F}, {"mouth/mouth-lowerlip-volume", 0.12F}, {"mouth/mouth-angles-y", 0.12F}, {"ears/ear-wing", -0.28F}, {"forehead/forehead-scale-vert", -0.16F}};
        const float by = to - was, calm = std::exp(-0.45F * (to - was)); auto& s = now_.shape;
        for (auto& [name, v] : s.more) { if (!ofBody(name)) { v = std::clamp(v * calm, -0.95F, 0.95F); } }
        for (const auto& [name, w] : s.male > 0.5F ? him : her) { auto& v = s.more[name]; v = std::clamp(v + w * by, -0.95F, 0.95F); }
        auto& k = now_.skin; for (float* v : {&k.burn, &k.grime, &k.flush, &k.oil, &now_.eyes.red}) { *v = std::clamp(*v * calm, 0.0F, 1.0F); } s.definition = saturate(s.definition + 0.10F * by); s.proportions = saturate(s.proportions + 0.12F * by);
    }
    // How likely a haircut is on them; hair keeps its colour.
    void haircut(bool man) {
        const float african = now_.shape.stock[0], years = now_.shape.years; std::vector<std::pair<std::string, float>> bag; float all = 0;
        for (const auto& e : styles_) { const auto of = e.at("for").get<std::string>(); if (of == (man ? "w" : "m")) { continue; } const int kind = e.at("hair").value("style", 0); const float curl = e.at("hair").value("curl", 0.0F), length = e.at("hair").value("length", 0.0F); float w = 1; if (kind >= 8) { w = african > 0.5F ? 2.0F : 0.03F; } else if (african > 0.5F) { w = kind == 0 ? 1.4F : curl > 0.3F ? 1.6F : 0.25F; } if (man && kind != 0 && kind < 8) { w *= 0.30F; } if (man && kind == 0) { w *= 1.3F; } if (!man && kind == 0) { w *= 0.5F; } if (years > 58 && length > 0.45F) { w *= 0.3F; } all += w; bag.emplace_back(e.at("name").get<std::string>(), w); }
        float at = chance() * all; for (const auto& [name, w] : bag) { at -= w; if (at <= 0) { style(name); break; } } auto& h = now_.hair; h.length *= 0.88F + 0.24F * chance(); h.volume = saturate(h.volume + 0.3F * (chance() - 0.5F)); if (h.style > 0.5F && chance() < 0.4F) { h.part += 0.05F * (chance() - 0.5F); } if (african > 0.5F && h.style < 7.5F) { h.curl = std::max(h.curl, 0.6F + 0.4F * chance()); } h.seed = uint32_t(dice_() % 9999);
        h.streaks = h.tipped = 0; if (!man && chance() < 0.18F) { h.tips = glm::mix(h.colour * 2.4F + vec3(0.006F, 0.003F, 0.001F), vec3(0.26F, 0.16F, 0.085F), 0.28F); (chance() < 0.5F ? h.streaks : h.tipped) = 0.35F + 0.5F * chance(); }
    }
    void outfit(eh::Person& p, bool man) {
        std::vector<const json*> fits; for (const auto& o : outfits_) { if ((o.at("for") == "m") == man) { fits.push_back(&o); } } if (fits.empty()) { return; } json w = json::array(); json all = fits[size_t(chance() * (float(fits.size()) - 0.01F))]->at("wear");
        // Two times in three put together the way people dress: things that go together, one colour at most among quiet ones,
        // and never the top one of the last few wore.
        struct Way { int often; std::vector<const char*> tops, legs; };
        static const std::vector<Way> ways[2]{
            {{5, {"white tee", "grey tee", "fitted tee", "crop tee", "henley", "navy long sleeve", "striped tee", "v-neck tee", "scoop tee", "ribbed tank", "faded tee", "mock neck top", "cropped tank"}, {"jeans", "black jeans", "baggy jeans", "denim shorts", "chinos", "skinny jeans", "wide jeans", "light jeans", "white jeans", "linen shorts"}},
             {4, {"oxford shirt", "chambray shirt", "flannel shirt", "cable jumper", "satin camisole", "fine jumper", "polo shirt", "silk blouse", "spotted blouse", "striped shirt", "linen shirt", "denim shirt", "denim jacket", "leather jacket", "sweater vest", "mohair jumper", "striped jumper", "pink shirt", "roll neck"}, {"jeans", "black jeans", "linen trousers", "cord trousers", "chinos", "skinny jeans", "wide jeans", "checked trousers", "pinstripe trousers", "wool trousers"}},
             {3, {"racer top", "running top", "fitted tee", "waffle top", "ribbed tank", "scoop tee", "compression top"}, {"tights", "ribbed leggings", "capri tights", "spandex shorts", "navy shorts", "faded leggings", "running shorts"}},
             {2, {"sweatshirt", "oversized tee", "grey tee", "waffle top", "cropped sweatshirt", "grey sweatshirt", "quarter zip", "long line tee"}, {"sweatpants", "joggers", "ribbed leggings", "baggy jeans", "terry shorts"}},
             {1, {"bodysuit", "flower shirt", "baseball jersey", "hooped rugby shirt", "palm shirt", "camo tee", "hockey jersey", "velvet track top"}, {"jeans", "black jeans", "denim shorts", "black denim shorts"}}},
            {{5, {"white tee", "grey tee", "rust tee", "fitted tee", "henley", "navy long sleeve", "olive long sleeve", "striped tee", "v-neck tee", "faded tee", "pocket tee", "long line tee"}, {"jeans", "black jeans", "chinos", "baggy jeans", "denim shorts", "light jeans", "cargo trousers", "chino shorts", "skinny jeans"}},
             {4, {"oxford shirt", "chambray shirt", "flannel shirt", "polo shirt", "cable jumper", "fine jumper", "denim shirt", "blue check shirt", "linen shirt", "linen short sleeve", "cord shirt", "black shirt", "striped shirt", "white polo", "burgundy polo", "denim jacket", "leather jacket", "roll neck", "sweater vest", "camp shirt"}, {"jeans", "black jeans", "chinos", "cord trousers", "linen trousers", "grey jeans", "wool trousers", "checked trousers"}},
             {3, {"running top", "tank", "waffle top", "grey tee", "compression top"}, {"navy shorts", "grey shorts", "joggers", "black shorts", "running shorts", "terry shorts"}},
             {2, {"sweatshirt", "oversized tee", "waffle top", "quarter zip", "grey sweatshirt"}, {"sweatpants", "joggers", "baggy jeans", "camo shorts", "cargo trousers"}},
             {1, {"flower shirt", "baseball jersey", "hooped rugby shirt", "basketball vest", "palm shirt", "camo tee", "hockey jersey"}, {"jeans", "denim shorts", "basketball shorts", "board shorts", "cord shorts"}}}};
        const auto one2 = [&](const std::vector<const char*>& from) { return std::string(from[size_t(chance() * (float(from.size()) - 0.01F))]); };
        const auto known = [&](const json& o) { return figures_.wardrobe().spec(o).is_object(); };
        for (int go = 0; go < 16; ++go) {
            if (go > 0 || chance() < 0.75F) { int sum = 0; for (const auto& way : ways[man]) { sum += way.often; } float at = chance() * float(sum) - 0.001F; const Way* way = &ways[man][0]; for (const auto& o : ways[man]) { way = &o; at -= float(o.often); if (at < 0) { break; } } all = json::array({one2(way->tops), one2(way->legs)}); if (!known(all[0]) || !known(all[1])) { continue; } }
            const auto top = all.at(0).is_object() ? all.at(0).value("name", "") : all.at(0).get<std::string>(); if (std::ranges::find(lately_, top) == lately_.end()) { lately_.push_back(top); if (lately_.size() > 7) { lately_.erase(lately_.begin()); } break; }
        }
        static const std::array<vec3, 8> quiet{vec3(0.50F, 0.49F, 0.47F), vec3(0.024F, 0.024F, 0.026F), vec3(0.085F, 0.087F, 0.092F), vec3(0.022F, 0.032F, 0.062F), vec3(0.34F, 0.29F, 0.22F), vec3(0.17F, 0.13F, 0.095F), vec3(0.055F, 0.066F, 0.042F), vec3(0.22F, 0.22F, 0.22F)}, spoken{vec3(0.15F, 0.030F, 0.028F), vec3(0.055F, 0.085F, 0.055F), vec3(0.21F, 0.095F, 0.045F), vec3(0.10F, 0.15F, 0.21F), vec3(0.26F, 0.15F, 0.145F), vec3(0.075F, 0.032F, 0.050F), vec3(0.30F, 0.21F, 0.075F), vec3(0.035F, 0.080F, 0.085F)};
        const bool loud = chance() < 0.45F;
        for (auto i = all.rbegin(); i != all.rend(); ++i) {
            const auto spec = figures_.wardrobe().spec(*i); json one = i->is_object() ? *i : json::object({{"name", *i}}); const bool printed = spec.is_object() && spec.contains("pattern") && !(spec.at("pattern").is_string() && spec.at("pattern").get<std::string>().empty()), legs = spec.is_object() && spec.value("kind", "") == "bottoms";
            if (!printed && chance() < 0.75F) { const vec3 c = (loud && !legs ? spoken : quiet)[size_t(chance() * 7.99F)] * (0.8F + 0.4F * chance()); one["colour"] = json::array({json::array({c.x, c.y, c.z})}); }
            if (chance() < 0.4F) { one["fit"] = std::round(10 * bell(0.02F, 0.16F, -0.3F, 0.4F)) / 10; } if (chance() < 0.30F) { one["long"] = std::round(10 * bell(0, 0.25F, -0.4F, 0.4F)) / 10; } w.push_back(one);
        }
        w.push_back(chance() < 0.5F ? "sand trainers" : "black trainers"); if (chance() < 0.5F) { w.insert(w.begin() + 1, "white socks"); } if (chance() < 0.3F) { w.push_back("sports watch"); } if (chance() < 0.25F) { w.push_back("steel chain"); } if (chance() < 0.16F) { static const std::array<const char*, 9> hats{"navy cap", "black cap", "stone cap", "rust cap", "grey beanie", "forest beanie", "olive bucket hat", "white visor", "black headband"}; w.push_back(hats[size_t(chance() * 8.99F)]); } p.wear = w;
    }
    // Somebody who could be met in the street: things that belong together change together. `sex`: 0 a woman, 1 a man, -1 either.
    void random(int sex) {
        remember(); eh::Person p; const bool man = sex < 0 ? chance() < 0.5F : sex == 1; const float years = 19 + 54 * chance() * (0.14F + 0.86F * chance() * chance()), old = saturate((years - 35) / 45);
        now_ = p; now_.shape.years = now_.skin.years = years;
        // A build that people have, then their own version of it.
        std::vector<std::string> kinds; for (const auto& b : bodies_) { if ((b.at("for") == "m") == man) { const auto of = b.at("name").get<std::string>(); const int often = of == "Average" ? 6 : of == "Slim" ? 4 : of == "Lifter" ? 1 : of == "Boxer" || of == "Swimmer" ? 2 : 3; kinds.insert(kinds.end(), size_t(often), of); } } if (!kinds.empty()) { build(kinds[size_t(chance() * (float(kinds.size()) - 0.01F))], man); } p = now_;
        p.shape.male = man ? bell(0.95F, 0.05F, 0.82F, 1) : bell(0.0F, 0.03F, 0, 0.06F); p.shape.muscle = saturate(p.shape.muscle + bell(-0.14F * old, 0.07F, -0.3F, 0.2F)); p.shape.weight = std::clamp(p.shape.weight + bell(0.08F * old, 0.06F, -0.2F, 0.2F), 0.2F, 1.0F); p.shape.definition = saturate(p.shape.definition - 0.35F * old + bell(0, 0.08F, -0.2F, 0.2F)); p.shape.height = bell(man ? 1.77F : 1.65F, 0.072F, 1.48F, 2.05F); p.shape.proportions = saturate(p.shape.proportions + bell(0, 0.10F, -0.3F, 0.3F)); for (auto& g : p.shape.group) { g = std::clamp(g + bell(0, 0.08F, -0.2F, 0.2F), 0.15F, 1.0F); } if (!man) { p.shape.cup = saturate(p.shape.cup + bell(0, 0.14F, -0.35F, 0.35F)); p.shape.firmness = saturate(p.shape.firmness - 0.4F * old); }
        const auto body = [&](const char* name, float spread) { p.shape.more[name] = std::clamp((p.shape.more.contains(name) ? p.shape.more[name] : 0.0F) + bell(0, spread, -0.5F, 0.5F), -0.9F, 0.9F); }; body("torso/measure-shoulder-dist", 0.20F); if (man) { auto& wide = p.shape.more["torso/measure-shoulder-dist"]; wide = std::min(wide - 0.12F, 0.25F); } body("torso/measure-waist-circ", 0.15F); body("torso/measure-hips-circ", 0.15F);
        // Where their people are from: mostly one place, often two.
        std::array<float, 3> stock{chance(), chance(), chance()}; const float sharp = chance() < 0.6F ? 5.0F : 1.6F; for (auto& s : stock) { s = std::pow(s, sharp) + 0.01F; } const float all = stock[0] + stock[1] + stock[2]; for (size_t k = 0; k < 3; ++k) { p.shape.stock[k] = stock[k] / all; } face(p, man);
        const vec3 dark(0.066F, 0.034F, 0.020F), warm(0.215F, 0.108F, 0.056F), pale(0.420F, 0.235F, 0.165F); const float a = p.shape.stock[0], e = p.shape.stock[2], asia = p.shape.stock[1]; p.skin.tone = glm::mix(glm::mix(warm, pale, saturate(e * 1.0F + asia * 0.55F + bell(0, 0.16F, -0.5F, 0.5F))), dark, saturate(a * 1.15F + bell(0, 0.10F, -0.3F, 0.3F))); p.skin.sun = 0.1F + 0.6F * chance(); p.skin.flush = (0.3F + 0.4F * chance()) * 0.75F; p.skin.freckles = e * chance() * chance(); p.skin.burn = 0.30F * e * chance(); p.skin.moles = 0.7F * chance(); p.skin.oil = 0.3F + 0.4F * chance(); p.skin.grime = 0.10F * chance(); p.skin.seed = uint32_t(dice_() % 9999);
        static const std::array<vec3, 9> tones{vec3(0.008F, 0.006F, 0.005F), vec3(0.014F, 0.008F, 0.006F), vec3(0.030F, 0.016F, 0.010F), vec3(0.055F, 0.030F, 0.017F), vec3(0.090F, 0.050F, 0.026F), vec3(0.150F, 0.090F, 0.045F), vec3(0.260F, 0.170F, 0.090F), vec3(0.120F, 0.034F, 0.012F), vec3(0.200F, 0.065F, 0.020F)}, dyed{vec3(0.018F, 0.002F, 0.0035F), vec3(0.09F, 0.006F, 0.008F), vec3(0.36F, 0.27F, 0.17F), vec3(0.010F, 0.020F, 0.060F), vec3(0.045F, 0.012F, 0.060F), vec3(0.34F, 0.10F, 0.12F), vec3(0.012F, 0.050F, 0.045F), vec3(0.16F, 0.05F, 0.012F), vec3(0.32F, 0.31F, 0.30F)};
        const vec3 own = tones[size_t(chance() * (e > 0.5F ? 8.99F : 2.2F))]; p.hair.beardColour = own; p.skin.hair = own; p.hair.colour = !man && years < 45 && chance() < 0.02F ? dyed[size_t(chance() * 8.99F)] : own; p.hair.grey = saturate((old - 0.15F) * 1.5F * chance() * 1.4F); p.hair.beardGrey = saturate(p.hair.grey + 0.15F); p.hair.recede = p.skin.recede = man && chance() < 0.6F ? saturate(old * chance() * 1.3F) : 0.0F;
        p.hair.beard = man && chance() < 0.45F ? 0.002F + 0.022F * chance() * chance() : 0.0F; p.hair.beardDense = 0.5F + 0.6F * chance(); p.skin.stubble = man ? 0.2F + 0.8F * chance() : 0.0F; p.hair.arms = man ? 0.3F + 0.9F * chance() : 0.06F; p.hair.chest = man ? chance() * chance() : 0.0F; p.hair.brows = man ? 0.60F + 0.45F * chance() : 0.5F + 0.45F * chance(); p.hair.lashes = man ? 0.8F : 1.2F + 0.3F * chance();
        if (!man && chance() < 0.65F) { const float much = 0.3F + 0.7F * chance(); static const std::array<vec3, 6> lips{vec3(0.36F, 0.10F, 0.10F), vec3(0.30F, 0.012F, 0.018F), vec3(0.42F, 0.15F, 0.12F), vec3(0.14F, 0.02F, 0.03F), vec3(0.45F, 0.10F, 0.14F), vec3(0.24F, 0.09F, 0.06F)}; p.skin.base = 0.4F * much; p.skin.lipstick = much * chance(); p.skin.lipColour = lips[size_t(chance() * 5.99F)] * std::clamp(0.28F + 3.6F * p.skin.tone.g, 0.35F, 1.0F);     // On dark skin the same red is a deeper one.
            p.skin.gloss = 0.6F * chance(); p.skin.blush = 0.6F * much * chance(); p.skin.liner = chance() < 0.6F ? much * 0.8F : 0.0F; p.skin.shadow = 0.6F * much * chance(); p.skin.polish = chance() < 0.4F ? 1.0F : 0.0F; p.skin.polishColour = lips[size_t(chance() * 5.99F)]; }
        static const std::array<vec3, 6> irises{vec3(0.028F, 0.013F, 0.007F), vec3(0.060F, 0.030F, 0.014F), vec3(0.110F, 0.070F, 0.028F), vec3(0.085F, 0.110F, 0.055F), vec3(0.080F, 0.120F, 0.160F), vec3(0.100F, 0.120F, 0.130F)}; p.eyes.iris = irises[size_t(chance() * (e > 0.55F ? 5.99F : 1.8F))]; p.eyes.inner = p.eyes.iris * vec3(1.9F, 1.6F, 1.3F); p.eyes.seed = uint32_t(dice_() % 999); p.name = called(man); outfit(p, man);
        now_ = p; { const float a2 = man ? bell(0.15F, 0.38F, -0.8F, 1.0F) : bell(0.32F, 0.36F, -0.7F, 1.0F); now_.shape.appeal = a2; charm(0, a2); } haircut(man); kept_ = now_; weeks_ = 0; wake2();
    }

    // ---- Files ----
    void listPeople() { names_ = json::array(); std::error_code no; for (const auto& f : std::filesystem::directory_iterator(root / "people", no)) { if (f.path().extension() == ".json") { names_.push_back(f.path().stem().string()); } } const json in = read(game_ / "people.json"); if (in.is_array()) { for (const auto& p : in) { const auto n = p.value("name", ""); if (std::ranges::find(names_, json(n)) == names_.end()) { names_.push_back(n); } } } }
    static std::string fileName(std::string n) { for (char& c : n) { if (!std::isalnum(static_cast<unsigned char>(c)) && c != ' ' && c != '-') { c = '_'; } } return n.empty() ? "nobody" : n; }
    void save() { std::filesystem::create_directories(root / "people"); std::ofstream(root / "people" / (fileName(now_.name) + ".json")) << eh::writePerson(now_).dump(1); listPeople(); say("Saved"); }
    void open(const std::string& n) { json j = read(root / "people" / (fileName(n) + ".json")); if (!j.is_object()) { const json in = read(game_ / "people.json"); if (in.is_array()) { for (const auto& p : in) { if (p.value("name", "") == n) { j = p; } } } } if (!j.is_object()) { say("Nobody of that name"); return; } remember(); now_ = kept_ = eh::readPerson(j); weeks_ = 0; wake2(); }
    // The recipe and its skin into the game's own folder. What was there is kept beside it.
    void send() {
        if (coat_ < 3 || painting_.valid()) { say("The skin is still being painted. Try again in a moment"); return; } json all = read(game_ / "people.json"); if (!all.is_array()) { say("The game is not here"); return; }
        const auto stamp = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count()); std::error_code no; const auto safe = root / "backups" / stamp; std::filesystem::create_directories(safe, no); std::filesystem::copy_file(game_ / "people.json", safe / "people.json", no); const std::string name = fileName(now_.name);
        for (size_t s = 0; s < 2; ++s) { const std::string at = name + (s == 0 ? "_head_" : "_body_"); const auto& m = paint_.maps.sheet[s]; for (const auto& [kind, image] : {std::pair{"colour", m.colour}, std::pair{"normal", m.normal}, std::pair{"surface", m.surface}}) { const auto f = game_ / (at + kind + ".png"); if (std::filesystem::exists(f)) { std::filesystem::copy_file(f, safe / f.filename(), no); } engine::assets::writePng(f, image->width, image->height, image->rgba); } }
        auto mine = eh::writePerson(now_); mine["name"] = name; bool there = false; for (auto& p : all) { if (p.value("name", "") == name) { p = mine; there = true; } } if (!there) { all.push_back(mine); } std::ofstream(game_ / "people.json") << all.dump(1); listPeople(); say("In the game: " + now_.name);
    }

    studio::Figures figures_; std::filesystem::path game_; eh::Person now_, kept_, untrained_; eh::Shape trained_; int row_ = 0; bool pad_ = false, padDial_ = false, padBefore_ = false; std::deque<eh::Person> past_, next_; std::set<std::string> locks_;
    MadePtr shown_, coming_; std::unique_ptr<eh::Live> live_; std::shared_ptr<eh::Body> shape_; eh::Shape shapeOf_; eh::Paint paint_; eh::SkinLook painted_; eh::EyeLook paintedEyes_;
    std::future<MadePtr> making_; std::future<eh::Paint> painting_; std::future<std::shared_ptr<eh::Body>> shaping_; std::atomic<bool> stop_{false};
    std::vector<std::shared_ptr<const engine::assets::Mesh>> old_; std::shared_ptr<engine::assets::Mesh> ring_; uint32_t finest_ = 4096; int coat_ = 0, version_ = 0, paintWanted_ = 0; bool changed_ = true, fresh_ = false, begun_ = false, posed_ = false, dialing_ = false, aimed_ = true, lit_ = false, compare_ = false, turning_ = false;
    bool still_ = false; float time_ = 0, stirred_ = 0, volume_ = 0, weeks_ = 0, noteAt_ = -99, breath_ = 0, nextBlink_ = 2, show_ = 0, open_ = 0, speed_ = 4.2F; std::string note_, mode_ = "body", motion_ = "stand"; std::vector<std::string> watched_; json names_ = json::array();
    engine::platform::Controls in_, was_; studio::Skeleton23 skeleton_; studio::Bones bones_, before_; studio::Gait gait_; eh::Touch touch_; std::array<float, eh::faceCount> mien_{}; std::vector<std::string> lately_; std::mt19937 dice_{std::random_device{}()};
    Entity eye_, band_; std::map<std::string, Thing, std::less<>> things_; json catalogue_ = json::array(), library_ = json::array(), libraryNames_ = json::array(), fabrics_ = json::array(), fabricNames_ = json::array(), styles_ = json::array(), bodies_ = json::array(), outfits_ = json::array(), styleNames_ = json::array(), bodyNames_ = json::array(), pictures_ = json::array(); std::string rail_, prepared_; std::set<std::string> ready_; eh::Shape readyFor_; std::future<void> preparing_; bool outstanding_ = false; WorkPtr make_, coat0_; std::map<const Work*, std::string> kinds_; std::map<std::string, float> cost_{{"first", 9.0F}, {"body", 0.4F}, {"hair", 1.0F}, {"wear", 1.6F}, {"cloth", 1.2F}, {"skin1024", 1.0F}, {"skin4096", 7.0F}}; eh::EyeLook paintedEyesKept_; std::array<Entity, 3> lamp_; std::array<Lamp, 3> lamps_{}; int setting_ = 0; float ambient_ = 0.3F, exposure_ = 1, lampTurn_ = 0; vec3 room_{0.02F};
    float yaw_ = 0.42F, pitch_ = 0.05F, near_ = 0.06F, yawAt_ = 0.42F, pitchAt_ = 0.05F, far_ = 4.6F, level_ = 0.96F, spin_ = 0, aspect_ = 1.78F; quat view_{1, 0, 0, 0}; vec3 eyeAt_{0, 1, 4};
    int over_ = -1, held_ = -1; float side_ = 1, overSide_ = 1, glow_ = 0, girth_ = 0; uint32_t grip_ = 0; vec2 tag_{0.5F}; std::vector<vec3> placed_, joints_; std::array<vec3, ringSteps> hoop_{}; std::array<quat, ringSteps> hoopTurn_{};
};


} // namespace forge

namespace {
using namespace engine;
using Json = nlohmann::json;

render::CameraView camera(const world::Scene& scene_) {
    const auto entity = scene_.camera;
    const auto* component = scene_.world.camera(entity.value());
    const auto matrix = scene_.world.matrix(*entity);
    const auto position = glm::vec3(matrix[3]);
    return {position, position - glm::normalize(glm::vec3(matrix[2])),
        glm::normalize(glm::vec3(matrix[1])), component->fovYDegrees, component->nearPlane, component->farPlane};
}

render::SceneLight lighting(const world::Scene& scene_, assets::Store& assets_) {

    render::SceneLight light;
    if (!scene_.environment.empty()) {
        light.environment = assets_.environment(scene_.environment);
        light.excludeEnvironmentSun = scene_.excludeEnvironmentSun;
    }
    if (!scene_.indirectEnvironment.empty()) {
        light.indirectEnvironment = assets_.environment(scene_.indirectEnvironment);
    }
    light.indirectIntensity = scene_.indirectIntensity;
    light.realism = scene_.realism;
    light.contactOcclusionRadius = scene_.contactOcclusionRadius;
    light.bounceIntensity = std::clamp(scene_.bounce.intensity, 0.0F, 4.0F);
    light.bounceDistance = scene_.bounce.distance;
    light.screenReflections = std::clamp(scene_.screenReflections.intensity, 0.0F, 1.0F);
    light.screenReflectionDistance = scene_.screenReflections.distance;
    const auto& fog = scene_.volumetricFog;
    light.volume = {std::clamp(fog.density, 0.0F, 1.0F),
        fog.anisotropy, fog.height, fog.falloff, fog.color, fog.distance};
    light.contactShadowStrength = std::clamp(
        scene_.contactShadowStrength, 0.0F, 1.0F);
    light.shadowResolution = scene_.shadowResolution;
    light.localShadowResolution = scene_.localShadowResolution;
    light.shadowDistance = std::clamp(scene_.shadowDistance, 0.0F, 10000.0F);
    world::validateShadowResolution(light.shadowResolution);
    world::validateShadowResolution(light.localShadowResolution);
    bool directional = false;
    for (const auto entity : scene_.world.lights()) {
        if (const auto* component = scene_.world.light(entity)) {
            const auto model = scene_.world.matrix(entity);
            if (component->shape == world::LightShape::directional) {
                if (!directional) {
                    light.toLight = glm::normalize(glm::vec3(model[2]));
                    light.radiance = component->color * component->intensity;
                    directional = true;
                }
            } else {
                light.localIds.push_back(uint64_t{entity.generation} << 32U | entity.index);
                const bool spot = component->shape == world::LightShape::spot;
                light.local.push_back({glm::vec4(glm::vec3(model[3]), component->range),
                    glm::vec4(component->color * component->intensity, 0.0F),
                    glm::vec4(-glm::normalize(glm::vec3(model[2])), std::cos(glm::radians(component->outerDegrees))),
                    {std::cos(glm::radians(component->innerDegrees)), spot ? 1.0F : 0.0F,
                        component->castsShadow ? 1.0F : 0.0F, component->sourceRadius},
                    {component->shadowBias, component->shadowNormalBias,
                        component->shadowNearPlane > 0.0F ? component->shadowNearPlane
                            : std::min(0.04F, component->range * 0.10F), 0.0F}});
            }
        }
    }

    return light;
}

render::ColorSettings grading(const world::Scene& scene_) {
    const auto& grade = scene_.grading;
    const auto& exposure = scene_.exposure;

    render::ColorSettings color;
    color.exposure = exposure.multiplier;
    color.saturation = grade.saturation;
    color.toneMapper = grade.toneMapper == "agx" ? 1U : grade.toneMapper == "gt" ? 2U
        : grade.toneMapper == "neutral" ? 3U : 0U;
    color.toneCurve = {grade.toe, grade.shoulder, grade.linearStart, grade.linearLength};
    color.blackPoint = grade.blackPoint;
    color.contrast = grade.contrast;
    color.vibrance = grade.vibrance;
    color.temperature = grade.temperature;
    color.tint = grade.tint;
    color.lift = grade.lift;
    color.gamma = grade.gamma;
    color.gain = grade.gain;
    color.autoExposure = exposure.automatic;
    color.exposureLowPercentile = exposure.lowPercentile;
    color.exposureHighPercentile = exposure.highPercentile;
    color.exposureCompensation = exposure.compensation;
    color.minimumExposureStops = exposure.minimumStops;
    color.maximumExposureStops = exposure.maximumStops;
    color.adaptToLight = exposure.adaptToLight;
    color.adaptToDark = exposure.adaptToDark;
    color.skyShare = exposure.skyShare;
    color.fogDensity = scene_.effects.fogDensity;
    color.fogFalloff = scene_.effects.fogFalloff;
    color.fogTint = glm::vec4(scene_.effects.fogTint, scene_.effects.fogTintShare);
    color.skySun = glm::vec4(scene_.effects.skySun, scene_.effects.skySunStrength);
    color.skyTint = scene_.effects.skyTint;
    color.nightZenith = scene_.effects.nightZenith;
    color.nightHorizon = scene_.effects.nightHorizon;
    color.groundColor = scene_.effects.groundColor;

    color.sky = !scene_.environment.empty();
    color.antiAliasing = color.temporal = color.occlusion = true;
    color.detailError = scene_.detail.pixelError;
    color.bloom = scene_.realism.bloomStrength;
    return color;
}

void run(bool smoke) {
    const auto& root = forge::root;
    platform::Window window(1080, 720, !smoke, false);
    window.setTitle("HumanForge");
    render::Renderer gpu({root / "bin/shaders", false, window.requiredExtensions(),
        [&window](VkInstance instance) { return window.createSurface(instance); }});
    assets::Store store({root, {}});
    auto scene = world::instantiate(world::parseScene(Json::parse(std::ifstream(root / "content/forge.scene.json"))));
    auto& world = scene.world;
    ui::Overlay panel(store.mounts().resolve(scene.ui), root / "bin/ui-fonts");
    forge::Forge editor;
    if (smoke) editor.handleUi("finest:512");
    platform::FramePacer pacer(platform::parsePacing("adaptive"));
    double debt = 0;
    constexpr double step = 1.0 / 60;
    int frames = 0, attempts = 0;
    const auto started = std::chrono::steady_clock::now();
    while (!window.shouldClose(false)) {
        const auto seconds = pacer.beginFrame();
        window.pollEvents();
        const auto controls = window.controls();
        const auto extent = window.framebuffer();
        if (!extent.width || !extent.height) { window.sleepUntilEvent(); continue; }
        debt = std::min(0.1, debt + seconds);
        while (debt > 0) {
            editor.tick(float(step), controls, world);
            debt -= step;
        }
        editor.present(scene);
        gpu.release(editor.retire());
        const auto& drawn = world.renderables();
        std::vector<render::DrawObject> objects(drawn.size());
        std::vector<std::vector<glm::vec4>> offsets(drawn.size());
        const float share = std::clamp(float(1 + debt / step), 0.f, 1.f);
        for (size_t i = 0; i < drawn.size(); ++i) {
            const auto entity = drawn[i];
            const auto& mesh = *world.mesh(entity);
            auto& object = objects[i];
            object.model = world.matrix(entity);
            object.instance = (uint64_t(entity.generation) << 32U) | entity.index;
            object.mesh = mesh.asset.starts_with("game://")
                ? editor.mesh(std::string_view(mesh.asset).substr(7)) : store.mesh(mesh.asset);
            object.tint = mesh.tint;
            object.emission = mesh.emission;
            object.castsShadow = mesh.castsShadow;
            object.visible = object.solid = bool(object.mesh);
            if (!object.mesh || !object.mesh->skeleton || !editor.poses(entity)) continue;
            const auto& skeleton = *object.mesh->skeleton;
            auto pose = assets::restPose(skeleton);
            editor.pose(entity, skeleton, share, pose);
            auto palette = std::make_shared<std::vector<glm::mat4>>();
            assets::skinningPalette(skeleton, assets::nodeMatrices(skeleton, pose), *palette);
            object.palette = std::move(palette);
            if (object.mesh->morphRows > 0) {
                thread_local std::vector<float> weights;
                weights.assign(object.mesh->morphs.size(), 0.0F);
                if (editor.shapes(entity, *object.mesh, share, weights)) {
                    assets::sumMorphs(object.mesh->morphs, object.mesh->morphRows, weights, offsets[i]);
                    editor.bend(entity, *object.mesh, offsets[i]);
                    object.morphOffsets = offsets[i];
                }
            }
        }
        ui::Input input{controls.pointerX, controls.pointerY, controls.pointer, controls.next,
            controls.previous, controls.confirm, controls.cancel, controls.move.y > 0.5F,
            controls.move.y < -0.5F, {}, controls.wheel};
        for (char key : editor.uiKeys()) {
            if (key < 32 ? controls.keys.test(size_t(key)) : window.keyDown(key)) input.keys.push_back(key);
        }
        auto state = editor.status();
        auto overlay = panel.update(int(extent.width), int(extent.height),
            {{"title", "HumanForge"}, {"playing", true}, {"mode", "playing"}}, input, false, &state);
        if (!overlay.action.empty()) editor.handleUi(overlay.action);
        auto color = grading(scene);
        color.overlay = &overlay.draws;
        color.gpuBudgetMs = float(pacer.steadyBudgetMs());
        const auto frame = gpu.drawScene(extent, camera(scene), lighting(scene, store), objects, render::View::color, false, color);
        pacer.endFrame(gpu.lastGpuMs(), gpu.lastBlockedMs());
        if (!smoke) continue;
        if (++attempts == 1 || attempts % 120 == 0)
            std::cout << "Frame " << attempts << ", objects " << drawn.size()
                      << ", work " << state.at("work") << std::endl;
        if (std::chrono::steady_clock::now() - started > std::chrono::minutes(3))
            throw std::runtime_error("Timed out waiting for a rendered character");
        if (!frame.rendered || !state.at("shown").get<bool>() || drawn.size() < 3) continue;
        ++frames;
        if (frames == 1) editor.handleUi("mode:move;motion:walk;light:golden");
        if (frames == 30) {
            if (state.at("motion") != "walk" || state.at("settingId") != "golden")
                throw std::runtime_error("Motion or lighting control failed");
            editor.handleUi("motion:run;light:studio");
        }
        if (frames == 60) {
            if (state.at("motion") != "run" || state.at("settingId") != "studio")
                throw std::runtime_error("Motion or lighting reset failed");
            std::cout << "Rendered 60 character frames and " << drawn.size()
                      << " objects. Walk, run and lighting checks passed." << std::endl;
            return;
        }
    }
    if (smoke) throw std::runtime_error("Smoke test interrupted");
}
}

int main(int argc, char** argv) try {
    forge::root = std::filesystem::absolute(argv[0]).parent_path().parent_path();
    run(argc > 1 && std::string_view(argv[1]) == "--smoke");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}

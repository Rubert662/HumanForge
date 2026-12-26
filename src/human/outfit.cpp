#include "human/outfit.hpp"

#include "human/gear.hpp"
#include "human/shapes.hpp"

#include <algorithm>
#include <set>

namespace engine::human {
namespace {

using glm::vec3;
constexpr size_t roomInMemory = 320U << 20U, roomOnDisk = 1200U << 20U;
constexpr float undyed = 0.5F;               // How bright plain cloth is painted; the colour goes on top.

const std::set<std::string>& looks() {       // What of a garment is only paint.
    static const std::set<std::string> all{"name", "label", "colour", "weave", "pattern", "print", "rough", "sheen", "worn", "weaveTile", "weaveDetail", "tone", "group", "fabric", "relief", "number", "piping", "crease", "placket", "rail"};
    return all;
}
size_t weigh(const Kept& k) {
    size_t all = k.mesh.vertices.size() * sizeof(assets::Vertex) + k.mesh.indices.size() * 4 + k.mesh.centres.size() * sizeof(vec3) + k.cloth.corners.size() * sizeof(Cloth::Corner);
    std::set<const assets::Image*> seen;
    for (const auto& m : k.mesh.materials) { for (const auto p : keeping::pictures()) { if (const auto& i = m.*p; i && seen.insert(i.get()).second) { all += i->rgba.size(); } } }
    return all;
}
bool cloth(const std::string& kind) { return kind == "top" || kind == "bottoms" || kind == "sock"; }
bool plain(const nlohmann::json& g) { return g.value("pattern", "plain") == "plain" && g.value("print", "").empty() && !g.value("piping", false) && g.value("number", -1) < 0; }
// Does the lower piece hold the upper one away from the body?
bool bears(const std::string& lower, const std::string& upper) {
    if (upper == "bottoms") { return lower == "shoes" || lower == "sock"; }
    if (upper == "top") { return lower == "bottoms" || lower == "top"; }
    return false;
}

} // namespace

void Wardrobe::open(Json garments, std::vector<std::filesystem::path> folders) {
    garments_ = std::move(garments);
    folders_ = std::move(folders);
    // Our own store must not grow for ever: the longest unused go.
    if (folders_.empty()) { return; }
    std::error_code no;
    std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::directory_entry>> files;
    uintmax_t all = 0;
    for (const auto& f : std::filesystem::directory_iterator(folders_.back(), no)) { const auto e = f.path().extension(); if (f.is_regular_file(no) && (e == ".wear" || e == ".half" || e == ".png")) { files.emplace_back(f.last_write_time(no), f); all += f.file_size(no); } }
    std::ranges::sort(files, {}, [](const auto& f) { return f.first; });
    for (const auto& [when, f] : files) { if (all <= roomOnDisk) { break; } const auto size = f.file_size(no); if (std::filesystem::remove(f.path(), no)) { all -= size; } }
}
Wardrobe::~Wardrobe() { for (auto& w : writing_) { w.wait(); } }

int Wardrobe::layer(const std::string& kind) { return kind == "sock" ? 0 : kind == "shoes" ? 1 : kind == "bottoms" ? 2 : kind == "top" ? 3 : 4; }

nlohmann::json Wardrobe::spec(const Json& worn) const {
    const auto name = nameOf(worn);
    for (const auto& g : garments_) {
        if (g.at("name") != name || g.value("kind", "") == "fabric") { continue; }
        // Its own cloth first, then what the garment says of itself; another cloth, asked for by the wearer, goes over both.
        const auto into = [&](Json& to, const Json& from) { if (!from.contains("fabric")) { return; } for (const auto& f : garments_) { if (f.value("kind", "") == "fabric" && f.at("name") == from.at("fabric")) { for (const auto& [key, v] : f.items()) { if (key != "name" && key != "kind" && key != "label") { to[key] = v; } } } } };
        Json out = Json::object();
        into(out, g);
        for (const auto& [key, v] : g.items()) { out[key] = v; }
        if (worn.is_object()) { into(out, worn); for (const auto& [key, v] : worn.items()) { out[key] = v; } }
        return out;
    }
    return {};
}
vec3 Wardrobe::tintOf(const Json& g) {
    if (g.value("kind", "top") == "hat") { const auto& c = g.at("colour").at(0); return vec3(c.at(0).get<float>(), c.at(1).get<float>(), c.at(2).get<float>()) / undyed; }
    if (!cloth(g.value("kind", "top")) || !plain(g)) { return vec3(1); }
    const auto& c = g.at("colour").at(0);
    return vec3(c.at(0).get<float>(), c.at(1).get<float>(), c.at(2).get<float>()) / undyed;
}

std::shared_ptr<const Kept> Wardrobe::find(const std::string& key) const {
    {
        const std::scoped_lock lock(door_);
        if (const auto f = near_.find(key); f != near_.end()) { order_.erase(std::ranges::find(order_, key)); order_.push_back(key); return f->second; }
    }
    for (const auto& at : folders_) { if (auto k = kept(at, key)) { std::error_code no; if (at == folders_.back()) { std::filesystem::last_write_time(at / (key + ".wear"), std::filesystem::file_time_type::clock::now(), no); } return put(key, std::move(*k), false); } }
    return {};
}
std::shared_ptr<const Kept> Wardrobe::put(const std::string& key, Kept what, bool onDisk) const {
    auto out = std::make_shared<const Kept>(std::move(what));
    const std::scoped_lock lock(door_);
    if (near_.emplace(key, out).second) { order_.push_back(key); }
    size_t all = 0;
    for (auto i = order_.rbegin(); i != order_.rend(); ++i) { all += weigh(*near_.at(*i)); }
    while (all > roomInMemory && order_.size() > 1) { const auto f = near_.find(order_.front()); all -= weigh(*f->second); near_.erase(f); order_.pop_front(); }
    if (onDisk && !folders_.empty()) {
        std::erase_if(writing_, [](auto& w) { return w.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
        // Packing pictures is slower than making them: what is made next waits for the disk, or it would all pile up in memory.
        while (writing_.size() >= 2) { writing_.front().wait(); writing_.erase(writing_.begin()); }
        writing_.push_back(std::async(std::launch::async, [folder = folders_.back(), key, out] { keep(folder, key, *out); }));
    }
    return out;
}

std::vector<Piece> Wardrobe::dress(const Atlas& atlas, const Body& body, const Rig& rig, const Json& wear, const std::array<glm::quat, driverCount>* stance, const Wish& wish) const {
    struct Order { Json g; std::string kind, key; };
    std::vector<Order> orders;
    for (const auto& w : wear) { if (auto g = spec(w); g.is_object()) { auto kind = g.value("kind", "top"); orders.push_back({std::move(g), std::move(kind), {}}); } }
    std::ranges::stable_sort(orders, {}, [](const Order& o) { return layer(o.kind); });
    Key base;
    base.add(body.fine);
    const auto rest = rig.rest();
    base.bytes(rest.data(), rest.size() * sizeof(rest[0]));
    if (stance) { base.bytes(stance->data(), sizeof *stance); }
    std::vector<Piece> out;
    for (size_t i = 0; i < orders.size(); ++i) {
        auto& o = orders[i];
        Json shape = o.g;
        if (cloth(o.kind)) { for (const auto& l : looks()) { shape.erase(l); } } else if (o.kind == "hat") { for (const char* l : {"name", "label", "colour", "rail"}) { shape.erase(l); } }
        Key key = base;
        key.add(shape.dump());
        for (size_t k = 0; k < i; ++k) { if (bears(orders[k].kind, o.kind)) { key.add(orders[k].key); } }
        o.key = key.name();
        Piece p{o.g.at("name").get<std::string>(), o.kind, find(o.key), {}, {}, tintOf(o.g), false};
        const bool may = wish.sew && (wish.only.empty() || wish.only == p.name);
        if (!p.cut && may) {
            // Sewn over whatever is there already.
            const auto tailor = std::make_unique<Tailor>(atlas, body, rig, stance);
            for (const auto& done : out) { if (done.cut && bears(done.kind, o.kind)) { tailor->wear(done.cut->mesh, done.cut->hidden); } }
            std::ranges::fill(tailor->hidden(), uint8_t(0));
            Kept k;
            const auto tone = [&](vec3 v) { if (o.g.contains("tone")) { const auto& t = o.g["tone"]; v = {t[0].get<float>(), t[1].get<float>(), t[2].get<float>()}; } return v; };
            if (wish.progress) { wish.progress(p.name, 0.0F); }
            if (o.kind == "shoes") { addShoes(atlas, body, readShoe(o.g), k.mesh, &tailor->hidden()); k.sole = shoeSole; }
            else if (o.kind == "watch") { addWatch(atlas, body, tone(vec3(0.02F)), k.mesh); }
            else if (o.kind == "hat") { addHat(atlas, body, readHat(o.g), k.mesh); }
            else if (o.kind == "chain") { addChain(atlas, body, tone(vec3(0.75F, 0.73F, 0.69F)), o.g.value("drop", 0.06F), k.mesh); }
            else { tailor->sew(readGarment(o.g), k.mesh, k.cloth, [&](float s) { if (wish.progress) { wish.progress(p.name, s * 0.85F); } }); }
            k.hidden = tailor->hidden();
            p.cut = put(o.key, std::move(k), true);
        }
        if (p.cut && cloth(o.kind) && !p.cut->cloth.corners.empty()) {
            Json look = o.g;
            look.erase("name"); look.erase("label"); look.erase("group");
            const bool dyed = plain(o.g);
            if (dyed) { look.erase("colour"); }
            Key coat;
            coat.add(o.key);
            coat.add(look.dump());
            const auto name = coat.name() + (wish.most < 2048 ? "h" : "c");
            p.coat = find(name);
            if (!p.coat && !(wish.fine && may)) { p.coat = find(name + "q"); p.rough = bool(p.coat); }
            if (!p.coat) {
                const bool fine = wish.fine && may;
                p.rough = !fine;
                auto g = readGarment(o.g);
                if (dyed) { g.colour[0] = vec3(undyed); }
                if (wish.progress) { wish.progress(p.name, 0.88F); }
                Kept k;
                const uint32_t size = std::min(wish.most, 2048U) / (o.kind == "sock" ? 2 : 1);
                k.mesh.materials.push_back(paintCloth(atlas, g, p.cut->cloth, fine ? size : size / 4));
                p.coat = put(fine ? name : name + "q", std::move(k), fine);
            }
            if (wish.progress && may) { wish.progress(p.name, 1.0F); }
        }
        out.push_back(std::move(p));
    }
    for (size_t i = 0; i < out.size(); ++i) {   // What lies under other cloth.
        auto& p = out[i];
        if (!p.cut || !cloth(p.kind)) { continue; }
        std::vector<uint8_t> over;
        std::string name = orders[i].key;
        for (size_t k = 0; k < out.size(); ++k) { if (out[k].cut && ((k > i && cloth(out[k].kind) && bears(p.kind, out[k].kind)) || (p.kind == "sock" && out[k].kind == "shoes"))) { cover(over, out[k].cut->hidden); name += orders[k].key; } }
        if (over.empty()) { continue; }
        { const std::scoped_lock lock(door_); for (const auto& [n, m] : under_) { if (n == name) { p.under = m; break; } } }
        if (p.under) { continue; }
        auto to = std::make_shared<assets::Mesh>(p.cut->mesh);
        followSkin(body, *to);
        const auto flags = [&](uint32_t v) { const auto s = to->vertices[v].morph; return s < over.size() ? over[s] : uint8_t(0); };
        std::vector<uint32_t> kept;
        kept.reserve(to->indices.size());
        for (size_t t = 0; t + 2 < to->indices.size(); t += 3) { const auto* c = &to->indices[t]; if (!(flags(c[0]) & flags(c[1]) & flags(c[2]) & (1U | clothGone))) { kept.insert(kept.end(), c, c + 3); } }
        to->indices = std::move(kept);
        // The inside of a hem looks the other way: all of it goes along the skin's normal.
        for (uint32_t v = 0; v < to->vertices.size(); ++v) {
            const auto s = float(sunk(flags(v)));
            if (s <= 0) { continue; }
            const auto skin = to->vertices[v].morph;
            const float room = glm::dot(to->vertices[v].position - body.fine[skin], body.normal[skin]) - 0.002F;   // Loose cloth can give way further.
            to->vertices[v].position -= body.normal[skin] * std::max(sinkStep * s, std::min(room, 0.0022F * s));
        }
        p.under = to;
        const std::scoped_lock lock(door_);
        under_.emplace_back(name, std::move(to));
        while (under_.size() > 12) { under_.pop_front(); }
    }
    return out;
}

std::shared_ptr<assets::Mesh> Wardrobe::mesh(const Piece& piece, std::shared_ptr<const assets::Skeleton> skeleton, bool dyed) {
    auto out = std::make_shared<assets::Mesh>(piece.under ? *piece.under : piece.cut->mesh);
    if (piece.coat) { out->materials = piece.coat->mesh.materials; }
    if (dyed) { for (auto& m : out->materials) { m.baseColor *= glm::vec4(piece.tint, 1); } }
    out->skeleton = std::move(skeleton);
    return out;
}
std::shared_ptr<assets::Mesh> Wardrobe::together(const std::vector<Piece>& pieces, std::shared_ptr<const assets::Skeleton> skeleton) {
    auto out = std::make_shared<assets::Mesh>();
    out->skeleton = skeleton;
    for (const auto& p : pieces) {
        if (!p.cut) { continue; }
        const auto one = mesh(p, skeleton, true);
        const auto first = uint32_t(out->vertices.size()), material = uint32_t(out->materials.size());
        out->centres.resize(first);
        for (auto v : one->vertices) { v.material += material; out->vertices.push_back(v); }
        for (const auto i : one->indices) { out->indices.push_back(first + i); }
        out->centres.insert(out->centres.end(), one->centres.begin(), one->centres.end());
        for (size_t i = one->centres.size(); i < one->vertices.size(); ++i) { out->centres.push_back(one->vertices[i].position); }
        out->materials.insert(out->materials.end(), one->materials.begin(), one->materials.end());
    }
    return out;
}
std::vector<uint8_t> Wardrobe::hidden(const std::vector<Piece>& pieces) {
    std::vector<uint8_t> out;
    for (const auto& p : pieces) { if (p.cut) { cover(out, p.cut->hidden); } }
    return out;
}
float Wardrobe::sole(const std::vector<Piece>& pieces) { float s = 0; for (const auto& p : pieces) { if (p.cut) { s = std::max(s, p.cut->sole); } } return s; }

} // namespace engine::human

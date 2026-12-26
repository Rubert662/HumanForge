#include "human/body.hpp"

#include "core/jobs.hpp"
#include "human/pack.hpp"

#include <glm/vector_relational.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/type_precision.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace engine::human {

Pack::Pack(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) { throw std::runtime_error("Cannot open " + file.string()); }
    data_.resize(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data_.data()), static_cast<std::streamsize>(data_.size()));
    uint32_t size = 0;
    if (data_.size() < 12 || std::memcmp(data_.data(), "HUMAN001", 8) != 0) { throw std::runtime_error(file.string() + " is not a human pack"); }
    std::memcpy(&size, data_.data() + 8, 4);
    if (size > data_.size() - 12) { throw std::runtime_error(file.string() + " is cut short"); }
    const auto* text = reinterpret_cast<const char*>(data_.data() + 12);
    auto head = nlohmann::json::parse(text, text + size);
    arrays_ = std::move(head.at("arrays"));
    facts_ = std::move(head.at("facts"));
    start_ = (12 + size_t(size) + 15) / 16 * 16;
}

Pack::Place Pack::find(const std::string& name) const {
    if (!arrays_.contains(name)) { throw std::runtime_error("The pack has no array " + name); }
    const auto& entry = arrays_.at(name);
    const auto kind = entry.at("type").get<std::string>();
    const size_t width = kind.ends_with("32") ? 4 : kind.ends_with("16") ? 2 : 1;
    size_t count = 1;
    for (const auto& side : entry.at("shape")) { count *= side.get<size_t>(); }
    const size_t at = start_ + entry.at("at").get<size_t>();
    if (at + count * width > data_.size()) { throw std::runtime_error("The pack's array " + name + " is cut short"); }
    return {at, count * width, width};
}

struct Atlas::Data {
    explicit Data(const std::filesystem::path& file) : pack(file) {}
    Pack pack;
    std::span<const glm::vec3> base;
    std::span<const uint32_t> stencilStart, shapeFirst;
    std::span<const uint16_t> stencilId, shapeId, jointCube, patch, corId;
    std::span<const float> stencilW, shapeScale, corW;
    std::span<const glm::i16vec3> shapeDelta;
    std::span<const uint32_t> reliefFirst;
    std::span<const uint16_t> reliefId;
    std::span<const int16_t> reliefValue;
    std::span<const float> reliefScale;
    std::vector<uint32_t> around, aroundStart;  // Fine quads at each fine vertex.
    size_t meshVertices = 0, fineVertices = 0;
};

Atlas::Atlas(const std::filesystem::path& file) : data_(std::make_unique<Data>(file)) {
    auto& d = *data_;
    const auto& facts = d.pack.facts();
    shapes_ = facts.at("shapes").get<std::vector<std::string>>();
    joints_ = facts.at("joints").get<std::vector<std::string>>();
    for (uint32_t i = 0; i < shapes_.size(); ++i) { shapeIndex_[shapes_[i]] = i; }
    for (const auto& s : facts.at("sliders")) {
        Slider slider{s.at("name"), s.at("sided"), {}};
        for (size_t k = 0; k < 4; ++k) { slider.of[k] = s.at("of")[k]; }
        sliderIndex_[slider.name] = uint32_t(sliders_.size());
        sliders_.push_back(std::move(slider));
    }
    d.base = d.pack.get<glm::vec3>("base");
    d.stencilStart = d.pack.get<uint32_t>("stencil_start");
    d.stencilId = d.pack.get<uint16_t>("stencil_id");
    d.stencilW = d.pack.get<float>("stencil_w");
    d.shapeFirst = d.pack.get<uint32_t>("shape_first");
    d.shapeId = d.pack.get<uint16_t>("shape_id");
    d.shapeDelta = d.pack.get<glm::i16vec3>("shape_delta");
    d.shapeScale = d.pack.get<float>("shape_scale");
    d.jointCube = d.pack.get<uint16_t>("joint_cube");
    d.patch = d.pack.get<uint16_t>("patch");
    d.corId = d.pack.get<uint16_t>("cor_id");
    d.corW = d.pack.get<float>("cor_w");
    const auto parents = d.pack.get<int32_t>("joint_parent");
    parents_.assign(parents.begin(), parents.end());
    cornerVertex = d.pack.get<uint32_t>("corner_vertex");
    cornerUv = d.pack.get<glm::vec2>("corner_uv");
    cornerPart = d.pack.get<uint8_t>("corner_part");
    corners = d.pack.get<uint32_t>("quads");
    fineQuads = d.pack.get<uint32_t>("fine_quads");
    quadPart = d.pack.get<uint8_t>("quad_part");
    quadSheet = d.pack.get<uint8_t>("quad_sheet");
    skinJoint = d.pack.get<uint8_t>("skin_joint");
    skinWeight = d.pack.get<float>("skin_weight");
    d.fineVertices = d.stencilStart.size() - 1;
    d.meshVertices = d.corId.size() / 12;
    d.aroundStart.assign(d.fineVertices + 1, 0);
    for (const auto v : fineQuads) { ++d.aroundStart[v + 1]; }
    for (size_t v = 0; v < d.fineVertices; ++v) { d.aroundStart[v + 1] += d.aroundStart[v]; }
    d.around.resize(fineQuads.size());
    auto next = d.aroundStart;
    for (size_t i = 0; i < fineQuads.size(); ++i) { d.around[next[fineQuads[i]]++] = uint32_t(i / 4); }
    lashUp = d.pack.get<uint16_t>("lash_up");
    lashLow = d.pack.get<uint16_t>("lash_low");
    if (d.pack.has("relief_first")) {
        reliefs_ = facts.at("reliefs").get<std::vector<std::string>>();
        d.reliefFirst = d.pack.get<uint32_t>("relief_first");
        d.reliefId = d.pack.get<uint16_t>("relief_id");
        d.reliefValue = d.pack.get<int16_t>("relief_value");
        d.reliefScale = d.pack.get<float>("relief_scale");
        open = d.pack.get<uint8_t>("open");
    }
    if (facts.contains("forms")) {
        for (const auto& from : facts.at("forms")) {
            Form form{from.at("kind") == "bone", from.at("width").get<float>() * 0.001F, from.at("height").get<float>() * 0.001F, {}, glm::vec3(1e9F), glm::vec3(-1e9F)};
            for (const auto& p : from.at("points")) { form.points.emplace_back(p[0].get<float>(), p[1].get<float>(), p[2].get<float>()); form.low = glm::min(form.low, form.points.back()); form.high = glm::max(form.high, form.points.back()); }
            form.low -= 2.6F * form.width; form.high += 2.6F * form.width;
            forms_.push_back(std::move(form));
        }
    }
    Shape plain;
    plain.muscle = 0.70F;
    plain.definition = 0.0F;
    plain.stock = {0.12F, 0.12F, 0.76F};
    plain_ = build(plain);
    for (auto& field : formed_) { field.assign(d.fineVertices, 0.0F); }
    core::JobSystem::shared().parallelFor(d.fineVertices / 1024 + 1, [&](size_t run) {
        for (size_t v = run * 1024; v < std::min((run + 1) * 1024, d.fineVertices); ++v) {
            const glm::vec3 p(std::abs(plain_.fine[v].x), plain_.fine[v].y, plain_.fine[v].z);
            if (p.y > 1.60F) { continue; }
            for (const auto& f : forms_) {
                const float width = std::max(f.width, 0.0085F), reach = 2.6F * (width - f.width);
                if (glm::any(glm::lessThan(p, f.low - reach)) || glm::any(glm::greaterThan(p, f.high + reach))) { continue; }
                float best = 1e9F;
                for (size_t i = 0; i + 1 < f.points.size(); ++i) { const glm::vec3 a = f.points[i + 1] - f.points[i]; best = std::min(best, glm::length(p - f.points[i] - a * std::clamp(glm::dot(p - f.points[i], a) / std::max(glm::dot(a, a), 1e-12F), 0.0F, 1.0F))); }
                const float x = best / width;
                if (x < 2.6F) { formed_[f.bone ? 1 : 0][v] += f.height * std::sqrt(f.width / width) * std::exp(-x * x); }
            }
        }
    });
}

Atlas::~Atlas() = default;

int Atlas::joint(std::string_view name) const {
    const auto found = std::ranges::find(joints_, name);
    return found == joints_.end() ? -1 : int(found - joints_.begin());
}

void Atlas::weigh(const Shape& s, std::vector<std::pair<uint32_t, float>>& out) const {
    const auto add = [&](const std::string& name, float w) {
        if (std::abs(w) < 1e-4F) { return; }
        if (const auto found = shapeIndex_.find(name); found != shapeIndex_.end()) { out.emplace_back(found->second, w); }
    };
    using Mix = std::vector<std::pair<const char*, float>>;
    const auto thirds = [](float v, const char* low, const char* middle, const char* high) -> Mix {
        v = std::clamp(v, 0.0F, 1.0F);
        return v < 0.5F ? Mix{{low, 1 - 2 * v}, {middle, 2 * v}} : Mix{{middle, 2 - 2 * v}, {high, 2 * v - 1}};
    };
    const float male = std::clamp(s.male, 0.0F, 1.0F), old = std::clamp((s.years - 25.0F) / 60.0F, 0.0F, 1.0F);
    const Mix genders{{"male", male}, {"female", 1 - male}}, ages{{"young", 1 - old}, {"old", old}};
    const Mix muscles = thirds(s.muscle, "minmuscle", "averagemuscle", "maxmuscle"), weights = thirds(s.weight, "minweight", "averageweight", "maxweight");
    static constexpr std::array stocks{"african", "asian", "caucasian"};
    const float whole = std::max(s.stock[0] + s.stock[1] + s.stock[2], 1e-3F), shape = 2 * std::clamp(s.proportions, 0.0F, 1.0F) - 1;
    for (const auto& [gender, wg] : genders) {
        for (const auto& [age, wa] : ages) {
            for (size_t r = 0; r < 3; ++r) { add(std::string("macro/") + stocks[r] + "-" + gender + "-" + age, wg * wa * s.stock[r] / whole); }
            for (const auto& [m, wm] : muscles) {
                for (const auto& [w, ww] : weights) {
                    const float share = wg * wa * wm * ww;
                    if (share <= 0) { continue; }
                    const std::string body = std::string(gender) + "-" + age + "-" + m + "-" + w;
                    add("macro/universal-" + body, share);
                    add("macro/proportions/" + body + (shape > 0 ? "-idealproportions" : "-uncommonproportions"), share * std::abs(shape));
                    // Tall people are not only larger: legs and arms gain more. Half of the way comes from these shapes.
                    const float tall = std::clamp((s.height - (1.62F + 0.13F * male)) / 0.42F, -0.6F, 0.6F);
                    add("macro/height/" + body + (tall > 0 ? "-maxheight" : "-minheight"), share * std::abs(tall));
                    if (gender[0] == 'f') {
                        for (const auto& [c, wc] : thirds(s.cup, "mincup", "averagecup", "maxcup")) {
                            for (const auto& [f, wf] : thirds(s.firmness, "minfirmness", "averagefirmness", "maxfirmness")) { add("breast/" + body + "-" + c + "-" + f, share * wc * wf); }
                        }
                    }
                }
            }
        }
    }
    // Everyone here is dressed: what lies under a lined top is smooth.
    std::map<std::string, float> more = s.more;
    if (male < 0.5F) { for (const char* name : {"breast/nipple-size", "breast/nipple-point"}) { more[name] = -1.0F; } more["breast/breast-point"] = std::clamp(more["breast/breast-point"] - 0.75F, -1.0F, 1.0F); }      // Round, as a sports top holds it.
    for (const auto& [name, value] : more) {
        std::string_view key = name;
        if (key.starts_with("own/")) { continue; }                                      // Shaped below, in build(): the library has none of its kind.
        const bool left = !key.ends_with(".r"), right = !key.ends_with(".l");
        if (!left || !right) { key.remove_suffix(2); }
        const auto found = sliderIndex_.find(std::string(key));
        if (found == sliderIndex_.end()) { add(name, value); continue; }  // A shape by its own name.
        const auto& of = sliders_[found->second].of;
        const size_t side = value < 0 ? 0 : 1;
        if (left && of[side] >= 0) { out.emplace_back(uint32_t(of[side]), std::abs(value)); }
        if (right && of[2 + side] >= 0) { out.emplace_back(uint32_t(of[2 + side]), std::abs(value)); }
    }
}

Body Atlas::build(const Shape& shape) const {
    const auto& d = *data_;
    Body body;
    body.base.assign(d.base.begin(), d.base.end());
    std::vector<std::pair<uint32_t, float>> weights;
    weigh(shape, weights);
    for (const auto& [index, weight] : weights) {
        const float unit = d.shapeScale[index] * weight;
        for (uint32_t k = d.shapeFirst[index]; k < d.shapeFirst[index + 1]; ++k) { body.base[d.shapeId[k]] += glm::vec3(d.shapeDelta[k]) * unit; }
    }
    // Stand it on its soles at the height asked for.
    float low = 1e9F, high = -1e9F;
    for (size_t v = 0; v < 13380; ++v) { low = std::min(low, body.base[v].y); high = std::max(high, body.base[v].y); }
    body.female = 1 - std::clamp(shape.male, 0.0F, 1.0F);
    body.scale = std::clamp(shape.height, 1.2F, 2.4F) / (high - low);
    for (auto& p : body.base) { p = {p.x * body.scale, (p.y - low) * body.scale, p.z * body.scale}; }

    // Shapes of our own. "own/jaw-taper": the sides of the lower face run in towards the chin, a heart or a V (1), or stay
    // broad down to the corners of the jaw (-1), without touching mouth, chin or neck as the library's sliders do.
    // "own/cheek-fall": fuller (1) or hollow (-1) below the cheekbones. "own/cheek-apple": the round of the cheek in front.
    // "own/midface": from the eyes to the lips, longer (1) or shorter (-1); mouth, chin and jaw go with it. "own/nose-root": the
    // bridge between the eyes, high (1) or low (-1). "own/nose-round": a round tip (1) or a sharp one (-1).
    if (plain_.base.size() == body.base.size()) {
        const auto own = [&](const char* name) { const auto f = shape.more.find(name); return f == shape.more.end() ? 0.0F : std::clamp(f->second, -1.0F, 1.0F); };
        const float taper = own("own/jaw-taper"), fall = own("own/cheek-fall"), apple = own("own/cheek-apple"), middle = own("own/midface"), root = own("own/nose-root"), round2 = own("own/nose-round");
        const auto rise = [](float a, float b, float x) { const float t = std::clamp((x - a) / (b - a), 0.0F, 1.0F); return t * t * (3 - 2 * t); };
        if (taper != 0 || fall != 0) {
            for (size_t v = 0; v < 13380; ++v) {
                const glm::vec3 q = plain_.base[v]; const float x = std::abs(q.x), s = q.x < 0 ? -1.0F : 1.0F;
                if (q.y < 1.50F || q.y > 1.68F || x < 0.008F) { continue; }
                const float jaw = rise(1.662F, 1.592F, q.y) * rise(1.512F, 1.548F, q.y) * rise(0.012F, 0.046F, q.z) * rise(0.012F, 0.046F, x), cheek = rise(1.660F, 1.632F, q.y) * rise(1.578F, 1.606F, q.y) * rise(0.050F, 0.080F, q.z) * rise(0.026F, 0.044F, x);
                body.base[v].x += s * body.scale / plain_.scale * (cheek * fall * 0.0055F - jaw * taper * 0.0105F);
                body.base[v].y += body.scale / plain_.scale * jaw * taper * 0.0035F;
            }
        }
        if (apple != 0 || middle != 0 || root != 0 || round2 != 0) {
            const auto bell = [](float x, float y) { return std::exp(-(x * x + y * y)); };
            const float size = body.scale / plain_.scale;
            size_t tip = 0;
            for (size_t v = 0; v < 13380; ++v) { const auto& q = plain_.base[v]; if (q.y > 1.60F && q.y < 1.66F && std::abs(q.x) < 0.01F && q.z > plain_.base[tip].z) { tip = v; } }
            const glm::vec3 nose = plain_.base[tip], ball = body.base[tip] - glm::vec3(0, 0, 0.0125F * size);
            for (size_t v = 0; v < 13380; ++v) {
                const glm::vec3 q = plain_.base[v];
                if (q.y < 1.48F || q.y > 1.72F || q.z < -0.03F) { continue; }
                const float x = std::abs(q.x), s = q.x < 0 ? -1.0F : 1.0F;
                auto& p = body.base[v];
                if (round2 != 0) { const float w = bell(x / 0.013F, (q.y - nose.y) / 0.012F) * rise(nose.z - 0.024F, nose.z - 0.008F, q.z); const glm::vec3 to = ball + glm::normalize(p - ball + glm::vec3(0, 0, 1e-5F)) * (0.0128F * size); p += (to - p) * (w * round2 * (round2 > 0 ? 0.75F : 0.45F)); }
                const float cheek = bell((x - 0.038F) / 0.017F, (q.y - 1.641F) / 0.014F) * rise(0.050F, 0.075F, q.z), bridge = bell(x / 0.0095F, (q.y - 1.664F) / 0.013F) * rise(0.080F, 0.095F, q.z);
                p.z += size * (cheek * apple * 0.0062F + bridge * root * 0.0058F);
                p.x += size * s * cheek * apple * 0.0016F;
                p.y -= size * middle * 0.0085F * rise(1.660F, 1.612F, q.y) * rise(1.490F, 1.555F, q.y) * rise(-0.020F, 0.035F, q.z);
            }
        }
    }

    body.joint.resize(joints_.size());
    for (size_t j = 0; j < joints_.size(); ++j) {
        glm::vec3 sum(0.0F);
        for (size_t k = 0; k < 8; ++k) { sum += body.base[d.jointCube[8 * j + k]]; }
        body.joint[j] = sum / 8.0F;
    }
    body.joint[0] = glm::vec3(0.0F);

    std::vector<glm::vec3> patches(d.patch.size() / 8), centres(d.meshVertices);
    for (size_t p = 0; p < patches.size(); ++p) {
        glm::vec3 sum(0.0F);
        for (size_t k = 0; k < 8; ++k) { sum += body.base[d.patch[8 * p + k]]; }
        patches[p] = sum / 8.0F;
    }
    for (size_t v = 0; v < centres.size(); ++v) {
        glm::vec3 sum(0.0F);
        float total = 0;
        for (size_t k = 0; k < 12; ++k) { const float w = d.corW[12 * v + k]; sum += patches[d.corId[12 * v + k]] * w; total += w; }
        centres[v] = total > 0.5F ? sum / total : body.base[v];
    }
    body.fine.resize(d.fineVertices);
    body.centre.resize(d.fineVertices);
    body.normal.resize(d.fineVertices);
    constexpr size_t grain = 4096;
    const size_t runs = (d.fineVertices + grain - 1) / grain;
    auto& jobs = core::JobSystem::shared();
    jobs.parallelFor(runs, [&](size_t run) {
        for (size_t v = run * grain; v < std::min((run + 1) * grain, d.fineVertices); ++v) {
            glm::vec3 p(0.0F), c(0.0F);
            for (uint32_t k = d.stencilStart[v]; k < d.stencilStart[v + 1]; ++k) { p += body.base[d.stencilId[k]] * d.stencilW[k]; c += centres[d.stencilId[k]] * d.stencilW[k]; }
            body.fine[v] = p;
            body.centre[v] = c;
        }
    });
    const auto face = [&] { jobs.parallelFor(runs, [&](size_t run) {
        for (size_t v = run * grain; v < std::min((run + 1) * grain, d.fineVertices); ++v) {
            glm::vec3 n(0.0F);
            for (uint32_t k = d.aroundStart[v]; k < d.aroundStart[v + 1]; ++k) {
                const uint32_t* q = &fineQuads[size_t(4) * d.around[k]];
                n += glm::cross(body.fine[q[2]] - body.fine[q[0]], body.fine[q[3]] - body.fine[q[1]]);
            }
            const float length = glm::length(n);
            body.normal[v] = length > 1e-12F ? n / length : glm::vec3(0, 1, 0);
        }
    }); };
    face();
    if (!reliefs_.empty()) { swell(shape, body); face(); }
    return body;
}

// Muscles, the furrows between them, bones under the skin and pads of fat, each along the skin's normal.
void Atlas::swell(const Shape& s, Body& body) const {
    const auto& d = *data_;
    const float mass = std::clamp(s.muscle, 0.0F, 1.0F), old = std::clamp((s.years - 40.0F) / 45.0F, 0.0F, 1.0F), male = std::clamp(s.male, 0.0F, 1.0F);
    const float fat = std::clamp(0.30F + 1.1F * (s.weight - 0.5F) - 0.35F * (mass - 0.5F) + 0.10F * (1 - male), 0.0F, 1.0F);
    const float size = (0.2F + 2.1F * mass) * (1 - 0.45F * fat) * (1 - 0.45F * old), shown = std::clamp(s.definition, 0.0F, 1.0F) * (1 - 0.9F * fat) * (1 - 0.5F * old);
    const float amount = std::pow(shown, 0.7F) * (0.3F + 0.7F * mass) * 2.1F, t = std::clamp((shown - 0.25F) / 0.60F, 0.0F, 1.0F), sharp = t * t * (3 - 2 * t);
    const auto g = [&](Shape::Group k) { return 2.0F * std::clamp(s.group[k], 0.0F, 1.0F); };
    const std::unordered_map<std::string_view, float> volume{{"pecs", g(Shape::chest)}, {"rectus", g(Shape::abs)}, {"obliques", 1.5F * (g(Shape::abs) * 0.8F + 0.2F)}, {"serratus", 1.3F * (g(Shape::chest) + g(Shape::back))},
        {"traps", (g(Shape::back) + g(Shape::neck) + g(Shape::shoulders)) / 3}, {"scm", g(Shape::neck)}, {"lats", g(Shape::back)}, {"upperback", g(Shape::back)}, {"erectors", g(Shape::back)}, {"delts", g(Shape::shoulders)},
        {"biceps", g(Shape::arms)}, {"triceps", g(Shape::arms)}, {"forearms", g(Shape::forearms)}, {"quads", g(Shape::legs)}, {"hamstrings", g(Shape::legs)}, {"adductors", g(Shape::legs)}, {"calves", g(Shape::calves)}, {"tibialis", g(Shape::calves)}};
    const std::unordered_map<std::string_view, float> furrow{{"g_chest", g(Shape::chest) * (0.3F + 0.7F * male)}, {"g_ablines", 0.8F * (1 + g(Shape::abs))}, {"g_vline", (g(Shape::abs) + 1) / 2}, {"g_abrows6", 0.65F * (1 + g(Shape::abs))},
        {"g_back", 1.35F * g(Shape::back)}, {"g_glute", 0.4F + 0.6F * g(Shape::glutes)}, {"g_delts", g(Shape::shoulders)}, {"g_arms", 1.35F * g(Shape::arms)}, {"g_legs", 1.3F * g(Shape::legs)}};
    std::vector<float> out(body.fine.size(), 0.0F);
    for (size_t k = 0; k < reliefs_.size(); ++k) {
        std::string_view name = reliefs_[k];
        float w = 0;
        if (const auto v = volume.find(name); v != volume.end()) { const bool above = name == "traps" || name == "delts" || name == "biceps" || name == "triceps" || name == "forearms" || name == "upperback" || name == "scm"; w = size * v->second * (1 - (above ? 0.40F : 0.38F) * (1 - male)); }     // Women carry less of it above the waist.
        else if (name == "glutes") { w = g(Shape::glutes) * (0.55F + 0.45F * (0.2F + 1.6F * mass)); }
        else if (name == "glute_lift") { w = 0.5F * g(Shape::glutes) * (0.6F + 0.4F * mass) * (1 - 0.6F * old); }
        else if (name == "belly_fat") { w = 1.7F * std::pow(fat, 1.6F); }
        else if (name == "hip_fat") { w = 1.5F * std::pow(fat, 1.4F); }
        else if (name == "thigh_fat") { w = 1.3F * std::pow(fat, 1.3F) * (1.35F - 0.7F * male); }
        else if (name == "bony") { w = 1.2F * std::pow(1 - fat, 1.5F); }
        else if (name == "glute_shape") { w = 1; }
        else {
            const bool soft = name.ends_with("_soft");
            if (soft) { name.remove_suffix(5); }
            if (const auto f = furrow.find(name); f != furrow.end()) { w = amount * f->second * (soft ? (1 - sharp) * 1.4F : sharp); }
        }
        if (w == 0) { continue; }
        const float unit = d.reliefScale[k] * w * body.scale * 1.05F;
        for (uint32_t i = d.reliefFirst[k]; i < d.reliefFirst[k + 1]; ++i) { out[d.reliefId[i]] += float(d.reliefValue[i]) * unit; }
    }
    if (!formed_[0].empty()) {
        const float cut = 0.95F * std::min(1.0F, 1.25F * shown * (0.35F + 0.75F * mass)), lean = 0.85F * std::pow(1 - fat, 1.4F) * (0.55F + 0.45F * s.definition);
        for (size_t v = 0; v < out.size(); ++v) { out[v] += (formed_[0][v] * cut + formed_[1][v] * lean) * body.scale; }
    }
    for (size_t v = 0; v < out.size(); ++v) { body.fine[v] += body.normal[v] * out[v]; }
}

void Atlas::normals(std::span<const glm::vec3> fine, std::vector<glm::vec3>& out) const {
    const auto& d = *data_;
    out.resize(fine.size());
    for (size_t v = 0; v < fine.size(); ++v) {
        glm::vec3 n(0.0F);
        for (uint32_t k = d.aroundStart[v]; k < d.aroundStart[v + 1]; ++k) {
            const uint32_t* q = &fineQuads[size_t(4) * d.around[k]];
            n += glm::cross(fine[q[2]] - fine[q[0]], fine[q[3]] - fine[q[1]]);
        }
        const float length = glm::length(n);
        out[v] = length > 1e-12F ? n / length : glm::vec3(0, 1, 0);
    }
}

std::vector<std::pair<uint32_t, glm::vec3>> Atlas::offsets(std::string_view shape, float scale) const {
    const auto& d = *data_;
    const auto found = shapeIndex_.find(std::string(shape));
    if (found == shapeIndex_.end()) { return {}; }
    std::vector<glm::vec3> moved(d.base.size(), glm::vec3(0.0F));
    const float unit = d.shapeScale[found->second] * scale;
    for (uint32_t k = d.shapeFirst[found->second]; k < d.shapeFirst[found->second + 1]; ++k) { moved[d.shapeId[k]] = glm::vec3(d.shapeDelta[k]) * unit; }
    std::vector<std::pair<uint32_t, glm::vec3>> out;
    for (uint32_t v = 0; v < d.fineVertices; ++v) {
        glm::vec3 p(0.0F);
        for (uint32_t k = d.stencilStart[v]; k < d.stencilStart[v + 1]; ++k) { p += moved[d.stencilId[k]] * d.stencilW[k]; }
        if (glm::dot(p, p) > 1e-10F) { out.emplace_back(v, p); }
    }
    return out;
}

} // namespace engine::human

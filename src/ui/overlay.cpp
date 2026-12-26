#include "ui/overlay.hpp"

#include "script/script.hpp"

#include <RmlUi/Core.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace engine::ui {
namespace {

using Json = nlohmann::json;

std::string fileText(const std::filesystem::path& path) {
    const auto bytes = assets::readFile(path, 512 * 1024);
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

std::filesystem::path local(const assets::Path& page, std::string_view uri) {
    if (uri.empty() || uri.find(':') != uri.npos || uri.find('\0') != uri.npos) {
        throw std::runtime_error("UI resources must use a local relative path");
    }
    const auto relative = assets::fromUtf8(uri);
    if (relative.has_root_path()) {
        throw std::runtime_error("UI resource must be relative to its document");
    }
    return assets::contained(page.root, page.file.parent_path() / relative);
}

std::string attribute(std::string_view tag, std::string_view name) {
    const auto query = std::string(name) + '=';
    const auto start = tag.find(query);
    if (start == tag.npos || start + query.size() >= tag.size()) {
        throw std::runtime_error("UI resource tag is missing attribute " + std::string(name));
    }
    const auto quote = start + query.size();
    const char marker = tag[quote];
    const auto stop = tag.find(marker, quote + 1);
    if ((marker != '"' && marker != '\'') || stop == tag.npos) {
        throw std::runtime_error("UI resource attributes must be quoted");
    }
    return std::string(tag.substr(quote + 1, stop - quote - 1));
}

struct Document {
    std::string rml;
    std::vector<script::Source> scripts;
    std::vector<std::filesystem::path> fonts;
    std::vector<std::filesystem::path> pictures;  // Worth having ready before they are first shown.
};

Document readDocument(const assets::Path& page) {
    Document document{fileText(page.file), {}, {}, {}};
    auto& text = document.rml;
    if (const auto parent = text.find("<html"); parent != text.npos) {
        const auto end = text.find('>', parent);
        const auto close = text.rfind("</html>");
        if (end == text.npos || close == text.npos || close <= end) {
            throw std::runtime_error("Malformed HTML document root");
        }
        text.replace(close, 7, "</rml>");
        text.replace(parent, end - parent + 1, "<rml>");
    }
    if (const auto declaration = text.find("<!DOCTYPE"); declaration != text.npos) {
        const auto end = text.find('>', declaration);
        if (end == text.npos) { throw std::runtime_error("Malformed HTML doctype"); }
        text.erase(declaration, end - declaration + 1);
    }
    for (auto link = text.find("<link"); link != text.npos; link = text.find("<link")) {
        const auto end = text.find('>', link);
        if (end == text.npos) { throw std::runtime_error("Malformed stylesheet link"); }
        const auto tag = std::string_view(text).substr(link, end - link);
        const auto path = local(page, attribute(tag, "href"));
        if (tag.find("rel=") != tag.npos && attribute(tag, "rel") == "font") {
            document.fonts.push_back(path);
            text.erase(link, end - link + 1);
            continue;
        }
        const auto css = fileText(path);
        if (css.find("@import") != css.npos || css.find("</style") != css.npos) {
            throw std::runtime_error("Stylesheet imports must be linked explicitly");
        }
        text.replace(link, end - link + 1, "<style>" + css + "</style>");
    }
    if (const auto body = text.find("<body"); body != text.npos) {  // Pictures to have ready: <body pictures="a.png b.png">
        const auto tag = std::string_view(text).substr(body, text.find('>', body) - body);
        if (tag.find("pictures=") != tag.npos) {
            std::istringstream names(attribute(tag, "pictures"));
            for (std::string name; names >> name;) { document.pictures.push_back(local(page, name)); }
        }
    }
    for (auto start = text.find("<script"); start != text.npos; start = text.find("<script", start)) {
        const auto end = text.find('>', start);
        const auto close = text.find("</script>", start);
        if (end == text.npos || close == text.npos || close < end) {
            throw std::runtime_error("Malformed JavaScript tag");
        }
        const auto tag = std::string_view(text).substr(start, end - start);
        if (document.scripts.size() >= 32) { throw std::runtime_error("Too many UI scripts"); }
        if (tag.find("src=") != tag.npos) {
            const auto path = local(page, attribute(tag, "src"));
            document.scripts.push_back({fileText(path), assets::utf8(path)});
        } else {
            document.scripts.push_back({text.substr(end + 1, close - end - 1), assets::utf8(page.file)});
        }
        text.erase(start, close + 9 - start);
    }
    return document;
}

class Clock final : public Rml::SystemInterface {
public:
    double GetElapsedTime() override {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }
    bool LogMessage(Rml::Log::Type type, const Rml::String& message) override {
        if (type == Rml::Log::LT_ASSERT || type == Rml::Log::LT_ERROR || type == Rml::Log::LT_WARNING) {
            std::fprintf(stderr, "[ui] %s\n", message.c_str());
        }
        return true;
    }

private:
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

struct Geometry {
    Rml::Span<const Rml::Vertex> vertices;
    Rml::Span<const int> indices;
};

using Polygon = std::vector<glm::vec2>;

float cross(glm::vec2 origin, glm::vec2 a, glm::vec2 b) {
    return (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);
}

// The convex outline of a clip shape. RmlUi clips to boxes with rounded corners, which are convex.
Polygon outline(Polygon points) {
    std::ranges::sort(points, [](auto a, auto b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
    Polygon hull;
    for (int side = 0; side < 2; ++side) {
        const size_t base = hull.size();
        for (const auto& point : points) {
            while (hull.size() >= base + 2 && cross(hull[hull.size() - 2], hull.back(), point) <= 1e-4F) { hull.pop_back(); }
            hull.push_back(point);
        }
        if (!hull.empty()) { hull.pop_back(); }
        std::ranges::reverse(points);
    }
    return hull;
}

Vertex between(const Vertex& a, const Vertex& b, float t) {
    Vertex result{a.position + (b.position - a.position) * t, a.uv + (b.uv - a.uv) * t, {}};
    for (size_t i = 0; i < 4; ++i) {
        result.color[i] = static_cast<uint8_t>(std::lround(std::lerp(static_cast<float>(a.color[i]),
            static_cast<float>(b.color[i]), t)));
    }
    return result;
}

// Cuts a convex shape down to the part inside a convex outline.
void clip(std::vector<Vertex>& shape, const Polygon& bounds) {
    std::vector<Vertex> kept;
    for (size_t edge = 0; edge < bounds.size() && !shape.empty(); ++edge) {
        const auto from = bounds[edge];
        const auto to = bounds[(edge + 1) % bounds.size()];
        // Most edges of a rounded clip are far from this triangle. An
        // all-inside step would copy every vertex without changing it.
        if (std::ranges::all_of(shape, [&](const Vertex& v) {
                return cross(from, to, v.position) >= 0.0F;
            })) { continue; }
        kept.clear();
        for (size_t i = 0; i < shape.size(); ++i) {
            const auto& a = shape[i];
            const auto& b = shape[(i + 1) % shape.size()];
            const float insideA = cross(from, to, a.position);
            const float insideB = cross(from, to, b.position);
            if (insideA >= 0.0F) { kept.push_back(a); }
            if ((insideA >= 0.0F) != (insideB >= 0.0F)) { kept.push_back(between(a, b, insideA / (insideA - insideB))); }
        }
        shape.swap(kept);
    }
}

// A picture on its way from its file. Its size is known at once, its pixels when 'ready' is set.
struct Picture {
    std::shared_ptr<assets::Image> image;
    std::atomic<bool> ready = false;
    bool broken = false;
};

// Unpacks pictures beside the frames. A page that shows twenty new ones would otherwise stand still for a third of a second.
class Unpacker {
public:
    ~Unpacker() {
        {
            const std::lock_guard lock(mutex_);
            waiting_.clear();
            stopping_ = true;
        }
        wake_.notify_all();
    }

    // Null when the file is not a PNG, whose size stands at its start.
    std::shared_ptr<Picture> request(const std::filesystem::path& file) {
        std::array<unsigned char, 24> head{};
        std::ifstream stream(file, std::ios::binary);
        if (!stream.read(reinterpret_cast<char*>(head.data()), head.size()) || head[0] != 0x89 || head[1] != 'P') { return nullptr; }
        const auto number = [&](size_t at) {
            return uint32_t(head[at]) << 24U | uint32_t(head[at + 1]) << 16U | uint32_t(head[at + 2]) << 8U | uint32_t(head[at + 3]);
        };
        auto picture = std::make_shared<Picture>();
        picture->image = std::make_shared<assets::Image>(assets::Image{number(16), number(20), {}});
        picture->image->shrinks = std::min(picture->image->width, picture->image->height) >= 64;
        {
            const std::lock_guard lock(mutex_);
            waiting_.push_back({file, picture});
            if (threads_.empty()) {
                const auto count = std::clamp(std::thread::hardware_concurrency() / 4U, 1U, 3U);
                for (unsigned i = 0; i < count; ++i) { threads_.emplace_back([this] { work(); }); }
            }
        }
        wake_.notify_one();
        return picture;
    }

    static void unpack(const std::filesystem::path& file, assets::Image& image) {
        auto decoded = assets::decodeImage(assets::readFile(file, 16 * 1024 * 1024));
        for (size_t index = 0; index < decoded->rgba.size(); index += 4) {
            const auto alpha = std::to_integer<unsigned>(decoded->rgba[index + 3]);
            if (alpha == 255U) { continue; }
            for (size_t channel = 0; channel < 3; ++channel) {
                decoded->rgba[index + channel] = static_cast<std::byte>(
                    std::to_integer<unsigned>(decoded->rgba[index + channel]) * alpha / 255U);
            }
        }
        if (image.width != 0 && (decoded->width != image.width || decoded->height != image.height)) {
            throw std::runtime_error("Picture has another size than it says");
        }
        image.width = decoded->width;
        image.height = decoded->height;
        image.shrinks = std::min(image.width, image.height) >= 64;
        image.rgba = std::move(decoded->rgba);
    }

private:
    struct Task {
        std::filesystem::path file;
        std::shared_ptr<Picture> picture;
    };

    void work() {
        while (true) {
            Task task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stopping_ || !waiting_.empty(); });
                if (stopping_) { return; }
                task = std::move(waiting_.front());
                waiting_.pop_front();
            }
            try {
                unpack(task.file, *task.picture->image);
            } catch (const std::exception& problem) {
                std::fprintf(stderr, "[ui] %s: %s\n", assets::utf8(task.file.filename()).c_str(), problem.what());
                task.picture->broken = true;
            }
            task.picture->ready = true;
            task.picture->ready.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Task> waiting_;
    bool stopping_ = false;
    std::vector<std::jthread> threads_;  // Last, so that they end before what they use.
};

struct Gradient {
    Fill fill;
    glm::vec4 shape;
    std::shared_ptr<assets::Image> ramp;
};

// The gradient's colors along its length. Mixes them premultiplied, as CSS does, and stores them straight, which
// keeps the hue of faint glows. A second row holds the opacity's next eight bits, without which long faint gradients
// show steps.
std::shared_ptr<assets::Image> makeRamp(const Rml::ColorStopList& stops) {
    constexpr uint32_t width = 512;
    auto image = std::make_shared<assets::Image>(assets::Image{width, 2, {}});
    image->rgba.resize(width * 2 * 4);
    size_t next = 0;
    for (uint32_t x = 0; x < width; ++x) {
        const float t = static_cast<float>(x) / (width - 1);
        while (next < stops.size() && stops[next].position.number <= t) { ++next; }
        const auto& from = stops[next == 0 ? 0 : next - 1];
        const auto& to = stops[std::min(next, stops.size() - 1)];
        const float span = to.position.number - from.position.number;
        const float share = span > 0.0F ? std::clamp((t - from.position.number) / span, 0.0F, 1.0F) : 0.0F;
        std::array<float, 4> color{};
        for (int i = 0; i < 4; ++i) {
            color[i] = std::lerp(static_cast<float>(from.color[i]), static_cast<float>(to.color[i]), share);
        }
        for (int i = 0; i < 3; ++i) {
            const float straight = color[3] > 0.0F ? color[i] * 255.0F / color[3] : 0.0F;
            image->rgba[4 * x + i] = static_cast<std::byte>(std::lround(std::min(straight, 255.0F)));
        }
        const auto opacity = static_cast<uint32_t>(std::lround(color[3] * 257.0F));
        image->rgba[4 * x + 3] = static_cast<std::byte>(opacity >> 8U);
        image->rgba[4 * (width + x) + 3] = static_cast<std::byte>(opacity & 255U);
    }
    return image;
}

class Backend final : public Rml::RenderInterface {
public:
    void setPage(const assets::Path& page) { page_ = page; }
    void prepare(const std::filesystem::path& file) {
        if (auto picture = unpacker_.request(file)) { early_.insert_or_assign(file, std::move(picture)); }
    }
    void begin(int width, int height, float density, bool wait) {
        density_ = density;
        wait_ = wait;
        ++generation;
        pending = false;
        seen_ = pictured_ = 0;
        looks_ = 0;
        list.vertices.clear();
        list.indices.clear();
        list.draws.clear();
        list.glass = list.smooth = false;
        masked_ = masking_ = false;
        blur_ = 0.0F;
        dimensions_ = {0, 0, width, height};
        clipping_ = false;
        transform_.reset();
    }

    Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices,
        Rml::Span<const int> indices) override {
        const auto id = ++next_;
        geometry_.emplace(id, Geometry{vertices, indices});
        return id;
    }

    void RenderGeometry(Rml::CompiledGeometryHandle handle, Rml::Vector2f translation,
        Rml::TextureHandle texture) override {
        Draw fill;
        if (texture != 0) {
            const auto& picture = *textures_.at(texture);
            if (wait_) { picture.ready.wait(false); }
            if (!picture.ready) { pending = true; return; }
            if (picture.broken) { return; }
            fill.texture = picture.image;
        }
        draw(handle, translation, std::move(fill));
    }

    void ReleaseGeometry(Rml::CompiledGeometryHandle handle) override { geometry_.erase(handle); }

    void EnableClipMask(bool enable) override { masking_ = enable; }
    void RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle handle,
        Rml::Vector2f translation) override {
        if (operation == Rml::ClipMaskOperation::SetInverse) {  // Only box shadows ask for it, and they are not drawn.
            masked_ = false;
            return;
        }
        Polygon points;
        for (const auto& vertex : geometry_.at(handle).vertices) { points.push_back(place(vertex.position + translation)); }
        auto shape = outline(std::move(points));
        if (operation == Rml::ClipMaskOperation::Intersect && masked_) {
            std::vector<Vertex> common;
            for (const auto point : shape) { common.push_back({point, {}, {}}); }
            clip(common, mask_);
            shape.clear();
            for (const auto& vertex : common) { shape.push_back(vertex.position); }
        }
        mask_ = std::move(shape);
        masked_ = true;
    }

    // The only filter is the blur of a backdrop. RmlUi first blurs what is behind the element into a layer of its
    // own, then puts that layer back clipped to the element. The second step asks the renderer for glass.
    Rml::CompiledFilterHandle CompileFilter(const Rml::String& name, const Rml::Dictionary& parameters) override {
        if (name != "blur") { return {}; }
        const auto id = ++next_;
        blurs_.emplace(id, Rml::Get(parameters, "sigma", 1.0F));
        return id;
    }
    void ReleaseFilter(Rml::CompiledFilterHandle filter) override { blurs_.erase(filter); }
    Rml::LayerHandle PushLayer() override { return ++layers_; }
    void PopLayer() override { --layers_; }
    void CompositeLayers(Rml::LayerHandle, Rml::LayerHandle, Rml::BlendMode,
        Rml::Span<const Rml::CompiledFilterHandle> filters) override {
        if (!filters.empty()) {
            for (const auto filter : filters) { blur_ = std::max(blur_, blurs_.at(filter)); }
            return;
        }
        const float sigma = std::exchange(blur_, 0.0F);
        if (sigma <= 0.0F) { return; }
        const auto& area = clipping_ ? region_ : dimensions_;
        const glm::vec2 low{static_cast<float>(area[0]), static_cast<float>(area[1])};
        const glm::vec2 high{static_cast<float>(area[2]), static_cast<float>(area[3])};
        const Polygon shape = masking_ && masked_ ? mask_ : Polygon{low, {high.x, low.y}, high, {low.x, high.y}};
        if (shape.size() < 3) { return; }
        const auto base = static_cast<uint32_t>(list.vertices.size());
        Draw glass;
        glass.start = static_cast<uint32_t>(list.indices.size());
        glass.bounds = area;
        glass.fill = Fill::glass;
        glass.shape.x = sigma;
        for (const auto point : shape) { list.vertices.push_back({point, {}, {255, 255, 255, 255}}); }
        fan(base);
        glass.count = static_cast<uint32_t>(list.indices.size()) - glass.start;
        glass.box = boxOf(base, glass.bounds);
        list.draws.push_back(std::move(glass));
        list.glass = list.smooth = true;
    }

    // Liquid glass is written in a style sheet as a decorator, with its lengths in dp:
    //     decorator: shader("liquid radius 24 blur 6 bend 14 rim 0.8 shadow 0.3 spread 18 tint #ffffff22");
    static std::optional<Liquid> liquidOf(const std::string& text) {
        std::istringstream words(text);
        std::string word;
        if (!(words >> word) || word != "liquid") { return std::nullopt; }
        Liquid glass{{0, 0, -1, 6}, {12, 0.8F, 0.25F, 16}, {1, 1, 1, 0.12F}};
        while (words >> word) {
            std::string value;
            if (!(words >> value)) { break; }
            if (word == "tint") {
                if (value.size() != 9 || value[0] != '#') { continue; }
                const auto bits = std::strtoul(value.c_str() + 1, nullptr, 16);
                for (int i = 0; i < 4; ++i) { glass.tint[i] = static_cast<float>((bits >> (24 - 8 * i)) & 255U) / 255.0F; }
                continue;
            }
            const float number = std::strtof(value.c_str(), nullptr);
            if (word == "radius") { glass.body.z = number; }
            else if (word == "blur") { glass.body.w = number; }
            else if (word == "bend") { glass.light.x = number; }
            else if (word == "rim") { glass.light.y = number; }
            else if (word == "shadow") { glass.light.z = number; }
            else if (word == "spread") { glass.light.w = number; }
        }
        return glass;
    }

    Rml::CompiledShaderHandle CompileShader(const Rml::String& name, const Rml::Dictionary& parameters) override {
        if (name == "shader") {
            const auto glass = liquidOf(Rml::Get(parameters, "value", Rml::String()));
            if (!glass) { return {}; }
            const auto id = ++next_;
            liquids_.emplace(id, *glass);
            return id;
        }
        const auto stops = parameters.find("color_stop_list");
        const bool linear = name == "linear-gradient";
        if ((!linear && name != "radial-gradient") || stops == parameters.end() || Rml::Get(parameters, "repeating", false)) {
            return {};
        }
        Gradient gradient{linear ? Fill::linear : Fill::radial, glm::vec4(0.0F),
            ramp(stops->second.GetReference<Rml::ColorStopList>())};
        if (linear) {
            const auto from = Rml::Get(parameters, "p0", Rml::Vector2f(0.0F));
            const auto way = Rml::Get(parameters, "p1", Rml::Vector2f(0.0F)) - from;
            const float squared = std::max(way.x * way.x + way.y * way.y, 1e-6F);
            gradient.shape = {from.x, from.y, way.x / squared, way.y / squared};
        } else {
            const auto center = Rml::Get(parameters, "center", Rml::Vector2f(0.0F));
            const auto radius = Rml::Get(parameters, "radius", Rml::Vector2f(1.0F));
            gradient.shape = {center.x, center.y, 1.0F / std::max(radius.x, 1e-3F), 1.0F / std::max(radius.y, 1e-3F)};
        }
        const auto id = ++next_;
        gradients_.emplace(id, std::move(gradient));
        return id;
    }
    void RenderShader(Rml::CompiledShaderHandle shader, Rml::CompiledGeometryHandle handle, Rml::Vector2f translation,
        Rml::TextureHandle) override {
        if (const auto glass = liquids_.find(shader); glass != liquids_.end()) {
            pour(glass->second, handle, translation);
            return;
        }
        const auto& gradient = gradients_.at(shader);
        Draw fill;
        fill.texture = gradient.ramp;
        fill.fill = gradient.fill;
        fill.shape = gradient.shape;
        draw(handle, translation, std::move(fill));
    }
    void ReleaseShader(Rml::CompiledShaderHandle shader) override { gradients_.erase(shader); liquids_.erase(shader); }

    // One sheet of liquid glass: a rectangle big enough for its shadow, whose shader finds the rounded shape in it.
    void pour(Liquid glass, Rml::CompiledGeometryHandle handle, Rml::Vector2f translation) {
        const auto& geometry = geometry_.at(handle);
        if (geometry.vertices.empty() || geometry.vertices[0].colour.alpha == 0) { return; }
        glm::vec2 low(1e9F), high(-1e9F);
        for (const auto& vertex : geometry.vertices) {
            const auto at = place(vertex.position + translation);
            low = glm::min(low, at);
            high = glm::max(high, at);
        }
        const glm::vec2 half = (high - low) * 0.5F, middle = (low + high) * 0.5F;
        if (half.x < 1.0F || half.y < 1.0F) { return; }
        for (const int i : {2, 3}) { glass.body[i] *= density_; }
        glass.light.x *= density_;
        glass.light.w *= density_;
        const float most = std::min(half.x, half.y);
        glass.body = {half.x, half.y, glass.body.z < 0.0F ? most : std::min(glass.body.z, most), glass.body.w};
        const float reach = glass.light.z > 0.0F ? glass.light.w * 1.9F + 2.0F : 2.0F;
        const auto alpha = geometry.vertices[0].colour.alpha;
        const auto base = static_cast<uint32_t>(list.vertices.size());
        Draw draw;
        draw.start = static_cast<uint32_t>(list.indices.size());
        const glm::vec2 out = half + reach;
        std::vector<Vertex> sheet;
        for (const auto corner : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
            sheet.push_back({middle + corner * out, corner * out, {255, 255, 255, alpha}});
        }
        if (masking_ && masked_) { clip(sheet, mask_); }
        list.vertices.insert(list.vertices.end(), sheet.begin(), sheet.end());
        fan(base);
        draw.count = static_cast<uint32_t>(list.indices.size()) - draw.start;
        draw.fill = Fill::liquid;
        draw.liquid = glass;
        draw.bounds = clipping_ ? region_ : dimensions_;
        draw.box = boxOf(base, draw.bounds);
        if (draw.box[0] >= draw.box[2] || draw.box[1] >= draw.box[3]) {  // Off the screen, or not in the mask.
            list.vertices.resize(base);
            list.indices.resize(draw.start);
            return;
        }
        // Anything drawn under it since the last picture was taken calls for another one. A few are plenty.
        const float near = glass.body.w * 2.0F + glass.light.x;
        const glm::vec4 around(low - near, high + near);
        for (; !draw.look && looks_ < 6 && seen_ < list.draws.size(); ++seen_) {
            const auto& before = list.draws[seen_];
            if (before.fill == Fill::glass) { continue; }
            const glm::vec4 box(before.box[0], before.box[1], before.box[2], before.box[3]);
            draw.look = box.x < around.z && box.z > around.x && box.y < around.w && box.w > around.y;
        }
        if (draw.look) {
            pictured_ = list.draws.size();
            ++looks_;
        }
        seen_ = pictured_;
        list.draws.push_back(std::move(draw));
        list.glass = list.smooth = true;
    }

    glm::vec2 place(Rml::Vector2f position) const {
        if (transform_) {
            const auto value = *transform_ * Rml::Vector4f(position.x, position.y, 0.0F, 1.0F);
            return {value.x / value.w, value.y / value.w};
        }
        return {position.x, position.y};
    }

    // The whole pixels that the vertices from 'first' on reach within some bounds.
    std::array<int, 4> boxOf(uint32_t first, const std::array<int, 4>& bounds) const {
        glm::vec2 low(1e6F), high(-1e6F);
        for (size_t i = first; i < list.vertices.size(); ++i) {
            low = glm::min(low, list.vertices[i].position);
            high = glm::max(high, list.vertices[i].position);
        }
        return {std::max(bounds[0], static_cast<int>(std::floor(low.x)) - 1), std::max(bounds[1], static_cast<int>(std::floor(low.y)) - 1),
            std::min(bounds[2], static_cast<int>(std::ceil(high.x)) + 1), std::min(bounds[3], static_cast<int>(std::ceil(high.y)) + 1)};
    }

    bool inMask(glm::vec2 point) const {
        for (size_t edge = 0; edge < mask_.size(); ++edge) {
            if (cross(mask_[edge], mask_[(edge + 1) % mask_.size()], point) < 0.0F) { return false; }
        }
        return true;
    }

    // The same colors give the same ramp again and again while things move, and each new one has to go to the graphics card.
    std::shared_ptr<assets::Image> ramp(const Rml::ColorStopList& stops) {
        std::string key;
        for (const auto& stop : stops) {
            key.append(reinterpret_cast<const char*>(&stop.color[0]), 4);
            key.append(reinterpret_cast<const char*>(&stop.position.number), sizeof(float));
        }
        auto& kept = ramps_[key];
        if (!kept.image) { kept.image = makeRamp(stops); }
        kept.used = ++rampUse_;
        auto result = kept.image;
        if (ramps_.size() > 128) {
            ramps_.erase(std::ranges::min_element(ramps_, {}, [](const auto& entry) { return entry.second.used; }));
        }
        return result;
    }

    // Triangles for a convex shape made of the vertices from 'first' on.
    void fan(uint32_t first) {
        for (auto k = first + 2; k < list.vertices.size(); ++k) {
            list.indices.insert(list.indices.end(), {first, k - 1, k});
        }
    }

    void draw(Rml::CompiledGeometryHandle handle, Rml::Vector2f translation, Draw fill) {
        const auto& geometry = geometry_.at(handle);
        if (list.vertices.size() + geometry.vertices.size() > 250000) {
            return;
        }
        if (std::ranges::all_of(geometry.vertices, [](const auto& vertex) { return vertex.colour.alpha == 0; })) {
            return;  // Such as the layers of a skin that is not worn.
        }
        const auto base = static_cast<uint32_t>(list.vertices.size());
        const auto start = static_cast<uint32_t>(list.indices.size());
        for (const auto& vertex : geometry.vertices) {
            list.vertices.push_back({place(vertex.position + translation), {vertex.tex_coord.x, vertex.tex_coord.y},
                {vertex.colour.red, vertex.colour.green, vertex.colour.blue, vertex.colour.alpha}});
        }
        const auto& bounds = clipping_ ? region_ : dimensions_;
        const auto box = boxOf(base, bounds);
        if (box[0] >= box[2] || box[1] >= box[3]) {  // Such as rows scrolled out of a list.
            list.vertices.resize(base);
            return;
        }
        // Most of what a rounded screen shows is nowhere near its corners.
        const bool cut = masking_ && masked_ && !(inMask({box[0], box[1]}) && inMask({box[2], box[1]})
            && inMask({box[2], box[3]}) && inMask({box[0], box[3]}));
        if (masking_ && masked_) { list.smooth = true; }
        if (cut) {
            const std::vector<Vertex> whole(list.vertices.begin() + base, list.vertices.end());
            list.vertices.resize(base);
            std::vector<Vertex> part;
            std::vector<uint8_t> inside(whole.size());
            for (size_t i = 0; i < whole.size(); ++i) { inside[i] = inMask(whole[i].position) ? 1 : 0; }
            for (size_t i = 0; i + 2 < geometry.indices.size(); i += 3) {
                part = {whole[geometry.indices[i]], whole[geometry.indices[i + 1]], whole[geometry.indices[i + 2]]};
                if (!inside[geometry.indices[i]] || !inside[geometry.indices[i + 1]] || !inside[geometry.indices[i + 2]]) { clip(part, mask_); }
                const auto first = static_cast<uint32_t>(list.vertices.size());
                list.vertices.insert(list.vertices.end(), part.begin(), part.end());
                fan(first);
            }
        } else {
            for (const int index : geometry.indices) {
                list.indices.push_back(base + static_cast<uint32_t>(index));
            }
        }
        fill.start = start;
        fill.count = static_cast<uint32_t>(list.indices.size()) - start;
        fill.bounds = bounds;
        fill.box = box;
        list.draws.push_back(std::move(fill));
    }

    Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions, const Rml::String& source) override {
        try {
            const auto path = local(page_, source);
            std::shared_ptr<Picture> picture;
            if (const auto found = early_.find(path); found != early_.end()) {
                picture = std::move(found->second);
                early_.erase(found);
            } else {
                picture = unpacker_.request(path);
            }
            if (!picture) {
                picture = std::make_shared<Picture>();
                picture->image = std::make_shared<assets::Image>();
                Unpacker::unpack(path, *picture->image);
                picture->ready = true;
            }
            dimensions = {static_cast<int>(picture->image->width), static_cast<int>(picture->image->height)};
            const auto id = ++next_;
            textures_.emplace(id, std::move(picture));
            return id;
        } catch (const std::exception&) {
            return 0;
        }
    }

    Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> source, Rml::Vector2i size) override {
        const auto* data = reinterpret_cast<const std::byte*>(source.data());
        const auto id = ++next_;
        auto picture = std::make_shared<Picture>();
        picture->image = std::make_shared<assets::Image>(assets::Image{
            static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), {data, data + source.size()}});
        picture->ready = true;
        textures_.emplace(id, std::move(picture));
        return id;
    }

    void ReleaseTexture(Rml::TextureHandle texture) override { textures_.erase(texture); }
    void EnableScissorRegion(bool enable) override { clipping_ = enable; }
    void SetScissorRegion(Rml::Rectanglei region) override {
        region_ = {region.Left(), region.Top(), region.Right(), region.Bottom()};
    }
    void SetTransform(const Rml::Matrix4f* transform) override {
        transform_ = transform ? std::optional(*transform) : std::nullopt;
    }

    DrawList list;
    uint64_t generation = 0;
    bool pending = false;

private:
    assets::Path page_;
    uintptr_t next_ = 0;
    std::unordered_map<Rml::CompiledGeometryHandle, Geometry> geometry_;
    std::unordered_map<Rml::TextureHandle, std::shared_ptr<Picture>> textures_;
    std::unordered_map<std::filesystem::path, std::shared_ptr<Picture>> early_;  // Asked for before they were needed.
    struct Ramp {
        std::shared_ptr<assets::Image> image;
        uint64_t used = 0;
    };
    std::unordered_map<std::string, Ramp> ramps_;
    uint64_t rampUse_ = 0;
    bool wait_ = false;  // For pictures that are not ready.
    std::array<int, 4> dimensions_{};
    std::array<int, 4> region_{};
    bool clipping_ = false;
    std::unordered_map<Rml::CompiledFilterHandle, float> blurs_;
    std::unordered_map<Rml::CompiledShaderHandle, Gradient> gradients_;
    std::unordered_map<Rml::CompiledShaderHandle, Liquid> liquids_;
    float density_ = 1.0F;   // Pixels to a dp.
    size_t seen_ = 0;        // Draws already looked through for the next sheet of liquid glass,
    size_t pictured_ = 0;    // those in the last picture taken of what lies beneath,
    uint32_t looks_ = 0;     // and how many pictures this frame takes.
    Polygon mask_;
    bool masking_ = false;  // Whether RmlUi wants clipping to the mask,
    bool masked_ = false;   // and whether there is one.
    uintptr_t layers_ = 0;
    float blur_ = 0.0F;     // Of the backdrop being put together.
    std::optional<Rml::Matrix4f> transform_;
    Unpacker unpacker_;
};

class Library {
public:
    explicit Library(const std::filesystem::path& fonts) {
        Rml::SetSystemInterface(&clock_);
        Rml::SetRenderInterface(&backend);
        if (!Rml::Initialise()) {
            throw std::runtime_error("Could not initialize the embedded HTML layout engine");
        }
        try {
            for (const auto* name : {"LatoLatin-Regular.ttf", "LatoLatin-Bold.ttf"}) {
                if (!Rml::LoadFontFace(assets::utf8(fonts / name))) {
                    throw std::runtime_error("Could not load the bundled Lato font");
                }
            }
        } catch (...) {
            Rml::Shutdown();
            throw;
        }
    }
    ~Library() { Rml::Shutdown(); }

    void loadFont(const std::filesystem::path& font) {
        if (fonts_.contains(font)) { return; }
        if (!Rml::LoadFontFace(assets::utf8(font))) {
            throw std::runtime_error("Could not load the UI font " + assets::utf8(font.filename()));
        }
        fonts_.insert(font);
    }

    Backend backend;

private:
    Clock clock_;
    std::unordered_set<std::filesystem::path> fonts_;
};

std::shared_ptr<Library> acquireLibrary(const std::filesystem::path& fontDirectory) {
    static std::weak_ptr<Library> active;
    if (auto existing = active.lock()) {
        return existing;
    }
    auto created = std::make_shared<Library>(fontDirectory);
    active = created;
    return created;
}

class Clicks final : public Rml::EventListener {
public:
    // For script-controlled pages with button-only :active styles. RmlUi
    // already focuses the target and tracks click/release. Its default
    // mousedown also activates every ancestor, invalidating the whole tree.
    bool buttonsOnly = false;
    void ProcessEvent(Rml::Event& event) override {
        const bool down = event == Rml::EventId::Mousedown;
        if (down) {
            if (!buttonsOnly || event.GetParameter("button", 0) != 0) { return; }
            event.StopPropagation();
        }
        for (auto* element = event.GetTargetElement(); element; element = element->GetParentNode()) {
            if (element->GetTagName() == "button") {
                if (down) { element->SetPseudoClass("active", true); }
                else { clicked = element->GetId(); }
                return;
            }
        }
    }
    std::string clicked;
};

std::string buttonOf(Rml::Element* element) {
    for (; element; element = element->GetParentNode()) {
        if (element->GetTagName() == "button") { return element->GetId(); }
    }
    return {};
}

std::string escape(std::string_view text) {
    std::string result;
    for (const char ch : text) {
        if (ch == '&') { result += "&amp;"; }
        else if (ch == '<') { result += "&lt;"; }
        else if (ch == '>') { result += "&gt;"; }
        else { result.push_back(ch); }
    }
    return result;
}

} // namespace

struct Overlay::State {
    State(assets::Path file, const std::filesystem::path& fontDirectory)
        : library(acquireLibrary(fontDirectory)), page(std::move(file)) {}
    ~State() {
        if (document) {
            document->RemoveEventListener("mousedown", &clicks);
            document->RemoveEventListener("click", &clicks);
        }
        if (context) { Rml::RemoveContext(name); }
    }

    std::shared_ptr<Library> library;
    assets::Path page;
    Clicks clicks;
    std::string name;
    Rml::Context* context = nullptr;
    Rml::ElementDocument* document = nullptr;
    std::unique_ptr<script::Script> script;
    Input previous;
    Json applied = Json::object();
    uint64_t painted = 0;
    bool changed = false;
    std::string hover;
    std::string focus;
    // Only for static layouts where hover changes paint alone. Cache the
    // actual native geometry, never a picture of the world behind glass.
    std::unordered_map<std::string, DrawList> hoverDraws;
    bool canCacheHover = false;
    // A script can retain read-only game fields across frames. Only omit
    // exact matches, and name each one so deletions need no sentinel.
    Json retained;
    bool retainGame = false;

    void addGame(Json& event, const Json& game) {
        auto& target = event["state"]["game"];
        if (!retainGame || !game.is_object()) {
            target = game;
            retained = nullptr;
            return;
        }
        if (!retained.is_object()) { retained = Json::object(); }
        target = Json::object();
        auto& same = event["sameGame"] = Json::array();
        for (const auto& [key, value] : game.items()) {
            if (value.is_structured()) {
                auto old = retained.find(key);
                if (old != retained.end() && *old == value) {
                    same.push_back(key);
                    continue;
                }
                retained[key] = value;
            } else {
                retained.erase(key);
            }
            target[key] = value;
        }
        for (auto i = retained.begin(); i != retained.end();) {
            if (!game.contains(i.key())) { i = retained.erase(i); }
            else { ++i; }
        }
    }
    // Elements by id. Searching the page for each of hundreds of values cost more than drawing it.
    std::unordered_map<std::string, Rml::Element*> known;

    Rml::Element* element(const std::string& id) {
        if (known.empty()) {
            // Index the document in RmlUi's breadth-first order. A screen
            // opening hundreds of controls now pays for just one traversal.
            std::vector<Rml::Element*> queue{document};
            for (size_t i = 0; i < queue.size(); ++i) {
                auto* node = queue[i];
                if (!node->GetId().empty()) { known.try_emplace(node->GetId(), node); }
                for (int j = 0; j < node->GetNumChildren(); ++j) { queue.push_back(node->GetChild(j)); }
            }
        }
        if (const auto found = known.find(id); found != known.end()) { return found->second; }
        return document->GetElementById(id);
    }

    // Replies are sparse patches. Omitted properties retain their current value.
    void apply(const Json& response, const char* group) {
        const auto updates = response.find(group);
        if (updates == response.end() || !updates->is_object()) { return; }
        auto& cache = applied[group];
        for (const auto& [id, value] : updates->items()) {
            auto& previousValue = cache[id];
            if (value == previousValue) { continue; }
            if (value.is_object() && previousValue.is_object() && std::ranges::all_of(value.items(), [&](const auto& item) {
                    const auto old = previousValue.find(item.key());
                    return old != previousValue.end() && *old == item.value(); })) { continue; }
            auto* element = this->element(id);
            if (!element) { continue; }
            changed = true;
            const std::string_view kind(group);
            if (kind == "text" && value.is_string()) {
                // Text replaces whatever elements stood inside, so what is known of them no longer holds.
                for (int i = 0; i < element->GetNumChildren(); ++i) {
                    if (element->GetChild(i)->GetTagName() != "#text") { known.clear(); break; }
                }
                element->SetInnerRML(escape(value.get_ref<const std::string&>()));
                previousValue = value;
            } else if (kind == "visible" && value.is_boolean()) {
                // Bare text cannot be a flex item: what holds nothing else is shown as a block.
                bool items = false;
                for (int i = 0; i < element->GetNumChildren(); ++i) { items = items || element->GetChild(i)->GetTagName() != "#text"; }
                element->SetProperty("display", value.get<bool>() ? items ? "flex" : "block" : "none");
                previousValue = value;
            } else if (value.is_object() && (kind == "classes" || kind == "style")) {
                for (const auto& [name, setting] : value.items()) {
                    if (previousValue.contains(name) && previousValue.at(name) == setting) { continue; }
                    if (kind == "classes" && setting.is_boolean()) {
                        element->SetClass(name, setting.get<bool>());
                    } else if (kind == "style" && setting.is_null()) {
                        element->RemoveProperty(name);
                    } else if (kind == "style" && setting.is_string() && name != "display") {
                        if (!element->SetProperty(name, setting.get_ref<const std::string&>())) { continue; }
                    } else {
                        continue;
                    }
                    previousValue[name] = setting;
                }
            }
        }
    }
};

Overlay::Overlay(assets::Path page, const std::filesystem::path& fontDirectory)
    : state_(std::make_unique<State>(page, fontDirectory)) {
    static std::atomic_uint64_t next = 0;
    const auto document = readDocument(page);
    for (const auto& font : document.fonts) { state_->library->loadFont(font); }
    state_->name = "overlay-" + std::to_string(++next);
    state_->library->backend.setPage(page);
    for (const auto& picture : document.pictures) { state_->library->backend.prepare(picture); }
    state_->context = Rml::CreateContext(state_->name, {960, 640});
    if (!state_->context) { throw std::runtime_error("Could not create UI layout context"); }
    state_->document = state_->context->LoadDocumentFromMemory(document.rml);
    if (!state_->document) { throw std::runtime_error("Could not parse the UI document"); }
    if (!document.scripts.empty()) {
        state_->script = std::make_unique<script::Script>(document.scripts);
    }
    state_->document->AddEventListener("mousedown", &state_->clicks);
    state_->document->AddEventListener("click", &state_->clicks);
    state_->document->Show();
}

Overlay::~Overlay() = default;

Update Overlay::update(int width, int height, const Json& snapshot, const Input& input, bool wait, const Json* game) {
    auto& context = *state_->context;
    auto& backend = state_->library->backend;
    backend.setPage(state_->page);
    // Only a page with script-driven animation may reuse geometry. The
    // backend is shared, so another context drawing invalidates it too.
    const bool current = state_->painted != 0 && state_->painted == backend.generation &&
        context.GetDimensions() == Rml::Vector2i(width, height);
    state_->changed = !current || input.pointer != state_->previous.pointer;
    context.SetDimensions({width, height});
    context.SetDensityIndependentPixelRatio(std::clamp(static_cast<float>(height) / 720.0F, 0.75F, 2.0F));
    if (!current) { context.Update(); }
    context.ProcessMouseMove(input.x, input.y, 0);
    if (input.pointer && !state_->previous.pointer) { context.ProcessMouseButtonDown(0, 0); }
    if (!input.pointer && state_->previous.pointer) { context.ProcessMouseButtonUp(0, 0); }
    if (input.next && !state_->previous.next) {
        context.ProcessKeyDown(Rml::Input::KI_TAB, 0);
        context.ProcessKeyUp(Rml::Input::KI_TAB, 0);
    }
    if (input.previous && !state_->previous.previous) {
        context.ProcessKeyDown(Rml::Input::KI_TAB, Rml::Input::KM_SHIFT);
        context.ProcessKeyUp(Rml::Input::KI_TAB, Rml::Input::KM_SHIFT);
    }
    if (input.confirm && !state_->previous.confirm) {
        if (auto* focused = context.GetFocusElement(); focused && focused->GetTagName() == "button"
            && focused->IsVisible(true)) {
            state_->clicks.clicked = focused->GetId();
        } else if (auto* play = state_->document->GetElementById("play"); play && play->IsVisible(true)) {
            state_->clicks.clicked = "play";
        }
    }
    const bool cancel = input.cancel && !state_->previous.cancel;
    std::string event = cancel ? "cancel" : "frame";
    std::string target = state_->clicks.clicked;
    if (!cancel && !target.empty()) {
        event = "click";
    } else if (!cancel) {
        const auto pressed = std::ranges::find_if(input.keys, [this](char key) {
            return state_->previous.keys.find(key) == std::string::npos;
        });
        if (pressed != input.keys.end()) {
            event = "key";
            target = std::string(1, *pressed);
        } else if (input.up && !state_->previous.up) {
            event = "up";
        } else if (input.down && !state_->previous.down) {
            event = "down";
        }
    }
    state_->previous = input;
    std::string action;
    bool reuse = false;
    bool cacheHover = false;
    const auto previousHover = state_->hover;
    if (state_->script) {
        auto hover = buttonOf(context.GetHoverElement());
        auto focusId = buttonOf(context.GetFocusElement());
        state_->changed |= focusId != state_->focus;
        state_->hover = std::move(hover);
        state_->focus = std::move(focusId);
        Json request{{"event", event}, {"target", target},
            {"hover", state_->hover}, {"focus", state_->focus}, {"pointerX", input.x}, {"pointerY", input.y}, {"pointerDown", input.pointer}, {"wheel", input.wheel}, {"keys", input.keys}, {"viewport", {{"width", width}, {"height", height}}}};
        if (!game && snapshot.contains("game")) {
            game = &snapshot.at("game");
            auto& state = request["state"] = Json::object();
            for (const auto& [key, value] : snapshot.items()) {
                if (key != "game") { state[key] = value; }
            }
        } else {
            request["state"] = snapshot;
        }
        if (game) { state_->addGame(request, *game); }
        const auto response = state_->script->update(request);
        state_->retainGame = response.is_object() && response.value("retainGame", false);
        reuse = response.is_object() && response.value("reuseGeometry", false);
        state_->clicks.buttonsOnly = response.is_object() && response.value("buttonPressOnly", false);
        cacheHover = reuse && !input.pointer && response.value("cacheHover", false);
        if (!state_->retainGame || !game) { state_->retained = nullptr; }
        if (response.is_object()) {
            action = response.value("action", "");
            state_->apply(response, "text");
            state_->apply(response, "classes");
            state_->apply(response, "style");
            state_->apply(response, "visible");
            if (const auto focus = response.find("focus"); focus != response.end() && focus->is_string()) {
                state_->changed = true;
                context.Update();
                if (auto* button = state_->document->GetElementById(focus->get<std::string>());
                    button && button->GetTagName() == "button" && button->IsVisible(true)) {
                    button->Focus();
                }
            }
        }
    }
    state_->clicks.clicked.clear();
    if (reuse && !state_->changed && !backend.pending) {
        if (previousHover == state_->hover) { return {backend.list, std::move(action)}; }
        if (cacheHover && state_->canCacheHover && backend.list.vertices.size() <= 20000) {
            auto& saved = state_->hoverDraws;
            if (saved.size() >= 8) { saved.erase(saved.begin()); }
            saved.insert_or_assign(previousHover, std::move(backend.list));
            if (auto it = saved.find(state_->hover); it != saved.end()) {
                backend.list = std::move(it->second);
                saved.erase(it);
                return {backend.list, std::move(action)};
            }
        }
    } else {
        state_->hoverDraws.clear();
    }
    context.Update();
    backend.begin(width, height, context.GetDensityIndependentPixelRatio(), wait);
    context.Render();
    state_->painted = reuse ? backend.generation : 0;
    state_->canCacheHover = cacheHover && !backend.pending && state_->hover == buttonOf(context.GetHoverElement());
    if (!state_->canCacheHover) { state_->hoverDraws.clear(); }
    return {backend.list, std::move(action)};
}

} // namespace engine::ui

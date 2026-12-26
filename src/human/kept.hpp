#pragma once
// Finished clothes kept on disk: draping them takes seconds, reading them back a moment. A file is named after everything that went into it, so a changed body, stance or garment never finds an old one.
#include "assets/assets.hpp"
#include "human/garment.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace engine::human {

class Key {   // FNV-1a over 8 bytes at a time.
public:
    Key() { char salt[32]{}; size_t length = 0; if (getenv_s(&length, salt, sizeof salt, "HUMAN_SALT") == 0 && length > 1) { add(std::string(salt)); } }   // While working on the sewing: another word, everything sewn anew.
    template <class T> void add(const std::vector<T>& v) { bytes(v.data(), v.size() * sizeof(T)); }
    void add(const std::string& v) { bytes(v.data(), v.size()); }
    void bytes(const void* data, size_t size) { const auto* p = static_cast<const unsigned char*>(data); for (; size >= 8; size -= 8, p += 8) { uint64_t v; std::memcpy(&v, p, 8); mix(v); } uint64_t v = size; for (; size; --size, ++p) { v = v << 8U | *p; } mix(v); }
    std::string name() const { char out[17]; std::snprintf(out, sizeof out, "%016llx", static_cast<unsigned long long>(at_)); return out; }
private:
    void mix(uint64_t v) { at_ = (at_ ^ v) * 1099511628211ULL; at_ ^= at_ >> 29U; }
    uint64_t at_ = 14695981039346656037ULL;
};

struct Kept { assets::Mesh mesh; std::vector<uint8_t> hidden; float sole = 0; Cloth cloth; };

namespace keeping {
inline constexpr uint32_t version = 59;   // Raise it when the code that makes clothes changes.
inline constexpr size_t plain = offsetof(assets::Material, albedo);   // The numbers of a material, ahead of its pictures.
using Picture = std::shared_ptr<assets::Image>;
using Slot = Picture assets::Material::*;
inline std::array<Slot, 7> pictures() { using M = assets::Material; return {&M::albedo, &M::emissiveMap, &M::roughnessMap, &M::metallicMap, &M::occlusion, &M::normal, &M::displacement}; }
template <class T> void put(std::ofstream& to, const std::vector<T>& v) { const uint64_t n = v.size(); to.write(reinterpret_cast<const char*>(&n), 8); to.write(reinterpret_cast<const char*>(v.data()), std::streamsize(n * sizeof(T))); }
template <class T> void get(std::ifstream& from, std::vector<T>& v) { uint64_t n = 0; from.read(reinterpret_cast<char*>(&n), 8); if (!from || n > (1ULL << 28U)) { throw std::runtime_error("kept clothes are cut short"); } v.resize(size_t(n)); from.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T))); if (!from) { throw std::runtime_error("kept clothes are cut short"); } }
}

// Writes under other names first, so a half-written one is never found.
inline void keep(const std::filesystem::path& folder, const std::string& name, const Kept& what) {
    try {
        std::filesystem::create_directories(folder); std::map<const assets::Image*, uint32_t> known; std::vector<std::shared_ptr<assets::Image>> images; std::vector<uint32_t> which; std::vector<std::byte> numbers;
        for (const auto& m : what.mesh.materials) {
            const size_t at = numbers.size(); numbers.resize(at + keeping::plain); std::memcpy(numbers.data() + at, &m, keeping::plain);
            for (const auto p : keeping::pictures()) { const auto& i = m.*p; if (!i) { which.push_back(UINT32_MAX); continue; } const auto [f, fresh] = known.emplace(i.get(), uint32_t(images.size())); if (fresh) { images.push_back(i); } which.push_back(f->second); }
        }
        std::vector<std::future<void>> jobs; for (size_t i = 0; i < images.size(); ++i) { jobs.push_back(std::async(std::launch::async, [&, i] { assets::writePng(folder / (name + "_" + std::to_string(i) + ".png"), images[i]->width, images[i]->height, images[i]->rgba); })); } for (auto& j : jobs) { j.get(); }
        const auto half = folder / (name + ".half"); { std::ofstream to(half, std::ios::binary); const uint32_t head[4] = {keeping::version, uint32_t(sizeof(assets::Vertex)), uint32_t(keeping::plain), uint32_t(images.size())}; to.write(reinterpret_cast<const char*>(head), sizeof head); to.write(reinterpret_cast<const char*>(&what.sole), 4);
            keeping::put(to, numbers); keeping::put(to, which); keeping::put(to, what.mesh.vertices); keeping::put(to, what.mesh.indices); keeping::put(to, what.mesh.centres); keeping::put(to, what.hidden); keeping::put(to, what.cloth.corners); keeping::put(to, what.cloth.panel); to.write(reinterpret_cast<const char*>(&what.cloth.metres), 4); if (!to) { return; } }
        std::filesystem::rename(half, folder / (name + ".wear"));
    } catch (const std::exception&) {}   // A full disk only costs the time next start.
}

inline std::optional<Kept> kept(const std::filesystem::path& folder, const std::string& name) {
    try {
        std::ifstream from(folder / (name + ".wear"), std::ios::binary); uint32_t head[4]{}; Kept out; if (!from.read(reinterpret_cast<char*>(head), sizeof head) || head[0] != keeping::version || head[1] != sizeof(assets::Vertex) || head[2] != keeping::plain || head[3] > 256) { return std::nullopt; } from.read(reinterpret_cast<char*>(&out.sole), 4);
        std::vector<std::byte> numbers; std::vector<uint32_t> which; keeping::get(from, numbers); keeping::get(from, which); keeping::get(from, out.mesh.vertices); keeping::get(from, out.mesh.indices); keeping::get(from, out.mesh.centres); keeping::get(from, out.hidden); keeping::get(from, out.cloth.corners); keeping::get(from, out.cloth.panel); from.read(reinterpret_cast<char*>(&out.cloth.metres), 4);
        std::vector<std::future<std::shared_ptr<assets::Image>>> jobs; for (uint32_t i = 0; i < head[3]; ++i) { jobs.push_back(std::async(std::launch::async, [file = folder / (name + "_" + std::to_string(i) + ".png")] { return assets::decodeImage(assets::readFile(file, 1U << 28U)); })); }
        std::vector<std::shared_ptr<assets::Image>> images; for (auto& j : jobs) { images.push_back(j.get()); }
        const auto slots = keeping::pictures(); const size_t count = numbers.size() / keeping::plain; if (which.size() != count * slots.size()) { return std::nullopt; } out.mesh.materials.resize(count);
        for (size_t i = 0; i < count; ++i) { auto& m = out.mesh.materials[i]; std::memcpy(static_cast<void*>(&m), numbers.data() + i * keeping::plain, keeping::plain); for (size_t s = 0; s < slots.size(); ++s) { if (const auto w = which[i * slots.size() + s]; w < images.size()) { m.*slots[s] = images[w]; } } }
        return out;
    } catch (const std::exception&) { return std::nullopt; }
}

} // namespace engine::human

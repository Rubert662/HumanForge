#include "assets/assets.hpp"

#include <glm/gtc/packing.hpp>

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace engine::assets {
namespace {

constexpr std::array<char, 8> magicV1{'A', 'F', 'P', 'R', 'O', 'B', 'E', '1'};
constexpr std::array<char, 8> magic{'A', 'F', 'P', 'R', 'O', 'B', 'E', '2'};
constexpr uint32_t maximumProbes = 32768;

struct Header {
    std::array<char, 8> magic;
    std::array<uint32_t, 3> counts;
    std::array<float, 3> minimum;
    std::array<float, 3> spacing;
};

} // namespace

ProbeVolume readProbes(const std::filesystem::path& file) {
    const auto bytes = readFile(file, size_t{64} << 20);
    Header header{};
    if (bytes.size() < sizeof(header)) { throw std::runtime_error("Probe file is truncated"); }
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.magic != magic && header.magic != magicV1) { throw std::runtime_error("Probe file has an unknown format"); }
    ProbeVolume volume;
    size_t offset = sizeof(header);
    if (header.magic == magic) {
        if (bytes.size() < offset + sizeof(uint32_t)) { throw std::runtime_error("Probe file is truncated"); }
        std::memcpy(&volume.layers, bytes.data() + offset, sizeof(uint32_t));
        offset += sizeof(uint32_t);
        if (volume.layers == 0 || volume.layers > maximumProbeLayers) {
            throw std::runtime_error("Probe file has an invalid layer count");
        }
        if (bytes.size() < offset + volume.layers * sizeof(float)) { throw std::runtime_error("Probe file is truncated"); }
        volume.layerReference.resize(volume.layers);
        std::memcpy(volume.layerReference.data(), bytes.data() + offset, volume.layers * sizeof(float));
        offset += volume.layers * sizeof(float);
    } else {
        volume.layerReference = {1.0F};
    }
    volume.counts = {header.counts[0], header.counts[1], header.counts[2]};
    volume.minimum = {header.minimum[0], header.minimum[1], header.minimum[2]};
    volume.spacing = {header.spacing[0], header.spacing[1], header.spacing[2]};
    const uint64_t count = static_cast<uint64_t>(volume.counts.x) * volume.counts.y * volume.counts.z;
    if (count == 0 || count > maximumProbes || volume.counts.x < 2 || volume.counts.y < 2 || volume.counts.z < 2) {
        throw std::runtime_error("Probe file has an invalid grid");
    }
    const size_t tile = probeVisibilitySize * probeVisibilitySize;
    const size_t expected = offset + count * (volume.layers * probeShCoefficients * sizeof(glm::vec3)
        + tile * sizeof(glm::vec2) + 1);
    if (bytes.size() != expected) { throw std::runtime_error("Probe file size does not match its grid"); }
    volume.irradiance.resize(count * probeShCoefficients * volume.layers);
    volume.visibility.resize(count * tile);
    volume.valid.resize(count);
    auto cursor = bytes.data() + offset;
    const auto take = [&cursor](void* target, size_t size) {
        std::memcpy(target, cursor, size);
        cursor += size;
    };
    take(volume.irradiance.data(), volume.irradiance.size() * sizeof(glm::vec3));
    take(volume.visibility.data(), volume.visibility.size() * sizeof(glm::vec2));
    take(volume.valid.data(), volume.valid.size());
    return volume;
}

void writeProbes(const std::filesystem::path& file, const ProbeVolume& volume) {
    Header header{magic, {volume.counts.x, volume.counts.y, volume.counts.z},
        {volume.minimum.x, volume.minimum.y, volume.minimum.z}, {volume.spacing.x, volume.spacing.y, volume.spacing.z}};
    auto temporary = file;
    temporary += ".part";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) { throw std::runtime_error("Could not open the probe file for writing"); }
        if (volume.layers == 0 || volume.layers > maximumProbeLayers || volume.layerReference.size() != volume.layers
            || volume.irradiance.size() != static_cast<size_t>(volume.count()) * probeShCoefficients * volume.layers) {
            throw std::invalid_argument("Probe volume layers do not match its data");
        }
        stream.write(reinterpret_cast<const char*>(&header), sizeof(header));
        stream.write(reinterpret_cast<const char*>(&volume.layers), sizeof(volume.layers));
        stream.write(reinterpret_cast<const char*>(volume.layerReference.data()),
            static_cast<std::streamsize>(volume.layerReference.size() * sizeof(float)));
        stream.write(reinterpret_cast<const char*>(volume.irradiance.data()),
            static_cast<std::streamsize>(volume.irradiance.size() * sizeof(glm::vec3)));
        stream.write(reinterpret_cast<const char*>(volume.visibility.data()),
            static_cast<std::streamsize>(volume.visibility.size() * sizeof(glm::vec2)));
        stream.write(reinterpret_cast<const char*>(volume.valid.data()),
            static_cast<std::streamsize>(volume.valid.size()));
        if (!stream) { throw std::runtime_error("Could not write the probe file"); }
    }
    std::filesystem::rename(temporary, file);
}

std::shared_ptr<const ProbeVolume> Store::probes(const std::string& id, bool refresh) {
    if (!refresh) {
        if (const auto found = probes_.find(id); found != probes_.end()) { return found->second; }
    }
    const auto volume = std::make_shared<const ProbeVolume>(readProbes(mounts_.resolve(id).file));
    probes_.insert_or_assign(id, volume);
    return volume;
}

void Store::storeProbes(const std::string& id, std::shared_ptr<const ProbeVolume> volume) {
    probes_.insert_or_assign(id, std::move(volume));
}

namespace {

constexpr std::array<char, 8> reflectionMagic{'A', 'F', 'R', 'E', 'F', 'L', 'C', '1'};

struct ReflectionHeader {
    std::array<char, 8> magic;
    uint32_t width;
    uint32_t height;
    uint32_t layers;
};

void validate(const ReflectionCapture& capture) {
    if (capture.width < 8 || capture.width > 4096 || capture.height * 2 != capture.width || capture.layers == 0
        || capture.layers > maximumProbeLayers || capture.layerReference.size() != capture.layers
        || capture.radiance.size() != static_cast<size_t>(capture.width) * capture.height * capture.layers) {
        throw std::runtime_error("Reflection capture size, layers or data do not agree");
    }
}

} // namespace

ReflectionCapture readReflection(const std::filesystem::path& file) {
    const auto bytes = readFile(file, size_t{512} << 20);
    ReflectionHeader header{};
    if (bytes.size() < sizeof(header)) { throw std::runtime_error("Reflection file is truncated"); }
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.magic != reflectionMagic) { throw std::runtime_error("Reflection file has an unknown format"); }
    ReflectionCapture capture{header.width, header.height, header.layers, {}, {}};
    if (capture.layers == 0 || capture.layers > maximumProbeLayers || capture.width > 4096 || capture.height > 2048) {
        throw std::runtime_error("Reflection file has an invalid size");
    }
    capture.layerReference.resize(capture.layers);
    capture.radiance.resize(static_cast<size_t>(capture.width) * capture.height * capture.layers);
    // Radiance is stored as half floats, three per texel.
    const size_t expected = sizeof(header) + capture.layers * sizeof(float) + capture.radiance.size() * 3 * sizeof(uint16_t);
    if (bytes.size() != expected) { throw std::runtime_error("Reflection file size does not match its header"); }
    std::memcpy(capture.layerReference.data(), bytes.data() + sizeof(header), capture.layers * sizeof(float));
    std::vector<uint16_t> halves(capture.radiance.size() * 3);
    std::memcpy(halves.data(), bytes.data() + sizeof(header) + capture.layers * sizeof(float), halves.size() * sizeof(uint16_t));
    for (size_t texel = 0; texel < capture.radiance.size(); ++texel) {
        capture.radiance[texel] = {glm::unpackHalf1x16(halves[texel * 3]), glm::unpackHalf1x16(halves[texel * 3 + 1]),
            glm::unpackHalf1x16(halves[texel * 3 + 2])};
    }
    validate(capture);
    return capture;
}

void writeReflection(const std::filesystem::path& file, const ReflectionCapture& capture) {
    validate(capture);
    const ReflectionHeader header{reflectionMagic, capture.width, capture.height, capture.layers};
    auto temporary = file;
    temporary += ".part";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) { throw std::runtime_error("Could not open the reflection file for writing"); }
        stream.write(reinterpret_cast<const char*>(&header), sizeof(header));
        stream.write(reinterpret_cast<const char*>(capture.layerReference.data()),
            static_cast<std::streamsize>(capture.layerReference.size() * sizeof(float)));
        std::vector<uint16_t> halves;
        halves.reserve(capture.radiance.size() * 3);
        for (const auto& value : capture.radiance) {
            const auto safe = glm::clamp(value, glm::vec3(0.0F), glm::vec3(64000.0F));
            halves.insert(halves.end(), {glm::packHalf1x16(safe.x), glm::packHalf1x16(safe.y), glm::packHalf1x16(safe.z)});
        }
        stream.write(reinterpret_cast<const char*>(halves.data()),
            static_cast<std::streamsize>(halves.size() * sizeof(uint16_t)));
        if (!stream) { throw std::runtime_error("Could not write the reflection file"); }
    }
    std::filesystem::rename(temporary, file);
}

std::shared_ptr<const ReflectionCapture> Store::reflection(const std::string& id) {
    if (const auto found = reflections_.find(id); found != reflections_.end()) { return found->second; }
    const auto capture = std::make_shared<const ReflectionCapture>(readReflection(mounts_.resolve(id).file));
    reflections_.insert_or_assign(id, capture);
    return capture;
}

void Store::storeReflection(const std::string& id, std::shared_ptr<const ReflectionCapture> capture) {
    reflections_.insert_or_assign(id, std::move(capture));
}

} // namespace engine::assets

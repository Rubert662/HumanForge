#include "assets/assets.hpp"
#include "assets/gltf_images.hpp"
#include "core/jobs.hpp"

#define STBI_NO_STDIO
#include <libdeflate.h>
#include <stb_image.h>
#include <tinyexr.h>

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <unordered_set>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace engine::assets {
namespace {

constexpr size_t maxAssetBytes = 256ULL * 1024 * 1024;
constexpr size_t maxImagePixels = 32ULL * 1024 * 1024;

std::string lower(std::string value) {
    for (char& character : value) {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    return value;
}

size_t imageSize(int64_t width, int64_t height) {
    if (width < 1 || height < 1 || width > 16384 || height > 16384
        || static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > maxImagePixels) {
        throw std::runtime_error("Image dimensions exceed the asset budget");
    }
    return static_cast<size_t>(width * height) * 4;
}

std::array<unsigned char, 4> bigEndian(uint32_t value) {
    return {static_cast<unsigned char>(value >> 24), static_cast<unsigned char>(value >> 16),
        static_cast<unsigned char>(value >> 8), static_cast<unsigned char>(value)};
}

void writeBytes(std::ostream& stream, std::span<const unsigned char> bytes) {
    if (!bytes.empty()) {
        stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

struct PngChunk {
    std::array<unsigned char, 4> type;
    std::span<const unsigned char> data;
    std::array<unsigned char, 4> crc;

    PngChunk(std::array<unsigned char, 4> name, std::span<const unsigned char> bytes)
        : type(name), data(bytes) {
        const auto typeCrc = libdeflate_crc32(0, type.data(), type.size());
        crc = bigEndian(data.empty() ? typeCrc : libdeflate_crc32(typeCrc, data.data(), data.size()));
    }

    void write(std::ostream& stream) const {
        writeBytes(stream, bigEndian(static_cast<uint32_t>(data.size())));
        writeBytes(stream, type);
        writeBytes(stream, data);
        writeBytes(stream, crc);
    }
};

const unsigned char* imageBytes(std::span<const std::byte> bytes) {
    if (bytes.empty() || bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Invalid image input size");
    }
    return reinterpret_cast<const unsigned char*>(bytes.data());
}

std::filesystem::path relativeAsset(std::string_view value) {
    if (value.empty() || value.size() > 4096 || value.find(':') != value.npos
        || value.find('\\') != value.npos || std::ranges::any_of(value, [](unsigned char ch) { return ch < 32; })) {
        throw std::invalid_argument("Asset ID must contain a relative UTF-8 path");
    }
    auto path = fromUtf8(value);
    if (path.has_root_path() || std::ranges::any_of(path, [](const auto& part) {
            return part == ".." || part == ".";
        })) {
        throw std::invalid_argument("Asset ID is outside the mounted root");
    }
    return path;
}

Environment loadEnvironment(const std::filesystem::path& path) {
    const auto bytes = readFile(path, maxAssetBytes);
    const auto* data = imageBytes(bytes);
    const auto extension = lower(path.extension().string());
    int width = 0;
    int height = 0;
    if (extension == ".hdr") {
        const int length = static_cast<int>(bytes.size());
        if (!stbi_info_from_memory(data, length, &width, &height, nullptr)
            || !stbi_is_hdr_from_memory(data, length)) {
            throw std::runtime_error("Invalid Radiance HDR image");
        }
        imageSize(width, height);
        std::unique_ptr<float, decltype(&stbi_image_free)> pixels(
            stbi_loadf_from_memory(data, length, &width, &height, nullptr, 4), stbi_image_free);
        if (!pixels) {
            throw std::runtime_error("Could not decode Radiance HDR image");
        }
        const size_t count = imageSize(width, height);
        return {static_cast<uint32_t>(width), static_cast<uint32_t>(height),
            {pixels.get(), pixels.get() + count}};
    }
    if (extension != ".exr") {
        throw std::invalid_argument("Environment must use EXR or Radiance HDR");
    }
    EXRVersion version{};
    if (ParseEXRVersionFromMemory(&version, data, bytes.size()) != TINYEXR_SUCCESS
        || version.multipart || version.non_image) {
        throw std::runtime_error("EXR environment must be a single raster image");
    }
    EXRHeader header{};
    InitEXRHeader(&header);
    const char* headerError = nullptr;
    const int status = ParseEXRHeaderFromMemory(&header, &version, data, bytes.size(), &headerError);
    const auto dataWindow = header.data_window;
    FreeEXRHeader(&header);
    std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> headerMessage(headerError, FreeEXRErrorMessage);
    if (status != TINYEXR_SUCCESS) {
        throw std::runtime_error(headerMessage ? headerMessage.get() : "Invalid EXR header");
    }
    imageSize(static_cast<int64_t>(dataWindow.max_x) - dataWindow.min_x + 1,
        static_cast<int64_t>(dataWindow.max_y) - dataWindow.min_y + 1);
    float* decoded = nullptr;
    const char* error = nullptr;
    const int decodedStatus = LoadEXRFromMemory(&decoded, &width, &height, data, bytes.size(), &error);
    std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> message(error, FreeEXRErrorMessage);
    std::unique_ptr<float, decltype(&std::free)> pixels(decoded, std::free);
    if (decodedStatus != TINYEXR_SUCCESS || !pixels) {
        throw std::runtime_error(message ? message.get() : "Could not decode EXR environment");
    }
    const size_t count = imageSize(width, height);
    return {static_cast<uint32_t>(width), static_cast<uint32_t>(height),
        {pixels.get(), pixels.get() + count}};
}

std::vector<std::filesystem::path> filesIn(const Path& path) {
    if (std::filesystem::is_regular_file(path.file)) {
        return {path.file};
    }
    if (!std::filesystem::is_directory(path.file)) {
        throw std::runtime_error("Asset directory is missing: " + utf8(path.file));
    }
    std::vector<std::filesystem::path> files;
    for (const auto& folder : {path.file, path.file / "textures"}) {
        if (std::filesystem::is_directory(folder)) {
            for (const auto& item : std::filesystem::directory_iterator(folder)) {
                if (item.is_regular_file()) {
                    files.push_back(contained(path.root, item.path()));
                }
            }
        }
    }
    std::ranges::sort(files);
    return files;
}

bool hasMap(std::string_view stem, std::string_view suffix) {
    const std::string key = "_" + std::string(suffix);
    const auto index = stem.rfind(key);
    return index != stem.npos && (index + key.size() == stem.size() || stem[index + key.size()] == '_');
}

std::shared_ptr<Image> materialMap(const std::vector<std::filesystem::path>& files, std::string_view suffix) {
    for (const auto& file : files) {
        const auto extension = lower(file.extension().string());
        if ((extension == ".png" || extension == ".jpg" || extension == ".jpeg")
            && hasMap(lower(utf8(file.stem())), suffix)) {
            return decodeImage(readFile(file, maxAssetBytes));
        }
    }
    return {};
}

Material loadMaterial(const Path& path, bool directX) {
    const auto files = filesIn(path);
    Material material;
    material.albedo = materialMap(files, "diff");
    material.roughnessMap = materialMap(files, "rough");
    material.metallicMap = materialMap(files, "metal");
    material.occlusion = materialMap(files, "ao");
    material.displacement = materialMap(files, "disp");
    material.normal = materialMap(files, directX ? "nor_dx" : "nor_gl");
    material.directXNormals = directX && static_cast<bool>(material.normal);
    if (!material.normal) {
        material.normal = materialMap(files, directX ? "nor_gl" : "nor_dx");
        material.directXNormals = !directX && static_cast<bool>(material.normal);
    }
    if (!material.roughnessMap || !material.metallicMap || !material.occlusion) {
        const auto packed = materialMap(files, "arm");
        material.polyHavenArm = static_cast<bool>(packed);
        if (!material.roughnessMap) { material.roughnessMap = packed; }
        if (!material.metallicMap) { material.metallicMap = packed; }
        if (!material.occlusion) { material.occlusion = packed; }
    }
    if (!material.albedo && !material.normal && !material.roughnessMap && !material.displacement) {
        throw std::runtime_error("No recognized Poly Haven material maps in " + utf8(path.file));
    }
    if (material.roughnessMap) { material.roughness = 1.0F; }
    if (material.metallicMap) { material.metallic = 1.0F; }
    return material;
}

void buildTangentFrames(Mesh& mesh) {
    std::vector<glm::vec3> normals(mesh.vertices.size());
    std::vector<glm::vec3> tangents(mesh.vertices.size());
    std::vector<glm::vec3> bitangents(mesh.vertices.size());
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        const uint32_t first = mesh.indices[i];
        const uint32_t second = mesh.indices[i + 1];
        const uint32_t third = mesh.indices[i + 2];
        const auto& a = mesh.vertices.at(first);
        const auto& b = mesh.vertices.at(second);
        const auto& c = mesh.vertices.at(third);
        const auto e1 = b.position - a.position;
        const auto e2 = c.position - a.position;
        const auto n = glm::cross(e1, e2);
        const auto uv1 = b.uv - a.uv;
        const auto uv2 = c.uv - a.uv;
        const float determinant = uv1.x * uv2.y - uv1.y * uv2.x;
        for (const auto index : {first, second, third}) {
            normals[index] += n;
            if (std::abs(determinant) > 1.0e-10F) {
                tangents[index] += (e1 * uv2.y - e2 * uv1.y) / determinant;
                bitangents[index] += (e2 * uv1.x - e1 * uv2.x) / determinant;
            }
        }
    }
    const auto safeNormalize = [](glm::vec3 v, glm::vec3 fallback) {
        return glm::dot(v, v) > 1.0e-12F ? glm::normalize(v) : fallback;
    };
    for (size_t index = 0; index < mesh.vertices.size(); ++index) {
        auto& vertex = mesh.vertices[index];
        const auto n = safeNormalize(vertex.normal, safeNormalize(normals[index], {0.0F, 1.0F, 0.0F}));
        const auto provided = glm::vec3(vertex.tangent);
        const auto tangent = vertex.tangent.w == 0.0F ? tangents[index] : provided;
        const auto axis = std::abs(n.y) < 0.99F ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        const auto t = safeNormalize(tangent - n * glm::dot(n, tangent), glm::normalize(glm::cross(axis, n)));
        const float sign = vertex.tangent.w == 0.0F
            ? (glm::dot(glm::cross(n, t), bitangents[index]) < 0.0F ? -1.0F : 1.0F)
            : vertex.tangent.w;
        vertex.normal = n;
        vertex.tangent = {t, sign};
    }
}

} // namespace

Mounts::Mounts(std::filesystem::path project, std::filesystem::path polyHaven)
    : project_(std::filesystem::weakly_canonical(project)) {
    if (!polyHaven.empty()) {
        polyHaven_ = std::filesystem::weakly_canonical(polyHaven);
    }
}

Path Mounts::resolve(std::string_view id, bool writable) const {
    constexpr std::string_view project = "project://";
    constexpr std::string_view polyHaven = "polyhaven://";
    if (id.starts_with(project)) {
        return {contained(project_, project_ / relativeAsset(id.substr(project.size()))), project_};
    }
    if (id.starts_with(polyHaven) && !writable && !polyHaven_.empty()) {
        return {contained(polyHaven_, polyHaven_ / relativeAsset(id.substr(polyHaven.size()))), polyHaven_};
    }
    throw std::invalid_argument("Asset ID does not name an available mount with the requested access");
}

std::filesystem::path contained(const std::filesystem::path& root, const std::filesystem::path& file) {
    const auto result = std::filesystem::weakly_canonical(file);
    const auto relative = result.lexically_relative(root);
    if (relative.empty() || relative.is_absolute() || *relative.begin() == "..") {
        throw std::invalid_argument("Resolved asset path is outside its mounted root");
    }
    return result;
}

std::vector<std::byte> readFile(const std::filesystem::path& file, size_t limit) {
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(stream.tellg());
    if (size < 0 || static_cast<uint64_t>(size) > limit) {
        throw std::runtime_error("Cannot open asset or asset exceeds its input budget: " + utf8(file));
    }
    std::vector<std::byte> bytes(static_cast<size_t>(size));
    stream.seekg(0);
    if (size != 0 && !stream.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error("Could not read asset: " + utf8(file));
    }
    return bytes;
}

std::string utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

std::filesystem::path fromUtf8(std::string_view path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

std::shared_ptr<Image> decodeImage(std::span<const std::byte> bytes) {
    const auto* data = imageBytes(bytes);
    const int length = static_cast<int>(bytes.size());
    int width = 0;
    int height = 0;
    if (!stbi_info_from_memory(data, length, &width, &height, nullptr)) {
        throw std::runtime_error("Unrecognized image");
    }
    imageSize(width, height);
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(data, length, &width, &height, nullptr, 4), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("Image decode failed");
    }
    const size_t count = imageSize(width, height);
    const auto* rgba = reinterpret_cast<const std::byte*>(pixels.get());
    return std::make_shared<Image>(Image{static_cast<uint32_t>(width), static_cast<uint32_t>(height),
        {rgba, rgba + count}});
}

double writePng(const std::filesystem::path& path, uint32_t width, uint32_t height,
    std::span<const std::byte> rgba) {
    if (rgba.size() != imageSize(width, height)) {
        throw std::invalid_argument("Capture pixel data does not match its extent");
    }
    using Clock = std::chrono::steady_clock;
    const auto encoding = Clock::now();
    constexpr size_t pixelBytes = 4;
    const size_t rowBytes = width * pixelBytes;
    const size_t scanlineBytes = rowBytes + 1;
    const size_t filteredBytes = scanlineBytes * height;
    auto filtered = std::make_unique_for_overwrite<unsigned char[]>(filteredBytes);
    const auto* pixels = reinterpret_cast<const unsigned char*>(rgba.data());
    for (size_t row = 0; row < height; ++row) {
        const auto* input = pixels + row * rowBytes;
        auto* scanline = filtered.get() + row * scanlineBytes;
        scanline[0] = 1; // PNG Sub predicts each component from the pixel to its left.
        std::copy_n(input, pixelBytes, scanline + 1);
        std::transform(input + pixelBytes, input + rowBytes, input, scanline + 1 + pixelBytes,
            [](unsigned char value, unsigned char left) { return static_cast<unsigned char>(value - left); });
    }

    using Compressor = std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)>;
    thread_local Compressor compressor(libdeflate_alloc_compressor(1), libdeflate_free_compressor);
    if (!compressor) { throw std::runtime_error("Could not allocate the PNG compressor"); }
    const auto capacity = libdeflate_zlib_compress_bound(compressor.get(), filteredBytes);
    auto compressed = std::make_unique_for_overwrite<unsigned char[]>(capacity);
    const auto length = libdeflate_zlib_compress(compressor.get(), filtered.get(), filteredBytes, compressed.get(), capacity);
    if (length == 0 || length > 0x7fffffffU) {
        throw std::runtime_error("Could not compress PNG capture: " + utf8(path));
    }

    constexpr std::array<unsigned char, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    std::array<unsigned char, 13> imageHeader{};
    std::ranges::copy(bigEndian(width), imageHeader.begin());
    std::ranges::copy(bigEndian(height), imageHeader.begin() + 4);
    imageHeader[8] = 8; // Bits per channel.
    imageHeader[9] = 6; // RGBA.
    const PngChunk header({'I', 'H', 'D', 'R'}, imageHeader);
    const PngChunk image({'I', 'D', 'A', 'T'}, {compressed.get(), length});
    const PngChunk end({'I', 'E', 'N', 'D'}, {});
    const auto bytesReady = Clock::now();

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    writeBytes(output, signature);
    header.write(output);
    image.write(output);
    end.write(output);
    output.close();
    if (!output) {
        throw std::runtime_error("Could not flush PNG capture: " + utf8(path));
    }
    return std::chrono::duration<double, std::milli>(bytesReady - encoding).count();
}

Store::Store(Mounts mounts) : mounts_(std::move(mounts)), gltfImages_(std::make_shared<GltfImages>()) {}

std::shared_ptr<const Mesh> Store::mesh(const std::string& id) {
    if (const auto found = meshes_.find(id); found != meshes_.end()) {
        return found->second;
    }
    const auto path = mounts_.resolve(id);
    const auto extension = lower(path.file.extension().string());
    auto mesh = std::make_shared<Mesh>(extension == ".gltf" || extension == ".glb"
        ? importGltf(path, gltfImages_.get()) : throw std::runtime_error("Expected glTF"));
    buildTangentFrames(*mesh);
    optimizeMesh(*mesh);
    return meshes_.emplace(id, mesh).first->second;
}

void Store::prefetch(const std::vector<std::string>& meshIds,
    const std::vector<std::pair<std::string, bool>>& materialIds) {
    // Resolve paths and pick out uncached, distinct assets on this thread; only the loading runs in parallel.
    struct Job {
        std::string id;
        bool mesh = true;
        bool directX = false;
        std::optional<Path> path;
        std::exception_ptr error;
        std::shared_ptr<const Mesh> loadedMesh;
        std::shared_ptr<const Material> loadedMaterial;
    };
    std::vector<Job> jobs;
    std::unordered_set<std::string> queued;
    for (const auto& id : meshIds) {
        if (id != "builtin://cube" && !meshes_.contains(id) && queued.insert("m:" + id).second) {
            jobs.push_back({id, true});
        }
    }
    for (const auto& [id, directX] : materialIds) {
        if (!id.empty() && !materials_[directX ? 1 : 0].contains(id)
            && queued.insert((directX ? "x:" : "n:") + id).second) {
            jobs.push_back({id, false, directX});
        }
    }
    for (auto& job : jobs) {
        try { job.path = mounts_.resolve(job.id); } catch (...) { job.error = std::current_exception(); }
    }
    core::JobSystem::shared().parallelFor(jobs.size(), [this, &jobs](size_t index) {
        auto& job = jobs[index];
        if (!job.path) { return; }
        try {
            if (job.mesh) {
                const auto extension = lower(job.path->file.extension().string());
                auto mesh = std::make_shared<Mesh>(extension == ".gltf" || extension == ".glb"
                    ? importGltf(*job.path, gltfImages_.get()) : throw std::runtime_error("Expected glTF"));
                buildTangentFrames(*mesh);
                optimizeMesh(*mesh);
                job.loadedMesh = std::move(mesh);
            } else {
                job.loadedMaterial = std::make_shared<Material>(loadMaterial(*job.path, job.directX));
            }
        } catch (...) {
            job.error = std::current_exception();
        }
    });
    std::exception_ptr first;
    for (auto& job : jobs) {
        if (job.loadedMesh) { meshes_.emplace(job.id, std::move(job.loadedMesh)); }
        if (job.loadedMaterial) { materials_[job.directX ? 1 : 0].emplace(job.id, std::move(job.loadedMaterial)); }
        if (job.error && !first) { first = job.error; }
    }
    if (first) { std::rethrow_exception(first); }
}

std::shared_ptr<const Material> Store::material(const std::string& id, bool directX) {
    auto& variants = materials_[directX ? 1 : 0];
    if (const auto found = variants.find(id); found != variants.end()) {
        return found->second;
    }
    auto material = std::make_shared<Material>(loadMaterial(mounts_.resolve(id), directX));
    return variants.emplace(id, material).first->second;
}

std::shared_ptr<const Environment> Store::environment(const std::string& id) {
    if (const auto found = environments_.find(id); found != environments_.end()) {
        return found->second;
    }
    auto path = mounts_.resolve(id);
    if (std::filesystem::is_directory(path.file)) {
        const auto files = filesIn(path);
        for (const auto& candidate : files) {
            if (const auto ext = lower(candidate.extension().string()); ext == ".exr" || ext == ".hdr") {
                path.file = candidate;
                break;
            }
        }
    }
    auto environment = std::make_shared<Environment>(loadEnvironment(path.file));
    return environments_.emplace(id, environment).first->second;
}

} // namespace engine::assets

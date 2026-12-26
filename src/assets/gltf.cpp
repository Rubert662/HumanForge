#include "assets/assets.hpp"
#include "assets/gltf_images.hpp"

#include <cgltf.h>
#include <nlohmann/json.hpp>

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace engine::assets {
namespace {

constexpr size_t maxInputBytes = 256ULL * 1024 * 1024;
constexpr size_t maxVertices = 4000000;
constexpr size_t maxIndices = 12000000;

cgltf_result readBuffer(const cgltf_memory_options*, const cgltf_file_options* options,
    const char* path, cgltf_size* size, void** data) {
    try {
        const auto& root = *static_cast<const std::filesystem::path*>(options->user_data);
        const auto bytes = readFile(contained(root, fromUtf8(path)), maxInputBytes);
        if (*size != 0 && *size > bytes.size()) {
            return cgltf_result_data_too_short;
        }
        const size_t count = *size == 0 ? bytes.size() : *size;
        *data = std::malloc(std::max<size_t>(1, count));
        if (*data == nullptr) {
            return cgltf_result_out_of_memory;
        }
        std::memcpy(*data, bytes.data(), count);
        *size = count;
        return cgltf_result_success;
    } catch (const std::exception&) {
        return cgltf_result_io_error;
    }
}

void releaseBuffer(const cgltf_memory_options*, const cgltf_file_options*, void* data) {
    std::free(data);
}

std::vector<std::byte> decodeDataUri(std::string_view uri) {
    constexpr std::string_view digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto endOfHeader = uri.find(',');
    if (endOfHeader == uri.npos || !uri.substr(0, endOfHeader).ends_with(";base64")) {
        throw std::runtime_error("glTF embedded image must use a base64 data URI");
    }
    const auto encoded = uri.substr(endOfHeader + 1);
    if (encoded.size() % 4 != 0 || encoded.size() > maxInputBytes) {
        throw std::runtime_error("Invalid embedded glTF image length");
    }
    std::vector<std::byte> bytes;
    bytes.reserve(encoded.size() * 3 / 4);
    uint32_t bits = 0;
    unsigned available = 0;
    for (const char byte : encoded.substr(0, encoded.find('='))) {
        const auto value = digits.find(byte);
        if (value == digits.npos) {
            throw std::runtime_error("Invalid base64 byte in glTF image");
        }
        bits = (bits << 6) | static_cast<uint32_t>(value);
        available += 6;
        if (available >= 8) {
            available -= 8;
            bytes.push_back(static_cast<std::byte>((bits >> available) & 0xFF));
        }
    }
    return bytes;
}

std::shared_ptr<Image> loadImage(const Path& path, const cgltf_image& source, GltfImages* sharedImages) {
    if (source.buffer_view) {
        const auto* bytes = cgltf_buffer_view_data(source.buffer_view);
        if (!bytes) {
            throw std::runtime_error("glTF image buffer is missing");
        }
        return decodeImage({reinterpret_cast<const std::byte*>(bytes), source.buffer_view->size});
    }
    if (!source.uri) {
        throw std::runtime_error("glTF image source is missing");
    }
    std::string uri(source.uri);
    if (uri.starts_with("data:")) {
        return decodeImage(decodeDataUri(uri));
    }
    uri.resize(cgltf_decode_uri(uri.data()));
    const auto relative = fromUtf8(uri);
    if (relative.has_root_path() || uri.find(':') != uri.npos || uri.find('\0') != uri.npos) {
        throw std::runtime_error("glTF image URI must identify a local file in the asset mount");
    }
    const auto file = contained(path.root, path.file.parent_path() / relative);
    if (sharedImages) { return sharedImages->load(file, maxInputBytes); }
    return decodeImage(readFile(file, maxInputBytes));
}

Material loadMaterial(const Path& path, const cgltf_material& source,
    std::unordered_map<const cgltf_image*, std::shared_ptr<Image>>& cache, GltfImages* sharedImages) {
    const auto imageFrom = [&](const cgltf_texture_view& view) -> std::shared_ptr<Image> {
        if (!view.texture || !view.texture->image) {
            return {};
        }
        const auto* image = view.texture->image;
        if (const auto found = cache.find(image); found != cache.end()) {
            return found->second;
        }
        return cache.emplace(image, loadImage(path, *image, sharedImages)).first->second;
    };
    const auto& pbr = source.pbr_metallic_roughness;
    Material material;
    material.baseColor = glm::make_vec4(pbr.base_color_factor);
    material.roughness = pbr.roughness_factor;
    material.metallic = pbr.metallic_factor;
    material.albedo = imageFrom(pbr.base_color_texture);
    material.roughnessMap = imageFrom(pbr.metallic_roughness_texture);
    material.metallicMap = material.roughnessMap;
    material.gltfMetalRough = static_cast<bool>(material.roughnessMap);
    material.normal = imageFrom(source.normal_texture);
    material.normalScale = source.normal_texture.scale;
    material.occlusion = imageFrom(source.occlusion_texture);
    material.occlusionStrength = source.occlusion_texture.scale;
    if (source.alpha_mode == cgltf_alpha_mode_mask) {
        material.alphaCutoff = source.alpha_cutoff;
    }
    if (source.has_clearcoat) {
        material.clearcoat = std::clamp(source.clearcoat.clearcoat_factor, 0.0F, 1.0F);
        material.clearcoatRoughness = std::clamp(source.clearcoat.clearcoat_roughness_factor, 0.0F, 1.0F);
    }
    if (source.has_sheen) {
        material.sheenColor = glm::clamp(glm::make_vec3(source.sheen.sheen_color_factor), 0.0F, 1.0F);
        material.sheenRoughness = std::clamp(source.sheen.sheen_roughness_factor, 0.0F, 1.0F);
    }
    float ior = 1.5F;
    if (source.has_ior && source.ior.ior >= 1.0F) { ior = std::min(source.ior.ior, 3.0F); }
    material.dielectricF0 = ((ior - 1.0F) / (ior + 1.0F)) * ((ior - 1.0F) / (ior + 1.0F));
    if (source.has_specular) {
        const auto tint = glm::make_vec3(source.specular.specular_color_factor);
        material.dielectricF0 = std::min(material.dielectricF0 * source.specular.specular_factor
            * std::max(tint.x, std::max(tint.y, tint.z)), 1.0F);
    }
    material.emissive = glm::make_vec3(source.emissive_factor)
        * (source.has_emissive_strength ? source.emissive_strength.emissive_strength : 1.0F);
    material.emissiveMap = imageFrom(source.emissive_texture);
    if (source.extras.data) {
        const std::string_view extras(source.extras.data);
        if (const auto key = extras.find("\"chatengine_surface\""); key != std::string_view::npos) {
            const auto value = extras.substr(key);
            const auto colon = value.find(':');
            const auto quote = value.find('"', colon == std::string_view::npos ? 0 : colon);
            const auto rest = quote == std::string_view::npos ? std::string_view{} : value.substr(quote);
            if (rest.starts_with("\"skin\"")) { material.surface = Material::Surface::skin; }
            if (rest.starts_with("\"hair\"")) { material.surface = Material::Surface::hair; }
            if (rest.starts_with("\"eye\"")) { material.surface = Material::Surface::eye; }
            if (rest.starts_with("\"foliage\"")) { material.surface = Material::Surface::foliage; }
            if (rest.starts_with("\"glass\"")) { material.surface = Material::Surface::glass; }
        }
        // A number-valued extra, clamped to [low, high]; absent keys leave the value alone.
        const auto number = [&](std::string_view name, float& value, float low, float high) {
            const std::string quoted = "\"" + std::string(name) + "\"";
            const auto key = extras.find(quoted);
            if (key == std::string_view::npos) { return; }
            const auto rest = extras.substr(key + quoted.size());
            const auto colon = rest.find(':');
            if (colon == std::string_view::npos) { return; }
            const std::string text(rest.substr(colon + 1, rest.find_first_of(",}", colon) - colon - 1));
            try {
                value = std::clamp(std::stof(text), low, high);
            } catch (const std::exception&) {
                throw std::runtime_error(std::string(name) + " must be a number");
            }
        };
        number("chatengine_retroreflection", material.retroreflection, 0.0F, 1.0F);
        number("chatengine_skin_detail", material.skinDetail, 0.0F, 4.0F);
        number("chatengine_skin_sweat", material.skinSweat, 0.0F, 1.0F);
        number("chatengine_eye_iris", material.eyeIris, 0.02F, 0.5F);
        number("chatengine_arm_height", material.armHeightScale, 0.0F, 0.05F);
        if (material.armHeightScale > 0.0F) {
            if (!material.roughnessMap) throw std::runtime_error("ARM relief requires a metallic-roughness map");
            material.displacement = material.roughnessMap;
        }
        constexpr std::string_view fabricKey = "\"chatengine_fabric\"";
        if (const auto key = extras.find(fabricKey); key != std::string_view::npos) {
            const auto value = extras.substr(key + fabricKey.size());
            const auto colon = value.find(':');
            const auto quote = value.find('"', colon == std::string_view::npos ? 0 : colon);
            const auto rest = quote == std::string_view::npos ? std::string_view{} : value.substr(quote);
            using W = Material::Weave;
            for (const auto& [name, weave] : {std::pair{"\"jersey\"", W::jersey}, {"\"rib\"", W::rib},
                     {"\"interlock\"", W::interlock}, {"\"fleece\"", W::fleece}, {"\"twill\"", W::twill},
                     {"\"plain\"", W::plain}, {"\"leather\"", W::leather}}) {
                if (rest.starts_with(name)) { material.weave = weave; }
            }
        }
        number("chatengine_fabric_tile", material.weaveTile, 0.0005F, 0.2F);
        number("chatengine_fabric_detail", material.weaveDetail, 0.0F, 4.0F);
        number("chatengine_cloth_stretch", material.cloth.stretch, 0.05F, 1.0F);
        number("chatengine_cloth_bend", material.cloth.bend, 0.0F, 1.0F);
        number("chatengine_cloth_damping", material.cloth.damping, 0.0F, 0.5F);
        number("chatengine_cloth_drive", material.cloth.drive, 0.0F, 0.5F);
    }
    return material;
}

const cgltf_accessor* namedAttribute(const cgltf_primitive& primitive, std::string_view name) {
    for (size_t index = 0; index < primitive.attributes_count; ++index) {
        if (primitive.attributes[index].name && name == primitive.attributes[index].name) {
            return primitive.attributes[index].data;
        }
    }
    return nullptr;
}

const cgltf_accessor* attribute(const cgltf_primitive& primitive, cgltf_attribute_type type) {
    for (size_t index = 0; index < primitive.attributes_count; ++index) {
        if (primitive.attributes[index].type == type && primitive.attributes[index].index == 0) {
            return primitive.attributes[index].data;
        }
    }
    return nullptr;
}

std::vector<float> floats(const cgltf_accessor* accessor, size_t count, size_t components) {
    if (!accessor) {
        return {};
    }
    if (accessor->count != count || cgltf_num_components(accessor->type) != components) {
        throw std::runtime_error("Invalid glTF mesh attribute layout");
    }
    std::vector<float> result(components * count);
    if (cgltf_accessor_unpack_floats(accessor, result.data(), result.size()) != result.size()
        || !std::ranges::all_of(result, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Could not decode finite glTF mesh attributes");
    }
    return result;
}

// How a primitive's vertices bind to the skinning palette: through its skin's joint list, or rigidly to one
// palette entry for a mesh node that sits inside an animated hierarchy without a skin of its own.
struct Binding {
    const std::vector<uint16_t>* skinPalette = nullptr;
    uint16_t rigidEntry = 0;
};

// Blend shapes of a primitive: standard morph targets (named by the mesh's targetNames) and vector
// attributes called _MORPH_<name>, which exporters that cannot keep shape keys through modifiers write.
std::vector<std::pair<std::string, std::vector<float>>> primitiveMorphs(const cgltf_primitive& primitive,
    const cgltf_mesh* owner, size_t count) {
    std::vector<std::pair<std::string, std::vector<float>>> morphs;
    for (size_t target = 0; target < primitive.targets_count; ++target) {
        for (size_t index = 0; index < primitive.targets[target].attributes_count; ++index) {
            const auto& entry = primitive.targets[target].attributes[index];
            if (entry.type != cgltf_attribute_type_position) { continue; }
            std::string name = owner && target < owner->target_names_count && owner->target_names[target]
                ? owner->target_names[target] : "target" + std::to_string(target);
            morphs.emplace_back(std::move(name), floats(entry.data, count, 3));
        }
    }
    for (size_t index = 0; index < primitive.attributes_count; ++index) {
        const auto& entry = primitive.attributes[index];
        constexpr std::string_view prefix = "_MORPH_";
        if (!entry.name || !std::string_view(entry.name).starts_with(prefix) || cgltf_num_components(entry.data->type) != 3) {
            continue;
        }
        morphs.emplace_back(std::string(entry.name).substr(prefix.size()), floats(entry.data, count, 3));
    }
    return morphs;
}

void appendPrimitive(Mesh& mesh, const cgltf_data& data, const cgltf_primitive& primitive,
    const glm::mat4& model, const Binding* binding = nullptr, const cgltf_mesh* owner = nullptr) {
    if (primitive.type != cgltf_primitive_type_triangles || primitive.has_draco_mesh_compression) {
        throw std::runtime_error("glTF static mesh requires a triangle primitive with plain accessors");
    }
    const auto* positions = attribute(primitive, cgltf_attribute_type_position);
    if (!positions || positions->count == 0 || positions->count > maxVertices - mesh.vertices.size()) {
        throw std::runtime_error("glTF mesh has missing positions or exceeds its vertex budget");
    }
    const size_t count = positions->count;
    const auto position = floats(positions, count, 3);
    const auto normal = floats(attribute(primitive, cgltf_attribute_type_normal), count, 3);
    const auto uv = floats(attribute(primitive, cgltf_attribute_type_texcoord), count, 2);
    const auto tangent = floats(attribute(primitive, cgltf_attribute_type_tangent), count, 4);
    const auto* colors = attribute(primitive, cgltf_attribute_type_color);
    const size_t colorSize = colors ? cgltf_num_components(colors->type) : 4;
    if (colors && colorSize != 3 && colorSize != 4) {
        throw std::runtime_error("glTF vertex colors require three or four components");
    }
    const auto color = floats(colors, count, colorSize);
    std::vector<float> jointValues;
    std::vector<float> weightValues;
    const auto clothValues = floats(namedAttribute(primitive, "_CLOTH_MAX_DISTANCE"), count, 1);
    const auto morphValues = primitiveMorphs(primitive, owner, count);
    std::vector<size_t> morphSlot;  // Mesh morph target per primitive morph.
    for (const auto& [name, values] : morphValues) {
        auto found = std::ranges::find(mesh.morphs, name, &MorphTarget::name);
        if (found == mesh.morphs.end()) {
            mesh.morphs.push_back({name, {}});
            found = mesh.morphs.end() - 1;
        }
        morphSlot.push_back(static_cast<size_t>(found - mesh.morphs.begin()));
    }
    if (binding && binding->skinPalette) {
        const auto* joints = attribute(primitive, cgltf_attribute_type_joints);
        const auto* weights = attribute(primitive, cgltf_attribute_type_weights);
        if (!joints || !weights) { throw std::runtime_error("Skinned glTF primitive lacks JOINTS_0 or WEIGHTS_0"); }
        jointValues.resize(4 * count);
        for (size_t index = 0; index < count; ++index) {
            cgltf_uint values[4]{};
            if (!cgltf_accessor_read_uint(joints, index, values, 4)) { throw std::runtime_error("Could not read glTF joints"); }
            for (int lane = 0; lane < 4; ++lane) { jointValues[4 * index + lane] = static_cast<float>(values[lane]); }
        }
        weightValues = floats(weights, count, 4);
    }
    const size_t indexCount = primitive.indices ? primitive.indices->count : count;
    if (indexCount % 3 != 0 || indexCount > maxIndices - mesh.indices.size()) {
        throw std::runtime_error("glTF mesh exceeds its index budget or has incomplete triangles");
    }
    const auto linear = glm::mat3(model);
    const float determinant = glm::determinant(linear);
    if (std::abs(determinant) < 1.0e-12F || !std::isfinite(determinant)) {
        throw std::runtime_error("glTF node has a singular transform");
    }
    const glm::mat3 normals = glm::inverseTranspose(linear);
    const uint32_t material = primitive.material
        ? static_cast<uint32_t>(primitive.material - data.materials + 1) : 0;
    const uint32_t firstVertex = static_cast<uint32_t>(mesh.vertices.size());
    for (size_t index = 0; index < count; ++index) {
        Vertex vertex{};
        vertex.position = model * glm::vec4(glm::make_vec3(position.data() + 3 * index), 1.0F);
        vertex.normal = normal.empty() ? glm::vec3(0) : normals * glm::make_vec3(normal.data() + 3 * index);
        vertex.uv = uv.empty() ? glm::vec2(0) : glm::make_vec2(uv.data() + 2 * index);
        if (!color.empty()) {
            vertex.color = colorSize == 3 ? glm::vec4(glm::make_vec3(color.data() + 3 * index), 1.0F)
                : glm::make_vec4(color.data() + 4 * index);
        }
        vertex.tangent = glm::vec4(0.0F);
        if (!tangent.empty()) {
            const auto original = glm::make_vec4(tangent.data() + 4 * index);
            vertex.tangent = glm::vec4(linear * glm::vec3(original), original.w * (determinant < 0 ? -1.0F : 1.0F));
        }
        vertex.material = material;
        if (!clothValues.empty()) { vertex.cloth = std::clamp(clothValues[index], 0.0F, 0.5F); }
        for (size_t target = 0; target < morphValues.size(); ++target) {
            const glm::vec3 offset = linear * glm::make_vec3(morphValues[target].second.data() + 3 * index);
            if (glm::dot(offset, offset) < 1e-14F) { continue; }
            if (vertex.morph == UINT32_MAX) { vertex.morph = mesh.morphRows++; }
            mesh.morphs[morphSlot[target]].offsets.emplace_back(vertex.morph, offset);
        }
        if (binding && binding->skinPalette) {
            const auto& palette = *binding->skinPalette;
            glm::vec4 weight = glm::max(glm::make_vec4(weightValues.data() + 4 * index), glm::vec4(0.0F));
            const float total = weight.x + weight.y + weight.z + weight.w;
            weight = total > 1e-6F ? weight / total : glm::vec4(1.0F, 0.0F, 0.0F, 0.0F);
            for (int lane = 0; lane < 4; ++lane) {
                const auto joint = static_cast<size_t>(jointValues[4 * index + lane]);
                if (weight[lane] > 0.0F && joint >= palette.size()) { throw std::runtime_error("glTF vertex names a missing joint"); }
                vertex.joints[lane] = weight[lane] > 0.0F ? palette[joint] : 0;
                vertex.weights[lane] = weight[lane];
            }
        } else if (binding) {
            vertex.joints = glm::u16vec4(binding->rigidEntry, 0, 0, 0);
            vertex.weights = glm::vec4(1.0F, 0.0F, 0.0F, 0.0F);
        }
        mesh.vertices.push_back(vertex);
    }

    std::vector<uint32_t> localIndices(indexCount);
    if (primitive.indices) {
        if (cgltf_accessor_unpack_indices(primitive.indices, localIndices.data(), sizeof(uint32_t), indexCount)
            != indexCount) {
            throw std::runtime_error("Could not decode glTF mesh indices");
        }
    } else {
        for (size_t index = 0; index < indexCount; ++index) {
            localIndices[index] = static_cast<uint32_t>(index);
        }
    }
    for (size_t index = 0; index < indexCount; index += 3) {
        if (determinant < 0) {
            std::swap(localIndices[index + 1], localIndices[index + 2]);
        }
    }
    for (const uint32_t index : localIndices) {
        if (index >= count) {
            throw std::runtime_error("glTF triangle indexes a missing vertex");
        }
        mesh.indices.push_back(firstVertex + index);
    }
}

glm::mat4 nodeWorld(const cgltf_node* node) {
    std::array<float, 16> transform{};
    cgltf_node_transform_world(node, transform.data());
    return glm::make_mat4(transform.data());
}

// Every node of the file, parents first, with its rest TRS; glTF matrices are decomposed.
std::shared_ptr<Skeleton> buildSkeleton(const cgltf_data& data, std::unordered_map<const cgltf_node*, uint32_t>& order) {
    auto skeleton = std::make_shared<Skeleton>();
    std::vector<const cgltf_node*> queue;
    for (size_t index = 0; index < data.nodes_count; ++index) {
        if (!data.nodes[index].parent) { queue.push_back(&data.nodes[index]); }
    }
    for (size_t at = 0; at < queue.size(); ++at) {
        const auto* node = queue[at];
        if (order.contains(node)) { throw std::runtime_error("glTF nodes require an acyclic tree"); }
        order[node] = static_cast<uint32_t>(skeleton->nodes.size());
        SkeletonNode entry;
        entry.name = node->name ? node->name : "";
        entry.parent = node->parent ? static_cast<int32_t>(order.at(node->parent)) : -1;
        std::array<float, 16> local{};
        cgltf_node_transform_local(node, local.data());
        const glm::mat4 matrix = glm::make_mat4(local.data());
        entry.translation = glm::vec3(matrix[3]);
        glm::vec3 axes[3] = {glm::vec3(matrix[0]), glm::vec3(matrix[1]), glm::vec3(matrix[2])};
        entry.scale = {glm::length(axes[0]), glm::length(axes[1]), glm::length(axes[2])};
        if (glm::dot(glm::cross(axes[0], axes[1]), axes[2]) < 0.0F) { entry.scale.x = -entry.scale.x; }
        if (entry.scale.x == 0.0F || entry.scale.y == 0.0F || entry.scale.z == 0.0F) {
            entry.rotation = glm::quat(1.0F, 0.0F, 0.0F, 0.0F);
        } else {
            entry.rotation = glm::normalize(glm::quat_cast(glm::mat3(axes[0] / entry.scale.x, axes[1] / entry.scale.y,
                axes[2] / entry.scale.z)));
        }
        skeleton->nodes.push_back(std::move(entry));
        for (size_t child = 0; child < node->children_count; ++child) { queue.push_back(node->children[child]); }
    }
    return skeleton;
}

std::vector<AnimationClip> loadAnimations(const cgltf_data& data,
    const std::unordered_map<const cgltf_node*, uint32_t>& order) {
    std::vector<AnimationClip> clips;
    for (size_t index = 0; index < data.animations_count; ++index) {
        const auto& source = data.animations[index];
        AnimationClip clip;
        clip.name = source.name ? source.name : "animation" + std::to_string(index);
        for (size_t channelIndex = 0; channelIndex < source.channels_count; ++channelIndex) {
            const auto& channel = source.channels[channelIndex];
            if (!channel.target_node || !channel.sampler) { continue; }
            AnimationChannel output;
            switch (channel.target_path) {
            case cgltf_animation_path_type_translation: output.target = AnimationChannel::Target::translation; break;
            case cgltf_animation_path_type_rotation: output.target = AnimationChannel::Target::rotation; break;
            case cgltf_animation_path_type_scale: output.target = AnimationChannel::Target::scale; break;
            default: continue;  // Morph weights are not animated yet.
            }
            output.node = order.at(channel.target_node);
            const auto& sampler = *channel.sampler;
            output.step = sampler.interpolation == cgltf_interpolation_type_step;
            const bool cubic = sampler.interpolation == cgltf_interpolation_type_cubic_spline;
            const size_t keys = sampler.input->count;
            output.times.resize(keys);
            if (cgltf_accessor_unpack_floats(sampler.input, output.times.data(), keys) != keys) {
                throw std::runtime_error("Could not read glTF animation times");
            }
            const size_t components = output.target == AnimationChannel::Target::rotation ? 4 : 3;
            const size_t stored = sampler.output->count;
            std::vector<float> values(stored * components);
            if (cgltf_num_components(sampler.output->type) != components
                || cgltf_accessor_unpack_floats(sampler.output, values.data(), values.size()) != values.size()
                || stored != keys * (cubic ? 3 : 1)) {
                throw std::runtime_error("Invalid glTF animation values");
            }
            output.values.resize(keys);
            for (size_t key = 0; key < keys; ++key) {
                // Cubic splines store in-tangent, value, out-tangent; the value alone plays as linear.
                const float* value = values.data() + (cubic ? 3 * key + 1 : key) * components;
                output.values[key] = components == 4 ? glm::vec4(value[0], value[1], value[2], value[3])
                    : glm::vec4(value[0], value[1], value[2], 0.0F);
            }
            if (!output.times.empty()) { clip.duration = std::max(clip.duration, output.times.back()); }
            clip.channels.push_back(std::move(output));
        }
        if (!clip.channels.empty()) { clips.push_back(std::move(clip)); }
    }
    return clips;
}

} // namespace

int32_t Skeleton::find(std::string_view name) const {
    for (size_t index = 0; index < nodes.size(); ++index) {
        if (nodes[index].name == name) { return static_cast<int32_t>(index); }
    }
    return -1;
}

Mesh importGltf(const Path& path, GltfImages* sharedImages) {
    const auto source = readFile(path.file, maxInputBytes);
    auto root = path.root;
    cgltf_options options{};
    options.file.read = readBuffer;
    options.file.release = releaseBuffer;
    options.file.user_data = &root;
    cgltf_data* parsed = nullptr;
    const auto parsedResult = cgltf_parse(&options, source.data(), source.size(), &parsed);
    const std::unique_ptr<cgltf_data, decltype(&cgltf_free)> data(parsed, cgltf_free);
    if (parsedResult != cgltf_result_success) {
        throw std::runtime_error("Could not parse glTF document");
    }
    if (data->extensions_required_count != 0) {
        throw std::runtime_error("Unsupported required glTF extension: " + std::string(data->extensions_required[0]));
    }
    for (size_t index = 0; index < data->buffers_count; ++index) {
        if (data->buffers[index].size > maxInputBytes) {
            throw std::runtime_error("glTF buffer exceeds the asset budget");
        }
    }
    const auto filename = utf8(path.file);
    if (cgltf_load_buffers(&options, data.get(), filename.c_str()) != cgltf_result_success
        || cgltf_validate(data.get()) != cgltf_result_success) {
        throw std::runtime_error("Could not resolve or validate glTF buffers");
    }

    Mesh mesh;
    mesh.materials.emplace_back();
    std::array<std::shared_ptr<Image>, 3> layers{};
    const auto manifest = path.file.parent_path() / "surface-layers.json";
    if (std::filesystem::exists(manifest)) {
        const auto bytes = readFile(contained(path.root, manifest), 65536);
        const auto spec = nlohmann::json::parse(reinterpret_cast<const char*>(bytes.data()),
                                                reinterpret_cast<const char*>(bytes.data()) + bytes.size());
        if (spec.at("version") != 1) { throw std::runtime_error("Unknown surface layer manifest version"); }
        const auto prefix = spec.at("prefix").get<std::string>();
        if (!prefix.empty() && utf8(path.file.filename()).starts_with(prefix)) {
            const auto files = spec.at("images").get<std::array<std::string,3>>();
            for (size_t i = 0; i < files.size(); ++i) {
                auto uri = files[i];
                cgltf_image image{};
                image.uri = uri.data();
                layers[i] = loadImage(path, image, sharedImages);
            }
        }
    }
    std::unordered_map<const cgltf_image*, std::shared_ptr<Image>> imageCache;
    for (size_t index = 0; index < data->materials_count; ++index) {
        mesh.materials.push_back(loadMaterial(path, data->materials[index], imageCache, sharedImages));
        mesh.materials.back().surfaceLayers = layers;
        const auto& authored = data->materials[index];
        const std::pair<bool, const char*> features[] = {
            {authored.clearcoat.clearcoat_texture.texture != nullptr, "clearcoatTexture"},
            {authored.clearcoat.clearcoat_normal_texture.texture != nullptr, "clearcoatNormalTexture"},
            {authored.sheen.sheen_color_texture.texture != nullptr, "sheenColorTexture"},
            {static_cast<bool>(authored.has_transmission), "KHR_materials_transmission"},
            {static_cast<bool>(authored.has_volume), "KHR_materials_volume"},
            {static_cast<bool>(authored.has_iridescence), "KHR_materials_iridescence"},
            {static_cast<bool>(authored.has_anisotropy), "KHR_materials_anisotropy"}};
        for (const auto& [present, name] : features) {
            if (present && std::ranges::find(mesh.unsupportedMaterialFeatures, name)
                    == mesh.unsupportedMaterialFeatures.end()) {
                mesh.unsupportedMaterialFeatures.emplace_back(name);
            }
        }
    }

    // Skinned files keep their node hierarchy: vertices stay in bind pose and bind to a palette.
    std::unordered_map<const cgltf_node*, uint32_t> order;
    std::shared_ptr<Skeleton> skeleton;
    std::vector<std::vector<uint16_t>> skinPalettes;
    std::unordered_map<const cgltf_node*, uint16_t> rigidEntries;
    if (data->skins_count > 0) {
        skeleton = buildSkeleton(*data, order);
        for (size_t index = 0; index < data->skins_count; ++index) {
            const auto& skin = data->skins[index];
            std::vector<float> matrices(16 * skin.joints_count);
            if (skin.inverse_bind_matrices
                && cgltf_accessor_unpack_floats(skin.inverse_bind_matrices, matrices.data(), matrices.size()) != matrices.size()) {
                throw std::runtime_error("Could not read glTF inverse bind matrices");
            }
            auto& palette = skinPalettes.emplace_back();
            for (size_t joint = 0; joint < skin.joints_count; ++joint) {
                if (skeleton->paletteNodes.size() >= 65535) { throw std::runtime_error("glTF skin has too many joints"); }
                palette.push_back(static_cast<uint16_t>(skeleton->paletteNodes.size()));
                skeleton->paletteNodes.push_back(order.at(skin.joints[joint]));
                skeleton->inverseBind.push_back(skin.inverse_bind_matrices ? glm::make_mat4(matrices.data() + 16 * joint)
                    : glm::mat4(1.0F));
            }
        }
        mesh.animations = loadAnimations(*data, order);
    }
    std::vector<const cgltf_node*> pending;
    if (const auto* scene = data->scene ? data->scene : (data->scenes_count ? data->scenes : nullptr)) {
        for (size_t index = 0; index < scene->nodes_count; ++index) {
            pending.push_back(scene->nodes[index]);
        }
    } else {
        for (size_t index = 0; index < data->nodes_count; ++index) {
            if (!data->nodes[index].parent) {
                pending.push_back(&data->nodes[index]);
            }
        }
    }
    std::unordered_set<const cgltf_node*> visited;
    while (!pending.empty()) {
        const auto* node = pending.back();
        pending.pop_back();
        if (!visited.insert(node).second) {
            throw std::runtime_error("glTF scene nodes require an acyclic tree");
        }
        if (node->mesh && skeleton) {
            // glTF ignores a skinned mesh node's own transform; its joints place it.
            Binding binding;
            glm::mat4 model(1.0F);
            if (node->skin) {
                binding.skinPalette = &skinPalettes.at(static_cast<size_t>(node->skin - data->skins));
            } else {
                model = nodeWorld(node);
                auto [entry, added] = rigidEntries.try_emplace(node, static_cast<uint16_t>(skeleton->paletteNodes.size()));
                if (added) {
                    skeleton->paletteNodes.push_back(order.at(node));
                    skeleton->inverseBind.push_back(glm::inverse(model));
                }
                binding.rigidEntry = entry->second;
            }
            for (size_t index = 0; index < node->mesh->primitives_count; ++index) {
                appendPrimitive(mesh, *data, node->mesh->primitives[index], model, &binding, node->mesh);
            }
        } else if (node->mesh) {
            const auto model = nodeWorld(node);
            for (size_t index = 0; index < node->mesh->primitives_count; ++index) {
                appendPrimitive(mesh, *data, node->mesh->primitives[index], model, nullptr, node->mesh);
            }
        }
        for (size_t index = 0; index < node->children_count; ++index) {
            pending.push_back(node->children[index]);
        }
    }
    if (mesh.indices.empty()) {
        throw std::runtime_error("glTF scene has no indexed triangle geometry");
    }
    if (std::any_of(mesh.materials.begin(), mesh.materials.end(), [](const auto& m) {
            return m.surface == Material::Surface::glass;
        })) {
        bool ordinary = false;
        for (const auto i : mesh.indices) {
            if (mesh.materials.at(mesh.vertices.at(i).material).surface == Material::Surface::glass) {
                mesh.glassOnly = true;
            } else { ordinary = true; }
        }
        if (mesh.glassOnly && (ordinary || skeleton)) {
            throw std::runtime_error("Export chatengine_surface glass as a separate static mesh");
        }
    }
    mesh.skeleton = std::move(skeleton);
    return mesh;
}

} // namespace engine::assets

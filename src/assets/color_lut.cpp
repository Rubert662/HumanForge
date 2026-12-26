#include "assets/assets.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace engine::assets {
namespace {

std::string_view takeWord(std::string_view& line) {
    constexpr std::string_view space = " \t\r";
    const auto first = line.find_first_not_of(space);
    if (first == std::string_view::npos) {
        line = {};
        return {};
    }
    line.remove_prefix(first);
    const auto length = line.find_first_of(space);
    const auto word = line.substr(0, length);
    line.remove_prefix(word.size());
    return word;
}

template<typename Number>
Number parseNumber(std::string_view token) {
    if (token.starts_with('+')) { token.remove_prefix(1); }
    Number value{};
    if (token.empty()) { throw std::invalid_argument("Expected a number"); }
    const auto end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value)) {
        throw std::invalid_argument("Expected a finite number");
    }
    return value;
}

glm::vec3 readTriple(std::string_view first, std::string_view& line) {
    const auto second = takeWord(line);
    const auto third = takeWord(line);
    return {parseNumber<float>(first), parseNumber<float>(second), parseNumber<float>(third)};
}

ColorLut readCube(const Path& path) {
    const auto bytes = readFile(path.file, 16 * 1024 * 1024);
    if (bytes.empty()) { throw std::invalid_argument("Empty .cube file"); }
    std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (text.starts_with("\xEF\xBB\xBF")) { text.remove_prefix(3); }
    ColorLut lut;
    size_t sampleCount = 0;
    size_t lineNumber = 0;
    while (!text.empty()) {
        ++lineNumber;
        const auto newline = text.find('\n');
        auto line = text.substr(0, newline);
        text.remove_prefix(newline == std::string_view::npos ? text.size() : newline + 1);
        line = line.substr(0, line.find('#'));
        const auto first = takeWord(line);
        if (first.empty() || first == "TITLE") { continue; }
        try {
            if (first == "LUT_3D_SIZE") {
                const auto size = parseNumber<uint32_t>(takeWord(line));
                if (lut.size != 0 || size < 2 || size > 65) {
                    throw std::invalid_argument("Expected one LUT_3D_SIZE from 2 to 65");
                }
                lut.size = size;
                sampleCount = static_cast<size_t>(size) * size * size;
                lut.samples.reserve(sampleCount);
            } else if (first == "DOMAIN_MIN" || first == "DOMAIN_MAX") {
                const auto component = takeWord(line);
                auto& domain = first == "DOMAIN_MIN" ? lut.domainMin : lut.domainMax;
                domain = readTriple(component, line);
            } else if (first == "LUT_3D_INPUT_RANGE") {
                lut.domainMin = glm::vec3(parseNumber<float>(takeWord(line)));
                lut.domainMax = glm::vec3(parseNumber<float>(takeWord(line)));
            } else {
                if (lut.samples.size() >= sampleCount) {
                    throw std::invalid_argument("Unexpected data or unsupported LUT type");
                }
                const auto sample = readTriple(first, line);
                for (glm::length_t channel = 0; channel < 3; ++channel) {
                    if (std::abs(sample[channel]) > 65504.0F) {
                        throw std::invalid_argument("RGB sample is outside the 16-bit float range");
                    }
                }
                lut.samples.push_back(sample);
            }
            if (!takeWord(line).empty()) { throw std::invalid_argument("Unexpected trailing fields"); }
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument("Invalid .cube at line " + std::to_string(lineNumber) + ": " + error.what());
        }
    }
    if (sampleCount == 0 || lut.samples.size() != sampleCount) {
        throw std::invalid_argument("The .cube sample count must match LUT_3D_SIZE cubed");
    }
    for (glm::length_t channel = 0; channel < 3; ++channel) {
        const float width = lut.domainMax[channel] - lut.domainMin[channel];
        if (width <= 0.0F || !std::isfinite(width) || !std::isfinite(1.0F / width)) {
            throw std::invalid_argument("The .cube input range must have finite positive width in every channel");
        }
    }
    return lut;
}

} // namespace

std::shared_ptr<const ColorLut> Store::colorLut(const std::string& id, bool refresh) {
    if (!refresh) {
        if (const auto found = colorLuts_.find(id); found != colorLuts_.end()) { return found->second; }
    }
    const auto path = mounts_.resolve(id);
    const auto lut = std::make_shared<const ColorLut>(readCube(path));
    colorLuts_.insert_or_assign(id, lut);
    return lut;
}

} // namespace engine::assets

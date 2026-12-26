#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace engine::script {

struct Source {
    std::string code;
    std::string name;
};

class Script {
public:
    Script(std::string_view source, std::string_view name);
    explicit Script(std::span<const Source> sources);
    ~Script();
    Script(const Script&) = delete;
    Script& operator=(const Script&) = delete;

    nlohmann::json update(const nlohmann::json& snapshot);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace engine::script

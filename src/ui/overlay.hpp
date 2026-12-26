#pragma once

#include "ui/draw_list.hpp"

#include <nlohmann/json.hpp>

namespace engine::ui {

struct Input {
    int x = 0;
    int y = 0;
    bool pointer = false;
    bool next = false;
    bool previous = false;
    bool confirm = false;
    bool cancel = false;
    bool up = false;
    bool down = false;
    std::string keys;  // Those of the keys the game asked for (runtime::Game::uiKeys) that are down.
    float wheel = 0.0F;  // Mouse wheel steps since the last update, up positive.
};

struct Update {
    const DrawList& draws;
    std::string action;
};

class Overlay {
public:
    Overlay(assets::Path page, const std::filesystem::path& fontDirectory);
    ~Overlay();
    Overlay(const Overlay&) = delete;
    Overlay& operator=(const Overlay&) = delete;
    // Pictures are unpacked beside the frames and show once they are ready. wait: be sure this frame has them all.
    Update update(int width, int height, const nlohmann::json& state, const Input& input = {}, bool wait = false,
        const nlohmann::json* game = nullptr);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace engine::ui

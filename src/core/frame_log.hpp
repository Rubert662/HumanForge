#pragma once

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <string_view>

namespace engine::core {

// For finding stalls: ENGINE_FRAMES=file writes one line for every frame, with the milliseconds spent since the last mark at each
// mark, and whatever values were noted. Only the thread that draws may use it. Costs nothing when off.
class FrameLog {
public:
    static FrameLog& get() { static FrameLog log; return log; }
    bool on() const { return out_.is_open(); }
    void mark(std::string_view name) {
        if (!on()) { return; }
        const auto now = std::chrono::steady_clock::now();
        parts_[std::string(name)] += std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
    }
    void note(std::string_view name, double value) { if (on()) { parts_[std::string(name)] = value; } }
    // Inside a part: how long one thing took, by kind, and by name when it was long.
    void span(std::string_view kind, std::string_view what, double milliseconds) {
        parts_["- " + std::string(kind)] += milliseconds;
        if (milliseconds > 4.0) { long_ += std::string(kind) + " " + std::string(what) + " " + std::to_string(static_cast<int>(milliseconds)) + "; "; }
    }
    void next() {
        if (!on()) { return; }
        const auto now = std::chrono::steady_clock::now();
        out_ << "{\"at\":" << std::chrono::duration<double>(now - began_).count() << ",\"ms\":" << std::chrono::duration<double, std::milli>(now - frame_).count();
        for (const auto& [name, value] : parts_) { out_ << ",\"" << name << "\":" << value; }
        for (char& c : long_) { if (c == '"' || c == '\\' || c == '\n') { c = '/'; } }
        if (!long_.empty()) { out_ << ",\"long\":\"" << long_ << "\""; long_.clear(); }
        out_ << "}" << std::endl;
        parts_.clear();
        frame_ = last_ = now;
    }

private:
    FrameLog() {
#ifdef _WIN32
        char* found = nullptr;
        size_t length = 0;
        if (_dupenv_s(&found, &length, "ENGINE_FRAMES") == 0 && found) { out_.open(found); }
        std::free(found);
#else
        if (const char* found = std::getenv("ENGINE_FRAMES")) { out_.open(found); }
#endif
    }
    std::ofstream out_;
    std::string long_;
    std::map<std::string, double> parts_;
    std::chrono::steady_clock::time_point began_ = std::chrono::steady_clock::now(), frame_ = began_, last_ = began_;
};

inline void frameMark(std::string_view name) { FrameLog::get().mark(name); }

struct FrameSpan {
    std::string_view kind;
    std::string what;
    std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
    explicit FrameSpan(std::string_view k, std::string_view w = {}) : kind(k) { if (FrameLog::get().on()) { what = w; } }
    ~FrameSpan() {
        if (FrameLog::get().on()) { FrameLog::get().span(kind, what, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count()); }
    }
    FrameSpan(const FrameSpan&) = delete;
    FrameSpan& operator=(const FrameSpan&) = delete;
};

} // namespace engine::core

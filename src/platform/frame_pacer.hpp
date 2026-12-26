#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>

namespace engine::platform {

// Experimental frame pacing for windowed play. Instead of capping the frame rate, the pacer schedules the
// start of every frame against the display's real vblank so each frame stays on screen for the same number
// of refreshes. It only paces at the refresh rate or an exact fraction of it (144, 72, 48 on a 144 Hz
// display), starts each frame as late as its measured cost allows to keep input latency low, and tells the
// game exactly how much display time each frame stands for.
enum class PacingMode {
    off,       // Run as fast as the swapchain allows (the default).
    display,   // Every refresh.
    adaptive,  // The fastest even fraction of the refresh rate the frame cost sustains, with hysteresis.
    fixed,     // A requested rate, snapped to the nearest even fraction of the refresh rate.
};

struct PacingOptions {
    PacingMode mode = PacingMode::off;
    double requestedHz = 0.0;       // For fixed.
    double minimumHz = 30.0;        // Adaptive never paces slower than this.
    double fallbackRefreshHz = 60.0;  // Used when the compositor cannot report display timing.
};

// Parses "off", "display", "adaptive" or a rate in Hz such as "72".
PacingOptions parsePacing(std::string_view text);

struct PacingReport {
    bool enabled = false;
    double refreshHz = 0.0;
    double targetHz = 0.0;
    uint32_t divisor = 1;            // Refreshes per frame.
    uint64_t frames = 0;
    uint64_t missed = 0;             // Frames that started too late to make their vblank.
    uint32_t divisorChanges = 0;     // Adaptive steps.
    double intervalP50Ms = 0.0;      // Measured frame-start intervals.
    double intervalP99Ms = 0.0;
    double jitterP99Ms = 0.0;        // Distance of a frame start from its schedule.
    double workP95Ms = 0.0;          // Estimated frame cost the schedule allows for.
    double inputAgeP50Ms = 0.0;      // From reading input to the vblank that shows the frame.
    bool vblankLocked = false;       // Whether display timing came from the compositor.
};

class FramePacer {
public:
    explicit FramePacer(PacingOptions options);
    ~FramePacer();
    FramePacer(const FramePacer&) = delete;
    FramePacer& operator=(const FramePacer&) = delete;

    bool enabled() const { return options_.mode != PacingMode::off; }

    // Waits until the scheduled start of the next frame. Returns the display time, in seconds, this frame
    // stands for: a whole number of refresh periods, more than one after a missed vblank.
    double beginFrame();
    // Call once the frame has been submitted. gpuMs is the GPU time of a recent frame (zero if unknown);
    // blockedMs is how long the frame waited on the GPU or the swapchain, which is not part of its cost.
    void endFrame(double gpuMs, double blockedMs = 0.0);

    // GPU milliseconds that hold an even fraction of the refresh rate no slower than `slowestHz`, or the display's own
    // rate if that is slower: 60 of 179 Hz, 72 of 144.
    double steadyBudgetMs(double slowestHz = 57.0) const;

    PacingReport report() const;
    std::string describe() const;

private:
    using Clock = std::chrono::steady_clock;

    void refreshDisplayTiming(Clock::time_point now);
    void chooseDivisor();
    void waitUntil(Clock::time_point deadline) const;
    double workEstimateSeconds() const;    // CPU plus GPU: how early a frame must start before its vblank.
    double usualWorkSeconds() const;       // The middle frame's CPU plus GPU, without slack.
    double throughputSeconds() const;      // The slower of CPU and GPU: the shortest sustainable interval.

    PacingOptions options_;
    void* timer_ = nullptr;           // Windows high-resolution waitable timer.
    double period_ = 1.0 / 60.0;      // Seconds per refresh.
    Clock::time_point vblank_{};      // A recent vblank, as steady_clock time.
    Clock::time_point lastTimingQuery_{};
    bool vblankLocked_ = false;
    uint32_t divisor_ = 1;
    Clock::time_point target_{};      // The vblank the current frame should be shown at.
    Clock::time_point frameStart_{};
    Clock::time_point scheduledStart_{};
    bool started_ = false;
    uint64_t frames_ = 0;
    uint64_t missed_ = 0;
    uint32_t divisorChanges_ = 0;
    uint32_t calmFrames_ = 0;
    std::deque<double> work_;         // Seconds, recent frames: CPU plus GPU.
    std::deque<double> cpu_;          // Seconds of CPU work, recent frames.
    std::deque<double> gpu_;          // Seconds of GPU work, recent frames.
    std::deque<bool> recentMisses_;
    std::deque<double> intervals_;    // Milliseconds between frame starts.
    std::deque<double> jitter_;       // Milliseconds from the scheduled start.
    std::deque<double> inputAge_;     // Milliseconds from frame start to its vblank.
};

} // namespace engine::platform

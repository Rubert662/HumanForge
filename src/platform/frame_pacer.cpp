#include "platform/frame_pacer.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dwmapi.h>
#endif

namespace engine::platform {
namespace {

using Seconds = std::chrono::duration<double>;

constexpr size_t historyLength = 600;
constexpr size_t workWindow = 90;
constexpr size_t missWindow = 30;
// Slack kept between the estimated end of a frame and its vblank.
constexpr double fixedMargin = 0.0010;
constexpr double periodMargin = 0.10;
constexpr uint64_t warmupFrames = 10;
constexpr size_t decisionSamples = 20;

template <typename T>
void push(std::deque<T>& values, T value, size_t limit) {
    values.push_back(value);
    while (values.size() > limit) { values.pop_front(); }
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) { return 0.0; }
    std::ranges::sort(values);
    const auto index = static_cast<size_t>(std::round(fraction * static_cast<double>(values.size() - 1)));
    return values[std::min(index, values.size() - 1)];
}

std::chrono::steady_clock::duration toDuration(double seconds) {
    return std::chrono::duration_cast<std::chrono::steady_clock::duration>(Seconds(seconds));
}

} // namespace

PacingOptions parsePacing(std::string_view text) {
    PacingOptions options;
    if (text == "off") { return options; }
    if (text == "display") { options.mode = PacingMode::display; return options; }
    if (text == "adaptive") { options.mode = PacingMode::adaptive; return options; }
    double hz = 0.0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), hz);
    if (error != std::errc{} || end != text.data() + text.size() || !(hz >= 10.0 && hz <= 1000.0)) {
        throw std::invalid_argument("--pacing expects off, display, adaptive, or a rate from 10 to 1000 Hz");
    }
    options.mode = PacingMode::fixed;
    options.requestedHz = hz;
    return options;
}

FramePacer::FramePacer(PacingOptions options) : options_(options) {
    period_ = 1.0 / std::max(options_.fallbackRefreshHz, 1.0);
#ifdef _WIN32
    if (enabled()) {
        // A high-resolution timer sleeps to within a fraction of a millisecond without raising the
        // system-wide timer frequency; older Windows falls back to a normal timer plus a longer spin.
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!timer_) { timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS); }
    }
#endif
    refreshDisplayTiming(Clock::now());
    chooseDivisor();
}

FramePacer::~FramePacer() {
#ifdef _WIN32
    if (timer_) { CloseHandle(static_cast<HANDLE>(timer_)); }
#endif
}

void FramePacer::refreshDisplayTiming(Clock::time_point now) {
    if (vblankLocked_ && now - lastTimingQuery_ < std::chrono::milliseconds(500)) { return; }
    lastTimingQuery_ = now;
#ifdef _WIN32
    // The compositor knows the real refresh period (143.98 Hz, not 144) and when the last vblank happened.
    DWM_TIMING_INFO info{};
    info.cbSize = sizeof(info);
    LARGE_INTEGER frequency{};
    LARGE_INTEGER counter{};
    if (SUCCEEDED(DwmGetCompositionTimingInfo(nullptr, &info)) && info.qpcRefreshPeriod > 0
        && QueryPerformanceFrequency(&frequency) && QueryPerformanceCounter(&counter)) {
        const auto steadyNow = Clock::now();
        const double ticks = static_cast<double>(frequency.QuadPart);
        const double period = static_cast<double>(info.qpcRefreshPeriod) / ticks;
        if (period > 0.001 && period < 0.1) {
            period_ = period;
            const double sinceVblank = static_cast<double>(static_cast<int64_t>(counter.QuadPart)
                - static_cast<int64_t>(info.qpcVBlank)) / ticks;
            vblank_ = steadyNow - toDuration(sinceVblank);
            vblankLocked_ = true;
            if (started_) {
                // Keep the current target on the (possibly drifted) vblank grid.
                const double offset = Seconds(target_ - vblank_).count() / period_;
                target_ = vblank_ + toDuration(std::round(offset) * period_);
            }
            return;
        }
    }
#endif
    if (!vblankLocked_) { vblank_ = now; }
}

void FramePacer::chooseDivisor() {
    const double refreshHz = 1.0 / period_;
    const auto slowest = std::max<uint32_t>(1, static_cast<uint32_t>(std::floor(refreshHz / options_.minimumHz + 1e-6)));
    const auto previous = divisor_;
    switch (options_.mode) {
    case PacingMode::off:
    case PacingMode::display:
        divisor_ = 1;
        break;
    case PacingMode::fixed: {
        // Only whole numbers of refreshes per frame keep every frame on screen equally long.
        uint32_t best = 1;
        for (uint32_t n = 1; n <= 16; ++n) {
            if (std::abs(refreshHz / n - options_.requestedHz) < std::abs(refreshHz / best - options_.requestedHz)) {
                best = n;
            }
        }
        divisor_ = best;
        break;
    }
    case PacingMode::adaptive: {
        // CPU and GPU overlap (the CPU builds the next frame while the GPU draws this one), so a rate is
        // sustainable when the slower of the two fits the interval; their sum only sets how early frames start.
        const double work = throughputSeconds() + fixedMargin + periodMargin * period_;
        const auto misses = std::ranges::count(recentMisses_, true);
        const double interval = divisor_ * period_;
        // Misses only justify a slower rate when the frames are close to the budget; a one-off stall (a shader
        // compile, a streaming hitch) would miss at any rate, and stepping down for it would only cost smoothness.
        if (cpu_.size() < decisionSamples) {
            // Loading and shader warm-up say nothing about the steady cost; decide from clean samples only.
        } else if (divisor_ < slowest && (work > interval || (misses >= 3 && work > 0.8 * interval))) {
            // Go straight to the fastest rate the measured cost fits, rather than trying each rate on the way.
            ++divisor_;
            while (divisor_ < slowest && work > divisor_ * period_) { ++divisor_; }
            calmFrames_ = 0;
            recentMisses_.clear();
        } else if (divisor_ > 1 && work < 0.94 * (divisor_ - 1) * period_) {
            // Step back up only after two seconds of comfortable headroom, so the rate does not flutter.
            if (++calmFrames_ >= static_cast<uint32_t>(2.0 * refreshHz / divisor_)) {
                --divisor_;
                calmFrames_ = 0;
            }
        } else {
            calmFrames_ = 0;
        }
        break;
    }
    }
    if (frames_ > 0 && divisor_ != previous) { ++divisorChanges_; }
}

double FramePacer::steadyBudgetMs(double slowestHz) const {
    const double refreshes = std::max(1.0, std::floor(1.0 / (period_ * slowestHz)));
    return 1000.0 * std::max(0.004, (refreshes - periodMargin) * period_ - fixedMargin - 0.0005);
}

double FramePacer::workEstimateSeconds() const {
    if (work_.empty()) { return 0.25 * period_; }
    const auto start = work_.size() > workWindow ? work_.end() - static_cast<std::ptrdiff_t>(workWindow) : work_.begin();
    return std::max(0.0005, percentile(std::vector<double>(start, work_.end()), 0.95));
}

double FramePacer::usualWorkSeconds() const {
    if (work_.empty()) { return 0.25 * period_; }
    const auto start = work_.size() > workWindow ? work_.end() - static_cast<std::ptrdiff_t>(workWindow) : work_.begin();
    return percentile(std::vector<double>(start, work_.end()), 0.5);
}

double FramePacer::throughputSeconds() const {
    const auto recent = [](const std::deque<double>& values) {
        const auto start = values.size() > workWindow ? values.end() - static_cast<std::ptrdiff_t>(workWindow) : values.begin();
        return percentile(std::vector<double>(start, values.end()), 0.95);
    };
    if (cpu_.empty()) { return 0.25 * period_; }
    return std::max({0.0005, recent(cpu_), recent(gpu_)});
}

void FramePacer::waitUntil(Clock::time_point deadline) const {
    for (;;) {
        const auto remaining = Seconds(deadline - Clock::now()).count();
        if (remaining <= 0.0) { return; }
#ifdef _WIN32
        if (timer_ && remaining > 0.0015) {
            // Sleep to about a millisecond early, then spin the rest for sub-millisecond accuracy.
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>((remaining - 0.0010) * 1e7);
            if (SetWaitableTimerEx(static_cast<HANDLE>(timer_), &due, 0, nullptr, nullptr, nullptr, 0)) {
                WaitForSingleObject(static_cast<HANDLE>(timer_), INFINITE);
                continue;
            }
        }
        if (remaining > 0.002) { Sleep(1); continue; }
        YieldProcessor();
#else
        if (remaining > 0.002) {
            std::this_thread::sleep_for(Seconds(remaining - 0.0015));
        } else {
            std::this_thread::yield();
        }
#endif
    }
}

double FramePacer::beginFrame() {
    if (!enabled()) { return 0.0; }
    auto now = Clock::now();
    refreshDisplayTiming(now);
    const double budget = workEstimateSeconds() + fixedMargin + periodMargin * period_;
    const auto interval = toDuration(divisor_ * period_);
    const auto previousTarget = target_;
    if (!started_) {
        // First frame: the first vblank on the grid far enough ahead to finish in time.
        const double offset = std::ceil(Seconds(now + toDuration(budget) - vblank_).count() / period_);
        target_ = vblank_ + toDuration(offset * period_);
    } else {
        target_ += interval;
    }
    bool late = false;
    // The slack in the budget is there to be used: a frame that starts a little late usually still makes its vblank.
    const double needed = std::min(budget, usualWorkSeconds());
    while (target_ - toDuration(needed) < now) {
        // Too late to make this vblank: skip whole frame intervals, which keeps the cadence's phase.
        target_ += interval;
        late = true;
    }
    if (late && started_ && frames_ >= warmupFrames) { ++missed_; }
    push(recentMisses_, late && started_, missWindow);
    // Start as late as the frame's cost allows: input is read just before the frame is built.
    scheduledStart_ = target_ - toDuration(budget);
    waitUntil(scheduledStart_);
    now = Clock::now();
    // Statistics skip the first frames, which include loading and shader warm-up.
    if (started_ && frames_ >= warmupFrames) {
        push(intervals_, std::chrono::duration<double, std::milli>(now - frameStart_).count(), historyLength);
        push(jitter_, std::chrono::duration<double, std::milli>(now - scheduledStart_).count(), historyLength);
    }
    frameStart_ = now;
    if (frames_ >= warmupFrames) {
        push(inputAge_, std::chrono::duration<double, std::milli>(target_ - now).count(), historyLength);
    }
    const double displaySeconds = started_ ? Seconds(target_ - previousTarget).count() : divisor_ * period_;
    started_ = true;
    return displaySeconds;
}

void FramePacer::endFrame(double gpuMs, double blockedMs) {
    if (!enabled() || !started_) { return; }
    // A frame must be built on the CPU and then drawn on the GPU before its vblank, so the cost to schedule for
    // is the CPU time actually worked (waits excluded) plus the GPU time.
    const double cpu = std::max(0.0, Seconds(Clock::now() - frameStart_).count() - std::max(blockedMs, 0.0) / 1000.0);
    const double cost = cpu + std::max(gpuMs, 0.0) / 1000.0;
    if (cost > 0.25) {
        // A load or a stall, not the frame's real cost: start the estimate again rather than plan around it.
        work_.clear();
        cpu_.clear();
        gpu_.clear();
        return;
    }
    if (frames_ == warmupFrames) {
        // Forget warm-up costs so they cannot hold the schedule or the rate back.
        work_.clear();
        cpu_.clear();
        gpu_.clear();
    }
    push(work_, cost, historyLength);
    push(cpu_, cpu, historyLength);
    push(gpu_, std::max(gpuMs, 0.0) / 1000.0, historyLength);
    ++frames_;
    chooseDivisor();
}

PacingReport FramePacer::report() const {
    PacingReport result;
    result.enabled = enabled();
    result.refreshHz = 1.0 / period_;
    result.divisor = divisor_;
    result.targetHz = result.refreshHz / divisor_;
    result.frames = frames_;
    result.missed = missed_;
    result.divisorChanges = divisorChanges_;
    const std::vector<double> intervals(intervals_.begin(), intervals_.end());
    result.intervalP50Ms = percentile(intervals, 0.50);
    result.intervalP99Ms = percentile(intervals, 0.99);
    result.jitterP99Ms = percentile(std::vector<double>(jitter_.begin(), jitter_.end()), 0.99);
    result.workP95Ms = workEstimateSeconds() * 1000.0;
    result.inputAgeP50Ms = percentile(std::vector<double>(inputAge_.begin(), inputAge_.end()), 0.50);
    result.vblankLocked = vblankLocked_;
    return result;
}

std::string FramePacer::describe() const {
    if (!enabled()) { return "Frame pacing off"; }
    const auto r = report();
    std::ostringstream text;
    text.precision(4);
    text << "Frame pacing "
         << (options_.mode == PacingMode::adaptive ? "adaptive" : options_.mode == PacingMode::display ? "display" : "fixed")
         << " at " << r.targetHz << " Hz (" << r.refreshHz << " Hz display / " << r.divisor << ")"
         << (r.vblankLocked ? ", vblank-locked" : ", no compositor timing");
    if (options_.mode == PacingMode::fixed && std::abs(r.targetHz - options_.requestedHz) > 0.5) {
        text << "; " << options_.requestedHz << " Hz is not an even fraction of the display rate";
    }
    return text.str();
}

} // namespace engine::platform

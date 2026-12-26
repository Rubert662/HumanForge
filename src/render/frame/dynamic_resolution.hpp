#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace engine::render {

// Picks the share of the output resolution to render at so that the GPU keeps within a time budget. Temporal
// upscaling hides the steps, but each one restarts some caches, so it lowers the resolution quickly when the
// budget is broken and raises it only after a calm stretch that leaves room for the next step.
class DynamicResolution {
public:
    static constexpr std::array<float, 6> steps{1.0F, 0.85F, 0.75F, 0.67F, 0.59F, 0.5F};

    // Call once per new measurement. Returns the share to use from now on.
    float update(double gpuMs, double budgetMs) {
        if (settle_ > 0) {  // Frames in flight were still drawn at the old size.
            --settle_;
            return share();
        }
        average_ = average_ <= 0.0 ? gpuMs : average_ + (gpuMs - average_) * 0.15;
        over_ = gpuMs > budgetMs ? over_ + 1 : 0;
        calm_ = average_ < budgetMs * 0.97 ? calm_ + 1 : 0;
        if (over_ >= 4 && step_ + 1 < steps.size()) {
            // As far down as the overrun asks, two steps at most. Part of the cost does not follow the pixels.
            change(average_ * costShare(step_ + 1) > budgetMs && step_ + 2 < steps.size() ? step_ + 2 : step_ + 1);
        } else if (calm_ >= 90 && step_ > 0 && average_ / costShare(step_, step_ - 1) < budgetMs * 0.92) {
            change(step_ - 1);
        }
        return share();
    }
    float share() const { return steps[step_]; }

private:
    // The expected cost at `to` as a share of the cost at `from`, with three quarters of it following the pixels.
    static double costShare(size_t to, size_t from) {
        const double ratio = static_cast<double>(steps[to]) / static_cast<double>(steps[from]);
        return 0.25 + 0.75 * ratio * ratio;
    }
    double costShare(size_t to) const { return costShare(to, step_); }
    void change(size_t step) {
        step_ = step;
        settle_ = 4;
        average_ = 0.0;
        over_ = calm_ = 0;
    }

    size_t step_ = 0;
    int settle_ = 0;
    int over_ = 0;
    int calm_ = 0;
    double average_ = 0.0;
};

} // namespace engine::render

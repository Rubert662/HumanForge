#pragma once

#include "human/hair.hpp"
#include "human/shapes.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace engine::human {

// What is soft on a body lags behind its bones and settles again: chest, seat, belly, thighs and long hair. Small springs on the
// skeleton, cheap enough for everybody. Step it once a tick after the pose is known, then add it to what flex() gives.
class Soft {
public:
    // How much each part gives, from the body's own build: fat swings, muscle and firm clothes hold.
    struct Give { float chest = 0.3F, seat = 0.3F, belly = 0.2F, thigh = 0.2F;
        float pace = 1, calm = 1;                        // Heavy and slack swings slower and longer; lean and firm is quick and soon at rest.
        float hairPace = 1, hairCalm = 1, hairFar = 1;   // Long hair is a longer pendulum; curls and locs spring or weigh.
    };
    static Give give(const Shape& s, const HairLook& h) {
        Give g = give(s); const float fat = std::clamp(s.weight, 0.0F, 1.0F), old = std::clamp((s.years - 35) / 45, 0.0F, 1.0F), firm = std::clamp(s.muscle, 0.0F, 1.0F);
        g.pace = std::clamp(1.12F - 0.42F * (fat - 0.35F) - 0.16F * old + 0.22F * (firm - 0.5F), 0.70F, 1.30F); g.calm = std::clamp(1.05F - 0.45F * (fat - 0.4F) - 0.20F * old + 0.40F * (firm - 0.5F), 0.65F, 1.45F);
        g.belly += 0.10F * old; g.seat *= 1 + 0.15F * old;
        const int style = int(h.style + 0.5F); const float length = std::clamp(h.length, 0.15F, 0.85F), curl = std::clamp(h.curl, 0.0F, 1.0F);
        g.hairPace = std::clamp(std::sqrt(0.45F / length), 0.72F, 1.55F) * (1 + 0.35F * curl); g.hairCalm = 1 + 0.6F * curl + 0.3F * h.volume; g.hairFar = 1 - 0.45F * curl;
        if (style == HairLook::tail || style == HairLook::tails || style == HairLook::half) { g.hairFar *= 1.35F; g.hairCalm *= 0.75F; }        // A tail whips.
        if (style == HairLook::braid || style == HairLook::braids || style == HairLook::locs || style == HairLook::boxBraids) { g.hairFar *= 0.80F; g.hairPace *= 0.88F; g.hairCalm *= 0.85F; }   // Heavy ropes.
        return g;
    }
    static Give give(const Shape& s) {
        const float woman = 1 - s.male, fat = std::clamp(s.weight, 0.0F, 1.0F), firm = 1 - 0.35F * std::clamp(s.muscle, 0.0F, 1.0F);
        return {(0.10F + 0.45F * fat + woman * (0.10F + 0.50F * s.cup) * (1.15F - 0.5F * s.firmness)) * firm, (0.16F + 0.75F * fat + 0.14F * woman) * firm, std::max(0.0F, 1.5F * fat - 0.45F), (0.12F + 0.60F * fat) * firm};
    }
    // rest: Rig::rest(); hips: where the hips are; forward: metres a second straight ahead when the figure itself stays in place; turning: radians a second.
    void step(const std::array<glm::vec3, driverCount>& rest, std::span<const glm::quat, driverCount> turns, glm::vec3 hips, float forward, float turning, float dt, const Give& of = {}) {
        if (dt <= 0) { return; }
        const auto parents = Rig::parents();
        std::array<glm::vec3, driverCount> at{};
        std::array<glm::quat, driverCount> whole{};
        for (size_t j = 0; j < driverCount; ++j) {
            const int p = parents[j];
            whole[j] = p < 0 ? turns[j] : whole[size_t(p)] * turns[j];
            at[j] = p < 0 ? glm::vec3(0) : at[size_t(p)] + whole[size_t(p)] * (rest[j] - rest[size_t(p)]);
            if (j == size_t(Driver::hips)) { at[j] = hips; }
        }
        const std::array<glm::vec3, 4> anchor{at[size_t(Driver::spine3)], at[size_t(Driver::hips)], (at[size_t(Driver::lthigh)] + at[size_t(Driver::lcalf)]) * 0.5F, (at[size_t(Driver::rthigh)] + at[size_t(Driver::rcalf)]) * 0.5F};
        const glm::vec3 head = at[size_t(Driver::head)] + whole[size_t(Driver::head)] * glm::vec3(0, 0.08F, 0);
        was_ = now_;
        if (!met_) { last_ = anchor; lastHead_ = head; lastWay_ = {}; lastHeadWay_ = {}; met_ = true; return; }
        // Which anchor each part hangs from, how fast it swings (a second) and how quickly it comes to rest.
        struct Part { size_t anchor; float pace, calm; };
        static constexpr std::array<Part, 7> parts{{{0, 3.1F, 0.24F}, {0, 3.1F, 0.24F}, {1, 4.2F, 0.26F}, {1, 4.2F, 0.26F}, {1, 3.4F, 0.28F}, {2, 5.0F, 0.30F}, {3, 5.0F, 0.30F}}};
        std::array<float, 4> push{};
        for (size_t a = 0; a < anchor.size(); ++a) { const glm::vec3 way = (anchor[a] - last_[a]) / dt; push[a] = std::clamp((way.y - lastWay_[a].y) / dt, -30.0F, 30.0F); lastWay_[a] = way; last_[a] = anchor[a]; }
        // The seat and the legs also take the jolt of their own side's step.
        const float lean = (at[size_t(Driver::lthigh)].y - at[size_t(Driver::rthigh)].y) * 40.0F;
        const glm::vec3 headWay = (head - lastHead_) / dt, headPush = glm::clamp((headWay - lastHeadWay_) / dt, glm::vec3(-30), glm::vec3(30));
        lastHead_ = head;
        lastHeadWay_ = headWay;
        const int steps = std::max(1, int(std::ceil(dt / 0.006F)));
        const float h = std::min(dt, 0.05F) / float(steps);
        for (int s = 0; s < steps; ++s) {
            for (size_t i = 0; i < parts.size(); ++i) {
                const float w = 6.2831853F * parts[i].pace * of.pace, side = i == 2 ? lean : i == 3 ? -lean : 0.0F;
                speed_[i] += (-w * w * now_[i] - 2 * parts[i].calm * of.calm * w * speed_[i] - push[parts[i].anchor] - side) * h;
                now_[i] = std::clamp(now_[i] + speed_[i] * h, -0.022F, 0.022F);
            }
            // Hair hangs from the head like a pendulum in its own wind.
            const float w = 6.2831853F * 1.15F * of.hairPace;
            const glm::vec3 goal(-0.030F * turning, 0.10F * std::min(1.0F, std::abs(forward) / 7.0F), -0.020F * forward);
            const glm::vec3 pull = (goal - hair_) * (w * w) - hairWay_ * (2 * 0.30F * of.hairCalm * w) - of.hairFar * headPush * glm::vec3(0.8F, 0.35F, 0.8F);
            hairWay_ += pull * h;
            hair_ = glm::clamp(hair_ + hairWay_ * h, glm::vec3(-0.14F, -0.03F, -0.16F), glm::vec3(0.14F, 0.12F, 0.07F));
        }
        for (size_t k = 0; k < 3; ++k) { now_[7 + k] = hair_[k == 0 ? 0 : k == 1 ? 2 : 1]; }
    }
    // Adds it to the weights of a pose; `share`: how far between the last tick and this one.
    void put(const Give& give, float share, std::span<float> weights) const {
        const std::array<float, 7> most{give.chest, give.chest, give.seat, give.seat, give.belly, give.thigh, give.thigh};
        for (size_t i = 0; i < now_.size(); ++i) {
            const float v = was_[i] + (now_[i] - was_[i]) * share;
            weights[size_t(Flex::chestL) + i] += i < 7 ? v / 0.010F * std::min(most[i], 1.0F) : v / 0.05F;
        }
    }
    void forget() { *this = {}; }

private:
    std::array<float, 10> now_{}, was_{};
    std::array<float, 7> speed_{};
    std::array<glm::vec3, 4> last_{}, lastWay_{};
    glm::vec3 lastHead_{0}, lastHeadWay_{0}, hair_{0}, hairWay_{0};
    bool met_ = false;
};

} // namespace engine::human

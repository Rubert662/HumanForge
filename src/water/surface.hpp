#pragma once

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cmath>
#include <stdexcept>
#include <optional>
#include <memory>
#include <algorithm>
#include <string>
#include <vector>

namespace engine::water {

inline constexpr int columns = 32;
inline constexpr int rows = 16;
inline constexpr size_t maxFloorPoints = 8;

inline constexpr int chartSize = 32; // Legacy authoring default.
inline constexpr int maxChartSide = 2305;

inline int chartSideForCount(size_t count) {
    const auto side = static_cast<size_t>(std::sqrt(static_cast<double>(count)));
    if (side < 2 || side > maxChartSide || side * side != count) {
        throw std::invalid_argument("Water chart must be a square from 2x2 to 2305x2305 samples");
    }
    return static_cast<int>(side);
}

struct Basin {
    // Row-major (floor elevation, suspended sediment fraction) at equally spaced x/z points.
    std::vector<glm::vec2> chart;
    // Optional companion layers, in the same order as the bed. Velocities in m/s.
    std::vector<glm::vec2> currents;
    std::vector<glm::vec2> stages; // local datum relative to sea (m), exposure (0..1)
    glm::vec2 wind{4.F,8.F};
    // Optional high-resolution reach. Four floats per sample, row-major:
    // horizontal velocity, standing wave offset and whitewater energy.
    glm::vec2 reachOrigin{};
    int reachWidth=0,reachHeight=0;
    // vec2 channels per reach sample: velocity, (offset, whitewater), then
    // optional game-defined layers such as advected foam coordinates.
    int reachChannels=2;
    float reachStep=1.f;
    std::vector<glm::vec2> reach;
    // Derived by Surface for regional charts: two layers every swellStride
    // chart samples. (swell phase in cycles, sheltering) then (wind-sea fetch
    // factor, bed slope). Uploaded after the reach.
    std::vector<glm::vec2> swellField;
    glm::vec2 chartOrigin{};
    float chartSpacing = 1.0F;
    glm::vec3 minimum{};
    glm::vec3 maximum{};
    glm::vec3 extinction{0.19F, 0.075F, 0.044F};
    glm::vec3 scatter{0.04F, 0.16F, 0.20F};
    float ior = 1.333F;
    std::vector<glm::vec2> floor;
    std::string reflectionProbe;
    std::string surfaceProbe;
    float opticsWallInset = 0.0F;
    float swell = 0.0F;
};

// Optical wake of a moving hull. The origin is the bow at the waterline.
// A zero strength disables a slot. Gameplay owns its lifetime.
struct Trail {
    glm::vec2 bow{};
    glm::vec2 forward{};
    float halfWidth{};
    float length{};
    float strength{};
};
inline constexpr size_t maxTrails = 4;

struct Splash {
    glm::vec3 position{};
    float strength = 0.0F;
    float age = 1.0F;
};

class Surface {
public:
    explicit Surface(const Basin& basin) : basin_(basin),
        chartSide_(basin.chart.empty() ? 0 : chartSideForCount(basin.chart.size())), wind(basin.wind) {
        if (basin.currents.size()!=basin.stages.size() ||
            (!basin.currents.empty() && basin.currents.size()!=basin.chart.size()))
            throw std::invalid_argument("Flow layers must match the bed grid");
        if(!basin.reach.empty() && (basin.reachWidth<2 || basin.reachHeight<2 ||
            !regional() || !(basin.reachStep>0) || basin.reachChannels<2 || basin.reach.size()!=size_t(basin.reachChannels)*size_t(basin.reachWidth)*size_t(basin.reachHeight)
            || 3*basin.chart.size()+basin.reach.size()>16777216ULL))
            throw std::invalid_argument("Invalid detail reach or chart larger than Vulkan storage limit");
        for (auto value:basin.stages) {
            if (!std::isfinite(value.x) || !(value.y>=0 && value.y<=1)) throw std::invalid_argument("Invalid stage or exposure");
            range=std::max(range,std::abs(value.x));
        }
        stageRange_=range;
        if(regional()){
            buildSwell();
            if(3*basin_.chart.size()+basin_.reach.size()+basin_.swellField.size()>16777216ULL)
                throw std::invalid_argument("Regional chart with swell field exceeds the Vulkan storage limit");
        }
    }
    bool regional() const { return !basin_.currents.empty(); }
    glm::vec2 current(float x,float z) const;
    glm::vec2 stage(float x,float z) const;
    float weather(float x,float z) const;
    glm::vec2 detail(float x,float z,int channel,glm::vec2 fallback={}) const;
    // Oil film thickness and water depth of the live tile (metres).
    glm::vec2 film(float x,float z) const { return basin_.reachChannels>=5 ? detail(x,z,4) : glm::vec2(0); }
    int swellSide() const {return chartSide_<2?0:(chartSide_-1)/6+1;}
    // Swell phase (cycles), its x/z gradient and sheltering; cubic B-spline.
    glm::vec4 swellAt(float x,float z) const;
    // Wind-sea fetch factor and bed slope.
    glm::vec2 swellCoast(float x,float z) const;
    // State of the coastal swell at a point, shared by height and immersion.
    struct Breaker {float elevation=0,h0=0,depth=0,d=0,curl=0,relief=0;};
    Breaker breaker(float x,float z) const;
    // Regeneration offset and age (0..1) of advected foam coordinates; the
    // renderer weights layer i by sin^2(pi*age). See foamAge in ocean.glsl.
    static float foamOffsetAt(float x,float z);
    static float foamAgeAt(float offset,float t,int layer);
    // 0 sea, 1 river, 2 lake (see waterKind in ocean.glsl).
    int kind(float x,float z) const;
    std::shared_ptr<const int> chartKey=std::make_shared<const int>(0);
    // The live tile has fixed allocation so frame slots can reuse the chart.
    bool live() const {return moving_;}
    void publish(glm::vec2 origin, float spacing, const std::vector<glm::vec2>& samples) {
        if(samples.empty() || samples.size()!=basin_.reach.size() || !(spacing>0.f))
            throw std::invalid_argument("Live water grid does not match basin");
        moving_=true;
        basin_.reachOrigin=origin;
        basin_.reachStep=spacing;
        // Live samples carry the absolute water level in channel 1; stored
        // relative to the basin's still level. Using it directly, not as an
        // offset from the coarse stage, keeps centimetre-deep films exact.
        std::copy(samples.begin(),samples.end(),basin_.reach.begin());
        const size_t c=size_t(basin_.reachChannels);
        // Puddles and films the live tile holds above the coarse stages
        // still need to fall inside the rendered water slab.
        float live=0;
        for(size_t k=1;k<basin_.reach.size();k+=c){
            basin_.reach[k].x-=basin_.maximum.y;
            if(c>4 && (basin_.reach[k+3].y>0.f || basin_.reach[k+3].x>0.f))live=std::max(live,std::abs(basin_.reach[k].x));
        }
        range=std::max(stageRange_,live);
    }
    float range=0;
    float stageRange_=0;
    int chartSide() const { return chartSide_; }

    float elapsed() const { return static_cast<float>(elapsed_); }
    const Basin& basin() const { return basin_; }
    // Optional +Z beach break. Surge start is measured in simulation seconds.
    bool surf = false;
    float shoreZ = 0.0F;
    float surgeStart = -60.0F;
    float coastCurrent(glm::vec3 point) const;
    // Suspended solids density, grain size and current speed multipliers.
    glm::vec3 suspension{1.0F};
    float particleTime() const { return static_cast<float>(particleTime_); }
    void setOptics(glm::vec3 extinction, glm::vec3 scatter) {
        basin_.extinction = extinction;
        basin_.scatter = scatter;
    }
    const std::array<float, columns * rows>& heights() const { return heights_; }
    std::optional<float> height(glm::vec3 point) const;
    bool contains(glm::vec3 point) const;
    glm::vec2 seabed(float x, float z) const;
    float floorHeight(float x, float z = 0) const { return seabed(x,z).x; }
    const Splash& splash() const { return splash_; }
    float wakeAmplitude() const;
    std::array<Trail, maxTrails> trails{};
    void disturb(glm::vec3 point, float strength);
    void step(float seconds);

private:
    void buildSwell();
    glm::vec2 layer(const std::vector<glm::vec2>& data,float x,float z) const;
    bool moving_=false;
    Basin basin_;
    int chartSide_;
public:
    glm::vec2 wind;
private:
    double elapsed_ = 0.0;
    double particleTime_ = 0.0;
    Splash splash_;
    std::array<float, columns * rows> heights_{};
    std::array<float, columns * rows> velocity_{};
};

} // namespace engine::water

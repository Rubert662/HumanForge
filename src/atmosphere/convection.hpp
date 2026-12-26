#pragma once
// Moist atmospheric convection for physically driven clouds.
//
// A periodic box of air over the ground (default 51.2 x 51.2 km, 12 km
// deep) on a staggered grid, integrated with the anelastic equations:
//   du/dt = -(u.grad)u - grad(p)/rho0 + B k - damping
//   B     = g (theta'/theta0 + 0.608 qv' - qc - qr)
//   div(rho0 u) = 0
// Potential temperature and water (vapour qv, cloud condensate qc, rain
// qr) are advected semi-Lagrangian. Condensation is a saturation
// adjustment that releases latent heat. Cold condensate (T < -20 C) is ice:
// it sublimates slowly, so anvils spread and persist under the stable
// tropopause. Warm rain follows Kessler: autoconversion, accretion, fall
// at terminal speed and evaporation below cloud base, whose cooling drives
// downdrafts and outflow. The sun heats the ground through sensible and
// latent fluxes that vary over the surface, which starts thermals; slow
// radiative cooling aloft keeps the column conditionally unstable.
//
// The solver runs on a worker thread. Each finished step publishes the
// extinction of the condensate, ready to be sampled by a renderer, and the
// state of the step before it so the renderer can blend between them.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <complex>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "core/jobs.hpp"

#include <glm/glm.hpp>

namespace engine::atmosphere {

struct Climate {
    float surfaceTemperature = 295.F;   // K
    float lapseRate = .0074F;           // K/m from the mixed layer to the tropopause
    float mixedLayer = 1100.F;          // depth of the dry-adiabatic afternoon boundary layer, m
    float tropopause = 10500.F;         // m
    float surfaceHumidity = .84F;       // relative humidity near the ground
    float humidityDecay = 6000.F;       // e-folding height of relative humidity above the boundary layer, m
    float heatFlux = 280.F;             // peak sensible heat flux at noon, W/m^2
    float moistureFlux = 210.F;         // peak latent heat flux at noon, W/m^2
    glm::vec2 windLow{2.5F, .8F};       // m/s at the ground
    glm::vec2 windHigh{17.F, 4.F};      // m/s at the tropopause
    float radiativeCooling = 1.6F;      // K/day in the free troposphere
    // Simulated seconds per world second. Real cumulus live 20-40 minutes
    // and drift a few hundred metres a minute; a time-lapse sky shows them
    // growing, drifting and raining out while the world clock runs normally.
    float timeScale = 1.F;
};

class Convection {
public:
    static constexpr int nx = 128, ny = 128, nz = 48;   // x, z (horizontal) and height
    static constexpr float dx = 400.F, dz = 250.F;
    static constexpr float sizeX = nx * dx, sizeZ = ny * dx, height = nz * dz;

    // Extinction (1/m) of cloud and rain per cell, plus vertical motion.
    struct Field {
        std::vector<glm::vec4> cells;   // (cloud extinction, rain extinction, w m/s, ice fraction)
        // Optical depth from each cell centre toward the sun, up through 2 km
        // and down through 500 m of cloud: lighting without marching.
        std::vector<glm::vec4> light;   // (sun, above, below, 0)
        double time = 0;                // simulated seconds at this state
        uint64_t version = 0;
    };

    explicit Convection(Climate climate = {}, uint32_t seed = 1) : climate_(climate), seed_(seed) {
        const size_t n = size_t(nx) * ny * nz;
        u_.assign(n, 0.F); v_.assign(n, 0.F); w_.assign(size_t(nx) * ny * (nz + 1), 0.F);
        theta_.assign(n, 0.F); qv_.assign(n, 0.F); qc_.assign(n, 0.F); qr_.assign(n, 0.F); phi_.assign(n, 0.F);
        scratch_.assign(n, 0.F);
        base();
        for (int l = 0; l < nz; ++l)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    qv_[k] = qv0_[l];
                    // Small random temperature noise in the boundary layer.
                    if (l < 4) theta_[k] = .3F * (hash(i, j, l, 17) - .5F);
                }
        // Leave a core or two for the game and renderer.
        threads_ = std::max(1U, std::min(12U, std::thread::hardware_concurrency() > 2 ? std::thread::hardware_concurrency() - 2 : 1U));
        startPool();
        worker_ = std::thread([this] { core::lowerThreadPriority(); run(); });
    }
    ~Convection() {
        {
            std::lock_guard lock(mutex_);
            quit_ = true;
        }
        wake_.notify_all();
        if (worker_.joinable()) worker_.join();
        stopPool();
    }
    Convection(const Convection&) = delete;
    Convection& operator=(const Convection&) = delete;

    // Ask the worker to bring the simulation to `time` (seconds). The sun
    // direction sets the surface heating. Spin-up runs flat out.
    void advance(double time, glm::vec3 toSun) {
        {
            std::lock_guard lock(mutex_);
            target_ = std::max(target_, display(time) + step);
            sun_ = toSun;
        }
        wake_.notify_one();
    }
    // Same, keeping the last sun direction: the world clock drives the
    // simulation even when nothing is drawn.
    void advance(double time) {
        {
            std::lock_guard lock(mutex_);
            target_ = std::max(target_, display(time) + step);
        }
        wake_.notify_one();
    }
    // Latest two published states; false until the first is ready.
    bool latest(Field& previous, Field& current) const {
        std::lock_guard lock(publish_);
        if (current_.version == 0) return false;
        if (current.version == current_.version) return true;
        previous = previous_;
        current = current_;
        return true;
    }
    uint64_t version() const { return published_.load(); }
    double simulated() const { return simTime_.load(); }
    double stepMilliseconds() const { return stepMs_.load(); }
    // Smoothed cost of surface, advection, forces, microphysics and pressure.
    const double* phaseMilliseconds() const { return phaseMs_; }
    // Diagnostics per level: mean potential temperature anomaly (K), mean
    // and maximum relative humidity. Not synchronised with the solver.
    std::vector<glm::vec3> profile() const {
        std::vector<glm::vec3> out(nz);
        for (int l = 0; l < nz; ++l) {
            double th = 0, rh = 0;
            float top = 0;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float t = (theta0_[l] + theta_[k]) * exner_[l];
                    const float r = qv_[k] / saturation(t, p0_[l], t < 253.15F);
                    th += theta_[k]; rh += r; top = std::max(top, r);
                }
            out[l] = {float(th / (nx * ny)), float(rh / (nx * ny)), top};
        }
        return out;
    }
    // Displayed simulation time for a frame time: the published states bracket it.
    double display(double time) const { return time * double(climate_.timeScale) + spinUp_; }
    static constexpr float step = 6.F;   // simulated seconds per step
    // Background wind at a height, which also carries the clouds between
    // published states.
    glm::vec2 wind(float z) const {
        const float t = std::clamp(z / climate_.tropopause, 0.F, 1.F);
        return glm::mix(climate_.windLow, climate_.windHigh, t);
    }
    const Climate& climate() const { return climate_; }

private:
    static constexpr float g = 9.81F, cp = 1004.F, rd = 287.F, lv = 2.5e6F, ls = 2.83e6F, p0 = 100000.F;
    static constexpr float kappa = rd / cp;

    static size_t at(int i, int j, int l) { return (size_t(l) * ny + size_t(j)) * nx + size_t(i); }
    static size_t atW(int i, int j, int l) { return (size_t(l) * ny + size_t(j)) * nx + size_t(i); }   // l in [0, nz]
    static_assert((nx & (nx - 1)) == 0 && (ny & (ny - 1)) == 0, "periodic sides wrap with a mask");
    static int wrapX(int i) { return i & (nx - 1); }
    static int wrapY(int j) { return j & (ny - 1); }
    static float hash(int x, int y, int z, uint32_t s) {
        uint32_t h = uint32_t(x) * 374761393U + uint32_t(y) * 668265263U + uint32_t(z) * 2654435761U + s * 2246822519U;
        h = (h ^ (h >> 13)) * 1274126177U;
        return float((h ^ (h >> 16)) & 0xffffff) / 16777215.F;
    }
    // Saturation mixing ratio over water or ice (Tetens), kg/kg.
    static float saturation(float t, float p, bool ice) {
        const float c = t - 273.15F;
        const float es = ice ? 611.2F * std::exp(21.87F * c / (t - 7.66F)) : 611.2F * std::exp(17.27F * c / (t - 35.86F));
        return .622F * es / std::max(p - es, 1000.F);
    }

    void base() {
        t0_.resize(nz); p0_.resize(nz); theta0_.resize(nz); rho0_.resize(nz); rhoW_.resize(nz + 1); qv0_.resize(nz);
        exner_.resize(nz);
        // Temperature: dry-adiabatic mixed layer, the climate's lapse rate to
        // the tropopause, then a slowly warming stratosphere. Pressure from
        // hydrostatic balance, integrated in 10 m steps.
        const float zi = climate_.mixedLayer, zt = std::max(climate_.tropopause, zi + 1000.F);
        auto temperature = [&](float z) {
            const float ti = climate_.surfaceTemperature - g / cp * zi;
            const float tt = ti - climate_.lapseRate * (zt - zi);
            if (z <= zi) return climate_.surfaceTemperature - g / cp * z;
            if (z <= zt) return ti - climate_.lapseRate * (z - zi);
            return tt + .002F * (z - zt);
        };
        auto state = [&](float z, float& t, float& p) {
            double lnp = std::log(double(p0));
            const int steps = int(std::ceil(z / 10.F));
            for (int s = 0; s < steps; ++s) {
                const float zm = (float(s) + .5F) * z / float(steps);
                lnp -= double(g) * (z / float(steps)) / (double(rd) * temperature(zm));
            }
            t = temperature(z);
            p = float(std::exp(lnp));
        };
        for (int l = 0; l < nz; ++l) {
            float t, p;
            state((float(l) + .5F) * dz, t, p);
            t0_[l] = t; p0_[l] = p;
            exner_[l] = std::pow(p / p0, kappa);
            theta0_[l] = t / exner_[l];
            rho0_[l] = p / (rd * t);
            const float z = (float(l) + .5F) * dz;
            // Vapour is well mixed through the boundary layer (constant
            // mixing ratio, so humidity rises toward cloud base); the free
            // troposphere dries with height.
            // The humidity setting places cloud base: at 0.84 the lifting
            // condensation level sits a little above the mixed layer.
            if (z <= zi) {
                float ti, pi;
                state(zi, ti, pi);
                qv0_[l] = (.6F + .4F * climate_.surfaceHumidity) * saturation(ti, pi, false);
            } else {
                const float rh = std::max(.12F, climate_.surfaceHumidity * std::exp(-(z - zi) / climate_.humidityDecay));
                qv0_[l] = std::max(1e-6F, rh * saturation(t, p, t < 253.F));
            }
        }
        for (int l = 0; l <= nz; ++l) {
            float t, p;
            state(float(l) * dz, t, p);
            rhoW_[l] = p / (rd * t);
        }
    }

    // Persistent workers: the solver issues ~150 parallel loops per step,
    // too many to pay for thread creation each time.
    template <class F> void parallel(int count, F&& body) {
        if (pool_.empty() || count < 4) {
            for (int l = 0; l < count; ++l) body(l);
            return;
        }
        std::function<void(int)> job = std::forward<F>(body);
        {
            std::lock_guard lock(poolMutex_);
            job_ = &job;
            jobCount_ = count;
            jobNext_ = 0;
            jobBusy_ = int(pool_.size());
            ++jobGeneration_;
        }
        poolWake_.notify_all();
        for (int l = jobNext_++; l < count; l = jobNext_++) job(l);
        std::unique_lock lock(poolMutex_);
        poolDone_.wait(lock, [&] { return jobBusy_ == 0; });
        job_ = nullptr;
    }
    void startPool() {
        const int workers = int(threads_) - 1;
        for (int t = 0; t < workers; ++t)
            pool_.emplace_back([this] {
                core::lowerThreadPriority();  // Its first minutes of weather would otherwise starve the game.
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)>* job;
                    int count;
                    {
                        std::unique_lock lock(poolMutex_);
                        poolWake_.wait(lock, [&] { return poolQuit_ || jobGeneration_ != seen; });
                        if (poolQuit_) return;
                        seen = jobGeneration_;
                        job = job_;
                        count = jobCount_;
                    }
                    for (int l = jobNext_++; l < count; l = jobNext_++) (*job)(l);
                    {
                        std::lock_guard lock(poolMutex_);
                        if (--jobBusy_ == 0) poolDone_.notify_all();
                    }
                }
            });
    }
    void stopPool() {
        {
            std::lock_guard lock(poolMutex_);
            poolQuit_ = true;
        }
        poolWake_.notify_all();
        for (auto& t : pool_) t.join();
        pool_.clear();
    }

    // Trilinear sample of a cell-centred field at grid coordinates.
    float sampleCell(const std::vector<float>& f, float x, float y, float z) const {
        z = std::clamp(z, 0.F, float(nz - 1));
        const int i = int(std::floor(x)), j = int(std::floor(y)), l = std::min(int(z), nz - 2);
        const float a = x - float(i), b = y - float(j), c = z - float(l);
        const int i0 = wrapX(i), i1 = wrapX(i + 1), j0 = wrapY(j), j1 = wrapY(j + 1);
        auto plane = [&](int ll) {
            return (1 - b) * ((1 - a) * f[at(i0, j0, ll)] + a * f[at(i1, j0, ll)]) +
                   b * ((1 - a) * f[at(i0, j1, ll)] + a * f[at(i1, j1, ll)]);
        };
        return (1 - c) * plane(l) + c * plane(l + 1);
    }
    float sampleW(float x, float y, float z) const {
        z = std::clamp(z, 0.F, float(nz));
        const int i = int(std::floor(x)), j = int(std::floor(y)), l = std::min(int(z), nz - 1);
        const float a = x - float(i), b = y - float(j), c = z - float(l);
        const int i0 = wrapX(i), i1 = wrapX(i + 1), j0 = wrapY(j), j1 = wrapY(j + 1);
        auto plane = [&](int ll) {
            return (1 - b) * ((1 - a) * w_[atW(i0, j0, ll)] + a * w_[atW(i1, j0, ll)]) +
                   b * ((1 - a) * w_[atW(i0, j1, ll)] + a * w_[atW(i1, j1, ll)]);
        };
        return (1 - c) * plane(l) + c * plane(l + 1);
    }
    // Velocity (grid cells per second) at grid coordinates where cell
    // centres sit on integers, from the packed cell-centred copy.
    glm::vec3 velocity(float x, float y, float z) const {
        z = std::clamp(z, 0.F, float(nz - 1));
        const int i = int(std::floor(x)), j = int(std::floor(y)), l = std::min(int(z), nz - 2);
        const float a = x - float(i), b = y - float(j), c = z - float(l);
        const int i0 = wrapX(i), i1 = wrapX(i + 1), j0 = wrapY(j), j1 = wrapY(j + 1);
        auto plane = [&](int ll) {
            return (1 - b) * ((1 - a) * centre_[at(i0, j0, ll)] + a * centre_[at(i1, j0, ll)]) +
                   b * ((1 - a) * centre_[at(i0, j1, ll)] + a * centre_[at(i1, j1, ll)]);
        };
        return (1 - c) * plane(l) + c * plane(l + 1);
    }
    void centreVelocity() {
        centre_.resize(u_.size());
        parallel(nz, [&](int l) {
            const glm::vec2 bg = wind((float(l) + .5F) * dz);
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float uu = .5F * (u_[k] + u_[at(wrapX(i - 1), j, l)]) + bg.x;
                    const float vv = .5F * (v_[k] + v_[at(i, wrapY(j - 1), l)]) + bg.y;
                    const float ww = .5F * (w_[atW(i, j, l)] + w_[atW(i, j, l + 1)]);
                    centre_[k] = {uu / dx, vv / dx, ww / dz};
                }
        });
    }

    void advect(float dt) {
        centreVelocity();
        const size_t n = u_.size();
        std::vector<float> nu(n), nv(n), nw(w_.size()), nt(n), nq(n), nc(n), nr(n);
        parallel(nz, [&](int l) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float fi = float(i), fj = float(j), fl = float(l);
                    // Scalars at cell centres; second-order midpoint trace.
                    glm::vec3 vel = velocity(fi, fj, fl);
                    glm::vec3 mid = glm::vec3(fi, fj, fl) - .5F * dt * vel;
                    vel = velocity(mid.x, mid.y, mid.z);
                    const glm::vec3 from = glm::vec3(fi, fj, fl) - dt * vel;
                    // theta_ is the anomaly about theta0(z): air arriving from
                    // another height brings that height's potential temperature.
                    const float zf = std::clamp(from.z, 0.F, float(nz - 1));
                    const int lf = std::min(int(zf), nz - 2);
                    const float background = theta0_[lf] + (zf - float(lf)) * (theta0_[lf + 1] - theta0_[lf]);
                    nt[k] = sampleCell(theta_, from.x, from.y, from.z) + background - theta0_[l];
                    nq[k] = sampleCell(qv_, from.x, from.y, from.z);
                    nc[k] = sampleCell(qc_, from.x, from.y, from.z);
                    nr[k] = sampleCell(qr_, from.x, from.y, from.z);
                    // Momentum perturbations (relative to the background wind).
                    glm::vec3 pu = glm::vec3(fi + .5F, fj, fl) - dt * velocity(fi + .5F, fj, fl);
                    nu[k] = sampleCell(u_, pu.x - .5F, pu.y, pu.z);
                    glm::vec3 pv = glm::vec3(fi, fj + .5F, fl) - dt * velocity(fi, fj + .5F, fl);
                    nv[k] = sampleCell(v_, pv.x, pv.y - .5F, pv.z);
                }
        });
        parallel(nz + 1, [&](int l) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = atW(i, j, l);
                    if (l == 0 || l == nz) { nw[k] = 0; continue; }
                    const float fz = float(l) - .5F;
                    const glm::vec3 from = glm::vec3(float(i), float(j), fz) - dt * velocity(float(i), float(j), fz);
                    nw[k] = sampleW(from.x, from.y, from.z + .5F);
                }
        });
        u_.swap(nu); v_.swap(nv); w_.swap(nw); theta_.swap(nt); qv_.swap(nq); qc_.swap(nc); qr_.swap(nr);
    }
    float terminal(int l, float qr) const {
        if (qr <= 1e-7F) return 0.F;
        // Kessler: 36.34 (rho qr)^0.1364 sqrt(rho_surface / rho), m/s.
        const float rho = rho0_[l];
        return 36.34F * std::pow(rho * qr, .1364F) * std::sqrt(rho0_[0] / rho);
    }

    void forces(float dt) {
        // Buoyancy at w faces, relative to the horizontal mean of each level.
        std::vector<float> buoy(u_.size());
        std::vector<double> mean(nz, 0.);
        parallel(nz, [&](int l) {
            double s = 0;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float b = g * (theta_[k] / theta0_[l] + .608F * (qv_[k] - qv0_[l]) - qc_[k] - qr_[k]);
                    buoy[k] = b;
                    s += b;
                }
            mean[l] = s / double(nx * ny);
        });
        parallel(nz - 1, [&](int lm) {
            const int l = lm + 1;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const float b = .5F * (buoy[at(i, j, l - 1)] - float(mean[l - 1]) + buoy[at(i, j, l)] - float(mean[l]));
                    w_[atW(i, j, l)] += dt * b;
                }
        });
        // Sponge above the tropopause plus 1.5 km and weak drag near the ground.
        const float top = climate_.tropopause + 1500.F;
        parallel(nz, [&](int l) {
            const float z = (float(l) + .5F) * dz;
            const float sponge = z > top ? std::min(1.F, dt * (z - top) / (height - top) / 120.F) : 0.F;
            const float drag = l == 0 ? dt / 900.F : 0.F;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    u_[k] *= 1.F - sponge - drag;
                    v_[k] *= 1.F - sponge - drag;
                    w_[atW(i, j, l + 1)] *= 1.F - sponge;
                    theta_[k] *= 1.F - .3F * sponge;
                }
        });
    }

    // Sensible and latent heat from the sunlit ground; radiative cooling.
    void surface(float dt, float sunHeight) {
        const float day = std::clamp(sunHeight * 1.25F, 0.F, 1.F);
        const float t = float(simTime_.load());
        // Ground patches (fields, forest, rock, water) heat unequally; the
        // pattern drifts slowly so thermals form in new places.
        const float drift = t / 2400.F;
        const float layer = 2.F * dz;   // flux mixed through the lowest two levels
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const float x = float(i) / 8.F, y = float(j) / 8.F;
                const float patch = .55F * smoothNoise(x + drift, y, 3, nx / 8) + .3F * smoothNoise(2.F * x, 2.F * y - drift, 5, nx / 4) +
                                    .15F * smoothNoise(4.F * x, 4.F * y, 7, nx / 2);
                const float bowen = std::clamp(.35F + 1.4F * (patch - .5F), .05F, 1.F);
                const float sensible = climate_.heatFlux * day * (.45F + 1.1F * patch);
                const float latent = climate_.moistureFlux * day * (.6F + .8F * (1.F - bowen));
                for (int l = 0; l < 2; ++l) {
                    const size_t k = at(i, j, l);
                    theta_[k] += dt * sensible / (rho0_[l] * cp * layer) / exner_[l];
                    qv_[k] += dt * latent / (rho0_[l] * lv * layer);
                    // Unresolved thermals: a little random forcing.
                    theta_[k] += day * dt * .002F * (hash(i, j, int(t / step), seed_ + 31U) - .5F);
                }
            }
        const float cool = climate_.radiativeCooling / 86400.F * dt;
        parallel(nz, [&](int l) {
            const float z = (float(l) + .5F) * dz;
            if (z < 800.F || z > climate_.tropopause) return;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) theta_[at(i, j, l)] -= cool / exner_[l];
        });
        // Relax the horizontal mean state toward the climate so heating and
        // cooling do not drift the whole column over long runs.
        parallel(nz, [&](int l) {
            double st = 0, sq = 0;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    st += theta_[at(i, j, l)];
                    sq += qv_[at(i, j, l)];
                }
            const float mt = float(st / (nx * ny)), mq = float(sq / (nx * ny));
            const float rate = dt / 5400.F;
            // Air from beyond the box replaces the upper troposphere: anvil
            // ice that would spread for hundreds of kilometres leaves it.
            const float z = (float(l) + .5F) * dz;
            const float export_ = z > 5000.F ? dt / 2700.F : 0.F;
            if (export_ > 0)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) qc_[at(i, j, l)] *= 1.F - export_;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    theta_[at(i, j, l)] -= rate * mt;
                    qv_[at(i, j, l)] -= rate * (mq - qv0_[l]);
                }
        });
    }
    // Value noise with an integer period, so the pattern tiles the box.
    float smoothNoise(float x, float y, int s, int period) const {
        const int i = int(std::floor(x)), j = int(std::floor(y));
        float a = x - float(i), b = y - float(j);
        a = a * a * (3 - 2 * a);
        b = b * b * (3 - 2 * b);
        auto h = [&](int p, int q) { return hash(((p % period) + period) % period, ((q % period) + period) % period, s, seed_); };
        return (h(i, j) * (1 - a) + h(i + 1, j) * a) * (1 - b) + (h(i, j + 1) * (1 - a) + h(i + 1, j + 1) * a) * b;
    }

    void microphysics(float dt) {
        parallel(nz, [&](int l) {
            const float p = p0_[l], ex = exner_[l];
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    float th = theta0_[l] + theta_[k];
                    float t = th * ex;
                    float qv = std::max(0.F, qv_[k]), qc = std::max(0.F, qc_[k]), qr = std::max(0.F, qr_[k]);
                    const bool ice = t < 253.15F;
                    const float latent = ice ? ls : lv;
                    const float qs = saturation(t, p, ice);
                    // Saturation adjustment with the Clausius-Clapeyron slope.
                    const float gamma = latent * latent * qs / (cp * 461.5F * t * t);
                    if (qv > qs) {
                        const float dq = (qv - qs) / (1.F + gamma);
                        qv -= dq; qc += dq; t += latent / cp * dq;
                    } else if (qc > 0) {
                        // Droplets evaporate at once; ice crystals sublimate
                        // over tens of minutes, so anvils outlive their towers.
                        float dq = std::min(qc, (qs - qv) / (1.F + gamma));
                        if (ice) dq *= std::min(1.F, dt / 600.F);
                        qv += dq; qc -= dq; t -= latent / cp * dq;
                    }
                    // Warm rain (Kessler) and snow from cold cloud.
                    const float auto_ = dt * 1e-3F * std::max(0.F, qc - (ice ? 1e-4F : 1e-3F));
                    const float accrete = dt * 2.2F * qc * std::pow(qr, .875F);
                    const float convert = std::min(qc, auto_ + accrete);
                    qc -= convert; qr += convert;
                    if (qr > 0 && qv < qs && qc <= 0) {
                        // Rain evaporating below cloud cools the air: about a
                        // quarter of an hour for 1 g/kg at half saturation.
                        const float rate = 2e-3F * (1.F - qv / qs) * std::pow(qr * 1e3F, .65F) * 1e-3F;
                        const float dq = std::min(qr, std::min(dt * rate, qs - qv));
                        qr -= dq; qv += dq; t -= lv / cp * dq;
                    }
                    theta_[k] = t / ex - theta0_[l];
                    qv_[k] = qv; qc_[k] = qc; qr_[k] = qr;
                }
        });
        // Rain falls at its terminal speed: upwind flux form, nothing enters
        // through the top and what reaches the ground leaves the box.
        parallel(ny, [&](int j) {
            std::vector<float> flux(nz + 1);
            for (int i = 0; i < nx; ++i) {
                flux[nz] = 0;
                for (int l = 0; l < nz; ++l) {
                    const float q = qr_[at(i, j, l)];
                    flux[l] = rho0_[l] * q * std::min(terminal(l, q), .9F * dz / dt);
                }
                for (int l = 0; l < nz; ++l) qr_[at(i, j, l)] = std::max(0.F, qr_[at(i, j, l)] + dt * (flux[l + 1] - flux[l]) / (rho0_[l] * dz));
                // Ice crystals settle at about 0.8 m/s: anvils thin and sink
                // into drier air where they sublimate.
                for (int l = 0; l < nz; ++l) {
                    const size_t k = at(i, j, l);
                    const float t = (theta0_[l] + theta_[k]) * exner_[l];
                    flux[l] = t < 253.15F ? rho0_[l] * qc_[k] * .8F : 0.F;
                }
                for (int l = 0; l < nz; ++l) qc_[at(i, j, l)] = std::max(0.F, qc_[at(i, j, l)] + dt * (flux[l + 1] - flux[l]) / (rho0_[l] * dz));
            }
        });
    }

    // In-place radix-2 FFT of n complex values with the given stride.
    static void fft(std::complex<float>* a, int n, int stride, bool inverse) {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i * stride], a[j * stride]);
        }
        for (int len = 2; len <= n; len <<= 1) {
            const float angle = 2.F * 3.14159265F / float(len) * (inverse ? 1.F : -1.F);
            const std::complex<float> turn(std::cos(angle), std::sin(angle));
            for (int i = 0; i < n; i += len) {
                std::complex<float> w(1.F, 0.F);
                for (int k = 0; k < len / 2; ++k) {
                    const auto u = a[(i + k) * stride], v = a[(i + k + len / 2) * stride] * w;
                    a[(i + k) * stride] = u + v;
                    a[(i + k + len / 2) * stride] = u - v;
                    w *= turn;
                }
            }
        }
    }

    // Anelastic projection: solve div(rho0 grad phi) = div(rho0 u) exactly.
    // The sides are periodic, so each horizontal Fourier mode decouples
    // into a tridiagonal system in height (no flow through ground or lid).
    void project() {
        const size_t n = u_.size();
        spectrum_.resize(n);
        const float ix = 1.F / dx, iz = 1.F / dz;
        parallel(nz, [&](int l) {
            auto* level = spectrum_.data() + size_t(l) * nx * ny;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float du = u_[k] - u_[at(wrapX(i - 1), j, l)];
                    const float dv = v_[k] - v_[at(i, wrapY(j - 1), l)];
                    const float dw = rhoW_[l + 1] * w_[atW(i, j, l + 1)] - rhoW_[l] * w_[atW(i, j, l)];
                    level[size_t(j) * nx + i] = rho0_[l] * (du + dv) * ix + dw * iz;
                }
            for (int j = 0; j < ny; ++j) fft(level + size_t(j) * nx, nx, 1, false);
            for (int i = 0; i < nx; ++i) fft(level + i, ny, nx, false);
        });
        const float az = 1.F / (dz * dz);
        parallel(ny, [&](int q) {
            std::vector<std::complex<float>> cprime(nz), dprime(nz);
            const float ky = 2.F - 2.F * std::cos(2.F * 3.14159265F * float(q) / float(ny));
            for (int p = 0; p < nx; ++p) {
                const float kx = 2.F - 2.F * std::cos(2.F * 3.14159265F * float(p) / float(nx));
                const float lambda = (kx + ky) / (dx * dx);
                // a phi[l-1] + b phi[l] + c phi[l+1] = d
                for (int l = 0; l < nz; ++l) {
                    const float cu = l + 1 < nz ? rhoW_[l + 1] * az : 0.F, cd = l > 0 ? rhoW_[l] * az : 0.F;
                    float b = -(cu + cd + rho0_[l] * lambda);
                    std::complex<float> d = spectrum_[size_t(l) * nx * ny + size_t(q) * nx + p];
                    if (p == 0 && q == 0 && l == 0) { b = 1.F; d = 0.F; }   // fix the free constant
                    const float a = (p == 0 && q == 0 && l == 0) ? 0.F : cd;
                    const float c = (p == 0 && q == 0 && l == 0) ? 0.F : cu;
                    if (l == 0) {
                        cprime[0] = c / b;
                        dprime[0] = d / b;
                    } else {
                        const std::complex<float> m = std::complex<float>(b) - a * cprime[l - 1];
                        cprime[l] = c / m;
                        dprime[l] = (d - a * dprime[l - 1]) / m;
                    }
                }
                for (int l = nz - 1; l >= 0; --l) {
                    const auto value = l == nz - 1 ? dprime[l] : dprime[l] - cprime[l] * spectrum_[size_t(l + 1) * nx * ny + size_t(q) * nx + p];
                    spectrum_[size_t(l) * nx * ny + size_t(q) * nx + p] = value;
                }
            }
        });
        const float norm = 1.F / float(nx * ny);
        parallel(nz, [&](int l) {
            auto* level = spectrum_.data() + size_t(l) * nx * ny;
            for (int i = 0; i < nx; ++i) fft(level + i, ny, nx, true);
            for (int j = 0; j < ny; ++j) fft(level + size_t(j) * nx, nx, 1, true);
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) phi_[at(i, j, l)] = level[size_t(j) * nx + i].real() * norm;
        });
        parallel(nz, [&](int l) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    // phi = p'/rho0: the same gradient for every face, and the
                    // weighted operator above makes div(rho0 u) vanish.
                    u_[k] -= (phi_[at(wrapX(i + 1), j, l)] - phi_[k]) * ix;
                    v_[k] -= (phi_[at(i, wrapY(j + 1), l)] - phi_[k]) * ix;
                    if (l > 0) w_[atW(i, j, l)] -= (phi_[k] - phi_[at(i, j, l - 1)]) * iz;
                }
        });
    }

    void publish(glm::vec3 sun) {
        Field f;
        f.cells.resize(u_.size());
        parallel(nz, [&](int l) {
            const float rho = rho0_[l];
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const size_t k = at(i, j, l);
                    const float t = (theta0_[l] + theta_[k]) * exner_[l];
                    const float ice = std::clamp((258.F - t) / 15.F, 0.F, 1.F);
                    // Extinction 3 LWC / (2 rho_w r_eff): 10 um droplets, 50 um
                    // crystals and 0.5 mm rain drops.
                    const float lwc = rho * qc_[k];
                    const float radius = glm::mix(10e-6F, 50e-6F, ice);
                    const float cloud = 1.5F * lwc / (1000.F * radius);
                    const float rain = 1.5F * rho * qr_[k] / (1000.F * 5e-4F);
                    const float wc = .5F * (w_[atW(i, j, l)] + w_[atW(i, j, l + 1)]);
                    f.cells[k] = {cloud, rain, wc, ice};
                }
        });
        f.light.resize(f.cells.size());
        lightDepths(f, sun);
        f.time = simTime_.load();
        std::lock_guard lock(publish_);
        f.version = current_.version + 1;
        previous_ = std::move(current_);
        current_ = std::move(f);
        published_ = current_.version;
    }

    void lightDepths(Field& f, glm::vec3 sun) {
        auto extinction = [&](float x, float y, float z) {
            if (z < 0.F || z > float(nz - 1)) return 0.F;
            const int i = int(std::floor(x)), j = int(std::floor(y)), l = std::min(int(z), nz - 2);
            const float a = x - float(i), b = y - float(j), c = z - float(l);
            const int i0 = wrapX(i), i1 = wrapX(i + 1), j0 = wrapY(j), j1 = wrapY(j + 1);
            auto plane = [&](int ll) {
                return (1 - b) * ((1 - a) * f.cells[at(i0, j0, ll)].x + a * f.cells[at(i1, j0, ll)].x) +
                       b * ((1 - a) * f.cells[at(i0, j1, ll)].x + a * f.cells[at(i1, j1, ll)].x);
            };
            return (1 - c) * plane(l) + c * plane(l + 1);
        };
        // Sun direction in grid cells per metre (x, z horizontal; y up).
        const glm::vec3 toSun = glm::normalize(sun.y < .05F ? glm::vec3(sun.x, .05F, sun.z) : sun);
        const glm::vec3 grid{toSun.x / dx, toSun.z / dx, toSun.y / dz};
        parallel(nz, [&](int l) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    float depth = 0, travelled = 0, segment = 60.F;
                    for (int s = 0; s < 18 && travelled < 12000.F; ++s) {
                        const float d = travelled + .5F * segment;
                        const float z = float(l) + grid.z * d;
                        if (z > float(nz - 1)) break;
                        depth += extinction(float(i) + grid.x * d, float(j) + grid.y * d, z) * segment;
                        travelled += segment;
                        segment *= 1.3F;
                    }
                    float above = 0, below = 0;
                    for (int m = 1; m <= 8 && l + m < nz; ++m) above += f.cells[at(i, j, l + m)].x * dz;
                    for (int m = 1; m <= 2 && l - m >= 0; ++m) below += f.cells[at(i, j, l - m)].x * dz;
                    // Half of the cell's own depth on each side.
                    const float own = .5F * f.cells[at(i, j, l)].x;
                    f.light[at(i, j, l)] = {depth, above + own * dz, below + own * dz, 0.F};
                }
        });
    }

    void run() {
        for (;;) {
            glm::vec3 sun;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return quit_ || simTime_.load() + step <= target_; });
                if (quit_) return;
                sun = sun_;
            }
            const auto start = std::chrono::steady_clock::now();
            auto mark = std::chrono::steady_clock::now();
            auto lap = [&](int phase) {
                const auto now = std::chrono::steady_clock::now();
                phaseMs_[phase] = .9 * phaseMs_[phase] + .1 * std::chrono::duration<double, std::milli>(now - mark).count();
                mark = now;
            };
            // Far behind (spin-up), take triple steps: the semi-Lagrangian
            // scheme stays stable and the cloud field is the same in
            // character; the last ten minutes use the fine step.
            const float dt = simTime_.load() + 3 * step + 600 <= target_ ? 3 * step : step;
            surface(dt, sun.y); lap(0);
            advect(dt); lap(1);
            forces(dt); lap(2);
            microphysics(dt); lap(3);
            project(); lap(4);
            simTime_ = simTime_.load() + dt;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            stepMs_ = .9 * stepMs_.load() + .1 * ms;
            // During spin-up publish only near its end.
            if (simTime_.load() + 4 * step > target_) publish(sun);
        }
    }

    Climate climate_;
    uint32_t seed_;
    unsigned threads_ = 1;
    std::vector<float> u_, v_, w_, theta_, qv_, qc_, qr_, phi_, scratch_;
    std::vector<glm::vec3> centre_;
    std::vector<std::complex<float>> spectrum_;
    std::vector<float> t0_, p0_, theta0_, rho0_, rhoW_, qv0_, exner_;
    std::thread worker_;
    std::vector<std::thread> pool_;
    std::mutex poolMutex_;
    std::condition_variable poolWake_, poolDone_;
    std::function<void(int)>* job_ = nullptr;
    int jobCount_ = 0, jobBusy_ = 0;
    std::atomic<int> jobNext_{0};
    uint64_t jobGeneration_ = 0;
    bool poolQuit_ = false;
    mutable std::mutex mutex_, publish_;
    std::condition_variable wake_;
    bool quit_ = false;
    double target_ = 0;
    double spinUp_ = 9000;   // two and a half hours of convection before the first frame
    glm::vec3 sun_{0, 1, 0};
    std::atomic<double> simTime_{0}, stepMs_{0};
    double phaseMs_[5]{};
    std::atomic<uint64_t> published_{0};
    Field previous_, current_;
};

}  // namespace engine::atmosphere

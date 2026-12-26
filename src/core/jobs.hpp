#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace engine::core {

// A small pool of worker threads shared by the engine. Work is handed out as parallel loops: the calling
// thread takes part, so a loop always makes progress, and a loop started from inside another loop is safe.
class JobSystem {
public:
    // The engine-wide pool: one worker per hardware thread beyond the caller's, at least one.
    static JobSystem& shared();

    explicit JobSystem(unsigned workers);
    ~JobSystem();
    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;

    unsigned workerCount() const;

    // Runs body(i) for every i in [0, count) across the workers and the calling thread, and returns when all
    // have finished. If any throw, the exception from the lowest index is rethrown, so failures read the same
    // as a sequential loop's.
    void parallelFor(size_t count, const std::function<void(size_t)>& body);

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Lets the threads that draw go first. For threads doing long work nobody waits for.
void lowerThreadPriority();

// Windows holds programs without a window back to save power: a few slow cores, at half the clock or less.
// Tools that wait for captures, bakes and measurements need all of it. Windowed play is left to the system.
void refusePowerThrottling();

// For the thread that builds every frame of a game that asked for steady frames: full speed, the fast cores of a
// processor that has two kinds, and a place just ahead of ordinary background work.
void favorThisThread();

} // namespace engine::core

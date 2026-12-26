#include "core/jobs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace engine::core {

namespace {

struct Batch {
    size_t count = 0;
    const std::function<void(size_t)>* body = nullptr;
    std::atomic<size_t> next{0};
    std::atomic<size_t> finished{0};
    std::mutex failure;
    size_t failedIndex = static_cast<size_t>(-1);
    std::exception_ptr error;

    // Runs claimed indices until none are left; returns true if this call finished the batch.
    bool work() {
        bool completed = false;
        for (size_t index = next.fetch_add(1); index < count; index = next.fetch_add(1)) {
            try {
                (*body)(index);
            } catch (...) {
                const std::scoped_lock lock(failure);
                if (index < failedIndex) {
                    failedIndex = index;
                    error = std::current_exception();
                }
            }
            completed = finished.fetch_add(1) + 1 == count;
        }
        return completed;
    }
};

// Polls for a moment, without giving the thread up.
template<class Ready>
void spin(const Ready& ready) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(40);
    while (!ready()) {
        for (int pause = 0; pause < 32; ++pause) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
        if (std::chrono::steady_clock::now() >= until) { return; }
    }
}

} // namespace

struct JobSystem::State {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::deque<std::shared_ptr<Batch>> batches;
    std::vector<std::jthread> workers;
    std::atomic<uint64_t> started{0};  // Batches ever queued.
    bool stopping = false;

    void run() {
        uint64_t seen = 0;
        for (;;) {
            std::shared_ptr<Batch> batch;
            // A frame runs several loops back to back; waking a sleeping thread for each costs more than
            // the loop, so look around briefly before going to sleep.
            spin([&] { return started.load(std::memory_order_relaxed) != seen; });
            {
                std::unique_lock lock(mutex);
                seen = started.load(std::memory_order_relaxed);
                wake.wait(lock, [this] { return stopping || !batches.empty(); });
                if (stopping) { return; }
                batch = batches.front();
                if (batch->next.load() >= batch->count) {
                    batches.pop_front();  // Every index is claimed; whoever holds them will finish.
                    continue;
                }
            }
            if (batch->work()) {
                const std::scoped_lock lock(mutex);
                done.notify_all();
            }
        }
    }
};

JobSystem& JobSystem::shared() {
    static JobSystem pool(std::max(1U, std::thread::hardware_concurrency()) - 1U);
    return pool;
}

JobSystem::JobSystem(unsigned workers) : state_(std::make_unique<State>()) {
    state_->workers.reserve(workers);
    for (unsigned index = 0; index < workers; ++index) {
        state_->workers.emplace_back([state = state_.get()] { state->run(); });
    }
}

JobSystem::~JobSystem() {
    {
        const std::scoped_lock lock(state_->mutex);
        state_->stopping = true;
    }
    state_->wake.notify_all();
    state_->workers.clear();  // Joins.
}

unsigned JobSystem::workerCount() const {
    return static_cast<unsigned>(state_->workers.size());
}

void JobSystem::parallelFor(size_t count, const std::function<void(size_t)>& body) {
    if (count == 0) { return; }
    if (count == 1 || state_->workers.empty()) {
        for (size_t index = 0; index < count; ++index) { body(index); }
        return;
    }
    auto batch = std::make_shared<Batch>();
    batch->count = count;
    batch->body = &body;
    {
        const std::scoped_lock lock(state_->mutex);
        state_->batches.push_back(batch);
        state_->started.fetch_add(1, std::memory_order_relaxed);
    }
    state_->wake.notify_all();
    batch->work();
    spin([&] { return batch->finished.load() == count; });
    {
        std::unique_lock lock(state_->mutex);
        state_->done.wait(lock, [&] { return batch->finished.load() == count; });
        std::erase(state_->batches, batch);
    }
    if (batch->error) { std::rethrow_exception(batch->error); }
}

void lowerThreadPriority() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

void refusePowerThrottling() {
#ifdef _WIN32
    PROCESS_POWER_THROTTLING_STATE state{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    // Older versions of Windows do not know it, and do not throttle either.
    static_cast<void>(SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state)));
#endif
}

void favorThisThread() {
#ifdef _WIN32
    refusePowerThrottling();
    THREAD_POWER_THROTTLING_STATE state{THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &state, sizeof(state)));
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    ULONG size = 0;
    GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
    std::vector<unsigned char> bytes(size);
    if (size == 0 || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(bytes.data()), size, &size, GetCurrentProcess(), 0)) { return; }
    BYTE fastest = 0, slowest = 255;
    const auto each = [&](const auto& visit) {
        for (ULONG at = 0; at < size;) {
            const auto* set = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(bytes.data() + at);
            if (set->Size == 0) { return; }
            if (set->Type == CpuSetInformation) { visit(set->CpuSet); }
            at += set->Size;
        }
    };
    each([&](const auto& cpu) { fastest = std::max(fastest, cpu.EfficiencyClass); slowest = std::min(slowest, cpu.EfficiencyClass); });
    if (fastest == slowest) { return; }   // One kind of core: Windows needs no advice.
    std::vector<ULONG> ids;
    each([&](const auto& cpu) { if (cpu.EfficiencyClass == fastest) { ids.push_back(cpu.Id); } });
    // A preference, not a cage: the thread may still run elsewhere when these are all taken.
    static_cast<void>(SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), static_cast<ULONG>(ids.size())));
#endif
}

} // namespace engine::core

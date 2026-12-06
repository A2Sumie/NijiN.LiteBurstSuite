#pragma once
#ifndef EXACT_ROUND
#define EXACT_ROUND 3
#endif
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) && EXACT_ROUND >= 2
#include "neon.hpp"
#endif

namespace edge_fast {
inline int jobs = 1;
inline int strip_budget() { return (EXACT_ROUND >= 3 ? 4 : 1) * 1024 * 1024; }

namespace detail {
#ifdef __APPLE__
using WaitInt = int64_t;
#else
using WaitInt = int32_t;
#endif

inline void relax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
}  // namespace detail

// Persistent low-latency N-thread pool supporting 1..64 threads.
// When max_threads == 2 (e.g., dual Cortex-A53), spawns only 1 background worker.
class Pool {
    alignas(64) std::atomic<detail::WaitInt> epoch_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> sleeping_{0};
    std::atomic<bool> main_waiting_{false};
    int active_workers_ = 1;
    int total_ = 0;
    int chunk_ = 1;
    void *ctx_ = nullptr;
    void (*fn_)(void *, int, int, int) = nullptr;
    std::mutex err_mtx_;
    std::exception_ptr err_;

    alignas(64) std::atomic<int> next_idx_{0};
    alignas(64) std::atomic<detail::WaitInt> active_rem_{0};
    std::vector<std::thread> threads_;

    void run_slices(int wid) {
        try {
            for (;;) {
                const int beg = next_idx_.fetch_add(chunk_, std::memory_order_relaxed);
                if (beg >= total_) break;
                const int end = std::min(total_, beg + chunk_);
                fn_(ctx_, beg, end, wid);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mtx_);
            if (!err_) err_ = std::current_exception();
        }
    }

    void worker_loop(int bg_id, detail::WaitInt seen) {
        for (;;) {
            detail::WaitInt cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int s = 0; s < 1500; ++s) {
                    detail::relax();
                    if (stop_.load(std::memory_order_acquire)) [[unlikely]] return;
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
                while (cur == seen) {
                    if (stop_.load(std::memory_order_acquire)) [[unlikely]] return;
                    sleeping_.fetch_add(1u, std::memory_order_seq_cst);
                    cur = epoch_.load(std::memory_order_seq_cst);
                    if (cur == seen && !stop_.load(std::memory_order_seq_cst))
                        epoch_.wait(seen, std::memory_order_acquire);
                    sleeping_.fetch_sub(1u, std::memory_order_relaxed);
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) [[unlikely]] return;
            seen = cur;
            if (bg_id + 1 < active_workers_) run_slices(bg_id + 1);
            if (active_rem_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_waiting_.load(std::memory_order_seq_cst)) [[unlikely]]
                    active_rem_.notify_one();
            }
        }
    }

    void ensure(size_t need_bg) {
        if (threads_.size() >= need_bg) return;
        const detail::WaitInt init_ep = epoch_.load(std::memory_order_relaxed);
        threads_.reserve(need_bg);
        while (threads_.size() < need_bg) {
            const int bg_id = int(threads_.size());
            threads_.emplace_back([this, bg_id, init_ep] { worker_loop(bg_id, init_ep); });
        }
    }

    template <class Fn>
    static void thunk(void *p, int b, int e, int w) {
        (*static_cast<Fn *>(p))(b, e, w);
    }

public:
    Pool() = default;
    ~Pool() {
        stop_.store(true, std::memory_order_seq_cst);
        epoch_.store(epoch_.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
        epoch_.notify_all();
        for (auto &t : threads_)
            if (t.joinable()) t.join();
    }
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;

    // Static-range dispatch: splits [0, total) into exactly `nw` contiguous blocks (wid in [0..nw)).
    template <class Fn>
    void parallel_blocks(int total, int max_threads, Fn &&fn) {
        if (total <= 0) return;
        const int nw = std::clamp(max_threads, 1, total);
        if (nw <= 1) {
            fn(0, total, 0);
            return;
        }
        auto block_fn = [&](int idx, int, int wid) {
            const int b = (idx * total) / nw;
            const int e = ((idx + 1) * total) / nw;
            if (b < e) fn(b, e, wid);
        };
        parallel_chunks(nw, 1, nw, block_fn);
    }

    // Dynamic chunk dispatch: calls fn(beg, end, wid) for chunks of size `chunk`.
    template <class Fn>
    void parallel_chunks(int total, int chunk, int max_threads, Fn &&fn) {
        if (total <= 0) return;
        const int safe_chunk = std::max(1, chunk);
        const int n_tasks = (total + safe_chunk - 1) / safe_chunk;
        const int nw = std::clamp(max_threads, 1, n_tasks);
        if (nw <= 1) {
            fn(0, total, 0);
            return;
        }
        ensure(size_t(nw - 1));
        using FnT = std::remove_reference_t<Fn>;
        total_ = total;
        chunk_ = safe_chunk;
        active_workers_ = nw;
        ctx_ = const_cast<void *>(static_cast<const void *>(&fn));
        fn_ = &thunk<FnT>;
        err_ = nullptr;
        next_idx_.store(0, std::memory_order_relaxed);
        const detail::WaitInt participants = detail::WaitInt(1 + threads_.size());
        active_rem_.store(participants, std::memory_order_release);
        epoch_.store(epoch_.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0u) [[unlikely]] epoch_.notify_all();
        run_slices(0);
        if (active_rem_.fetch_sub(1, std::memory_order_seq_cst) > 1) {
            for (int s = 0; s < 3000; ++s) {
                if (active_rem_.load(std::memory_order_acquire) == 0) goto done;
                detail::relax();
            }
            main_waiting_.store(true, std::memory_order_seq_cst);
            for (;;) {
                const detail::WaitInt cur = active_rem_.load(std::memory_order_seq_cst);
                if (cur == 0) break;
                active_rem_.wait(cur, std::memory_order_acquire);
            }
            main_waiting_.store(false, std::memory_order_relaxed);
        }
    done:
        if (err_) std::rethrow_exception(err_);
    }
};

inline Pool &pool() {
    static Pool p;
    return p;
}
}  // namespace edge_fast

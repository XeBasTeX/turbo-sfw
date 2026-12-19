// Core Eigen aliases, result types, and parallel execution primitives.

#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>
#include <version> // IWYU pragma: keep (defines __cpp_lib_jthread)

namespace sfw {

// ── Eigen aliases (RowMajor to match NumPy and FFTW3 natively) ──────────────

template <std::floating_point T>
using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;

template <std::floating_point T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <std::floating_point T>
using MatC = Eigen::Matrix<std::complex<T>, Eigen::Dynamic, Eigen::Dynamic,
                           Eigen::RowMajor>;

// Atom positions stored as (K, 2) row-major: each atom's (y, x) is contiguous.
template <std::floating_point T>
using PosMat = Eigen::Matrix<T, Eigen::Dynamic, 2, Eigen::RowMajor>;

// ── SFW result (shared between Python modules via py::module_local()) ───────

// Why the outer loop ended.
enum class StopReason : std::uint8_t {
  Certificate, // max eta <= 1: converged
  Stalled,     // the peak repeated, or recovery stopped improving the fit
  MaxIter,     // the iteration cap was reached: not converged
};

// The name Python sees in Reconstruction.stop_reason.
[[nodiscard]] constexpr std::string_view to_string(StopReason r) noexcept {
  switch (r) {
  case StopReason::Certificate:
    return "certificate";
  case StopReason::Stalled:
    return "stalled";
  case StopReason::MaxIter:
    return "max_iter";
  }
  return "max_iter";
}

struct SFWResult {
  std::vector<double> a;
  std::vector<double> x;
  int n_spikes = 0;
  std::vector<double> energy;
  double max_eta = 0.0;
  double runtime = 0.0;
  StopReason stop_reason = StopReason::MaxIter;
};

// ── Thread primitive (jthread when available, std::thread fallback) ─────────
//
// std::jthread (C++20) RAII-joins on destruction; Apple Clang's libc++ on
// macos-14 lacks it, so we fall back to std::thread + explicit join.

namespace detail {

#if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
using worker_thread = std::jthread;
inline constexpr bool worker_thread_auto_joins = true;
#else
using worker_thread = std::thread;
inline constexpr bool worker_thread_auto_joins = false;
#endif

// Run fn(i) for every i in [0, n) on up to n_threads workers (<= 0 means
// hardware concurrency), including the calling thread.  Captures the first
// exception, abandons remaining work, joins all workers, and rethrows on the
// calling thread so std::terminate is never triggered.
template <std::invocable<int> Fn>
void parallel_for(int n, int n_threads, Fn &&fn) {
  if (n <= 0) {
    return;
  }
  if (n_threads <= 0) {
    n_threads = static_cast<int>(std::thread::hardware_concurrency());
  }
  n_threads = std::min(std::max(n_threads, 1), n);

  if (n_threads == 1) {
    for (int i = 0; i < n; ++i) {
      fn(i);
    }
    return;
  }

  std::atomic<int> cursor{0};
  std::mutex error_mutex;
  std::exception_ptr first_error;

  auto worker = [&] {
    while (true) {
      const int i = cursor.fetch_add(1, std::memory_order_relaxed);
      if (i >= n) {
        break;
      }
      try {
        fn(i);
      } catch (...) {
        const std::scoped_lock lock(error_mutex);
        if (!first_error) {
          first_error = std::current_exception();
        }
        cursor.store(n, std::memory_order_relaxed);
      }
    }
  };

  {
    std::vector<worker_thread> threads;
    threads.reserve(static_cast<size_t>(n_threads - 1));
    for (int t = 0; t < n_threads - 1; ++t) {
      threads.emplace_back(worker);
    }
    worker();
    if constexpr (!worker_thread_auto_joins) {
      for (auto &th : threads) {
        th.join();
      }
    }
  }
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

} // namespace detail
} // namespace sfw

// Discrete measure representation (amplitudes + 2D positions) and atom
// housekeeping: pruning, merging, compaction, and unit-normalised packing.

#pragma once

#include "grid.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sfw {

template <std::floating_point T> struct AtomSet {
  Vec<T> a;
  PosMat<T> x;

  AtomSet() : a(0), x(0, 2) {}
  AtomSet(Vec<T> amps, PosMat<T> pos) : a(std::move(amps)), x(std::move(pos)) {}

  [[nodiscard]] Eigen::Index size() const noexcept {
    return a.size();
  }
  [[nodiscard]] bool empty() const noexcept {
    return a.size() == 0;
  }

  void push(T amp, T py, T px) {
    const Eigen::Index k = a.size();
    a.conservativeResize(k + 1);
    x.conservativeResize(k + 1, Eigen::NoChange);
    a(k) = amp;
    x(k, 0) = py;
    x(k, 1) = px;
  }

  void clamp_nonneg() noexcept {
    a = a.cwiseMax(T(0));
  }

  // Retain only atoms whose index satisfies pred(k).
  template <std::predicate<Eigen::Index> Pred> void compact(Pred &&keep_pred) {
    const Eigen::Index K = size();
    std::vector<Eigen::Index> keep;
    keep.reserve(static_cast<size_t>(K));
    for (Eigen::Index k = 0; k < K; ++k) {
      if (keep_pred(k)) {
        keep.push_back(k);
      }
    }
    if (std::cmp_equal(keep.size(), K)) {
      return;
    }
    const auto n = static_cast<Eigen::Index>(keep.size());
    Vec<T> a2(n);
    PosMat<T> x2(n, 2);
    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index src = keep[static_cast<size_t>(i)];
      a2(i) = a(src);
      x2.row(i) = x.row(src);
    }
    a = std::move(a2);
    x = std::move(x2);
  }

  // Drop atoms whose amplitude lies at or below `tol`.
  void prune(double tol) {
    compact([&](Eigen::Index k) { return static_cast<double>(a(k)) > tol; });
  }

  // Collapse near-duplicate Diracs (Pieper-Walter 2021) using an
  // amplitude-weighted centroid.
  void merge(double merge_dist) {
    if (!(merge_dist > 0.0) || size() < 2) {
      return;
    }
    const Eigen::Index K = size();
    const double merge_dist_sq = merge_dist * merge_dist;
    std::vector<uint8_t> alive(static_cast<size_t>(K), 1);

    for (Eigen::Index i = 0; i < K; ++i) {
      if (alive[static_cast<size_t>(i)] == 0) {
        continue;
      }
      for (Eigen::Index j = i + 1; j < K; ++j) {
        if (alive[static_cast<size_t>(j)] == 0) {
          continue;
        }
        const double dy =
            static_cast<double>(x(i, 0)) - static_cast<double>(x(j, 0));
        const double dx =
            static_cast<double>(x(i, 1)) - static_cast<double>(x(j, 1));
        if ((dy * dy) + (dx * dx) >= merge_dist_sq) {
          continue;
        }
        const double wi = std::abs(static_cast<double>(a(i)));
        const double wj = std::abs(static_cast<double>(a(j)));
        const double wsum = wi + wj;
        if (wsum > 0.0) {
          x(i, 0) = static_cast<T>(((wi * static_cast<double>(x(i, 0))) +
                                    (wj * static_cast<double>(x(j, 0)))) /
                                   wsum);
          x(i, 1) = static_cast<T>(((wi * static_cast<double>(x(i, 1))) +
                                    (wj * static_cast<double>(x(j, 1)))) /
                                   wsum);
        }
        a(i) += a(j);
        alive[static_cast<size_t>(j)] = 0;
      }
    }

    compact([&](Eigen::Index k) { return alive[static_cast<size_t>(k)] != 0; });
  }

  // Pack [a (K), unit-normalised positions (2K)] into `params` so L-BFGS sees
  // O(1) position variables regardless of the caller's physical domain width.
  void pack_unit(Vec<T> &params, const GridSpec &grid) const {
    const Eigen::Index K = size();
    params.resize(3 * K);
    params.head(K) = a;
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [uy, ux] = grid.phys_to_unit(static_cast<double>(x(k, 0)),
                                              static_cast<double>(x(k, 1)));
      params(K + (2 * k)) = static_cast<T>(uy);
      params(K + (2 * k) + 1) = static_cast<T>(ux);
    }
  }

  // Positions are projected onto the atom domain: the frame extended by
  // `margin` pixels, which the forward model represents without wrap-around.
  void unpack_unit(const Vec<T> &params, const GridSpec &grid, Margin margin) {
    const Eigen::Index K = size();
    a = params.head(K);
    const auto [lo_y, hi_y] = grid.unit_bounds_y(margin);
    const auto [lo_x, hi_x] = grid.unit_bounds_x(margin);
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [py, px] = grid.unit_to_phys(
          std::clamp(static_cast<double>(params(K + (2 * k))), lo_y, hi_y),
          std::clamp(static_cast<double>(params(K + (2 * k) + 1)), lo_x, hi_x));
      x(k, 0) = static_cast<T>(py);
      x(k, 1) = static_cast<T>(px);
    }
  }

  void to_result_vectors(std::vector<double> &ao,
                         std::vector<double> &xo) const {
    const Eigen::Index n = size();
    ao.resize(static_cast<size_t>(n));
    xo.resize(2ULL * static_cast<size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
      const auto idx = static_cast<size_t>(i);
      ao[idx] = static_cast<double>(a(i));
      xo[2ULL * idx] = static_cast<double>(x(i, 0));
      xo[(2ULL * idx) + 1] = static_cast<double>(x(i, 1));
    }
  }
};

} // namespace sfw

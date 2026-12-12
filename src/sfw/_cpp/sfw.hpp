// Sliding Frank-Wolfe outer loop, non-negative active-set refit, input
// validation, and parallel batch driver.

#pragma once

#include "atoms.hpp"
#include "forward_model.hpp"
#include "grid.hpp"
#include "objective.hpp"
#include "types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sfw {

// ── Configuration and validation ────────────────────────────────────────────

struct SFWConfig {
  int n_iter = 10;
  double regul = 1e-3;
  double sigma = 0.02;
  int lbfgs_maxiter = 50;
  double tol = 1e-10;
  double merge_dist = -1.0;
  bool l1_abs = true;

  void validate(bool allow_zero_regul = false) const {
    if (!std::isfinite(sigma) || !(sigma > 0.0)) {
      throw std::invalid_argument("sigma must be finite and > 0");
    }
    if (!std::isfinite(regul) ||
        (allow_zero_regul ? regul < 0.0 : regul <= 0.0)) {
      throw std::invalid_argument(allow_zero_regul
                                      ? "regul must be finite and >= 0"
                                      : "regul must be finite and > 0");
    }
    if (n_iter < 0 || lbfgs_maxiter < 0 || !std::isfinite(tol) || tol < 0.0 ||
        !std::isfinite(merge_dist)) {
      throw std::invalid_argument(
          "nIter/lbfgs_maxiter must be non-negative, tol must be finite and "
          ">= 0, and merge_dist must be finite");
    }
  }
};

template <std::floating_point T>
void validate_acquisition(const Eigen::Ref<const Mat<T>> &acq,
                          const GridSpec &grid) {
  grid.validate_even();
  if (!acq.allFinite()) {
    throw std::invalid_argument("acquis must contain only finite values");
  }
}

// Positions must lie in the frame extended by the model's atom margin.
template <std::floating_point T>
void validate_positions(const PosMat<T> &x, const GridSpec &grid,
                        Margin margin) {
  for (Eigen::Index k = 0; k < x.rows(); ++k) {
    if (!grid.contains(static_cast<double>(x(k, 0)),
                       static_cast<double>(x(k, 1)), margin)) {
      throw std::invalid_argument(
          "x outside the grid: positions must lie within " +
          std::to_string(std::max(margin.y, margin.x)) +
          " pixel(s) of the frame [gauche, gauche + (droit-gauche)*Ny/Nx] x "
          "[gauche, droit]");
    }
  }
}

// ── InnerSolver concept ─────────────────────────────────────────────────────
// Each L-BFGS backend (cppoptlib, Ceres) provides a small adapter modelling
// InnerSolver<S, T>.

template <typename S, typename T>
concept InnerSolver =
    std::floating_point<T> && requires(S &s, Vec<T> &a, const PosMat<T> &x,
                                       Vec<T> &params, Eigen::Index K) {
      s.solve_convex(a, x);
      s.solve_joint(params, K);
    };

// ── Non-negative amplitude active-set refit ─────────────────────────────────
// Clamping the unconstrained minimiser at 0 does not give the minimiser over
// {a >= 0}.  Refit on the surviving positive support until it stops shrinking.

template <std::floating_point T,
          std::invocable<const PosMat<T> &, Vec<T> &> SolveFn>
void nonneg_refit(Vec<T> &a, const PosMat<T> &x, SolveFn &&solve) {
  std::vector<Eigen::Index> support(static_cast<size_t>(a.size()));
  std::iota(support.begin(), support.end(), Eigen::Index{0});

  while (true) {
    std::vector<Eigen::Index> keep;
    keep.reserve(support.size());
    for (Eigen::Index k : support) {
      if (a(k) > T(0)) {
        keep.push_back(k);
      }
    }
    if (keep.size() == support.size()) {
      break;
    }
    const auto n = static_cast<Eigen::Index>(keep.size());
    PosMat<T> x_sub(n, 2);
    Vec<T> a_sub(n);
    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index src = keep[static_cast<size_t>(i)];
      x_sub.row(i) = x.row(src);
      a_sub(i) = a(src);
    }
    if (n > 0) {
      solve(x_sub, a_sub);
    }
    a.setZero();
    for (Eigen::Index i = 0; i < n; ++i) {
      a(keep[static_cast<size_t>(i)]) = a_sub(i);
    }
    support.swap(keep);
    if (support.empty()) {
      break;
    }
  }
  a = a.cwiseMax(T(0));
}

// ── Standalone amplitude-only solve ─────────────────────────────────────────

template <std::floating_point T, ForwardOperator<T> Model,
          std::invocable<const PosMat<T> &, Vec<T> &> SolveFn>
[[nodiscard]] std::pair<Vec<T>, double>
optimize_amplitudes_loop(const PosMat<T> &x, const Mat<T> &acq, Model &model,
                         double regul, bool l1_abs, bool nonneg,
                         const Vec<T> *a0, SolveFn &&solve) {
  const Eigen::Index K = x.rows();
  Vec<T> a = (a0 != nullptr) ? *a0 : Vec<T>::Ones(K);
  solve(x, a);
  if (nonneg) {
    nonneg_refit<T>(a, x, solve);
  }
  const T loss = dispatch_penalty<T>(l1_abs, [&](auto penalty) {
    return eval_convex_objective<T, decltype(penalty)>(a, x, acq, regul, model,
                                                       nullptr, penalty);
  });
  return {std::move(a), static_cast<double>(loss)};
}

// ── SFW outer loop ──────────────────────────────────────────────────────────
//
// Stopping (Denoyelle et al. 2019, Remark 8 — signed certificate):
//   "certificate"  max eta <= 1
//   "stalled"      new atom repeats the previous iteration's pixel
//   "max_iter"     n_iter reached

template <std::floating_point T, ForwardOperator<T> Op, InnerSolver<T> Solver>
[[nodiscard]] SFWResult run_sfw_loop(const Eigen::Ref<const Mat<T>> &acq,
                                     Op &model, const SFWConfig &cfg,
                                     Solver &solver) {
  const GridSpec &grid = model.grid();
  const double merge_dist =
      (cfg.merge_dist < 0.0) ? (0.5 * cfg.sigma) : cfg.merge_dist;

  const auto t0 = std::chrono::steady_clock::now();

  AtomSet<T> atoms;
  std::vector<double> energy_hist;
  energy_hist.reserve(static_cast<size_t>(cfg.n_iter));
  double max_val = 0.0;

  // Cached forward image avoids a redundant phi_fwd at the top of each iter.
  Mat<T> fwd = Mat<T>::Zero(grid.ny, grid.nx);
  Mat<T> residual(grid.ny, grid.nx);
  Vec<T> params;

  std::string stop_reason = "max_iter";
  Eigen::Index prev_ri = -1;
  Eigen::Index prev_ci = -1;

  for (int iter = 0; iter < cfg.n_iter; ++iter) {
    // 1. Dual certificate eta = adj(y - phi(a, x)) / regul over the atom
    //    domain; (ri, ci) are frame pixels, negative or >= n in the margin.
    residual = acq - fwd;
    const Mat<T> eta = model.adj(residual) / static_cast<T>(cfg.regul);

    Eigen::Index ri = 0;
    Eigen::Index ci = 0;
    max_val = static_cast<double>(eta.maxCoeff(&ri, &ci));
    ri -= model.margin().y;
    ci -= model.margin().x;
    const bool certified = max_val <= 1.0;
    if (certified || (ri == prev_ri && ci == prev_ci)) {
      stop_reason = certified ? "certificate" : "stalled";
      energy_hist.push_back(static_cast<double>(
          (T(0.5) * residual.squaredNorm()) +
          (static_cast<T>(cfg.regul) * atoms.a.cwiseAbs().sum())));
      break;
    }
    prev_ri = ri;
    prev_ci = ci;

    // 2. Append new Dirac candidate at peak pixel
    const auto [py, px] = grid.peak_pixel_to_phys(ri, ci);
    atoms.push(T(1), static_cast<T>(py), static_cast<T>(px));

    // 3. Convex step: optimise amplitudes with positions fixed
    solver.solve_convex(atoms.a, atoms.x);

    // 4. Joint step: optimise amplitudes and unit-normalised positions
    atoms.pack_unit(params, grid);
    solver.solve_joint(params, atoms.size());
    atoms.unpack_unit(params, grid, model.margin());

    // Project amplitudes to non-negative, then prune & merge near-duplicates.
    atoms.clamp_nonneg();
    atoms.prune(cfg.tol);
    atoms.merge(merge_dist);

    // 5. Update cached forward image and record energy
    if (atoms.empty()) {
      fwd.setZero();
    } else {
      fwd = model.phi_fwd(atoms);
    }
    energy_hist.push_back(static_cast<double>(
        (T(0.5) * (acq - fwd).squaredNorm()) +
        (static_cast<T>(cfg.regul) * atoms.a.cwiseAbs().sum())));
  }

  const double rt =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::vector<double> ao;
  std::vector<double> xo;
  atoms.to_result_vectors(ao, xo);

  return {
      .a = std::move(ao),
      .x = std::move(xo),
      .n_spikes = static_cast<int>(atoms.size()),
      .energy = std::move(energy_hist),
      .max_eta = max_val,
      .runtime = rt,
      .stop_reason = std::move(stop_reason),
  };
}

// ── Parallel batch driver ───────────────────────────────────────────────────
// Pure work-stealing dispatch over frame index [0, n_frames).  Callers supply
// a zero-copy frame-view lambda so large stacks are never duplicated in RAM.

template <std::invocable<int> RunFrameFn>
[[nodiscard]] std::vector<SFWResult>
run_sfw_batch_indexed(int n_frames, int n_threads, RunFrameFn &&run_frame) {
  if (n_frames <= 0) {
    throw std::invalid_argument("batch must contain at least one frame");
  }
  std::vector<SFWResult> results(static_cast<size_t>(n_frames));
  detail::parallel_for(n_frames, n_threads, [&](int i) {
    results[static_cast<size_t>(i)] = run_frame(i);
  });
  return results;
}

} // namespace sfw

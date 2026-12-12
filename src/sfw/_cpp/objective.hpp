// BLASSO convex and joint objective evaluators with compile-time PenaltyPolicy.
//
// Generic over any ForwardOperator.  With ForwardModel there are no heap
// allocations per call once warm: the model applies each atom's PSF stamp
// locally, evaluates the data loss over the frame and samples the adjoint at
// each atom; gradients are written directly to the caller's buffer (or
// skipped when grad_out == nullptr).

#pragma once

#include "forward_model.hpp"
#include "grid.hpp"
#include "types.hpp"

#include <concepts>

namespace sfw {

// ── PenaltyPolicy concept ───────────────────────────────────────────────────

template <typename P, typename T>
concept PenaltyPolicy =
    std::floating_point<T> &&
    requires(const P &p, const Eigen::Ref<const Vec<T>> &a, T ak) {
      { p.value(a) } -> std::convertible_to<T>;
      { p.subgrad(ak) } -> std::convertible_to<T>;
    };

// Standard BLASSO penalty: lam * ||a||_1, subgradient = sgn(a).
template <std::floating_point T> struct L1Penalty {
  [[nodiscard]] T value(const Eigen::Ref<const Vec<T>> &a) const noexcept {
    return a.cwiseAbs().sum();
  }
  [[nodiscard]] T subgrad(T ak) const noexcept {
    if (ak > T(0)) {
      return T(1);
    }
    if (ak < T(0)) {
      return T(-1);
    }
    return T(0);
  }
};

// Diagnostic smooth penalty: lam * sum(a), constant gradient +lam (removes the
// a = 0 kink for line-search diagnostics; not a valid production regulariser).
template <std::floating_point T> struct LinearPenalty {
  [[nodiscard]] T value(const Eigen::Ref<const Vec<T>> &a) const noexcept {
    return a.sum();
  }
  [[nodiscard]] T subgrad(T /*ak*/) const noexcept {
    return T(1);
  }
};

static_assert(PenaltyPolicy<L1Penalty<double>, double>);
static_assert(PenaltyPolicy<LinearPenalty<double>, double>);

// ── Zero-allocation objective + gradient evaluators ─────────────────────────

template <std::floating_point T, PenaltyPolicy<T> Penalty = L1Penalty<T>,
          ForwardOperator<T> Model>
[[nodiscard]] T
eval_convex_objective(const Eigen::Ref<const Vec<T>> &a, const PosMat<T> &x,
                      const Mat<T> &acq, double lam, Model &model,
                      T *grad_out = nullptr, Penalty penalty = {}) {
  const auto eval = model.data_term(a, x, acq, grad_out != nullptr);
  const T loss = eval.data_loss + (static_cast<T>(lam) * penalty.value(a));

  if (grad_out != nullptr) {
    const T lam_t = static_cast<T>(lam);
    for (Eigen::Index k = 0; k < a.size(); ++k) {
      grad_out[k] = eval.adj[k].val + (lam_t * penalty.subgrad(a(k)));
    }
  }
  return loss;
}

// Joint objective over packed [a (K), unit-normalised positions (2K)].
// Reads unit positions directly from `params` without allocating a PosMat.
template <std::floating_point T, PenaltyPolicy<T> Penalty = L1Penalty<T>,
          ForwardOperator<T> Model>
[[nodiscard]] T
eval_joint_objective(const Eigen::Ref<const Vec<T>> &params, Eigen::Index K,
                     const Mat<T> &acq, double lam, Model &model,
                     T *grad_out = nullptr, Penalty penalty = {}) {
  const GridSpec &grid = model.grid();
  const auto eval = model.data_term_unit(params, K, acq, grad_out != nullptr);
  const T loss =
      eval.data_loss + (static_cast<T>(lam) * penalty.value(params.head(K)));

  if (grad_out != nullptr) {
    // d(pixel)/d(unit coordinate) along each axis.
    const auto scale_y = static_cast<T>(grid.ny - 1);
    const auto scale_x = static_cast<T>(grid.nx - 1);
    const T lam_t = static_cast<T>(lam);

    for (Eigen::Index k = 0; k < K; ++k) {
      const auto &b = eval.adj[k];
      const T ak = params(k);
      grad_out[k] = b.val + (lam_t * penalty.subgrad(ak));
      grad_out[K + (2 * k)] = ak * b.d_pi * scale_y;
      grad_out[K + (2 * k) + 1] = ak * b.d_pj * scale_x;
    }
  }
  return loss;
}

// Runtime dispatch helper for the diagnostic `l1_abs` flag.
template <std::floating_point T, typename Fn>
decltype(auto) dispatch_penalty(bool l1_abs, Fn &&fn) {
  if (l1_abs) {
    return fn(L1Penalty<T>{});
  }
  return fn(LinearPenalty<T>{});
}

} // namespace sfw

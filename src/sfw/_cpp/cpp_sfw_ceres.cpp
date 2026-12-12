// Sliding Frank-Wolfe for SMLM — Ceres L-BFGS backend (_cpp_sfw_ceres).
//
// The forward model, SFW loop and Python glue are shared (src/sfw/_cpp/); this
// file adapts Ceres's GradientProblemSolver to the InnerSolver concept and
// describes the backend's options.
//
// Ceres GradientProblem only supports double precision (float64-only).
//
// Ceres solver configuration rationale (from gradient_problem_solver.h):
//   - function_tolerance / parameter_tolerance / gradient_tolerance: Ceres
//     defaults (1e-6, 1e-8, 1e-10).
//   - use_approximate_eigenvalue_bfgs_scaling = false (Ceres default): better
//     when parameter sensitivities vary (amplitudes vs. positions).
//   - line_search_interpolation_type = CUBIC (Ceres default): clean on real
//     SMLM frames and ~35% faster than BISECTION; QUADRATIC degenerates
//     against the L1 kink.

#include "cpp_sfw_common.hpp"
#include "pybind_common.hpp"

#include <ceres/ceres.h>

#include <concepts>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace py = pybind11;

namespace {

// ── Ceres FirstOrderFunction adapters (zero-copy evaluation) ────────────────

template <sfw::PenaltyPolicy<double> Penalty,
          sfw::ForwardOperator<double> Model>
struct ConvexFunction final : ceres::FirstOrderFunction {
  const sfw::PosMat<double> *x_ptr = nullptr;
  const sfw::Mat<double> *acq_ptr = nullptr;
  double lam = 0.0;
  Model *model_ptr = nullptr;
  int K = 0;

  [[nodiscard]] int NumParameters() const override {
    return K;
  }

  bool Evaluate(const double *parameters, double *cost,
                double *gradient) const override {
    const Eigen::Map<const sfw::Vec<double>> a(parameters, K);
    *cost = sfw::eval_convex_objective<double, Penalty>(
        a, *x_ptr, *acq_ptr, lam, *model_ptr, gradient);
    return true;
  }
};

template <sfw::PenaltyPolicy<double> Penalty,
          sfw::ForwardOperator<double> Model>
struct JointFunction final : ceres::FirstOrderFunction {
  int K = 0;
  const sfw::Mat<double> *acq_ptr = nullptr;
  double lam = 0.0;
  Model *model_ptr = nullptr;

  [[nodiscard]] int NumParameters() const override {
    return 3 * K;
  }

  bool Evaluate(const double *parameters, double *cost,
                double *gradient) const override {
    const Eigen::Index parameter_count = static_cast<Eigen::Index>(3) * K;
    const Eigen::Map<const sfw::Vec<double>> params(parameters,
                                                    parameter_count);
    *cost = sfw::eval_joint_objective<double, Penalty>(params, K, *acq_ptr, lam,
                                                       *model_ptr, gradient);
    return true;
  }
};

// ── Ceres option helpers ────────────────────────────────────────────────────

[[nodiscard]] ceres::LineSearchInterpolationType
parse_interp(std::string_view name) {
  const std::string up = sfw::pybind::to_upper(name);
  if (up == "BISECTION") {
    return ceres::BISECTION;
  }
  if (up == "QUADRATIC") {
    return ceres::QUADRATIC;
  }
  if (up == "CUBIC") {
    return ceres::CUBIC;
  }
  throw std::invalid_argument(
      "line_search_interpolation must be BISECTION, QUADRATIC, or CUBIC");
}

[[nodiscard]] ceres::GradientProblemSolver::Options
make_ceres_options(int maxiter, int lbfgs_memory,
                   ceres::LineSearchInterpolationType interp) {
  if (lbfgs_memory <= 0) {
    throw std::invalid_argument("lbfgs_memory must be > 0");
  }
  ceres::GradientProblemSolver::Options opts;
  opts.line_search_direction_type = ceres::LBFGS;
  opts.line_search_type = ceres::WOLFE;
  opts.line_search_interpolation_type = interp;
  opts.max_lbfgs_rank = lbfgs_memory;
  opts.max_num_iterations = maxiter;
  opts.logging_type = ceres::SILENT;
  opts.minimizer_progress_to_stdout = false;
  // Ceres discards all progress when a solve ends in FAILURE (e.g. a line
  // search that cannot satisfy Wolfe at the L1 kink); keeping the parameters
  // in step with every accepted iterate returns the best point reached.
  opts.update_state_every_iteration = true;
  // An invalid configuration makes ceres::Solve return without solving and
  // only log the reason, so reject it here instead.
  if (std::string err; !opts.IsValid(&err)) {
    throw std::invalid_argument("invalid Ceres options: " + err);
  }
  return opts;
}

// ── InnerSolver adapter for Ceres L-BFGS ────────────────────────────────────

template <sfw::ForwardOperator<double> Model> struct CeresSolver {
  Model &model;
  const sfw::Mat<double> &acq;
  double regul;
  int maxiter;
  bool l1_abs;
  const ceres::GradientProblemSolver::Options &opts;

  void solve_convex(sfw::Vec<double> &a, const sfw::PosMat<double> &x) const {
    if (a.size() == 0 || maxiter <= 0) {
      return;
    }
    sfw::dispatch_penalty<double>(l1_abs, [&](auto penalty) {
      using Penalty = decltype(penalty);
      auto fn = std::make_unique<ConvexFunction<Penalty, Model>>();
      fn->x_ptr = &x;
      fn->acq_ptr = &acq;
      fn->lam = regul;
      fn->model_ptr = &model;
      fn->K = static_cast<int>(a.size());
      const ceres::GradientProblem problem(fn.release());
      ceres::GradientProblemSolver::Summary summary;
      ceres::Solve(opts, problem, a.data(), &summary);
    });
  }

  void solve_joint(sfw::Vec<double> &params, Eigen::Index K) const {
    if (K == 0 || maxiter <= 0) {
      return;
    }
    sfw::dispatch_penalty<double>(l1_abs, [&](auto penalty) {
      using Penalty = decltype(penalty);
      auto fn = std::make_unique<JointFunction<Penalty, Model>>();
      fn->K = static_cast<int>(K);
      fn->acq_ptr = &acq;
      fn->lam = regul;
      fn->model_ptr = &model;
      const ceres::GradientProblem problem(fn.release());
      ceres::GradientProblemSolver::Summary summary;
      ceres::Solve(opts, problem, params.data(), &summary);
    });
  }
};

static_assert(sfw::InnerSolver<CeresSolver<sfw::ForwardModel<double>>, double>);

// ── Backend traits ──────────────────────────────────────────────────────────

struct CeresBackend {
  static constexpr std::string_view kModuleDoc =
      "Sliding Frank-Wolfe with Ceres L-BFGS (float64 only).";
  static constexpr std::string_view kOptionsDoc =
      "lbfgs_memory              : L-BFGS history length (default 10)\n"
      "line_search_interpolation : Wolfe step interpolation, 'CUBIC'\n"
      "                            (default), 'QUADRATIC' or 'BISECTION'\n"
      "l1_abs                    : diagnostic; False replaces |a| by a in\n"
      "                            the penalty (not a valid regulariser)\n";
  static constexpr double kDefaultTol = 1e-5;
  static constexpr bool kSupportsFloat32 = false;

  struct Options {
    ceres::GradientProblemSolver::Options solver;
  };

  static Options parse(sfw::pybind::OptionReader &reader, sfw::SFWConfig &cfg) {
    const int memory = reader.take<int>("lbfgs_memory", 10);
    const auto interp = parse_interp(
        reader.take<std::string>("line_search_interpolation", "CUBIC"));
    cfg.l1_abs = reader.take<bool>("l1_abs", true);
    return {.solver = make_ceres_options(cfg.lbfgs_maxiter, memory, interp)};
  }

  template <std::floating_point T, sfw::ForwardOperator<T> Model, typename Fn>
    requires std::same_as<T, double>
  static decltype(auto) with_solver(Model &model, const sfw::Mat<T> &acq,
                                    const sfw::SFWConfig &cfg,
                                    const Options &opts, Fn &&fn) {
    CeresSolver<Model> solver{
        .model = model,
        .acq = acq,
        .regul = cfg.regul,
        .maxiter = cfg.lbfgs_maxiter,
        .l1_abs = cfg.l1_abs,
        .opts = opts.solver,
    };
    return fn(solver);
  }
};

static_assert(sfw::pybind::SolverBackend<CeresBackend>);

} // namespace

PYBIND11_MODULE(_cpp_sfw_ceres, m) {
  sfw::pybind::register_backend<CeresBackend>(m);
}

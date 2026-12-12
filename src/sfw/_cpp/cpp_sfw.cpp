// Sliding Frank-Wolfe for SMLM — cppoptlib L-BFGS backend (_cpp_sfw).
//
// The forward model, SFW loop and Python glue are shared (src/sfw/_cpp/); this
// file adapts cppoptlib's L-BFGS to the InnerSolver concept, describes the
// backend's options, and adds the FFT `render` entry point.
//
// cppoptlib's L-BFGS memory is a compile-time template parameter, fixed here
// at m = 10.

#include "cpp_sfw_common.hpp"
#include "pybind_common.hpp"

#include "cppoptlib/function.h"
#include "cppoptlib/linesearch/hager_zhang.h"
#include "cppoptlib/linesearch/more_thuente.h"
#include "cppoptlib/solver/lbfgs.h"

#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace py = pybind11;

namespace {

constexpr int kLbfgsMemory = 10;

// ── Line-search selection ───────────────────────────────────────────────────
// MoreThuente is the default (~8x faster than Hager-Zhang on smooth SMLM
// objectives); Hager-Zhang is more robust at the L1 kink at a = 0.

enum class LineSearchKind : std::uint8_t { MoreThuente, HagerZhang };

[[nodiscard]] LineSearchKind parse_line_search(std::string_view s) {
  const std::string up = sfw::pybind::to_upper(s);
  if (up == "MORE_THUENTE" || up == "MORETHUENTE" || up == "MT") {
    return LineSearchKind::MoreThuente;
  }
  if (up == "HAGER_ZHANG" || up == "HAGERZHANG" || up == "HZ") {
    return LineSearchKind::HagerZhang;
  }
  throw std::invalid_argument(
      "line_search must be 'MORE_THUENTE' (default) or 'HAGER_ZHANG'");
}

template <typename Fn>
decltype(auto) dispatch_line_search(LineSearchKind ls, Fn &&fn) {
  switch (ls) {
  case LineSearchKind::MoreThuente:
    return fn.template operator()<cppoptlib::solver::linesearch::MoreThuente>();
  case LineSearchKind::HagerZhang:
    return fn.template operator()<cppoptlib::solver::linesearch::HagerZhang>();
  }
  throw std::invalid_argument("unknown LineSearchKind");
}

// ── cppoptlib CRTP problem wrappers ─────────────────────────────────────────

template <std::floating_point T, typename Derived>
using CppOptBase = std::conditional_t<std::is_same_v<T, float>,
                                      cppoptlib::function::FunctionXf<Derived>,
                                      cppoptlib::function::FunctionXd<Derived>>;

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#endif

template <std::floating_point T, sfw::ForwardOperator<T> Model>
struct ConvexProblem : CppOptBase<T, ConvexProblem<T, Model>> {
  using Base = CppOptBase<T, ConvexProblem<T, Model>>;
  using VectorType = Base::VectorType;

  const sfw::PosMat<T> *x_ptr = nullptr;
  const sfw::Mat<T> *acq_ptr = nullptr;
  double lam = 0.0;
  Model *model_ptr = nullptr;

  T operator()(const VectorType &a_vec, VectorType *grad = nullptr) const {
    T *grad_ptr = nullptr;
    if (grad != nullptr) {
      grad->resize(a_vec.size());
      grad_ptr = grad->data();
    }
    return sfw::eval_convex_objective<T>(a_vec, *x_ptr, *acq_ptr, lam,
                                         *model_ptr, grad_ptr);
  }
};

template <std::floating_point T, sfw::ForwardOperator<T> Model>
struct JointProblem : CppOptBase<T, JointProblem<T, Model>> {
  using Base = CppOptBase<T, JointProblem<T, Model>>;
  using VectorType = Base::VectorType;

  Eigen::Index K = 0;
  const sfw::Mat<T> *acq_ptr = nullptr;
  double lam = 0.0;
  Model *model_ptr = nullptr;

  T operator()(const VectorType &params, VectorType *grad = nullptr) const {
    T *grad_ptr = nullptr;
    if (grad != nullptr) {
      grad->resize(params.size());
      grad_ptr = grad->data();
    }
    return sfw::eval_joint_objective<T>(params, K, *acq_ptr, lam, *model_ptr,
                                        grad_ptr);
  }
};

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

// Standard Nocedal-style stopping tolerances (relative grad norm 1e-5, plateau
// test past=3 / past_delta=1e-6) bounded by `maxiter`.
template <typename FuncT> auto make_iter_progress(int maxiter) {
  using S = FuncT::ScalarType;
  using StateT = cppoptlib::function::FunctionState<S, FuncT::Dimension>;
  auto p = cppoptlib::solver::DefaultStoppingSolverProgress<FuncT, StateT>();
  p.num_iterations = static_cast<size_t>(maxiter);
  return p;
}

// ── InnerSolver adapter for cppoptlib L-BFGS ────────────────────────────────

template <std::floating_point T, sfw::ForwardOperator<T> Model,
          template <class, int> class LS>
struct CppOptLibSolver {
  Model &model;
  const sfw::Mat<T> &acq;
  double regul;
  int maxiter;

  void solve_convex(sfw::Vec<T> &a, const sfw::PosMat<T> &x) const {
    if (a.size() == 0 || maxiter <= 0) {
      return;
    }
    ConvexProblem<T, Model> prob;
    prob.x_ptr = &x;
    prob.acq_ptr = &acq;
    prob.lam = regul;
    prob.model_ptr = &model;
    cppoptlib::solver::Lbfgs<ConvexProblem<T, Model>, kLbfgsMemory, LS> solver(
        make_iter_progress<ConvexProblem<T, Model>>(maxiter));
    cppoptlib::function::FunctionState<T> state(a);
    a = std::get<0>(solver.Minimize(prob, state)).x;
  }

  void solve_joint(sfw::Vec<T> &params, Eigen::Index K) const {
    if (K == 0 || maxiter <= 0) {
      return;
    }
    JointProblem<T, Model> prob;
    prob.K = K;
    prob.acq_ptr = &acq;
    prob.lam = regul;
    prob.model_ptr = &model;
    cppoptlib::solver::Lbfgs<JointProblem<T, Model>, kLbfgsMemory, LS> solver(
        make_iter_progress<JointProblem<T, Model>>(maxiter));
    cppoptlib::function::FunctionState<T> state(params);
    params = std::get<0>(solver.Minimize(prob, state)).x;
  }
};

static_assert(sfw::InnerSolver<
              CppOptLibSolver<double, sfw::ForwardModel<double>,
                              cppoptlib::solver::linesearch::MoreThuente>,
              double>);

// ── Backend traits ──────────────────────────────────────────────────────────

struct CppOptLibBackend {
  static constexpr std::string_view kModuleDoc =
      "Sliding Frank-Wolfe with cppoptlib L-BFGS (float32 or float64).";
  static constexpr std::string_view kOptionsDoc =
      "line_search  : 'MORE_THUENTE' (default) or 'HAGER_ZHANG' (more robust\n"
      "               at the L1 kink at a = 0, slower)\n"
      "lbfgs_memory : must be 10 (fixed at compile time)\n";
  static constexpr double kDefaultTol = 1e-10;
  static constexpr bool kSupportsFloat32 = true;

  struct Options {
    LineSearchKind line_search = LineSearchKind::MoreThuente;
  };

  static Options parse(sfw::pybind::OptionReader &reader,
                       sfw::SFWConfig & /*cfg*/) {
    Options opts;
    opts.line_search = parse_line_search(
        reader.take<std::string>("line_search", "MORE_THUENTE"));
    if (reader.take<int>("lbfgs_memory", kLbfgsMemory) != kLbfgsMemory) {
      throw std::invalid_argument(
          "lbfgs_memory is fixed at 10 in the cppoptlib backend");
    }
    return opts;
  }

  template <std::floating_point T, sfw::ForwardOperator<T> Model, typename Fn>
  static decltype(auto) with_solver(Model &model, const sfw::Mat<T> &acq,
                                    const sfw::SFWConfig &cfg,
                                    const Options &opts, Fn &&fn) {
    return dispatch_line_search(opts.line_search,
                                [&]<template <class, int> class LS> {
                                  CppOptLibSolver<T, Model, LS> solver{
                                      .model = model,
                                      .acq = acq,
                                      .regul = cfg.regul,
                                      .maxiter = cfg.lbfgs_maxiter,
                                  };
                                  return fn(solver);
                                });
  }
};

static_assert(sfw::pybind::SolverBackend<CppOptLibBackend>);

// ── FFT rendering through the forward operator ──────────────────────────────

template <std::floating_point T>
py::array_t<T> render_impl(const sfw::pybind::CArray<T> &a_arr,
                           const sfw::pybind::CArray<T> &x_arr,
                           const sfw::GridSpec &grid, double sigma) {
  if (a_arr.ndim() != 1) {
    throw std::invalid_argument("a must be 1-D");
  }
  const sfw::PosMat<T> x = sfw::pybind::parse_positions_2d<T>(x_arr);
  if (a_arr.shape(0) != x.rows()) {
    throw std::invalid_argument("a and x must have matching first dim");
  }
  grid.validate_even();
  if (!std::isfinite(sigma) || !(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be finite and > 0");
  }

  const Eigen::Map<const sfw::Vec<T>> a(a_arr.data(), a_arr.shape(0));
  sfw::Mat<T> img;
  {
    const py::gil_scoped_release release;
    auto model = sfw::get_model<T>(grid, sigma);
    img = model.phi_fwd(a, x);
  }
  return sfw::pybind::mat_to_numpy<T>(img);
}

py::array render(const py::object &a_obj, const py::object &x_obj, int N_out_y,
                 int N_out_x, double gauche, double droit, double sigma,
                 const std::string &dtype) {
  const sfw::GridSpec grid{
      .ny = N_out_y,
      .nx = N_out_x,
      .gauche = gauche,
      .droit = droit,
  };
  return sfw::pybind::dispatch_backend_dtype<CppOptLibBackend, py::array>(
      dtype, [&]<std::floating_point T>() -> py::array {
        return render_impl<T>(py::cast<sfw::pybind::CArray<T>>(a_obj),
                              py::cast<sfw::pybind::CArray<T>>(x_obj), grid,
                              sigma);
      });
}

} // namespace

PYBIND11_MODULE(_cpp_sfw, m) {
  sfw::pybind::register_backend<CppOptLibBackend>(m);

  m.def("render", &render, py::arg("a"), py::arg("x"), py::arg("N_out_y"),
        py::arg("N_out_x"), py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
        py::arg("sigma") = 0.005, py::arg("dtype") = "float64",
        "Render (a, x) through the forward operator (scatter + FFT\n"
        "convolution with a Gaussian of width sigma) on an (N_out_y, N_out_x)\n"
        "grid with even sides; x is (n, 2) [y, x] in position units.");
}

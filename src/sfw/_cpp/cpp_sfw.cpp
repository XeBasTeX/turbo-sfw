// CPU implementation of Sliding Frank-Wolfe for SMLM — cppoptlib L-BFGS
// backend.
//
// Design choices (the codebase previously had a JAX/XLA prototype; these notes
// record why the C++ path is structured differently):
//   - Scatter phi only (bilinear + FFT). No NUFFT: that was a workaround for
//     GPU compute capability < 7.0, irrelevant on CPU.
//   - Dynamic std::vector for spikes. No pre-allocated max_spikes buffer:
//     that was an XLA static-shape constraint (lax.while_loop).
//   - L-BFGS with Hager-Zhang line search (cppoptlib). No fixed-iter scan loop:
//     that was needed to compile the whole optimiser into one XLA kernel.
//
// The SFW outer loop, atom merging, and batch driver live in cpp_sfw_common.hpp
// and are shared with the Ceres backend; this file only supplies the
// cppoptlib-flavoured convex / joint L-BFGS solver lambdas.
//
// NOTE: The cppoptlib L-BFGS memory is a compile-time template parameter fixed
// at m=10.  The lbfgs_memory argument is accepted for API compatibility with
// _cpp_sfw_ceres (which uses runtime-configurable memory) but has no effect.

#include "cpp_sfw_common.hpp"

#include "cppoptlib/function.h"
#include "cppoptlib/linesearch/hager_zhang.h"
#include "cppoptlib/linesearch/more_thuente.h"
#include "cppoptlib/solver/lbfgs.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace py = pybind11;

// ── Line-search selection ────────────────────────────────────────────────────
// cppoptlib's `Lbfgs` requires the State-returning `Search` overload, which
// only `MoreThuente` and `HagerZhang` provide (`Armijo` ships ScalarType-only).
// MoreThuente is cppoptlib's own default and on smooth-ish SMLM objectives
// runs ~8× faster than Hager-Zhang for an equivalent reconstruction (see
// bench_cpp_backends.py).  Hager-Zhang remains available because its extra
// interval safeguards can help on inputs that trip Wolfe interpolation on the
// L1 kink at a=0 — keep it opt-in for callers that have observed such cases.
enum class LineSearchKind : std::uint8_t { MoreThuente, HagerZhang };

LineSearchKind parse_line_search(const std::string &s) {
  std::string up;
  up.reserve(s.size());
  for (char c : s) {
    up.push_back(
        static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  }
  // accept "MORE_THUENTE", "MORETHUENTE", "MT" and the HagerZhang spellings
  if (up == "MORE_THUENTE" || up == "MORETHUENTE" || up == "MT") {
    return LineSearchKind::MoreThuente;
  }
  if (up == "HAGER_ZHANG" || up == "HAGERZHANG" || up == "HZ") {
    return LineSearchKind::HagerZhang;
  }
  throw std::invalid_argument(
      "line_search must be 'MORE_THUENTE' (default) or 'HAGER_ZHANG'");
}

// ── cppoptlib problem types ──────────────────────────────────────────────────
// CRTP structs wrapping the two loss functions.  CppOptBase selects
// FunctionXf or FunctionXd based on T.

template <typename T, typename Derived>
using CppOptBase = std::conditional_t<std::is_same_v<T, float>,
                                      cppoptlib::function::FunctionXf<Derived>,
                                      cppoptlib::function::FunctionXd<Derived>>;

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#endif

template <typename T> struct ConvexProblem : CppOptBase<T, ConvexProblem<T>> {
  using Base = CppOptBase<T, ConvexProblem<T>>;
  using VectorType = Base::VectorType;

  const Mat<T> *x_ptr;
  const MatC<T> *acq_f_ptr; // rfft2(acquisition), precomputed once per frame
  double lam;
  const ForwardModel<T> *model_ptr;

  T operator()(const VectorType &a_vec, VectorType *grad = nullptr) const {
    auto [L, g] = loss_grad_a<T>(a_vec, *x_ptr, *acq_f_ptr, lam, *model_ptr,
                                 true, grad != nullptr);
    if (grad) {
      *grad = g;
    }
    return L;
  }
};

template <typename T> struct JointProblem : CppOptBase<T, JointProblem<T>> {
  using Base = CppOptBase<T, JointProblem<T>>;
  using VectorType = Base::VectorType;

  int K;
  const MatC<T> *acq_f_ptr; // rfft2(acquisition), precomputed once per frame
  double lam;
  const ForwardModel<T> *model_ptr;

  T operator()(const VectorType &params, VectorType *grad = nullptr) const {
    auto [L, g] = loss_grad_joint<T>(params, K, *acq_f_ptr, lam, *model_ptr,
                                     true, grad != nullptr);
    if (grad) {
      *grad = g;
    }
    return L;
  }
};

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

// Progress with standard L-BFGS stopping tolerances (Nocedal-style: relative
// gradient-norm 1e-5, plateau test past=3 / past_delta=1e-6 — see
// cppoptlib/solver/progress.h::DefaultStoppingSolverProgress) bounded by an
// outer iteration cap.  Previously this zeroed every threshold, forcing each
// L-BFGS call to run all `maxiter` iterations even after convergence — making
// the SFW outer loop ~15× slower than the Ceres backend on real data even
// though the per-iteration cost is comparable.  The Ceres backend already
// inherits Ceres' default function/gradient/parameter tolerances; this brings
// the cppoptlib backend in line.
template <typename FuncT> auto make_iter_progress(int maxiter) {
  using S = FuncT::ScalarType;
  using StateT = cppoptlib::function::FunctionState<S, FuncT::Dimension>;
  auto p = cppoptlib::solver::DefaultStoppingSolverProgress<FuncT, StateT>();
  p.num_iterations = static_cast<size_t>(maxiter);
  return p;
}

// ── Core SFW computation ─────────────────────────────────────────────────────

template <template <class, int> class LS, typename T>
SFWResult run_sfw_cppoptlib_impl(const Mat<T> &acq, int Ny, int Nx, int nIter,
                                 double regul, double gauche, double droit,
                                 double sigma, int lbfgs_maxiter, double tol,
                                 double merge_dist,
                                 const Mat<T> *custom_psf = nullptr) {
  ForwardModel<T> model =
      get_model<T>(Ny, Nx, gauche, droit, sigma, custom_psf);
  // rfft2(acquisition) once per frame — reused by every inner-solve evaluation.
  const MatC<T> acq_f = model.rfft(acq);

  auto solve_convex = [&](Vec<T> &a, const Mat<T> &x) {
    if (lbfgs_maxiter <= 0) {
      return;
    }
    ConvexProblem<T> prob;
    prob.x_ptr = &x;
    prob.acq_f_ptr = &acq_f;
    prob.lam = regul;
    prob.model_ptr = &model;
    cppoptlib::solver::Lbfgs<ConvexProblem<T>, 10, LS> solver(
        make_iter_progress<ConvexProblem<T>>(lbfgs_maxiter));
    cppoptlib::function::FunctionState<T> state(a);
    a = std::get<0>(solver.Minimize(prob, state)).x;
  };

  auto solve_joint = [&](Vec<T> &params, int K) {
    if (lbfgs_maxiter <= 0) {
      return;
    }
    JointProblem<T> prob;
    prob.K = K;
    prob.acq_f_ptr = &acq_f;
    prob.lam = regul;
    prob.model_ptr = &model;
    cppoptlib::solver::Lbfgs<JointProblem<T>, 10, LS> solver(
        make_iter_progress<JointProblem<T>>(lbfgs_maxiter));
    cppoptlib::function::FunctionState<T> state(params);
    params = std::get<0>(solver.Minimize(prob, state)).x;
  };

  return run_sfw_loop<T>(acq, model, nIter, regul, sigma, tol, merge_dist,
                         solve_convex, solve_joint);
}

template <typename T>
SFWResult run_sfw_cppoptlib(const Mat<T> &acq, int Ny, int Nx, int nIter,
                            double regul, double gauche, double droit,
                            double sigma, int lbfgs_maxiter, double tol,
                            double merge_dist, LineSearchKind ls,
                            const Mat<T> *custom_psf = nullptr) {
  switch (ls) {
  case LineSearchKind::MoreThuente:
    return run_sfw_cppoptlib_impl<cppoptlib::solver::linesearch::MoreThuente,
                                  T>(acq, Ny, Nx, nIter, regul, gauche, droit,
                                     sigma, lbfgs_maxiter, tol, merge_dist,
                                     custom_psf);
  case LineSearchKind::HagerZhang:
    return run_sfw_cppoptlib_impl<cppoptlib::solver::linesearch::HagerZhang, T>(
        acq, Ny, Nx, nIter, regul, gauche, droit, sigma, lbfgs_maxiter, tol,
        merge_dist, custom_psf);
  }
  // unreachable; silences -Wreturn-type on compilers that don't see the
  // enum as exhaustive.
  throw std::invalid_argument("unknown LineSearchKind");
}

// ── Amplitude-only convex solve (fixed positions) ────────────────────────────
// Exposes the SFW inner convex step as a standalone operation: given fixed
// positions `x` and an acquisition, minimise L(a) = ½‖phi(a,x) − y‖² + lam‖a‖₁
// over the amplitudes only.  Same objective/gradient/solver as `solve_convex`
// inside run_sfw_cppoptlib_impl.

template <template <class, int> class LS, typename T>
std::pair<Vec<T>, double>
optimize_amp_cppoptlib_impl(const Mat<T> &acq, const Mat<T> &x, int Ny, int Nx,
                            double regul, double gauche, double droit,
                            double sigma, int lbfgs_maxiter, bool nonneg,
                            const Vec<T> *a0, const Mat<T> *custom_psf) {
  ForwardModel<T> model =
      get_model<T>(Ny, Nx, gauche, droit, sigma, custom_psf);
  const MatC<T> acq_f = model.rfft(acq);
  const int K = static_cast<int>(x.rows());

  auto solve = [&](const Mat<T> &xs, Vec<T> &as) {
    if (as.size() == 0 || lbfgs_maxiter <= 0) {
      return;
    }
    ConvexProblem<T> prob;
    prob.x_ptr = &xs;
    prob.acq_f_ptr = &acq_f;
    prob.lam = regul;
    prob.model_ptr = &model;
    cppoptlib::solver::Lbfgs<ConvexProblem<T>, 10, LS> solver(
        make_iter_progress<ConvexProblem<T>>(lbfgs_maxiter));
    cppoptlib::function::FunctionState<T> state(as);
    as = std::get<0>(solver.Minimize(prob, state)).x;
  };

  Vec<T> a = (a0 != nullptr) ? *a0 : Vec<T>::Ones(K);
  solve(x, a);
  if (nonneg) {
    nonneg_refit<T>(a, x, solve);
  }
  double loss =
      double(loss_grad_a<T>(a, x, acq_f, regul, model, true, false).first);
  return {a, loss};
}

template <typename T>
std::pair<Vec<T>, double>
optimize_amp_cppoptlib(const Mat<T> &acq, const Mat<T> &x, int Ny, int Nx,
                       double regul, double gauche, double droit, double sigma,
                       int lbfgs_maxiter, bool nonneg, LineSearchKind ls,
                       const Vec<T> *a0, const Mat<T> *custom_psf) {
  switch (ls) {
  case LineSearchKind::MoreThuente:
    return optimize_amp_cppoptlib_impl<
        cppoptlib::solver::linesearch::MoreThuente, T>(
        acq, x, Ny, Nx, regul, gauche, droit, sigma, lbfgs_maxiter, nonneg, a0,
        custom_psf);
  case LineSearchKind::HagerZhang:
    return optimize_amp_cppoptlib_impl<
        cppoptlib::solver::linesearch::HagerZhang, T>(
        acq, x, Ny, Nx, regul, gauche, droit, sigma, lbfgs_maxiter, nonneg, a0,
        custom_psf);
  }
  throw std::invalid_argument("unknown LineSearchKind");
}

// ── Single-frame numpy wrapper ───────────────────────────────────────────────

// Convert an optional PSF stamp (numpy, any 2-D float) to a Mat<T>.  Returns
// std::nullopt when `psf_obj` is None.
template <typename T>
std::optional<Mat<T>> psf_to_mat(const py::object &psf_obj) {
  if (psf_obj.is_none()) {
    return std::nullopt;
  }
  auto arr =
      py::cast<py::array_t<T, py::array::c_style | py::array::forcecast>>(
          psf_obj);
  auto buf = arr.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("psf must be a 2D array");
  }
  using RMat =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  int kh = static_cast<int>(buf.shape[0]);
  int kw = static_cast<int>(buf.shape[1]);
  return Mat<T>(
      Eigen::Map<const RMat>(static_cast<const T *>(buf.ptr), kh, kw));
}

// `c_style | forcecast` is load-bearing: without it a strided or F-ordered
// array is accepted as-is and the Eigen::Map below reads Ny*Nx contiguous
// elements from the parent buffer, silently ignoring its strides.
template <typename T>
SFWResult run_sfw_impl(
    py::array_t<T, py::array::c_style | py::array::forcecast> acquis_np,
    double regul, int nIter, double gauche, double droit, double sigma,
    int lbfgs_maxiter, double tol, double merge_dist, LineSearchKind ls,
    const Mat<T> *custom_psf = nullptr) {
  auto buf = acquis_np.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("acquis must be a 2D array");
  }
  int Ny = static_cast<int>(buf.shape[0]);
  int Nx = static_cast<int>(buf.shape[1]);
  if (Ny % 2 != 0 || Nx % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even");
  }

  using RMat =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Mat<T> acq = Eigen::Map<const RMat>(static_cast<const T *>(buf.ptr), Ny, Nx);
  validate_solver_inputs<T>(acq, regul, nIter, gauche, droit, sigma,
                            lbfgs_maxiter, tol, merge_dist);

  py::gil_scoped_release release;
  return run_sfw_cppoptlib<T>(acq, Ny, Nx, nIter, regul, gauche, droit, sigma,
                              lbfgs_maxiter, tol, merge_dist, ls, custom_psf);
}

// ── Amplitude-only convex solve: numpy wrapper ───────────────────────────────

template <typename T>
std::pair<py::array_t<T>, double> optimize_amplitudes_impl(
    py::array_t<T, py::array::c_style | py::array::forcecast> acquis_np,
    py::array_t<T, py::array::c_style | py::array::forcecast> x_np,
    double regul, const py::object &a0_obj, double gauche, double droit,
    double sigma, int lbfgs_maxiter, bool nonneg, LineSearchKind ls,
    const Mat<T> *custom_psf = nullptr) {
  auto buf = acquis_np.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("acquis must be a 2D array");
  }
  int Ny = static_cast<int>(buf.shape[0]);
  int Nx = static_cast<int>(buf.shape[1]);
  if (Ny % 2 != 0 || Nx % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even");
  }

  auto xbuf = x_np.request();
  if (xbuf.ndim != 2 || xbuf.shape[1] != 2) {
    throw std::invalid_argument("x must have shape (K, 2)");
  }
  const int K = static_cast<int>(xbuf.shape[0]);

  using RMat =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Mat<T> acq = Eigen::Map<const RMat>(static_cast<const T *>(buf.ptr), Ny, Nx);
  Mat<T> x = Eigen::Map<const RMat>(static_cast<const T *>(xbuf.ptr), K, 2);
  validate_solver_inputs<T>(acq, regul, 0, gauche, droit, sigma, lbfgs_maxiter,
                            0.0, -1.0, true);
  validate_amp_inputs<T>(x, Ny, Nx, gauche, droit, sigma);

  Vec<T> a0;
  const Vec<T> *a0_ptr = nullptr;
  if (!a0_obj.is_none()) {
    auto a0_arr =
        py::cast<py::array_t<T, py::array::c_style | py::array::forcecast>>(
            a0_obj);
    auto abuf = a0_arr.request();
    if (abuf.ndim != 1 || static_cast<int>(abuf.shape[0]) != K) {
      throw std::invalid_argument("a0 must be 1-D with length == len(x)");
    }
    a0 = Eigen::Map<const Vec<T>>(static_cast<const T *>(abuf.ptr), K);
    a0_ptr = &a0;
  }

  Vec<T> a;
  double loss = 0.0;
  {
    py::gil_scoped_release release;
    std::tie(a, loss) = optimize_amp_cppoptlib<T>(
        acq, x, Ny, Nx, regul, gauche, droit, sigma, lbfgs_maxiter, nonneg, ls,
        a0_ptr, custom_psf);
  }

  py::array_t<T> a_out(K);
  if (K > 0) {
    std::memcpy(a_out.mutable_data(), a.data(), sizeof(T) * K);
  }
  return {a_out, loss};
}

// ── Amplitude-only convex solve: Python-facing dispatcher ────────────────────

py::object optimize_amplitudes(
    py::object acquis_obj, py::object x_obj, double regul, const py::object &a0,
    double gauche, double droit, double sigma, int lbfgs_maxiter,
    int /* lbfgs_memory — fixed (m=10) */, const std::string &dtype,
    const std::string &line_search, bool nonneg, const py::object &psf) {
  const LineSearchKind ls = parse_line_search(line_search);
  if (dtype == "float64" || dtype == "f64" || dtype == "double") {
    auto k = psf_to_mat<double>(psf);
    using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
    auto [a, loss] = optimize_amplitudes_impl<double>(
        py::cast<Arr>(acquis_obj), py::cast<Arr>(x_obj), regul, a0, gauche,
        droit, sigma, lbfgs_maxiter, nonneg, ls, k ? &*k : nullptr);
    return py::make_tuple(a, loss);
  }
  if (dtype == "float32" || dtype == "f32" || dtype == "float") {
    auto k = psf_to_mat<float>(psf);
    using Arr = py::array_t<float, py::array::c_style | py::array::forcecast>;
    auto [a, loss] = optimize_amplitudes_impl<float>(
        py::cast<Arr>(acquis_obj), py::cast<Arr>(x_obj), regul, a0, gauche,
        droit, sigma, lbfgs_maxiter, nonneg, ls, k ? &*k : nullptr);
    return py::make_tuple(a, loss);
  }
  throw std::invalid_argument("dtype must be 'float32' or 'float64'");
}

// ── Parallel batch (std::thread, float64 only) ───────────────────────────────

// Both arrays take `c_style | forcecast` so an F-ordered stack or a strided
// `reguls` slice is materialised C-contiguous instead of being reinterpreted
// through the raw pointers below.
std::vector<SFWResult> run_sfw_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> batch_np,
    py::array_t<double, py::array::c_style | py::array::forcecast> reguls_np,
    int nIter, double gauche, double droit, double sigma, int lbfgs_maxiter,
    int /* lbfgs_memory — fixed at compile time (m=10) */, double tol,
    double merge_dist, int n_threads, const std::string &line_search,
    const py::object &psf) {
  const LineSearchKind ls = parse_line_search(line_search);
  auto psf_mat = psf_to_mat<double>(psf); // one shared PSF for the batch
  const Mat<double> *psf_ptr = psf_mat ? &*psf_mat : nullptr;
  auto bbuf = batch_np.request();
  if (bbuf.ndim != 3) {
    throw std::invalid_argument("batch must be 3-D (n_frames, Ny, Nx)");
  }
  int n_frames = static_cast<int>(bbuf.shape[0]);
  int Ny = static_cast<int>(bbuf.shape[1]);
  int Nx = static_cast<int>(bbuf.shape[2]);
  if (Ny % 2 != 0 || Nx % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even");
  }

  auto rbuf = reguls_np.request();
  if (rbuf.ndim != 1 || static_cast<int>(rbuf.shape[0]) != n_frames) {
    throw std::invalid_argument("reguls must be 1-D with length == n_frames");
  }

  const double *batch_ptr = static_cast<const double *>(bbuf.ptr);
  const double *reguls_ptr = static_cast<const double *>(rbuf.ptr);

  using RMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  std::vector<Mat<double>> frames(n_frames);
  const std::ptrdiff_t frame_stride =
      static_cast<std::ptrdiff_t>(Ny) * static_cast<std::ptrdiff_t>(Nx);
  for (int i = 0; i < n_frames; i++) {
    frames[i] = Eigen::Map<const RMat>(
        batch_ptr + (static_cast<std::ptrdiff_t>(i) * frame_stride), Ny, Nx);
  }
  std::vector<double> reguls(reguls_ptr, reguls_ptr + n_frames);
  for (int i = 0; i < n_frames; i++) {
    validate_solver_inputs<double>(frames[i], reguls[i], nIter, gauche, droit,
                                   sigma, lbfgs_maxiter, tol, merge_dist);
  }

  py::gil_scoped_release release;
  return run_sfw_batch_impl<double>(
      frames, reguls, n_threads, [&](const Mat<double> &acq, double regul) {
        return run_sfw_cppoptlib<double>(acq, Ny, Nx, nIter, regul, gauche,
                                         droit, sigma, lbfgs_maxiter, tol,
                                         merge_dist, ls, psf_ptr);
      });
}

// ── Python-facing dispatcher (single frame) ──────────────────────────────────

SFWResult run_sfw(py::object acquis_obj, double regul, int nIter, double gauche,
                  double droit, double sigma, int lbfgs_maxiter,
                  int /* lbfgs_memory — fixed at compile time (m=10) */,
                  double tol, double merge_dist, const std::string &dtype,
                  const std::string &line_search, const py::object &psf) {
  const LineSearchKind ls = parse_line_search(line_search);
  if (dtype == "float64" || dtype == "f64" || dtype == "double") {
    auto k = psf_to_mat<double>(psf);
    return run_sfw_impl<double>(
        py::cast<
            py::array_t<double, py::array::c_style | py::array::forcecast>>(
            acquis_obj),
        regul, nIter, gauche, droit, sigma, lbfgs_maxiter, tol, merge_dist, ls,
        k ? &*k : nullptr);
  }
  if (dtype == "float32" || dtype == "f32" || dtype == "float") {
    auto k = psf_to_mat<float>(psf);
    return run_sfw_impl<float>(
        py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(
            acquis_obj),
        regul, nIter, gauche, droit, sigma, lbfgs_maxiter, tol, merge_dist, ls,
        k ? &*k : nullptr);
  }
  throw std::invalid_argument("dtype must be 'float32' or 'float64'");
}

// ── Super-resolved rendering ─────────────────────────────────────────────────
// Reuses phi_fwd (bilinear scatter + Gaussian PSF FFT convolution) at an
// arbitrary output grid size. The rendering sigma is independent of the
// acquisition PSF — typically set to localisation precision (PSF / 4–8) for
// a sharper super-resolved look.

template <std::floating_point T>
Mat<T> render_impl(
    const py::array_t<T, py::array::c_style | py::array::forcecast> &a_arr,
    const py::array_t<T, py::array::c_style | py::array::forcecast> &x_arr,
    int N_out_y, int N_out_x, double gauche, double droit, double sigma) {
  if (a_arr.ndim() != 1) {
    throw std::invalid_argument("a must be 1-D");
  }
  if (x_arr.ndim() != 2 || x_arr.shape(1) != 2) {
    throw std::invalid_argument("x must have shape (N, 2)");
  }
  if (a_arr.shape(0) != x_arr.shape(0)) {
    throw std::invalid_argument("a and x must have matching first dim");
  }
  const int n = static_cast<int>(a_arr.shape(0));

  Vec<T> a(n);
  Mat<T> x(n, 2);
  if (n > 0) {
    std::memcpy(a.data(), a_arr.data(), sizeof(T) * n);
    auto x_un = x_arr.template unchecked<2>();
    for (int k = 0; k < n; k++) {
      x(k, 0) = x_un(k, 0);
      x(k, 1) = x_un(k, 1);
    }
  }
  auto model = get_model<T>(N_out_y, N_out_x, gauche, droit, sigma);
  return phi_fwd(a, x, model);
}

template <typename T>
py::array_t<T> eigen_to_numpy_rowmajor(const Mat<T> &img, int Ny, int Nx) {
  // Mat<T> is column-major by default; write into the numpy buffer via a
  // RowMajor Map so the result is in standard (row, col) numpy convention.
  py::array_t<T> out({Ny, Nx});
  using RMat =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<RMat>(out.mutable_data(), Ny, Nx) = img;
  return out;
}

py::array render(py::object a_obj, py::object x_obj, int N_out_y, int N_out_x,
                 double gauche, double droit, double sigma,
                 const std::string &dtype) {
  if (dtype == "float64" || dtype == "f64" || dtype == "double") {
    Mat<double> img =
        render_impl<double>(py::cast<py::array_t<double>>(a_obj),
                            py::cast<py::array_t<double>>(x_obj), N_out_y,
                            N_out_x, gauche, droit, sigma);
    return eigen_to_numpy_rowmajor<double>(img, N_out_y, N_out_x);
  }
  if (dtype == "float32" || dtype == "f32" || dtype == "float") {
    Mat<float> img = render_impl<float>(py::cast<py::array_t<float>>(a_obj),
                                        py::cast<py::array_t<float>>(x_obj),
                                        N_out_y, N_out_x, gauche, droit, sigma);
    return eigen_to_numpy_rowmajor<float>(img, N_out_y, N_out_x);
  }
  throw std::invalid_argument("dtype must be 'float32' or 'float64'");
}

// ── Localised Gaussian splat (batched, multi-threaded) ───────────────────────
// The renderer (`render_splat_frame` + `render_splat_batch_raw`) lives in
// cpp_sfw_common.hpp so `_cpp_sfw_ceres` can expose the same function over its
// own module_local SFWResult. The thin pybind wrapper that allocates the
// numpy output buffer stays per-module.

py::array render_splat_batch(const std::vector<SFWResult> &results, int N_out_y,
                             int N_out_x, double gauche, double droit,
                             double sigma, int n_threads,
                             double radius_sigmas) {
  if (N_out_y <= 0 || N_out_x <= 0) {
    throw std::invalid_argument("N_out_y and N_out_x must be > 0");
  }
  if (!(droit > gauche)) {
    throw std::invalid_argument("droit must be > gauche");
  }
  if (!(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be > 0");
  }
  if (!(radius_sigmas > 0.0)) {
    throw std::invalid_argument("radius_sigmas must be > 0");
  }
  const int n_frames = static_cast<int>(results.size());

  py::array_t<float> out({n_frames, N_out_y, N_out_x});
  float *out_ptr = out.mutable_data();
  std::memset(out_ptr, 0,
              sizeof(float) * static_cast<size_t>(n_frames) *
                  static_cast<size_t>(N_out_y) * static_cast<size_t>(N_out_x));

  py::gil_scoped_release release;
  render_splat_batch_raw(results, out_ptr, N_out_y, N_out_x, gauche, droit,
                         sigma, n_threads, radius_sigmas);
  return out;
}

// ── pybind11 module ──────────────────────────────────────────────────────────

PYBIND11_MODULE(_cpp_sfw, m) {
  m.doc() = "CPU Sliding Frank-Wolfe: scatter phi + closed-form gradients + "
            "cppoptlib L-BFGS";
#ifdef SFW_HAVE_FFTW3
  m.attr("fft_backend") = "fftw3";
#else
  m.attr("fft_backend") = "kissfft";
#endif

  // module_local: scope SFWResult to this .so so it can coexist with the
  // identically-named binding in _cpp_sfw_ceres without a pybind11 type
  // registry clash.
  py::class_<SFWResult>(m, "SFWResult", py::module_local())
      .def_readonly("a", &SFWResult::a)
      .def_readonly("x", &SFWResult::x)
      .def_readonly("n_spikes", &SFWResult::n_spikes)
      .def_readonly("energy", &SFWResult::energy)
      .def_readonly("max_eta", &SFWResult::max_eta)
      .def_readonly("runtime", &SFWResult::runtime);

  m.def(
      "run_sfw", &run_sfw, py::arg("acquis"), py::arg("regul"),
      py::arg("nIter") = 10, py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
      py::arg("sigma") = 0.02, py::arg("lbfgs_maxiter") = 50,
      py::arg("lbfgs_memory") = 10, py::arg("tol") = 1e-10,
      py::arg("merge_dist") = -1.0, py::arg("dtype") = "float64",
      py::arg("line_search") = "MORE_THUENTE", py::arg("psf") = py::none(),
      "Run Sliding Frank-Wolfe on a single 2D frame.\n\n"
      "acquis        : (Ny, Nx) numpy array (float32 or float64); Ny and Nx\n"
      "                must both be even, rectangular frames are supported\n"
      "regul         : L1 regularisation weight lambda\n"
      "nIter         : maximum SFW outer iterations\n"
      "gauche / droit: physical-space bounds for the column (x) axis (default\n"
      "                [0, 1]); the row (y) axis is derived as\n"
      "                [gauche, gauche + (droit-gauche)*Ny/Nx] so the pixel\n"
      "                pitch stays isotropic\n"
      "sigma         : Gaussian PSF standard deviation in physical units\n"
      "lbfgs_maxiter : maximum L-BFGS iterations per step\n"
      "lbfgs_memory  : accepted for API compatibility with _cpp_sfw_ceres;\n"
      "                the cppoptlib L-BFGS memory is fixed at compile time "
      "(m=10)\n"
      "tol           : amplitude pruning threshold (default 1e-10 for "
      "float64,\n"
      "                consider 1e-5 for float32)\n"
      "merge_dist    : collapse atoms closer than this (default sigma/2 when "
      "<0)\n"
      "dtype         : 'float32' or 'float64' (default 'float64')\n"
      "line_search   : 'MORE_THUENTE' (default, ~8x faster on smooth SMLM "
      "objectives)\n"
      "                or 'HAGER_ZHANG' (more robust to the L1 kink at "
      "a=0).\n"
      "psf           : optional (kh, kw) PSF stamp (kh<=Ny, kw<=Nx). When "
      "given,\n"
      "                the forward model convolves with this kernel instead "
      "of\n"
      "                the analytic Gaussian; `sigma` then only sets the\n"
      "                merge_dist default. The stamp is embedded centred + "
      "sum-\n"
      "                normalised. Its pixel scale must match the "
      "acquisition.\n\n"
      "FFT plans (FFTW_MEASURE) and the PSF are cached per-thread per unique\n"
      "(Ny, Nx, gauche, droit, sigma, psf, dtype). SFWResult fields are "
      "always\n"
      "float64. SFWResult.runtime excludes plan/PSF setup time.");

  m.def(
      "optimize_amplitudes", &optimize_amplitudes, py::arg("acquis"),
      py::arg("x"), py::arg("regul"), py::arg("a0") = py::none(),
      py::arg("gauche") = 0.0, py::arg("droit") = 1.0, py::arg("sigma") = 0.02,
      py::arg("lbfgs_maxiter") = 50, py::arg("lbfgs_memory") = 10,
      py::arg("dtype") = "float64", py::arg("line_search") = "MORE_THUENTE",
      py::arg("nonneg") = false, py::arg("psf") = py::none(),
      "Optimise amplitudes only, with positions fixed (the SFW convex "
      "step).\n\n"
      "Minimises L(a) = 0.5*||phi(a,x) - acquis||^2 + regul*||a||_1 over the\n"
      "amplitudes a, holding the positions x fixed.\n\n"
      "acquis        : (Ny, Nx) numpy array (float32 or float64); Ny, Nx even\n"
      "x             : (K, 2) positions; column 0 = y (row), column 1 = x "
      "(col),\n"
      "                in physical units anchored at `gauche`\n"
      "regul         : L1 regularisation weight lambda\n"
      "a0            : optional (K,) initial amplitudes (default: all ones)\n"
      "gauche / droit: physical-space bounds for the column (x) axis; the row\n"
      "                axis is derived to keep the pixel pitch isotropic\n"
      "sigma         : Gaussian PSF standard deviation in physical units\n"
      "lbfgs_maxiter : maximum L-BFGS iterations\n"
      "lbfgs_memory  : accepted for API compatibility; fixed at compile time "
      "(m=10)\n"
      "dtype         : 'float32' or 'float64' (default 'float64')\n"
      "line_search   : 'MORE_THUENTE' (default) or 'HAGER_ZHANG'; see run_sfw\n"
      "nonneg        : if True, constrain a >= 0. Negative amplitudes are\n"
      "                dropped and the survivors refit, so the result is the\n"
      "                minimiser over {a >= 0}, not a clamp of the free "
      "solution\n"
      "psf           : optional (kh, kw) PSF stamp; see run_sfw\n\n"
      "Raises ValueError if droit <= gauche, sigma <= 0, or any position in x\n"
      "lies outside the grid.\n\n"
      "Returns a tuple (a, loss): a is a (K,) numpy array of optimised\n"
      "amplitudes in the `dtype` given above (NOT the dtype of acquis, which\n"
      "is cast to it); loss is the final objective value.");

  m.def(
      "render", &render, py::arg("a"), py::arg("x"), py::arg("N_out_y"),
      py::arg("N_out_x"), py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
      py::arg("sigma") = 0.005, py::arg("dtype") = "float64",
      "Render a discrete measure (a, x) as a super-resolved image.\n\n"
      "a       : (n,) numpy array of amplitudes\n"
      "x       : (n, 2) numpy array of positions; column 0 = y (row), column\n"
      "          1 = x (col), both in physical units anchored at `gauche`\n"
      "N_out_y : output grid height\n"
      "N_out_x : output grid width — typically N_ech * super-resolution "
      "factor\n"
      "sigma   : Gaussian render sigma in physical units (NOT the PSF sigma;\n"
      "          set to the localisation precision, e.g. PSF / 4..8)\n\n"
      "Returns an (N_out_y, N_out_x) numpy array. Uses the same scatter + FFT\n"
      "convolution as the SFW forward operator, with FFT plans cached.");

  m.def(
      "render_splat_batch", &render_splat_batch, py::arg("results"),
      py::arg("N_out_y"), py::arg("N_out_x"), py::arg("gauche") = 0.0,
      py::arg("droit") = 1.0, py::arg("sigma") = 0.005,
      py::arg("n_threads") = 0, py::arg("radius_sigmas") = 4.0,
      "Render a list of SFWResult as a (F, N_out_y, N_out_x) float32 stack\n"
      "via localised Gaussian splatting, parallelised across frames.\n\n"
      "results       : list of SFWResult (e.g. the return of run_sfw_batch)\n"
      "N_out_y       : output grid height\n"
      "N_out_x       : output grid width — typically N_ech * super-res factor\n"
      "sigma         : Gaussian render sigma in physical units (NOT the PSF\n"
      "                sigma; set to localisation precision, e.g. PSF / 4..8)\n"
      "n_threads     : worker threads (0 = hardware_concurrency)\n"
      "radius_sigmas : window half-width in σ (default 4 → >99.99 % mass)\n\n"
      "Each atom is splatted onto a (2r+1)² window with r = "
      "ceil(radius_sigmas\n"
      "· sigma_px), kernel normalised to sum=1 over the windowed support.\n"
      "Cost is O(F · N_atoms · (2r+1)²) — independent of N_out for fixed\n"
      "physical sigma — replacing the F × (N_out² · log N_out) FFT path.");

  m.def("run_sfw_batch", &run_sfw_batch, py::arg("batch"), py::arg("reguls"),
        py::arg("nIter") = 10, py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
        py::arg("sigma") = 0.02, py::arg("lbfgs_maxiter") = 50,
        py::arg("lbfgs_memory") = 10, py::arg("tol") = 1e-10,
        py::arg("merge_dist") = -1.0, py::arg("n_threads") = 0,
        py::arg("line_search") = "MORE_THUENTE", py::arg("psf") = py::none(),
        "Run SFW on a batch of frames in parallel using std::thread.\n\n"
        "batch         : (n_frames, Ny, Nx) float64 numpy array; Ny, Nx must\n"
        "                both be even and may differ\n"
        "reguls        : (n_frames,) float64 numpy array — per-frame "
        "regularisation\n"
        "n_threads     : number of worker threads (0 = hardware_concurrency)\n"
        "lbfgs_memory  : accepted for API compatibility; fixed at compile time "
        "(m=10)\n"
        "line_search   : 'MORE_THUENTE' (default) or 'HAGER_ZHANG'; see "
        "run_sfw.\n\n"
        "Returns a list of SFWResult, one per frame, in input order.\n"
        "Each thread maintains its own FFTW plan / PSF cache.\n"
        "Only float64 is supported (use run_sfw for float32 single frames).");
}

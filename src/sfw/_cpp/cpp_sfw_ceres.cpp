// Eigen + Ceres Solver backend for Sliding Frank-Wolfe (SMLM).
//
// Identical forward model to cpp_sfw.cpp (scatter phi, FFTW, closed-form
// gradients) but replaces cppoptlib L-BFGS with Ceres GradientProblem +
// Wolfe-line-search L-BFGS.  The SFW outer loop, atom merging, and batch
// driver are shared via cpp_sfw_common.hpp; this file only provides the
// Ceres-flavoured convex / joint solver lambdas.
//
// Ceres GradientProblem only supports double precision; this module is
// float64-only.  The Python API is otherwise identical to _cpp_sfw so both
// can be swapped in the benchmark without changes.
//
// Ceres solver configuration rationale (from gradient_problem_solver.h):
//   function_tolerance, parameter_tolerance, gradient_tolerance — Ceres
//   defaults
//       (1e-6, 1e-8, 1e-10). Earlier code disabled the first two on the theory
//       that L1 kinks could trigger spurious early termination, but a 5-frame
//       sweep on data_smlm/real_data_smlm.tif (bench_ceres_realframe.py) shows
//       the kink is not actually hit at the iterates SFW visits — see comment
//       on line_search_interpolation_type below.
//   use_approximate_eigenvalue_bfgs_scaling = false (Ceres default) — correct:
//       the Ceres docs note this hurts when parameter sensitivities vary
//       significantly, which is the case here (amplitudes vs. positions).
//   line_search_interpolation_type = CUBIC (Ceres default) — empirically clean
//       on both synthetic stress tests and real SMLM frames (0 polynomial-root
//       warnings, ~35% faster than BISECTION). QUADRATIC is the actually
//       broken setting (it builds a degree-3 polynomial when a previous
//       sample exists and degenerates against the L1 kink); BISECTION was
//       safe but unnecessarily slow.

#include "cpp_sfw_common.hpp"

#include <ceres/ceres.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>

namespace py = pybind11;

// Use double everywhere (Ceres GradientProblem is double-only).
using T = double;

// Convert an optional PSF stamp (numpy, any 2-D float) to a Mat<T>; nullopt for
// None.  Mirrors the helper in cpp_sfw.cpp (separate translation unit).
inline std::optional<Mat<T>> psf_to_mat(const py::object &psf_obj) {
  if (psf_obj.is_none()) {
    return std::nullopt;
  }
  auto arr = py::cast<py::array_t<T, py::array::c_style | py::array::forcecast>>(
      psf_obj);
  auto buf = arr.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("psf must be a 2D array");
  }
  using RMat =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  int kh = static_cast<int>(buf.shape[0]);
  int kw = static_cast<int>(buf.shape[1]);
  return Mat<T>(Eigen::Map<const RMat>(static_cast<const T *>(buf.ptr), kh, kw));
}

// ── Ceres FirstOrderFunction wrappers ────────────────────────────────────────
// Raw pointers are valid for the duration of ceres::Solve() — they all point
// to stack-local objects in the solver lambdas.  Ceres takes ownership of
// the FirstOrderFunction via GradientProblem, so we use make_unique + release
// to make the ownership transfer explicit and exception-safe.

struct ConvexFunction : public ceres::FirstOrderFunction {
  const Mat<T> *x_ptr;
  const MatC<T> *acq_f_ptr; // rfft2(acquisition), precomputed once per frame
  double lam;
  const ForwardModel<T> *model_ptr;
  int K;
  bool l1_abs;

  int NumParameters() const override { return K; }

  bool Evaluate(const double *parameters, double *cost,
                double *gradient) const override {
    Eigen::Map<const Vec<T>> a(parameters, K);
    auto [L, g] = loss_grad_a<T>(a, *x_ptr, *acq_f_ptr, lam, *model_ptr, l1_abs,
                                 gradient != nullptr);
    *cost = L;
    if (gradient != nullptr) {
      Eigen::Map<Vec<T>>(gradient, K) = g;
    }
    return true;
  }
};

struct JointFunction : public ceres::FirstOrderFunction {
  int K;
  const MatC<T> *acq_f_ptr; // rfft2(acquisition), precomputed once per frame
  double lam;
  const ForwardModel<T> *model_ptr;
  bool l1_abs;

  int NumParameters() const override { return 3 * K; }

  bool Evaluate(const double *parameters, double *cost,
                double *gradient) const override {
    Eigen::Map<const Vec<T>> params(parameters, 3 * K);
    auto [L, g] = loss_grad_joint<T>(params, K, *acq_f_ptr, lam, *model_ptr,
                                     l1_abs, gradient != nullptr);
    *cost = L;
    if (gradient != nullptr) {
      Eigen::Map<Vec<T>>(gradient, 3 * K) = g;
    }
    return true;
  }
};

// interp_type: "BISECTION", "QUADRATIC", or "CUBIC" (case-insensitive).
ceres::LineSearchInterpolationType parse_interp(const std::string &name) {
  std::string up;
  up.reserve(name.size());
  for (char c : name) {
    up.push_back(
        static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  }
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

// Build Ceres solver options tuned for the SFW L1 objective.
// See module-level comment for the rationale behind the interpolation and
// tolerance choices (CUBIC default, Ceres-default tolerances).
ceres::GradientProblemSolver::Options
make_ceres_options(int maxiter, int lbfgs_memory,
                   ceres::LineSearchInterpolationType interp) {
  ceres::GradientProblemSolver::Options opts;
  opts.line_search_direction_type = ceres::LBFGS;
  opts.line_search_type = ceres::WOLFE;
  opts.line_search_interpolation_type = interp;
  opts.max_lbfgs_rank = lbfgs_memory;
  opts.max_num_iterations = maxiter;
  opts.logging_type = ceres::SILENT;
  opts.minimizer_progress_to_stdout = false;
  return opts;
}

// ── Core SFW computation ─────────────────────────────────────────────────────

SFWResult run_sfw_ceres(const Mat<T> &acq, int Ny, int Nx, int nIter,
                        double regul, double gauche, double droit, double sigma,
                        int lbfgs_maxiter, int lbfgs_memory, double tol,
                        double merge_dist,
                        ceres::LineSearchInterpolationType interp, bool l1_abs,
                        const Mat<T> *custom_psf = nullptr) {
  ForwardModel<T> model =
      get_model<T>(Ny, Nx, gauche, droit, sigma, custom_psf);
  // rfft2(acquisition) once per frame — reused by every inner-solve evaluation.
  const MatC<T> acq_f = model.rfft(acq);
  const auto solver_opts =
      make_ceres_options(lbfgs_maxiter, lbfgs_memory, interp);

  auto solve_convex = [&](Vec<T> &a, const Mat<T> &x) {
    if (lbfgs_maxiter <= 0) {
      return;
    }
    auto fn = std::make_unique<ConvexFunction>();
    fn->x_ptr = &x;
    fn->acq_f_ptr = &acq_f;
    fn->lam = regul;
    fn->model_ptr = &model;
    fn->K = (int)a.size();
    fn->l1_abs = l1_abs;
    ceres::GradientProblem problem(fn.release());
    ceres::GradientProblemSolver::Summary summary;
    ceres::Solve(solver_opts, problem, a.data(), &summary);
  };

  auto solve_joint = [&](Vec<T> &params, int K) {
    if (lbfgs_maxiter <= 0) {
      return;
    }
    auto fn = std::make_unique<JointFunction>();
    fn->K = K;
    fn->acq_f_ptr = &acq_f;
    fn->lam = regul;
    fn->model_ptr = &model;
    fn->l1_abs = l1_abs;
    ceres::GradientProblem problem(fn.release());
    ceres::GradientProblemSolver::Summary summary;
    ceres::Solve(solver_opts, problem, params.data(), &summary);
  };

  return run_sfw_loop<T>(acq, model, nIter, regul, sigma, tol, merge_dist,
                         solve_convex, solve_joint);
}

// ── Single-frame numpy wrapper ───────────────────────────────────────────────

SFWResult run_sfw_impl(py::array_t<double> acquis_np, double regul, int nIter,
                       double gauche, double droit, double sigma,
                       int lbfgs_maxiter, int lbfgs_memory, double tol,
                       double merge_dist,
                       const std::string &line_search_interpolation,
                       bool l1_abs, const Mat<T> *custom_psf = nullptr) {
  auto buf = acquis_np.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("acquis must be 2D");
  }
  int Ny = (int)buf.shape[0];
  int Nx = (int)buf.shape[1];
  if (Ny % 2 != 0 || Nx % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even");
  }

  const auto interp = parse_interp(line_search_interpolation);

  using RMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Mat<T> acq =
      Eigen::Map<const RMat>(static_cast<const double *>(buf.ptr), Ny, Nx);

  py::gil_scoped_release release;
  return run_sfw_ceres(acq, Ny, Nx, nIter, regul, gauche, droit, sigma,
                       lbfgs_maxiter, lbfgs_memory, tol, merge_dist, interp,
                       l1_abs, custom_psf);
}

// ── Parallel batch (std::thread, float64 only) ───────────────────────────────

std::vector<SFWResult>
run_sfw_batch(py::array_t<double> batch_np, py::array_t<double> reguls_np,
              int nIter, double gauche, double droit, double sigma,
              int lbfgs_maxiter, int lbfgs_memory, double tol,
              double merge_dist, int n_threads,
              const std::string &line_search_interpolation, bool l1_abs,
              const py::object &psf) {
  auto psf_mat = psf_to_mat(psf); // one shared PSF for the batch
  const Mat<T> *psf_ptr = psf_mat ? &*psf_mat : nullptr;
  auto bbuf = batch_np.request();
  if (bbuf.ndim != 3) {
    throw std::invalid_argument("batch must be 3-D (n_frames, Ny, Nx)");
  }
  int n_frames = (int)bbuf.shape[0];
  int Ny = (int)bbuf.shape[1];
  int Nx = (int)bbuf.shape[2];
  if (Ny % 2 != 0 || Nx % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even");
  }

  auto rbuf = reguls_np.request();
  if (rbuf.ndim != 1 || (int)rbuf.shape[0] != n_frames) {
    throw std::invalid_argument("reguls must be 1-D with length == n_frames");
  }

  const double *batch_ptr = static_cast<const double *>(bbuf.ptr);
  const double *reguls_ptr = static_cast<const double *>(rbuf.ptr);

  using RMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  std::vector<Mat<T>> frames(n_frames);
  const std::ptrdiff_t frame_stride =
      static_cast<std::ptrdiff_t>(Ny) * static_cast<std::ptrdiff_t>(Nx);
  for (int i = 0; i < n_frames; i++) {
    frames[i] = Eigen::Map<const RMat>(
        batch_ptr + ((std::ptrdiff_t)i * frame_stride), Ny, Nx);
  }
  std::vector<double> reguls(reguls_ptr, reguls_ptr + n_frames);

  const auto interp = parse_interp(line_search_interpolation);

  py::gil_scoped_release release;
  return run_sfw_batch_impl<double>(
      frames, reguls, n_threads, [&](const Mat<T> &acq, double regul) {
        return run_sfw_ceres(acq, Ny, Nx, nIter, regul, gauche, droit, sigma,
                             lbfgs_maxiter, lbfgs_memory, tol, merge_dist,
                             interp, l1_abs, psf_ptr);
      });
}

// ── Localised Gaussian splat (re-exposed so Ceres results can be rendered) ───
// The math lives in cpp_sfw_common.hpp (render_splat_batch_raw); this thin
// wrapper allocates the numpy buffer over this module's local SFWResult type.

py::array render_splat_batch(const std::vector<SFWResult> &results,
                             int N_out_y, int N_out_x, double gauche,
                             double droit, double sigma, int n_threads,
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

// ── Python-facing dispatcher (single frame) ──────────────────────────────────

SFWResult run_sfw(py::object acquis_obj, double regul, int nIter, double gauche,
                  double droit, double sigma, int lbfgs_maxiter,
                  int lbfgs_memory, double tol, double merge_dist,
                  const std::string &dtype,
                  const std::string &line_search_interpolation, bool l1_abs,
                  const py::object &psf) {
  if (dtype != "float64" && dtype != "f64" && dtype != "double") {
    throw std::invalid_argument("_cpp_sfw_ceres only supports float64 (Ceres "
                                "GradientProblem is double-only)");
  }
  auto k = psf_to_mat(psf);
  return run_sfw_impl(py::cast<py::array_t<double>>(acquis_obj), regul, nIter,
                      gauche, droit, sigma, lbfgs_maxiter, lbfgs_memory, tol,
                      merge_dist, line_search_interpolation, l1_abs,
                      k ? &*k : nullptr);
}

// ── pybind11 module ──────────────────────────────────────────────────────────

PYBIND11_MODULE(_cpp_sfw_ceres, m) {
  m.doc() = "CPU Sliding Frank-Wolfe: Eigen scatter phi + FFTW + Ceres L-BFGS "
            "(float64 only)";
#ifdef SFW_HAVE_FFTW3
  m.attr("fft_backend") = "fftw3";
#else
  m.attr("fft_backend") = "kissfft";
#endif

  // module_local: scope SFWResult to this .so so it can coexist with the
  // identically-named binding in _cpp_sfw without a pybind11 type registry
  // clash.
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
      py::arg("lbfgs_memory") = 10, py::arg("tol") = 1e-5,
      py::arg("merge_dist") = -1.0, py::arg("dtype") = "float64",
      py::arg("line_search_interpolation") = "CUBIC", py::arg("l1_abs") = true,
      py::arg("psf") = py::none(),
      "Run SFW (Eigen + Ceres L-BFGS) on a single 2D frame.\n\n"
      "Only float64 is supported; passing dtype='float32' raises ValueError.\n"
      "Interface is otherwise identical to _cpp_sfw.run_sfw.\n\n"
      "lbfgs_memory is runtime-configurable (unlike _cpp_sfw where it is "
      "fixed\n"
      "at compile time to m=10).\n"
      "merge_dist: collapse atoms closer than this (default sigma/2 when <0).\n"
      "line_search_interpolation: CUBIC (default), QUADRATIC, or BISECTION.\n"
      "  CUBIC is empirically clean on real SMLM frames and ~35% faster\n"
      "  than BISECTION; QUADRATIC degenerates against the L1 kink.\n"
      "  See module-level comment.\n"
      "l1_abs: True (default) uses lam*|a| (BLASSO). False uses lam*a (no "
      "abs)\n"
      "  — diagnostic only, removes the kink so smooth interpolation works.");

  m.def(
      "run_sfw_batch", &run_sfw_batch, py::arg("batch"), py::arg("reguls"),
      py::arg("nIter") = 10, py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
      py::arg("sigma") = 0.02, py::arg("lbfgs_maxiter") = 50,
      py::arg("lbfgs_memory") = 10, py::arg("tol") = 1e-5,
      py::arg("merge_dist") = -1.0, py::arg("n_threads") = 0,
      py::arg("line_search_interpolation") = "CUBIC", py::arg("l1_abs") = true,
      py::arg("psf") = py::none(),
      "Run SFW (Ceres L-BFGS) on a batch of frames in parallel using "
      "std::thread.\n\n"
      "batch    : (n_frames, Ny, Nx) float64 numpy array; Ny, Nx must both be\n"
      "           even and may differ\n"
      "reguls   : (n_frames,) float64 numpy array — per-frame regularisation\n"
      "n_threads: number of worker threads (0 = hardware_concurrency)\n"
      "line_search_interpolation / l1_abs: see run_sfw.\n\n"
      "Returns a list of SFWResult, one per frame, in input order.");

  m.def(
      "render_splat_batch", &render_splat_batch, py::arg("results"),
      py::arg("N_out_y"), py::arg("N_out_x"), py::arg("gauche") = 0.0,
      py::arg("droit") = 1.0, py::arg("sigma") = 0.005,
      py::arg("n_threads") = 0, py::arg("radius_sigmas") = 4.0,
      "Render a list of SFWResult as a (F, N_out_y, N_out_x) float32 stack\n"
      "via localised Gaussian splatting (same impl as\n"
      "_cpp_sfw.render_splat_batch). Provided so Ceres-side SFWResult objects\n"
      "can be rendered without crossing the pybind11 module_local boundary.");
}

// pybind11 / NumPy glue shared by _cpp_sfw and _cpp_sfw_ceres.
//
// Each extension only defines a *solver backend*: a traits struct that adapts
// one L-BFGS library to the SFW loop.  `register_backend<B>(m)` then binds the
// same three entry points (run_sfw, run_sfw_batch, optimize_amplitudes) with
// the same signature for every backend; backend-specific settings arrive as
// keyword arguments and are parsed, and rejected if unknown, by the backend.
//
// A backend B provides:
//   B::kModuleDoc, B::kOptionsDoc   module docstring; docs of its keywords
//   B::kDefaultTol                  default amplitude pruning threshold
//   B::kSupportsFloat32             whether dtype='float32' is accepted
//   B::kLineSearches                accepted `line_search` values, default
//   first B::kFixedLbfgsMemory            the L-BFGS memory, or 0 if
//   configurable B::Options                      parsed backend-specific
//   settings B::parse(OptionReader &, SFWConfig &) -> Options
//   B::with_solver<T>(model, acq, cfg, opts, fn)
//                                   calls fn(solver), solver an InnerSolver<T>

#pragma once

#include "fft.hpp"
#include "forward_model.hpp"
#include "grid.hpp"
#include "sfw.hpp"
#include "splat.hpp"
#include "types.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sfw::pybind {

namespace py = pybind11;

// `c_style | forcecast` ensures strided or F-ordered arrays are materialised
// C-contiguous before creating zero-copy Eigen::Map views over their data.
template <std::floating_point T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

// ── String & dtype helpers ──────────────────────────────────────────────────

[[nodiscard]] inline std::string to_upper(std::string_view s) {
  std::string up;
  up.reserve(s.size());
  for (char c : s) {
    up.push_back(
        static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  }
  return up;
}

[[nodiscard]] inline bool is_float64(std::string_view dtype) {
  return dtype == "float64" || dtype == "f64" || dtype == "double";
}

[[nodiscard]] inline bool is_float32(std::string_view dtype) {
  return dtype == "float32" || dtype == "f32" || dtype == "float";
}

// ── Backend keyword options ─────────────────────────────────────────────────

// Reads backend-specific keyword arguments; `finish` rejects any left over, so
// an option meant for the other backend is an error instead of being ignored.
class OptionReader {
  py::dict remaining_;

public:
  explicit OptionReader(const py::kwargs &kwargs) {
    for (const auto &item : kwargs) {
      remaining_[item.first] = item.second;
    }
  }

  template <typename V> [[nodiscard]] V take(const char *key, V fallback) {
    if (!remaining_.contains(key)) {
      return fallback;
    }
    return remaining_.attr("pop")(key).template cast<V>();
  }

  void finish(std::string_view function) const {
    if (remaining_.empty()) {
      return;
    }
    std::string names;
    for (const auto &item : remaining_) {
      names +=
          (names.empty() ? "'" : ", '") + item.first.cast<std::string>() + "'";
    }
    throw py::type_error(std::string(function) +
                         "() got unexpected keyword arguments " + names);
  }
};

template <typename B>
concept SolverBackend = requires(OptionReader &r, SFWConfig &cfg) {
  { B::kModuleDoc } -> std::convertible_to<std::string_view>;
  { B::kOptionsDoc } -> std::convertible_to<std::string_view>;
  { B::kDefaultTol } -> std::convertible_to<double>;
  { B::kSupportsFloat32 } -> std::convertible_to<bool>;
  { B::kFixedLbfgsMemory } -> std::convertible_to<int>;
  { B::kLineSearches[0] } -> std::convertible_to<std::string_view>;
  { B::parse(r, cfg) } -> std::same_as<typename B::Options>;
};

// ── NumPy <-> Eigen conversion helpers ──────────────────────────────────────

template <std::floating_point T>
[[nodiscard]] std::optional<Mat<T>> psf_to_mat(const py::object &psf_obj) {
  if (psf_obj.is_none()) {
    return std::nullopt;
  }
  auto arr = py::cast<CArray<T>>(psf_obj);
  const auto buf = arr.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("psf must be a 2D array");
  }
  const auto kh = static_cast<Eigen::Index>(buf.shape[0]);
  const auto kw = static_cast<Eigen::Index>(buf.shape[1]);
  return Mat<T>(
      Eigen::Map<const Mat<T>>(static_cast<const T *>(buf.ptr), kh, kw));
}

template <std::floating_point T>
[[nodiscard]] PosMat<T> parse_positions_2d(const CArray<T> &x_np) {
  const auto xbuf = x_np.request();
  if (xbuf.ndim != 2 || xbuf.shape[1] != 2) {
    throw std::invalid_argument("x must have shape (K, 2)");
  }
  const auto K = static_cast<Eigen::Index>(xbuf.shape[0]);
  return PosMat<T>(
      Eigen::Map<const PosMat<T>>(static_cast<const T *>(xbuf.ptr), K, 2));
}

template <std::floating_point T>
[[nodiscard]] std::optional<Vec<T>> parse_optional_a0(const py::object &a0_obj,
                                                      Eigen::Index K) {
  if (a0_obj.is_none()) {
    return std::nullopt;
  }
  auto a0_arr = py::cast<CArray<T>>(a0_obj);
  const auto abuf = a0_arr.request();
  if (abuf.ndim != 1 || static_cast<Eigen::Index>(abuf.shape[0]) != K) {
    throw std::invalid_argument("a0 must be 1-D with length == len(x)");
  }
  return Vec<T>(Eigen::Map<const Vec<T>>(static_cast<const T *>(abuf.ptr), K));
}

template <std::floating_point T>
[[nodiscard]] py::array_t<T> vec_to_numpy(const Vec<T> &v) {
  py::array_t<T> out(v.size());
  if (v.size() > 0) {
    std::memcpy(out.mutable_data(), v.data(),
                static_cast<size_t>(v.size()) * sizeof(T));
  }
  return out;
}

template <std::floating_point T>
[[nodiscard]] py::array_t<T> mat_to_numpy(const Mat<T> &img) {
  py::array_t<T> out({img.rows(), img.cols()});
  if (img.size() > 0) {
    std::memcpy(out.mutable_data(), img.data(),
                static_cast<size_t>(img.size()) * sizeof(T));
  }
  return out;
}

[[nodiscard]] inline GridSpec frame_grid(const py::buffer_info &buf,
                                         int row_dim, double gauche,
                                         double droit) {
  return {
      .ny = static_cast<int>(buf.shape[row_dim]),
      .nx = static_cast<int>(buf.shape[row_dim + 1]),
      .gauche = gauche,
      .droit = droit,
  };
}

// A validated (Ny, Nx) acquisition viewed in place. `owner` keeps the
// (possibly converted) NumPy buffer alive for as long as `acq` is used.
template <std::floating_point T> struct FrameView {
  CArray<T> owner;
  GridSpec grid;
  Eigen::Map<const Mat<T>> acq;
};

template <std::floating_point T>
[[nodiscard]] FrameView<T> parse_frame(const py::object &acquis, double gauche,
                                       double droit) {
  auto owner = py::cast<CArray<T>>(acquis);
  const auto buf = owner.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("acquis must be a 2D array");
  }
  const GridSpec grid = frame_grid(buf, 0, gauche, droit);
  const Eigen::Map<const Mat<T>> acq(static_cast<const T *>(buf.ptr), grid.ny,
                                     grid.nx);
  validate_acquisition<T>(acq, grid);
  return {.owner = std::move(owner), .grid = grid, .acq = acq};
}

// Run `fn.template operator()<T>()` for the requested dtype, refusing float32
// on backends that do not support it (without instantiating that path).
template <SolverBackend B, typename R, typename Fn>
R dispatch_backend_dtype(std::string_view dtype, Fn &&fn) {
  if (is_float64(dtype)) {
    return fn.template operator()<double>();
  }
  if (is_float32(dtype)) {
    if constexpr (B::kSupportsFloat32) {
      return fn.template operator()<float>();
    } else {
      throw std::invalid_argument("this backend only supports float64");
    }
  }
  throw std::invalid_argument("dtype must be 'float32' or 'float64'");
}

// ── Backend-generic solves (GIL released by the callers) ────────────────────

template <SolverBackend B, std::floating_point T>
[[nodiscard]] SFWResult solve_frame(const Eigen::Ref<const Mat<T>> &acq,
                                    const GridSpec &grid, const SFWConfig &cfg,
                                    const typename B::Options &opts,
                                    const Mat<T> *custom_psf) {
  auto model = get_model<T>(grid, cfg.sigma, custom_psf);
  const Mat<T> frame = acq;
  return B::template with_solver<T>(model, frame, cfg, opts, [&](auto &solver) {
    return run_sfw_loop<T>(frame, model, cfg, solver);
  });
}

template <SolverBackend B, std::floating_point T>
[[nodiscard]] std::pair<Vec<T>, double>
solve_amplitudes(const Eigen::Ref<const Mat<T>> &acq, const PosMat<T> &x,
                 const GridSpec &grid, const SFWConfig &cfg,
                 const typename B::Options &opts, bool nonneg, const Vec<T> *a0,
                 const Mat<T> *custom_psf) {
  auto model = get_model<T>(grid, cfg.sigma, custom_psf);
  validate_positions<T>(x, grid, model.margin());
  const Mat<T> frame = acq;
  return B::template with_solver<T>(model, frame, cfg, opts, [&](auto &solver) {
    auto solve = [&solver](const PosMat<T> &xs, Vec<T> &as) {
      solver.solve_convex(as, xs);
    };
    return optimize_amplitudes_loop<T>(x, frame, model, cfg.regul, cfg.l1_abs,
                                       nonneg, a0, solve);
  });
}

// ── Python entry points ─────────────────────────────────────────────────────

template <SolverBackend B>
[[nodiscard]] SFWResult
run_sfw_entry(const py::object &acquis, double regul, int n_iter, double gauche,
              double droit, double sigma, int lbfgs_maxiter, double tol,
              double merge_dist, const std::string &dtype,
              const py::object &psf, const py::kwargs &kwargs) {
  SFWConfig cfg{
      .n_iter = n_iter,
      .regul = regul,
      .sigma = sigma,
      .lbfgs_maxiter = lbfgs_maxiter,
      .tol = tol,
      .merge_dist = merge_dist,
  };
  OptionReader reader(kwargs);
  cfg.adaptive_seed = reader.take<bool>("adaptive_seed", true);
  const auto opts = B::parse(reader, cfg);
  reader.finish("run_sfw");

  return dispatch_backend_dtype<B, SFWResult>(
      dtype, [&]<std::floating_point T> {
        const auto kernel = psf_to_mat<T>(psf);
        const auto frame = parse_frame<T>(acquis, gauche, droit);
        cfg.validate();

        const py::gil_scoped_release release;
        return solve_frame<B, T>(frame.acq, frame.grid, cfg, opts,
                                 kernel ? &*kernel : nullptr);
      });
}

template <SolverBackend B>
[[nodiscard]] py::tuple
optimize_amplitudes_entry(const py::object &acquis, const py::object &x_obj,
                          double regul, const py::object &a0_obj, double gauche,
                          double droit, double sigma, int lbfgs_maxiter,
                          const std::string &dtype, bool nonneg,
                          const py::object &psf, const py::kwargs &kwargs) {
  SFWConfig cfg{
      .n_iter = 0,
      .regul = regul,
      .sigma = sigma,
      .lbfgs_maxiter = lbfgs_maxiter,
      .tol = 0.0,
      .merge_dist = -1.0,
  };
  OptionReader reader(kwargs);
  const auto opts = B::parse(reader, cfg);
  reader.finish("optimize_amplitudes");

  return dispatch_backend_dtype<B, py::tuple>(
      dtype, [&]<std::floating_point T> {
        const auto kernel = psf_to_mat<T>(psf);
        const auto frame = parse_frame<T>(acquis, gauche, droit);
        const PosMat<T> x = parse_positions_2d<T>(py::cast<CArray<T>>(x_obj));
        cfg.validate(/*allow_zero_regul=*/true);
        const auto a0 = parse_optional_a0<T>(a0_obj, x.rows());

        std::pair<Vec<T>, double> out;
        {
          const py::gil_scoped_release release;
          out = solve_amplitudes<B, T>(frame.acq, x, frame.grid, cfg, opts,
                                       nonneg, a0 ? &*a0 : nullptr,
                                       kernel ? &*kernel : nullptr);
        }
        return py::make_tuple(vec_to_numpy<T>(out.first), out.second);
      });
}

// Zero-copy parallel batch: frames are viewed in place, never duplicated.
template <SolverBackend B>
[[nodiscard]] std::vector<SFWResult>
run_sfw_batch_entry(const CArray<double> &batch_np,
                    const CArray<double> &reguls_np, int n_iter, double gauche,
                    double droit, double sigma, int lbfgs_maxiter, double tol,
                    double merge_dist, int n_threads, const py::object &psf,
                    const py::kwargs &kwargs) {
  SFWConfig base_cfg{
      .n_iter = n_iter,
      .regul = 1.0, // overridden per frame
      .sigma = sigma,
      .lbfgs_maxiter = lbfgs_maxiter,
      .tol = tol,
      .merge_dist = merge_dist,
  };
  OptionReader reader(kwargs);
  base_cfg.adaptive_seed = reader.take<bool>("adaptive_seed", true);
  const auto opts = B::parse(reader, base_cfg);
  reader.finish("run_sfw_batch");
  const auto kernel = psf_to_mat<double>(psf);

  const auto bbuf = batch_np.request();
  if (bbuf.ndim != 3) {
    throw std::invalid_argument("batch must be 3-D (n_frames, Ny, Nx)");
  }
  const int n_frames = static_cast<int>(bbuf.shape[0]);
  const GridSpec grid = frame_grid(bbuf, 1, gauche, droit);
  grid.validate_even();

  const auto rbuf = reguls_np.request();
  if (rbuf.ndim != 1 || static_cast<int>(rbuf.shape[0]) != n_frames) {
    throw std::invalid_argument("reguls must be 1-D with length == n_frames");
  }

  const auto *batch_ptr = static_cast<const double *>(bbuf.ptr);
  const auto *reguls_ptr = static_cast<const double *>(rbuf.ptr);
  const std::ptrdiff_t frame_stride = static_cast<std::ptrdiff_t>(grid.ny) *
                                      static_cast<std::ptrdiff_t>(grid.nx);
  auto frame_at = [&](int i) {
    return Eigen::Map<const Mat<double>>(
        batch_ptr + (static_cast<std::ptrdiff_t>(i) * frame_stride), grid.ny,
        grid.nx);
  };
  auto config_at = [&](int i) {
    SFWConfig cfg = base_cfg;
    cfg.regul = reguls_ptr[i];
    return cfg;
  };

  // Validate every frame and regularisation before releasing the GIL.
  for (int i = 0; i < n_frames; ++i) {
    if (!frame_at(i).allFinite()) {
      throw std::invalid_argument("acquis must contain only finite values");
    }
    config_at(i).validate();
  }

  const py::gil_scoped_release release;
  return run_sfw_batch_indexed(n_frames, n_threads, [&](int i) {
    return solve_frame<B, double>(frame_at(i), grid, config_at(i), opts,
                                  kernel ? &*kernel : nullptr);
  });
}

// ── Gaussian splat rendering (backend-independent) ──────────────────────────

// Render atoms stored flat over all frames: frame f owns rows
// [offsets[f], offsets[f+1]) of `a` (M,) and `x` (M, 2).
[[nodiscard]] inline py::array_t<float> render_splat_entry(
    const CArray<double> &a_np, const CArray<double> &x_np,
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast>
        &offsets_np,
    int N_out_y, int N_out_x, double gauche, double droit, double sigma,
    int n_threads, double radius_sigmas) {
  const GridSpec grid{
      .ny = N_out_y,
      .nx = N_out_x,
      .gauche = gauche,
      .droit = droit,
  };
  grid.validate_positive();
  if (!std::isfinite(sigma) || !(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be > 0");
  }
  if (!std::isfinite(radius_sigmas) || !(radius_sigmas > 0.0)) {
    throw std::invalid_argument("radius_sigmas must be > 0");
  }
  if (a_np.ndim() != 1) {
    throw std::invalid_argument("a must be 1-D");
  }
  const auto m = static_cast<int64_t>(a_np.shape(0));
  if (x_np.ndim() != 2 || x_np.shape(0) != m || x_np.shape(1) != 2) {
    throw std::invalid_argument("x must have shape (len(a), 2)");
  }
  if (offsets_np.ndim() != 1 || offsets_np.shape(0) < 1) {
    throw std::invalid_argument(
        "offsets must be 1-D with n_frames + 1 entries");
  }
  const std::span<const int64_t> offsets(
      offsets_np.data(), static_cast<size_t>(offsets_np.shape(0)));
  if (offsets.front() != 0 || offsets.back() != m) {
    throw std::invalid_argument("offsets must start at 0 and end at len(a)");
  }
  for (size_t f = 1; f < offsets.size(); ++f) {
    if (offsets[f] < offsets[f - 1]) {
      throw std::invalid_argument("offsets must be non-decreasing");
    }
  }
  if (!Eigen::Map<const Eigen::ArrayXd>(a_np.data(), m).allFinite() ||
      !Eigen::Map<const Eigen::ArrayXd>(x_np.data(), 2 * m).allFinite()) {
    throw std::invalid_argument("a and x must contain only finite values");
  }

  const auto n_frames = static_cast<py::ssize_t>(offsets.size() - 1);
  py::array_t<float> out({
      n_frames,
      static_cast<py::ssize_t>(N_out_y),
      static_cast<py::ssize_t>(N_out_x),
  });
  float *out_ptr = out.mutable_data();
  const double *a_ptr = a_np.data();
  const double *x_ptr = x_np.data();
  const py::gil_scoped_release release;
  std::memset(out_ptr, 0,
              sizeof(float) * static_cast<size_t>(n_frames) *
                  static_cast<size_t>(N_out_y) * static_cast<size_t>(N_out_x));
  render_splat_offsets<float>(a_ptr, x_ptr, offsets, out_ptr, grid, sigma,
                              n_threads, radius_sigmas);
  return out;
}

// ── Module registration ─────────────────────────────────────────────────────

inline constexpr std::string_view kRunSfwDoc =
    "Run Sliding Frank-Wolfe on one 2D frame.\n\n"
    "acquis        : (Ny, Nx) array; Ny and Nx even (rectangular allowed)\n"
    "regul         : L1 regularisation weight lambda\n"
    "n_iter        : maximum SFW outer iterations\n"
    "gauche, droit : bounds of the column (x) axis; the row (y) axis spans\n"
    "                [gauche, gauche + (droit-gauche)*Ny/Nx]\n"
    "sigma         : Gaussian PSF standard deviation, in position units\n"
    "lbfgs_maxiter : maximum L-BFGS iterations per step\n"
    "tol           : prune atoms with amplitude <= tol\n"
    "merge_dist    : merge atoms closer than this (< 0: sigma / 2)\n"
    "dtype         : 'float64' or 'float32'\n"
    "psf           : optional (kh, kw) stamp convolved with instead of the\n"
    "                Gaussian; `sigma` then only sets the merge distance\n\n"
    "stop_reason is 'certificate' (max eta <= 1), 'stalled' (the new atom\n"
    "repeated the previous pixel) or 'max_iter' (not converged). runtime\n"
    "excludes FFT plan / PSF setup, which is cached per thread.\n";

inline constexpr std::string_view kOptimizeDoc =
    "Optimise amplitudes only, positions fixed (the SFW convex step):\n"
    "minimise 0.5*||phi(a, x) - acquis||^2 + regul*||a||_1 over a.\n\n"
    "x      : (K, 2) [y, x] positions inside the grid\n"
    "a0     : optional (K,) warm start (default: ones)\n"
    "nonneg : constrain a >= 0 (active-set refit, not a clamp)\n"
    "Other arguments as in run_sfw. Returns (a, loss).\n";

inline constexpr std::string_view kBatchDoc =
    "Run SFW on (n_frames, Ny, Nx) float64 frames in parallel, with one\n"
    "regularisation per frame (reguls). n_threads=0 uses every core. Other\n"
    "arguments as in run_sfw. Returns one SFWResult per frame, in order.\n";

inline void register_common_bindings(py::module_ &m) {
#ifdef SFW_HAVE_FFTW3
  m.attr("fft_backend") = "fftw3";
  // Both extensions link one libfftw3, so they share one planner lock.
  fftw_plan_mutex_slot() =
      &py::get_or_create_shared_data<std::mutex>("sfw_fftw_plan_mutex");
#else
  m.attr("fft_backend") = "kissfft";
#endif

  // module_local scopes SFWResult to this .so so _cpp_sfw and _cpp_sfw_ceres
  // coexist in the same Python process without a type-registry clash.  The
  // public API converts it into sfw.Reconstruction straight away.
  py::class_<SFWResult>(m, "SFWResult", py::module_local())
      .def_readonly("a", &SFWResult::a)
      .def_readonly("x", &SFWResult::x)
      .def_readonly("n_spikes", &SFWResult::n_spikes)
      .def_readonly("energy", &SFWResult::energy)
      .def_readonly("max_eta", &SFWResult::max_eta)
      .def_readonly("runtime", &SFWResult::runtime)
      .def_property_readonly("stop_reason", [](const SFWResult &r) {
        return std::string(to_string(r.stop_reason));
      });

  m.def("render_splat", &render_splat_entry, py::arg("a"), py::arg("x"),
        py::arg("offsets"), py::arg("N_out_y"), py::arg("N_out_x"),
        py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
        py::arg("sigma") = 0.005, py::arg("n_threads") = 0,
        py::arg("radius_sigmas") = 4.0,
        "Render atoms as a (F, N_out_y, N_out_x) float32 stack of\n"
        "Gaussian splats, parallelised across frames.\n\n"
        "a, x    : (M,) amplitudes and (M, 2) [y, x] positions of all frames\n"
        "offsets : (F + 1,) frame f owns rows offsets[f]:offsets[f+1]\n"
        "sigma   : Gaussian width in position units\n"
        "Each atom's window spans radius_sigmas * sigma and is normalised to\n"
        "sum to its amplitude.");
}

template <SolverBackend B> void register_backend(py::module_ &m) {
  // Docstrings must outlive the module: keep them in function-local statics.
  static const std::string run_doc = std::string(kRunSfwDoc) +
                                     "\nBackend options:\n" +
                                     std::string(B::kOptionsDoc);
  static const std::string optimize_doc = std::string(kOptimizeDoc) +
                                          "\nBackend options:\n" +
                                          std::string(B::kOptionsDoc);
  static const std::string batch_doc = std::string(kBatchDoc) +
                                       "\nBackend options:\n" +
                                       std::string(B::kOptionsDoc);

  m.doc() = std::string(B::kModuleDoc);
  register_common_bindings(m);

  // Backend facts the Python layer validates against, so they are stated once.
  m.attr("default_tol") = B::kDefaultTol;
  m.attr("supports_float32") = B::kSupportsFloat32;
  m.attr("fixed_lbfgs_memory") = B::kFixedLbfgsMemory;
  py::tuple line_searches(std::size(B::kLineSearches));
  for (std::size_t i = 0; i < std::size(B::kLineSearches); ++i) {
    line_searches[i] = std::string(B::kLineSearches[i]);
  }
  m.attr("line_searches") = line_searches;

  m.def("run_sfw", &run_sfw_entry<B>, py::arg("acquis"), py::arg("regul"),
        py::arg("n_iter") = 10, py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
        py::arg("sigma") = 0.02, py::arg("lbfgs_maxiter") = 200,
        py::arg("tol") = B::kDefaultTol, py::arg("merge_dist") = -1.0,
        py::arg("dtype") = "float64", py::arg("psf") = py::none(),
        run_doc.c_str());

  m.def("optimize_amplitudes", &optimize_amplitudes_entry<B>, py::arg("acquis"),
        py::arg("x"), py::arg("regul"), py::arg("a0") = py::none(),
        py::arg("gauche") = 0.0, py::arg("droit") = 1.0,
        py::arg("sigma") = 0.02, py::arg("lbfgs_maxiter") = 200,
        py::arg("dtype") = "float64", py::arg("nonneg") = false,
        py::arg("psf") = py::none(), optimize_doc.c_str());

  m.def("run_sfw_batch", &run_sfw_batch_entry<B>, py::arg("batch"),
        py::arg("reguls"), py::arg("n_iter") = 10, py::arg("gauche") = 0.0,
        py::arg("droit") = 1.0, py::arg("sigma") = 0.02,
        py::arg("lbfgs_maxiter") = 200, py::arg("tol") = B::kDefaultTol,
        py::arg("merge_dist") = -1.0, py::arg("n_threads") = 0,
        py::arg("psf") = py::none(), batch_doc.c_str());
}

} // namespace sfw::pybind

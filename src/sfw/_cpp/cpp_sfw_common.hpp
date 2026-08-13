// Mathematical backbone shared by _cpp_sfw (cppoptlib) and _cpp_sfw_ceres.
//
// Each .cpp is compiled into its own .so; there are no cross-module shared
// symbols.  Internal-linkage globals (g_fftw_plan_mutex) and function-local
// thread_local caches are therefore independent per module, which is correct.
//
// Forward model:
//   phi(a, x)  = irfft2( H · rfft2( scatter(a, x) ) )     (bilinear scatter)
//   phi_adj(y) = irfft2( conj(H) · rfft2( y ) )
//
//   H is the rfft2 of the Gaussian PSF, normalised to integrate to 1.
//   For the analytic Gaussian, H is real and even, so the two operators
//   coincide. Arbitrary empirical PSFs need the conjugate in the adjoint.
//
// Frames are (Ny, Nx) row-major. Pixel pitch is isotropic by construction:
// the position domain is [gauche, droit] on the column (x) axis and
// [gauche, gauche + (droit-gauche)*Ny/Nx] on the row (y) axis, so a single
// scalar pitch (droit-gauche)/Nx governs both. Square frames (Ny == Nx)
// behave identically to the historical N×N code path.
//
// Closed-form gradients:
//   p            = phi_adj(phi(a,x) - y)
//   dL/da_k      = bilerp(p, x_k) + lambda * sign(a_k)
//   dL/dx_k[i]   = a_k * d_bilerp/d_pi(p, x_k) * (N_i-1)/range_i
//
// FFT backend (selected at compile time):
//   SFW_HAVE_FFTW3 defined  → FFTW3 (FFTW_MEASURE, thread-safe mutex,
//   preferred) SFW_HAVE_FFTW3 not set  → Eigen/kissfft (bundled in Eigen, zero
//   extra dep)
//
// SFW outer loop, atom pruning/merging, and the parallel batch driver are
// all hoisted into this header as templates parametrised on the L-BFGS solver
// callbacks; each .cpp supplies its own convex/joint solve lambdas.

#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <complex>
#include <concepts>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <version>

// ── Type aliases
// ──────────────────────────────────────────────────────────────

template <typename T> using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <typename T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template <typename T>
using MatC = Eigen::Matrix<std::complex<T>, Eigen::Dynamic, Eigen::Dynamic>;
template <typename T> using LG = std::pair<T, Vec<T>>;

// ── Thread primitive (jthread when available, std::thread fallback) ─────────
//
// std::jthread (C++20) RAII-joins on destruction, so the worker pools below
// don't need an explicit join loop. Apple Clang's libc++ on macos-14 doesn't
// ship jthread yet (`__cpp_lib_jthread` undefined), so we fall back to
// std::thread there and add the join loop via `if constexpr` at the call site.
namespace sfw::detail {
#if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
using worker_thread = std::jthread;
inline constexpr bool worker_thread_auto_joins = true;
#else
using worker_thread = std::thread;
inline constexpr bool worker_thread_auto_joins = false;
#endif
} // namespace sfw::detail

// ── FFT2D<T> — compile-time backend selection
// ─────────────────────────────────
//
// Both implementations expose:
//   MatC<T> rfft2 (const Mat<T>&)    →  Ny×(Nx/2+1) complex  (no scaling)
//   Mat<T>  irfft2(const MatC<T>&)   →  Ny×Nx real           (scales 1/(Ny·Nx))
//
// Plans/state are per-instance; thread safety is guaranteed by storing one
// instance per thread via the thread_local CtxCache below.

#ifdef SFW_HAVE_FFTW3
// ── FFTW3 backend
// ───────────────────────────────────────────────────────────── FFTW_MEASURE:
// benchmarks algorithms on first use per (Ny, Nx, dtype). Plan creation is
// serialised with g_fftw_plan_mutex (internal linkage → one mutex per .so,
// which is correct: each module builds its own plans).

#include <fftw3.h>
#include <mutex>
#include <type_traits>

template <typename T> struct FftwTraits;

template <> struct FftwTraits<float> {
  using Plan = fftwf_plan;
  using Cx = fftwf_complex;
  static Plan r2c(int ny, int nx, float *in, Cx *out, unsigned f) {
    return fftwf_plan_dft_r2c_2d(ny, nx, in, out, f);
  }
  static Plan c2r(int ny, int nx, Cx *in, float *out, unsigned f) {
    return fftwf_plan_dft_c2r_2d(ny, nx, in, out, f);
  }
  static void exec(Plan p) {
    fftwf_execute(p);
  }
  static void destroy(Plan p) {
    fftwf_destroy_plan(p);
  }
};

template <> struct FftwTraits<double> {
  using Plan = fftw_plan;
  using Cx = fftw_complex;
  static Plan r2c(int ny, int nx, double *in, Cx *out, unsigned f) {
    return fftw_plan_dft_r2c_2d(ny, nx, in, out, f);
  }
  static Plan c2r(int ny, int nx, Cx *in, double *out, unsigned f) {
    return fftw_plan_dft_c2r_2d(ny, nx, in, out, f);
  }
  static void exec(Plan p) {
    fftw_execute(p);
  }
  static void destroy(Plan p) {
    fftw_destroy_plan(p);
  }
};

static std::mutex g_fftw_plan_mutex; // internal linkage: one per .so

template <std::floating_point T> struct FFT2D {
  using Tr = FftwTraits<T>;
  using Cx = Tr::Cx;

  int Ny, Nx, Mx; // Mx = Nx/2+1
  std::vector<T> fwd_in;
  std::vector<std::complex<T>> fwd_out;
  Tr::Plan plan_fwd = nullptr;
  Tr::Plan plan_inv = nullptr;

  FFT2D(int ny, int nx)
      : Ny(ny), Nx(nx), Mx((nx / 2) + 1), fwd_in(ny * nx),
        fwd_out(ny * ((nx / 2) + 1)) {
    if (ny % 2 != 0 || nx % 2 != 0) {
      throw std::invalid_argument("Ny and Nx must be even");
    }
    std::scoped_lock lock(g_fftw_plan_mutex);
    plan_fwd = Tr::r2c(ny, nx, fwd_in.data(),
                       reinterpret_cast<Cx *>(fwd_out.data()), FFTW_MEASURE);
    plan_inv = Tr::c2r(ny, nx, reinterpret_cast<Cx *>(fwd_out.data()),
                       fwd_in.data(), FFTW_MEASURE);
  }
  ~FFT2D() {
    if (plan_fwd) {
      Tr::destroy(plan_fwd);
    }
    if (plan_inv) {
      Tr::destroy(plan_inv);
    }
  }
  FFT2D(const FFT2D &) = delete;
  FFT2D &operator=(const FFT2D &) = delete;
  FFT2D(FFT2D &&o) noexcept
      : Ny(o.Ny), Nx(o.Nx), Mx(o.Mx), fwd_in(std::move(o.fwd_in)),
        fwd_out(std::move(o.fwd_out)), plan_fwd(o.plan_fwd),
        plan_inv(o.plan_inv) {
    o.plan_fwd = nullptr;
    o.plan_inv = nullptr;
  }

  MatC<T> rfft2(const Mat<T> &x) {
    for (int i = 0; i < Ny; i++) {
      for (int j = 0; j < Nx; j++) {
        fwd_in[(i * Nx) + j] = x(i, j);
      }
    }
    Tr::exec(plan_fwd);
    MatC<T> out(Ny, Mx);
    for (int i = 0; i < Ny; i++) {
      for (int j = 0; j < Mx; j++) {
        out(i, j) = fwd_out[(i * Mx) + j];
      }
    }
    return out;
  }

  Mat<T> irfft2(const MatC<T> &X) {
    for (int i = 0; i < Ny; i++) {
      for (int j = 0; j < Mx; j++) {
        fwd_out[(i * Mx) + j] = X(i, j);
      }
    }
    Tr::exec(plan_inv);
    const T scale = T(1) / (T(Ny) * T(Nx));
    Mat<T> out(Ny, Nx);
    for (int i = 0; i < Ny; i++) {
      for (int j = 0; j < Nx; j++) {
        out(i, j) = fwd_in[(i * Nx) + j] * scale;
      }
    }
    return out;
  }
};

#else
// ── Eigen/kissfft backend (fallback) ─────────────────────────────────────────
// Uses Eigen's bundled kissfft via unsupported/Eigen/FFT (no external dep).
// Same Ny×(Nx/2+1) half-spectrum interface as the FFTW3 backend, via a
// row-column decomposition:
//
//   rfft2:  row FFTs (real→Nx cx, keep first Nx/2+1) + col FFTs on Mx columns
//   irfft2: col inv-FFTs (cx→cx, ×1/Ny) + row inv-FFTs (cx→real, ×1/Nx)
//             total scale = 1/(Ny·Nx) — identical to the FFTW irfft2.
//
// kissfft plan initialisation is trivial (twiddle precomputation, no global
// state), so no mutex is needed here.

#include <unsupported/Eigen/FFT>

template <std::floating_point T> struct FFT2D {
  using VC = Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1>;
  using VR = Eigen::Matrix<T, Eigen::Dynamic, 1>;

  int Ny, Nx, Mx; // Mx = Nx/2+1
  Eigen::FFT<T> fft;

  FFT2D(int ny, int nx) : Ny(ny), Nx(nx), Mx((nx / 2) + 1) {
    if (ny % 2 != 0 || nx % 2 != 0) {
      throw std::invalid_argument("Ny and Nx must be even");
    }
  }
  ~FFT2D() = default;
  FFT2D(const FFT2D &) = delete;
  FFT2D &operator=(const FFT2D &) = delete;
  FFT2D(FFT2D &&) = default;

  // Real Ny×Nx  →  complex Ny×(Nx/2+1)  (no scaling, matches FFTW r2c)
  MatC<T> rfft2(const Mat<T> &x) {
    MatC<T> half(Ny, Mx);
    VR row_re(Nx);
    VC row_cx;
    for (int i = 0; i < Ny; i++) {
      row_re = x.row(i).transpose();
      fft.fwd(row_cx, row_re); // → Nx complex (full spectrum)
      half.row(i) = row_cx.head(Mx).transpose();
    }
    MatC<T> out(Ny, Mx);
    VC col_cx(Ny);
    VC col_cx2;
    for (int j = 0; j < Mx; j++) {
      col_cx = half.col(j);
      fft.fwd(col_cx2, col_cx); // complex→complex, no scaling
      out.col(j) = col_cx2;
    }
    return out;
  }

  // Complex Ny×(Nx/2+1)  →  real Ny×Nx  (scales 1/(Ny·Nx) total, matches FFTW
  // c2r)
  Mat<T> irfft2(const MatC<T> &X) {
    MatC<T> half(Ny, Mx);
    VC col_cx(Ny);
    VC col_cx2;
    for (int j = 0; j < Mx; j++) {
      col_cx = X.col(j);
      fft.inv(col_cx2, col_cx); // complex→complex, ×1/Ny
      half.col(j) = col_cx2;
    }
    Mat<T> out(Ny, Nx);
    VR row_re;
    VC row_cx(Mx);
    for (int i = 0; i < Ny; i++) {
      row_cx = half.row(i).transpose(); // Mx = Nx/2+1 complex values
      fft.inv(row_re, row_cx);          // c2r: → Nx real, ×1/Nx
      out.row(i) = row_re.transpose();
    }
    return out; // total: 1/Ny × 1/Nx = 1/(Ny·Nx)
  }
};

#endif // SFW_HAVE_FFTW3

// ── Thread-local context cache
// ──────────────────────────────────────────────── FFT plans and the PSF are
// expensive to build; cache them per-thread per (Ny, Nx, gauche, droit, sigma,
// dtype).  One instance per (T, thread, .so).

struct CtxKey {
  int Ny, Nx;
  double gauche, droit, sigma;
  // 0 for the analytic Gaussian PSF; an FNV-1a hash of the kernel bytes for a
  // custom PSF, so a custom kernel never collides with the Gaussian entry of
  // the same (Ny, Nx, gauche, droit, sigma).
  uint64_t psf_hash;
  [[nodiscard]] bool matches(int ny, int nx, double g, double d, double s,
                             uint64_t h) const {
    return Ny == ny && Nx == nx && gauche == g && droit == d && sigma == s &&
           psf_hash == h;
  }
};

template <std::floating_point T> struct CtxCache {
  CtxKey key{.Ny = 0,
             .Nx = 0,
             .gauche = 0.0,
             .droit = 0.0,
             .sigma = -1.0, // sigma = -1 never matches a real call
             .psf_hash = 0};
  std::unique_ptr<FFT2D<T>> f2d;
  MatC<T> h_f;
};

// FNV-1a over the raw bytes of a kernel — cheap content id for the cache key.
template <std::floating_point T> inline uint64_t fnv1a_hash(const Mat<T> &m) {
  uint64_t h = 1469598103934665603ULL; // FNV offset basis
  const auto *p = reinterpret_cast<const unsigned char *>(m.data());
  const size_t n = static_cast<size_t>(m.size()) * sizeof(T);
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 1099511628211ULL; // FNV prime
  }
  // Fold in the shape so two same-byte kernels of different shape differ.
  h ^=
      (static_cast<uint64_t>(m.rows()) << 32) ^ static_cast<uint64_t>(m.cols());
  return h | 1ULL; // never 0 (0 is reserved for the Gaussian path)
}

template <std::floating_point T> inline CtxCache<T> &get_ctx() {
  thread_local CtxCache<T> cache;
  return cache;
}

// ── PSF (frequency domain)
// ────────────────────────────────────────────────────
//
// Isotropic pixel pitch: range_x = droit - gauche on the column axis, and
// range_y = range_x * Ny / Nx on the row axis so a pixel step is range_x/Nx
// on both axes.  σ stays a single scalar in normalised units (= isotropic in
// physical pixels, which is what SMLM cameras provide).

template <std::floating_point T>
MatC<T> build_psf(int Ny, int Nx, double gauche, double droit, double sigma,
                  FFT2D<T> &f2d) {
  const double range_x = droit - gauche;
  const double range_y = range_x * static_cast<double>(Ny) / Nx;
  const double two_s2 = 2.0 * sigma * sigma;
  Mat<T> h(Ny, Nx);
  for (int i = 0; i < Ny; i++) {
    double ti = static_cast<double>(i) / Ny;
    double tci = (ti > 0.5 ? ti - 1.0 : ti) * range_y;
    for (int j = 0; j < Nx; j++) {
      double tj = static_cast<double>(j) / Nx;
      double tcj = (tj > 0.5 ? tj - 1.0 : tj) * range_x;
      h(i, j) = T(std::exp(-((tci * tci) + (tcj * tcj)) / two_s2));
    }
  }
  h /= h.sum();
  return f2d.rfft2(h);
}

// ── Custom PSF (frequency domain) ────────────────────────────────────────────
//
// Embed an arbitrary real-space PSF stamp into the (Ny, Nx) grid centred at the
// origin with wrap-around (the same FFT-shift convention build_psf uses), then
// normalise to sum 1 and transform.  A sampled Gaussian stamp therefore
// reproduces build_psf's output, which the equivalence test relies on.

template <std::floating_point T>
MatC<T> build_psf_from_kernel(int Ny, int Nx, const Mat<T> &kernel,
                              FFT2D<T> &f2d) {
  const int kh = static_cast<int>(kernel.rows());
  const int kw = static_cast<int>(kernel.cols());
  if (kh > Ny || kw > Nx) {
    throw std::invalid_argument(
        "custom PSF kernel is larger than the frame (kh<=Ny, kw<=Nx required)");
  }
  if (!kernel.allFinite()) {
    throw std::invalid_argument(
        "custom PSF kernel must contain only finite values");
  }
  if ((kernel.array() < T(0)).any()) {
    throw std::invalid_argument("custom PSF kernel must be non-negative");
  }
  const int cy = kh / 2;
  const int cx = kw / 2;
  Mat<T> h = Mat<T>::Zero(Ny, Nx);
  for (int a = 0; a < kh; a++) {
    const int i = (((a - cy) % Ny) + Ny) % Ny;
    for (int b = 0; b < kw; b++) {
      const int j = (((b - cx) % Nx) + Nx) % Nx;
      h(i, j) += kernel(a, b);
    }
  }
  const T s = h.sum();
  if (!(s > T(0))) {
    throw std::invalid_argument("custom PSF kernel sums to zero");
  }
  h /= s;
  return f2d.rfft2(h);
}

// ── Forward model (non-owning view over FFT2D + PSF + grid) ──────────────────
// Lives as long as the CtxCache entry it points at; never construct one with
// raw fields, always obtain it from get_model().
//
// Two pixel scales (row vs. column) honour the same (N-1)/range convention the
// historical square code used; for Ny == Nx they collapse to a single scalar.

template <std::floating_point T> struct ForwardModel {
  int Ny, Nx;
  double gauche, droit;
  FFT2D<T> *f2d;      // non-owning
  const MatC<T> *h_f; // non-owning

  [[nodiscard]] double range_x() const {
    return droit - gauche;
  }
  [[nodiscard]] double range_y() const {
    return range_x() * static_cast<double>(Ny) / Nx;
  }
  [[nodiscard]] double pixel_scale_x() const {
    return static_cast<double>(Nx - 1) / range_x();
  }
  [[nodiscard]] double pixel_scale_y() const {
    return static_cast<double>(Ny - 1) / range_y();
  }

  [[nodiscard]] Mat<T> fwd(const Mat<T> &y) const {
    return f2d->irfft2(h_f->array() * f2d->rfft2(y).array());
  }

  [[nodiscard]] Mat<T> adj(const Mat<T> &y) const {
    return f2d->irfft2(h_f->array().conjugate() * f2d->rfft2(y).array());
  }

  // Lower-level transforms, exposed so the hot loss/grad path can work in the
  // frequency domain (compute the residual spectrum once, reuse it for the
  // adjoint) instead of round-tripping through real space twice.
  [[nodiscard]] MatC<T> rfft(const Mat<T> &y) const {
    return f2d->rfft2(y);
  }
  [[nodiscard]] Mat<T> irfft(const MatC<T> &Y) const {
    return f2d->irfft2(Y);
  }
};

// ‖irfft2(R)‖²  computed directly from the half-spectrum R (Ny×(Nx/2+1)) via
// Parseval, avoiding the inverse transform.  rfft2 here is unnormalised and
// irfft2 carries 1/(Ny·Nx), so ‖x‖²_spatial = (1/(Ny·Nx))·Σ_full|X|²; the rfft2
// half-spectrum double-counts every column except 0 and Nx/2 (Hermitian).
template <std::floating_point T>
T parseval_sq(const MatC<T> &R, int Ny, int Nx) {
  const int last = static_cast<int>(R.cols()) - 1; // = Nx/2 (Nx is always even)
  T full = (T(2) * R.cwiseAbs2().sum()) - R.col(0).cwiseAbs2().sum() -
           R.col(last).cwiseAbs2().sum();
  return full / (T(Ny) * T(Nx));
}

// custom_psf == nullptr → analytic Gaussian of width `sigma`; otherwise the
// frequency-domain kernel is built from the supplied real-space stamp (sigma is
// then only a scale hint, e.g. for the merge_dist default).
template <std::floating_point T>
ForwardModel<T> get_model(int Ny, int Nx, double gauche, double droit,
                          double sigma, const Mat<T> *custom_psf = nullptr) {
  auto &ctx = get_ctx<T>();
  const uint64_t psf_hash =
      (custom_psf != nullptr) ? fnv1a_hash<T>(*custom_psf) : 0ULL;
  if (!ctx.key.matches(Ny, Nx, gauche, droit, sigma, psf_hash)) {
    ctx.f2d = std::make_unique<FFT2D<T>>(Ny, Nx);
    ctx.h_f = (custom_psf != nullptr)
                  ? build_psf_from_kernel<T>(Ny, Nx, *custom_psf, *ctx.f2d)
                  : build_psf<T>(Ny, Nx, gauche, droit, sigma, *ctx.f2d);
    ctx.key = {Ny, Nx, gauche, droit, sigma, psf_hash};
  }
  return ForwardModel<T>{Ny, Nx, gauche, droit, ctx.f2d.get(), &ctx.h_f};
}

// Common validation for both public solver entry points. Acquisitions may be
// signed because callers commonly background-subtract camera frames.
template <std::floating_point T>
void validate_solver_inputs(const Mat<T> &acq, double regul, int nIter,
                            double gauche, double droit, double sigma,
                            int lbfgs_maxiter, double tol, double merge_dist,
                            bool allow_zero_regul = false) {
  if (acq.rows() < 2 || acq.cols() < 2 || acq.rows() % 2 != 0 ||
      acq.cols() % 2 != 0) {
    throw std::invalid_argument("Ny and Nx must be even and at least 2");
  }
  if (!acq.allFinite()) {
    throw std::invalid_argument("acquis must contain only finite values");
  }
  if (!std::isfinite(gauche) || !std::isfinite(droit) || !(droit > gauche)) {
    throw std::invalid_argument("droit must be finite and greater than gauche");
  }
  if (!std::isfinite(sigma) || !(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be finite and > 0");
  }
  if (!std::isfinite(regul) ||
      (allow_zero_regul ? regul < 0.0 : regul <= 0.0)) {
    throw std::invalid_argument(allow_zero_regul
                                    ? "regul must be finite and >= 0"
                                    : "regul must be finite and > 0");
  }
  if (nIter < 0 || lbfgs_maxiter < 0 || !std::isfinite(tol) || tol < 0.0 ||
      !std::isfinite(merge_dist)) {
    throw std::invalid_argument(
        "nIter/lbfgs_maxiter must be non-negative, tol must be finite and "
        ">= 0, and merge_dist must be finite");
  }
}

// ── Validation for the standalone amplitude solve ────────────────────────────
// Unlike the SFW inner convex step (where `x` always comes from the certificate
// argmax and is in range by construction), optimize_amplitudes takes
// caller-supplied positions, so out-of-range values must be rejected rather
// than silently clamped by bilerp_idx.  `x` is (row=y, col=x): the column axis
// spans [gauche, droit] and the row axis [gauche, gauche + range_x*Ny/Nx].
template <std::floating_point T>
void validate_amp_inputs(const Mat<T> &x, int Ny, int Nx, double gauche,
                         double droit, double sigma) {
  if (!(droit > gauche)) {
    throw std::invalid_argument("droit must be > gauche");
  }
  if (!(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be > 0");
  }
  const double range_x = droit - gauche;
  const double range_y = range_x * static_cast<double>(Ny) / Nx;
  for (Eigen::Index k = 0; k < x.rows(); k++) {
    const double py = double(x(k, 0));
    const double px = double(x(k, 1));
    // NaN fails every comparison, so it fails these too and is rejected.
    const bool row_ok = py >= gauche && py <= gauche + range_y;
    const bool col_ok = px >= gauche && px <= droit;
    if (!(row_ok && col_ok)) {
      throw std::invalid_argument(
          "x outside the grid: rows must lie in "
          "[gauche, gauche + (droit-gauche)*Ny/Nx] and columns in "
          "[gauche, droit]");
    }
  }
}

// ── Non-negative amplitude solve (active set) ────────────────────────────────
// Clamping the unconstrained minimiser at 0 does not give the minimiser over
// {a >= 0}: dropping an atom changes the optimal amplitudes of the survivors,
// and the clamped objective can even exceed the unclamped one.  Refit on the
// surviving support until it stops shrinking (at most K passes, since the
// support strictly shrinks otherwise).
//
// `solve(x_sub, a_sub)` must minimise the convex objective over `a_sub` for the
// fixed positions `x_sub`, warm-started from the passed-in `a_sub`.
template <std::floating_point T, typename SolveFn>
void nonneg_refit(Vec<T> &a, const Mat<T> &x, SolveFn &&solve) {
  std::vector<int> support(static_cast<size_t>(a.size()));
  std::iota(support.begin(), support.end(), 0);
  while (true) {
    std::vector<int> keep;
    keep.reserve(support.size());
    for (int k : support) {
      if (a(k) > T(0)) {
        keep.push_back(k);
      }
    }
    if (keep.size() == support.size()) {
      break; // every active amplitude is positive → constrained optimum
    }
    const int n = static_cast<int>(keep.size());
    Mat<T> x_sub(n, 2);
    Vec<T> a_sub(n);
    for (int i = 0; i < n; i++) {
      x_sub(i, 0) = x(keep[i], 0);
      x_sub(i, 1) = x(keep[i], 1);
      a_sub(i) = a(keep[i]); // warm start from the surviving values
    }
    if (n > 0) {
      solve(x_sub, a_sub);
    }
    a.setZero();
    for (int i = 0; i < n; i++) {
      a(keep[i]) = a_sub(i);
    }
    support.swap(keep);
    if (support.empty()) {
      break;
    }
  }
  a = a.cwiseMax(T(0)); // guard: exact zeros / a no-op solve
}

// ── Shared bilinear-interpolation index helper ───────────────────────────────
// phi_fwd (scatter) and bilerp (sample) both need the same (i0, j0, di, dj)
// from continuous pixel coordinates.  Keep the clamps in one place.
//
// `pi`, `pj` are continuous pixel coords on the row (y) and column (x) axes;
// they are clamped against Ny-2 and Nx-2 respectively.

struct BilerpIdx {
  int i0, j0;
  double di, dj;
};

inline BilerpIdx bilerp_idx(double pi, double pj, int Ny, int Nx) {
  int i0 = std::clamp(static_cast<int>(pi), 0, Ny - 2);
  int j0 = std::clamp(static_cast<int>(pj), 0, Nx - 2);
  double di = std::clamp(pi - static_cast<double>(i0), 0.0, 1.0);
  double dj = std::clamp(pj - static_cast<double>(j0), 0.0, 1.0);
  return {.i0 = i0, .j0 = j0, .di = di, .dj = dj};
}

// ── Forward / adjoint operators
// ───────────────────────────────────────────────

// Bilinear scatter of the atoms onto the pixel grid (pre-convolution spike
// map).
template <std::floating_point T>
Mat<T> scatter_atoms(const Vec<T> &a, const Mat<T> &x,
                     const ForwardModel<T> &m) {
  Mat<T> sp = Mat<T>::Zero(m.Ny, m.Nx);
  const double sc_y = m.pixel_scale_y();
  const double sc_x = m.pixel_scale_x();
  for (int k = 0; k < static_cast<int>(a.size()); k++) {
    auto idx = bilerp_idx((double(x(k, 0)) - m.gauche) * sc_y,
                          (double(x(k, 1)) - m.gauche) * sc_x, m.Ny, m.Nx);
    T ak = a(k);
    sp(idx.i0, idx.j0) += T(ak * (1 - idx.di) * (1 - idx.dj));
    sp(idx.i0 + 1, idx.j0) += T(ak * idx.di * (1 - idx.dj));
    sp(idx.i0, idx.j0 + 1) += T(ak * (1 - idx.di) * idx.dj);
    sp(idx.i0 + 1, idx.j0 + 1) += T(ak * idx.di * idx.dj);
  }
  return sp;
}

template <std::floating_point T>
Mat<T> phi_fwd(const Vec<T> &a, const Mat<T> &x, const ForwardModel<T> &m) {
  return m.fwd(scatter_atoms(a, x, m));
}

// ── Bilinear sample + gradient w.r.t. continuous pixel coords
// ─────────────────

template <std::floating_point T> struct Bilerp {
  T val, d_pi, d_pj;
};

template <std::floating_point T>
Bilerp<T> bilerp(const Mat<T> &p, double pi, double pj, int Ny, int Nx) {
  auto idx = bilerp_idx(pi, pj, Ny, Nx);
  double p00 = p(idx.i0, idx.j0);
  double p10 = p(idx.i0 + 1, idx.j0);
  double p01 = p(idx.i0, idx.j0 + 1);
  double p11 = p(idx.i0 + 1, idx.j0 + 1);
  return {T((p00 * (1 - idx.di) * (1 - idx.dj)) +
            (p10 * idx.di * (1 - idx.dj)) + (p01 * (1 - idx.di) * idx.dj) +
            (p11 * idx.di * idx.dj)),
          T((-p00 * (1 - idx.dj)) + (p10 * (1 - idx.dj)) - (p01 * idx.dj) +
            (p11 * idx.dj)),
          T((-p00 * (1 - idx.di)) - (p10 * idx.di) + (p01 * (1 - idx.di)) +
            (p11 * idx.di))};
}

// ── Loss + gradient
// ───────────────────────────────────────────────────────────

// L1 subgradient: sgn(a) for the BLASSO penalty (l1_abs), else constant 1.
template <std::floating_point T> inline T l1_subgrad(T ak, bool l1_abs) {
  if (!l1_abs) {
    return T(1);
  }
  if (ak > T(0)) {
    return T(1);
  }
  if (ak < T(0)) {
    return T(-1);
  }
  return T(0);
}

// l1_abs=true (default): standard BLASSO penalty lam*|a|. Subgradient sgn(a)
// has a kink at a=0 which poisons polynomial line-search interpolation.
// l1_abs=false (diagnostic): plain lam*a (no abs), gradient is constant +lam
// everywhere. Tests whether the kink is the sole cause of CUBIC/QUADRATIC
// degeneracy. NOT a valid production setup — cost is unbounded below in a;
// only the data term keeps amplitudes from running to -inf.
// Frequency-domain residual path.  `acq_f` = rfft2(acquisition), precomputed
// once per frame and reused across every inner solve / line-search probe.  The
// data term is evaluated via Parseval (no inverse transform); the adjoint `p`
// is only formed when a gradient is requested.  Per evaluation this is 1 rfft2
// (+ 1 irfft2 when `need_grad`), vs the previous 4 transforms.
template <std::floating_point T>
LG<T> loss_grad_a(const Vec<T> &a, const Mat<T> &x, const MatC<T> &acq_f,
                  double lam, const ForwardModel<T> &m, bool l1_abs = true,
                  bool need_grad = true) {
  const double sc_y = m.pixel_scale_y();
  const double sc_x = m.pixel_scale_x();
  // R_f = rfft2(residual) = h_f·rfft2(scatter) − rfft2(acq).
  MatC<T> R_f =
      (m.h_f->array() * m.rfft(scatter_atoms(a, x, m)).array()).matrix() -
      acq_f;
  T pen = l1_abs ? a.cwiseAbs().sum() : a.sum();
  T L = (T(0.5) * parseval_sq<T>(R_f, m.Ny, m.Nx)) + (T(lam) * pen);
  Vec<T> g;
  if (need_grad) {
    Mat<T> p = m.irfft(
        (m.h_f->array().conjugate() * R_f.array()).matrix()); // adj(res)
    g.resize(static_cast<int>(a.size()));
    for (int k = 0; k < static_cast<int>(a.size()); k++) {
      g(k) = bilerp(p, (double(x(k, 0)) - m.gauche) * sc_y,
                    (double(x(k, 1)) - m.gauche) * sc_x, m.Ny, m.Nx)
                 .val +
             (T(lam) * l1_subgrad<T>(a(k), l1_abs));
    }
  }
  return {L, g};
}

// Positions inside `params` are unit-normalised, not in grid units — see
// pack_joint_params.  The gradient below is therefore dL/d(unit), which carries
// (N-1) rather than the grid-dependent pixel_scale = (N-1)/range.
template <std::floating_point T>
LG<T> loss_grad_joint(const Vec<T> &params, int K, const MatC<T> &acq_f,
                      double lam, const ForwardModel<T> &m, bool l1_abs = true,
                      bool need_grad = true) {
  const double sc_y = m.pixel_scale_y();
  const double sc_x = m.pixel_scale_x();
  const double range_y = m.range_y();
  const double range_x = m.range_x();
  Vec<T> a = params.head(K);
  Mat<T> x(K, 2);
  for (int k = 0; k < K; k++) {
    x(k, 0) = T(m.gauche + (double(params(K + (2 * k))) * range_y));
    x(k, 1) = T(m.gauche + (double(params(K + (2 * k) + 1)) * range_x));
  }
  MatC<T> R_f =
      (m.h_f->array() * m.rfft(scatter_atoms(a, x, m)).array()).matrix() -
      acq_f;
  T pen = l1_abs ? a.cwiseAbs().sum() : a.sum();
  T L = (T(0.5) * parseval_sq<T>(R_f, m.Ny, m.Nx)) + (T(lam) * pen);
  Vec<T> g;
  if (need_grad) {
    Mat<T> p = m.irfft(
        (m.h_f->array().conjugate() * R_f.array()).matrix()); // adj(res)
    g = Vec<T>::Zero(3 * K);
    for (int k = 0; k < K; k++) {
      auto b = bilerp(p, (double(x(k, 0)) - m.gauche) * sc_y,
                      (double(x(k, 1)) - m.gauche) * sc_x, m.Ny, m.Nx);
      g(k) = b.val + (T(lam) * l1_subgrad<T>(a(k), l1_abs));
      g(K + (2 * k)) = a(k) * b.d_pi * T(sc_y * range_y);     // = (Ny - 1)
      g(K + (2 * k) + 1) = a(k) * b.d_pj * T(sc_x * range_x); // = (Nx - 1)
    }
  }
  return {L, g};
}

// ── Joint-step parameter packing ─────────────────────────────────────────────
//
// The joint L-BFGS optimises one vector [a (K), positions (2K)].  Positions are
// carried unit-normalised — each axis divided by its own range, so both live in
// [0, 1] whatever the caller's physical domain.
//
// In grid units the two blocks scale apart: position parameters grow with the
// domain width while their gradients shrink with it (the dL/dx chain rule
// carries pixel_scale = (N-1)/range), and the amplitude block does neither.
// L-BFGS has a single scalar Hessian scaling (gamma = s'y / y'y) to serve both,
// so accuracy collapses once |x| >> |a|: measured on a 64x64 synthetic frame,
// position RMSE went from 0.019 px on a unit-wide domain to 0.36 px at width
// 1e4 and 0.72 px at 1e5, purely from the domain — and scaling the image
// amplitudes to match kept it flat, confirming the block ratio was the cause.
//
// Pixel units are equally scale-free but the wrong *size*: they put |x| at
// O(N), and both backends stop on a test relative to |x| (cppoptlib's
// gradient_norm_relative, Ceres' parameter_tolerance), so an O(N) iterate
// loosens the threshold by N and terminates early — measurably worse than the
// status quo on the normalised domain everyone actually uses.  Unit-normalised
// keeps |x| at O(1), and on the default square [0,1] domain it *is* the old
// parameterisation, so the common path is unchanged.

template <std::floating_point T>
void pack_joint_params(Vec<T> &params, const Vec<T> &a, const Mat<T> &x,
                       const ForwardModel<T> &m) {
  const int K = static_cast<int>(a.size());
  const double range_y = m.range_y();
  const double range_x = m.range_x();
  params.resize(3 * K);
  params.head(K) = a;
  for (int k = 0; k < K; k++) {
    params(K + (2 * k)) = T((double(x(k, 0)) - m.gauche) / range_y);
    params(K + (2 * k) + 1) = T((double(x(k, 1)) - m.gauche) / range_x);
  }
}

template <std::floating_point T>
void unpack_joint_params(const Vec<T> &params, int K, Vec<T> &a, Mat<T> &x,
                         const ForwardModel<T> &m) {
  const double range_y = m.range_y();
  const double range_x = m.range_x();
  a = params.head(K);
  for (int k = 0; k < K; k++) {
    x(k, 0) = T(m.gauche + (double(params(K + (2 * k))) * range_y));
    x(k, 1) = T(m.gauche + (double(params(K + (2 * k) + 1)) * range_x));
  }
}

// ── SFW result (shared between modules) ──────────────────────────────────────
// Each pybind11 module binds this via py::module_local() so the two .so files
// can coexist in the same Python process without a type-registry clash.

struct SFWResult {
  std::vector<double> a;
  std::vector<double> x;
  int n_spikes;
  std::vector<double> energy;
  double max_eta;
  double runtime;
};

// ── Atom housekeeping ────────────────────────────────────────────────────────

// Drop atoms whose amplitude lies below `tol`.
template <std::floating_point T>
void prune_atoms(Vec<T> &a, Mat<T> &x, double tol) {
  const int K = static_cast<int>(a.size());
  std::vector<int> keep;
  keep.reserve(K);
  for (int k = 0; k < K; k++) {
    if (double(a(k)) > tol) {
      keep.push_back(k);
    }
  }
  if (std::cmp_equal(keep.size(), K)) {
    return;
  }
  Vec<T> a2(static_cast<int>(keep.size()));
  Mat<T> x2(static_cast<int>(keep.size()), 2);
  for (size_t i = 0; i < keep.size(); i++) {
    a2(static_cast<int>(i)) = a(keep[i]);
    x2.row(static_cast<int>(i)) = x.row(keep[i]);
  }
  a = std::move(a2);
  x = std::move(x2);
}

// Collapse near-duplicate Diracs (Pieper-Walter 2021).  Amplitude-weighted
// centroid for the merged position; greedy O(K^2), fine for small K.
template <std::floating_point T>
void atom_merge(Vec<T> &a, Mat<T> &x, double merge_dist) {
  if (!(merge_dist > 0.0) || a.size() < 2) {
    return;
  }
  const int K = static_cast<int>(a.size());
  std::vector<bool> alive(K, true);
  for (int i = 0; i < K; i++) {
    if (!alive[i]) {
      continue;
    }
    for (int j = i + 1; j < K; j++) {
      if (!alive[j]) {
        continue;
      }
      double dx0 = double(x(i, 0)) - double(x(j, 0));
      double dx1 = double(x(i, 1)) - double(x(j, 1));
      double d = std::sqrt((dx0 * dx0) + (dx1 * dx1));
      if (d >= merge_dist) {
        continue;
      }
      double wi = std::abs(double(a(i)));
      double wj = std::abs(double(a(j)));
      double wsum = wi + wj;
      if (wsum > 0.0) {
        x(i, 0) = T(((wi * double(x(i, 0))) + (wj * double(x(j, 0)))) / wsum);
        x(i, 1) = T(((wi * double(x(i, 1))) + (wj * double(x(j, 1)))) / wsum);
      }
      a(i) = a(i) + a(j);
      alive[j] = false;
    }
  }
  std::vector<int> kept;
  kept.reserve(K);
  for (int k = 0; k < K; k++) {
    if (alive[k]) {
      kept.push_back(k);
    }
  }
  if (std::cmp_equal(kept.size(), K)) {
    return;
  }
  Vec<T> a2(static_cast<int>(kept.size()));
  Mat<T> x2(static_cast<int>(kept.size()), 2);
  for (size_t i = 0; i < kept.size(); i++) {
    a2(static_cast<int>(i)) = a(kept[i]);
    x2.row(static_cast<int>(i)) = x.row(kept[i]);
  }
  a = std::move(a2);
  x = std::move(x2);
}

// ── SFW outer loop ───────────────────────────────────────────────────────────
//
// Parametrised on two callables supplied by each backend:
//
//   solve_convex(Vec<T>& a, const Mat<T>& x)
//       Convex L-BFGS over amplitudes only; mutates `a` in place.
//
//   solve_joint(Vec<T>& params, int K)
//       Joint L-BFGS over amplitudes + positions (length 3K, layout
//       [a_0..a_{K-1}, y_0,x_0, y_1,x_1, ...]); mutates `params` in place.
//       Positions are in pixel units — see pack_joint_params.
//
// merge_dist < 0  →  defaults to sigma/2.
template <std::floating_point T, typename ConvexFn, typename JointFn>
SFWResult run_sfw_loop(const Mat<T> &acq, const ForwardModel<T> &model,
                       int nIter, double regul, double sigma, double tol,
                       double merge_dist, ConvexFn &&solve_convex,
                       JointFn &&solve_joint) {
  if (merge_dist < 0.0) {
    merge_dist = 0.5 * sigma;
  }

  const int Ny = model.Ny;
  const int Nx = model.Nx;
  const double gauche = model.gauche;
  const double droit = model.droit;
  const double range_x = droit - gauche;
  const double range_y = range_x * static_cast<double>(Ny) / Nx;

  auto t0 = std::chrono::steady_clock::now();

  Vec<T> a(0);
  Mat<T> x(0, 2);
  std::vector<double> nrj_hist;
  double max_val = 0.0;

  // Cached forward image: avoids a redundant phi_fwd call at the top of
  // each iteration (only adj is needed to compute eta).
  Mat<T> fwd = Mat<T>::Zero(Ny, Nx);

  for (int iter = 0; iter < nIter; iter++) {
    // 1. Dual certificate eta = adj(y - phi(a,x)) / regul
    Mat<T> residual = acq - fwd;
    Mat<T> eta = model.adj(residual) / T(regul);

    Eigen::Index ri;
    Eigen::Index ci;
    max_val = double(eta.cwiseAbs().maxCoeff(&ri, &ci));
    if (max_val < 1.0) {
      nrj_hist.push_back(double((T(0.5) * residual.squaredNorm()) +
                                (T(regul) * a.cwiseAbs().sum())));
      break;
    }

    // 2. New Dirac candidate.
    // Peak detection maps pixel i → gauche + (i/N_i)*range_i, while phi_fwd
    // maps x → (x-gauche)*(N_i-1)/range_i.  The N vs N-1 asymmetry shifts
    // the initial position by one pixel fraction; L-BFGS corrects it.
    // Intentionally matches the JAX implementation.
    T xr = T(gauche + ((static_cast<double>(ri) / Ny) * range_y));
    T xc = T(gauche + ((static_cast<double>(ci) / Nx) * range_x));
    const int Kp = static_cast<int>(a.size());
    a.conservativeResize(Kp + 1);
    a(Kp) = T(1);
    x.conservativeResize(Kp + 1, 2);
    x(Kp, 0) = xr;
    x(Kp, 1) = xc;
    int K = Kp + 1;

    // 3. Convex step: optimise a with x fixed
    solve_convex(a, x);

    // 4. Joint step: optimise a and x together
    {
      Vec<T> params;
      pack_joint_params<T>(params, a, x, model);
      solve_joint(params, K);
      unpack_joint_params<T>(params, K, a, x, model);
    }

    // Project amplitudes to non-negative: negative values are unphysical
    // (negative photon count) and can arise from the unconstrained joint step.
    a = a.cwiseMax(T(0));

    // 5. Prune negligible atoms, then merge near-duplicates left by L-BFGS
    // on the flat amplitude-split ridge.
    prune_atoms<T>(a, x, tol);
    atom_merge<T>(a, x, merge_dist);

    // 6. Update cached forward image and record energy
    fwd = (a.size() > 0) ? phi_fwd(a, x, model) : Mat<T>::Zero(Ny, Nx);
    nrj_hist.push_back(double((T(0.5) * (acq - fwd).squaredNorm()) +
                              (T(regul) * a.cwiseAbs().sum())));
  }

  double rt =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const int ns = static_cast<int>(a.size());
  std::vector<double> ao(ns);
  std::vector<double> xo(2ULL * static_cast<size_t>(ns));
  for (int i = 0; i < ns; i++) {
    ao[i] = double(a(i));
    xo[2ULL * static_cast<size_t>(i)] = double(x(i, 0));
    xo[(2ULL * static_cast<size_t>(i)) + 1] = double(x(i, 1));
  }
  return {.a = ao,
          .x = xo,
          .n_spikes = ns,
          .energy = nrj_hist,
          .max_eta = max_val,
          .runtime = rt};
}

// ── Parallel batch driver ────────────────────────────────────────────────────
// Pure work-stealing dispatch; the actual per-frame computation is the
// caller-supplied `run_single(frame, regul) -> SFWResult` closure.  Each
// worker thread has its own CtxCache via thread_local, so FFT plans and the
// PSF are built lazily per thread on first use.

template <std::floating_point T, typename RunSingleFn>
std::vector<SFWResult> run_sfw_batch_impl(const std::vector<Mat<T>> &frames,
                                          const std::vector<double> &reguls,
                                          int n_threads,
                                          RunSingleFn &&run_single) {
  const int n_frames = static_cast<int>(frames.size());
  if (n_frames == 0) {
    throw std::invalid_argument("batch must contain at least one frame");
  }
  if (n_threads <= 0) {
    n_threads = static_cast<int>(std::thread::hardware_concurrency());
  }
  n_threads = std::max(n_threads, 1);
  n_threads = std::min(n_threads, n_frames);

  std::vector<SFWResult> results(n_frames);
  std::atomic<int> cursor{0};

  auto worker = [&]() {
    while (true) {
      int i = cursor.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_frames) {
        break;
      }
      results[i] = run_single(frames[i], reguls[i]);
    }
  };

  std::vector<sfw::detail::worker_thread> threads;
  threads.reserve(n_threads - 1);
  for (int t = 0; t < n_threads - 1; t++) {
    threads.emplace_back(worker);
  }
  worker();
  if constexpr (!sfw::detail::worker_thread_auto_joins) {
    for (auto &th : threads) {
      th.join();
    }
  }
  return results;
}

// ── Localised Gaussian splat renderer ────────────────────────────────────────
// Shared between modules so both `_cpp_sfw` and `_cpp_sfw_ceres` can expose
// `render_splat_batch` over their own (module_local) SFWResult. Pure C++ —
// the pybind11 wrapper that allocates the py::array stays in each .cpp.
//
// Renders one frame's atoms as a sum of localised Gaussians into a pre-zeroed
// `out` buffer of shape (N_out_y, N_out_x), row-major. Each atom is splatted
// onto a ±r_px window with r_px = ceil(radius_sigmas · sigma_px) and the
// kernel is normalised over the truncated support so total mass ≈ amplitude.
//
// Pixel pitch is isotropic: column-axis scale is (N_out_x-1)/range_x; row-axis
// scale is the same physical pitch (canvas aspect must match the source frame's
// aspect for atoms to land in the same relative positions).

inline void render_splat_frame(float *out, int N_out_y, int N_out_x,
                               double gauche, double droit, double sigma,
                               const double *a_data, const double *x_data,
                               int n_atoms, double radius_sigmas) {
  if (n_atoms <= 0) {
    return;
  }
  const double range_x = droit - gauche;
  const double sc_x = static_cast<double>(N_out_x - 1) / range_x;
  const double range_y = range_x * static_cast<double>(N_out_y) / N_out_x;
  const double sc_y = static_cast<double>(N_out_y - 1) / range_y;
  const double sigma_px = sigma * sc_x; // isotropic pitch → use either axis
  const double inv_two_s2 = 0.5 / (sigma_px * sigma_px);
  const int r_px =
      std::max(1, static_cast<int>(std::ceil(radius_sigmas * sigma_px)));

  std::vector<double> kernel;
  kernel.reserve(static_cast<size_t>((2 * r_px) + 1) * ((2 * r_px) + 1));

  for (int k = 0; k < n_atoms; k++) {
    const size_t kx = static_cast<size_t>(k) * 2;
    const double cy_px = (x_data[kx] - gauche) * sc_y;
    const double cx_px = (x_data[kx + 1] - gauche) * sc_x;
    const double ak = a_data[k];

    const int i0 = std::max(0, static_cast<int>(std::floor(cy_px)) - r_px);
    const int i1 =
        std::min(N_out_y - 1, static_cast<int>(std::ceil(cy_px)) + r_px);
    const int j0 = std::max(0, static_cast<int>(std::floor(cx_px)) - r_px);
    const int j1 =
        std::min(N_out_x - 1, static_cast<int>(std::ceil(cx_px)) + r_px);
    if (i0 > i1 || j0 > j1) {
      continue;
    }
    const int ni = (i1 - i0) + 1;
    const int nj = (j1 - j0) + 1;

    kernel.assign(static_cast<size_t>(ni) * nj, 0.0);
    double ksum = 0.0;
    for (int ii = 0; ii < ni; ii++) {
      const double dy = (i0 + ii) - cy_px;
      const double dy2 = dy * dy;
      double *krow = kernel.data() + (static_cast<size_t>(ii) * nj);
      for (int jj = 0; jj < nj; jj++) {
        const double dx = (j0 + jj) - cx_px;
        const double v = std::exp(-(dy2 + (dx * dx)) * inv_two_s2);
        krow[jj] = v;
        ksum += v;
      }
    }
    if (ksum <= 1e-300) {
      continue;
    }
    const double scale = ak / ksum;
    for (int ii = 0; ii < ni; ii++) {
      float *orow = out + (static_cast<size_t>(i0 + ii) * N_out_x) + j0;
      const double *krow = kernel.data() + (static_cast<size_t>(ii) * nj);
      for (int jj = 0; jj < nj; jj++) {
        orow[jj] += static_cast<float>(krow[jj] * scale);
      }
    }
  }
}

// Renders a batch of frames into a pre-allocated, pre-zeroed `out` buffer of
// shape (n_frames, N_out_y, N_out_x), row-major. Caller owns thread-count
// clamping past 0/HW concurrency. SFWResult is the same C++ struct in every
// module; only the pybind binding is module_local, so passing &results from a
// header is safe.

inline void render_splat_batch_raw(const std::vector<SFWResult> &results,
                                   float *out, int N_out_y, int N_out_x,
                                   double gauche, double droit, double sigma,
                                   int n_threads, double radius_sigmas) {
  const int n_frames = static_cast<int>(results.size());
  if (n_frames == 0) {
    return;
  }
  int nthr = n_threads;
  if (nthr <= 0) {
    nthr = static_cast<int>(std::thread::hardware_concurrency());
  }
  nthr = std::max(nthr, 1);
  nthr = std::min(nthr, n_frames);

  struct FrameView {
    const double *a;
    const double *x;
    int n;
  };
  std::vector<FrameView> views(n_frames);
  for (int i = 0; i < n_frames; i++) {
    const auto &r = results[i];
    const int n = static_cast<int>(r.a.size());
    views[i] = {.a = n > 0 ? r.a.data() : nullptr,
                .x = n > 0 ? r.x.data() : nullptr,
                .n = n};
  }
  const size_t slice_stride =
      static_cast<size_t>(N_out_y) * static_cast<size_t>(N_out_x);

  std::atomic<int> cursor{0};
  auto worker = [&]() {
    while (true) {
      int i = cursor.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_frames) {
        break;
      }
      const FrameView &v = views[i];
      render_splat_frame(out + (static_cast<size_t>(i) * slice_stride), N_out_y,
                         N_out_x, gauche, droit, sigma, v.a, v.x, v.n,
                         radius_sigmas);
    }
  };
  std::vector<sfw::detail::worker_thread> threads;
  threads.reserve(nthr - 1);
  for (int t = 0; t < nthr - 1; t++) {
    threads.emplace_back(worker);
  }
  worker();
  if constexpr (!sfw::detail::worker_thread_auto_joins) {
    for (auto &th : threads) {
      th.join();
    }
  }
}

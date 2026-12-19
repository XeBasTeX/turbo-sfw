// 2D Real-to-Complex FFT engines (FFTW3 preferred, Eigen/kissfft fallback)
// behind a unified C++20 FftEngine concept, plus a thread-local LRU plan cache.
//
// Both engines expose contiguous row-major scratch buffers (`real_buf()`,
// `complex_buf()`) and in-place execution (`exec_fwd()`, `exec_inv()`) so the
// hot objective path can scatter atoms directly into the aligned FFT input and
// multiply in the frequency domain with zero copies and zero heap allocations.

#pragma once

#include "types.hpp"

#include <algorithm>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef SFW_HAVE_FFTW3
#include <fftw3.h>
#else
#include <unsupported/Eigen/FFT>
#endif

namespace sfw {

// ── FftEngine concept ───────────────────────────────────────────────────────

template <typename E, typename T>
concept FftEngine = std::floating_point<T> && requires(E &e, const E &ce) {
  { ce.ny() } -> std::convertible_to<int>;
  { ce.nx() } -> std::convertible_to<int>;
  { ce.mx() } -> std::convertible_to<int>;
  { e.real_buf() } -> std::same_as<T *>;
  { e.complex_buf() } -> std::same_as<std::complex<T> *>;
  { ce.inv_scale() } -> std::convertible_to<T>;
  e.exec_fwd();
  e.exec_inv();
};

#ifdef SFW_HAVE_FFTW3

// ── FFTW3 backend ───────────────────────────────────────────────────────────

// FFTW_ESTIMATE, not FFTW_MEASURE: a measured plan is chosen by timing, so it
// can differ between runs and between threads and round differently, which
// made reconstructions irreproducible. On 64x64 frames the estimated plan is
// no slower. Spelled out (FFTW_ESTIMATE is 64U) because the macro, (1U << 6),
// trips bugprone-signed-bitwise.
inline constexpr unsigned kFftwPlannerFlags = 64U;

template <std::floating_point T> struct FftwTraits;

template <> struct FftwTraits<float> {
  using Plan = fftwf_plan;
  using Cx = fftwf_complex;

  static float *alloc_real(size_t n) {
    return fftwf_alloc_real(n);
  }
  static Cx *alloc_complex(size_t n) {
    return fftwf_alloc_complex(n);
  }
  static void free_buf(void *p) {
    fftwf_free(p);
  }

  static Plan r2c(int ny, int nx, float *in, Cx *out, unsigned flags) {
    return fftwf_plan_dft_r2c_2d(ny, nx, in, out, flags);
  }
  static Plan c2r(int ny, int nx, Cx *in, float *out, unsigned flags) {
    return fftwf_plan_dft_c2r_2d(ny, nx, in, out, flags);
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

  static double *alloc_real(size_t n) {
    return fftw_alloc_real(n);
  }
  static Cx *alloc_complex(size_t n) {
    return fftw_alloc_complex(n);
  }
  static void free_buf(void *p) {
    fftw_free(p);
  }

  static Plan r2c(int ny, int nx, double *in, Cx *out, unsigned flags) {
    return fftw_plan_dft_r2c_2d(ny, nx, in, out, flags);
  }
  static Plan c2r(int ny, int nx, Cx *in, double *out, unsigned flags) {
    return fftw_plan_dft_c2r_2d(ny, nx, in, out, flags);
  }
  static void exec(Plan p) {
    fftw_execute(p);
  }
  static void destroy(Plan p) {
    fftw_destroy_plan(p);
  }
};

// Process-wide mutex guarding FFTW's global planner state.  Defaults to one
// local to this .so; each pybind11 module init swaps in a shared mutex so
// _cpp_sfw and _cpp_sfw_ceres serialise plan creation/destruction across one
// libfftw3.
inline std::mutex *&fftw_plan_mutex_slot() noexcept {
  static std::mutex local;
  static std::mutex *slot = &local;
  return slot;
}

inline std::mutex &fftw_plan_mutex() noexcept {
  return *fftw_plan_mutex_slot();
}

template <std::floating_point T> class FftwEngine {
  using Tr = FftwTraits<T>;
  using Cx = Tr::Cx;

  struct Deleter {
    void operator()(void *p) const noexcept {
      if (p != nullptr) {
        Tr::free_buf(p);
      }
    }
  };

  int ny_ = 0;
  int nx_ = 0;
  int mx_ = 0;
  std::unique_ptr<T, Deleter> real_;
  std::unique_ptr<std::complex<T>, Deleter> complex_;
  Tr::Plan plan_fwd_ = nullptr;
  Tr::Plan plan_inv_ = nullptr;

  void destroy_plans() noexcept {
    if (plan_fwd_ == nullptr && plan_inv_ == nullptr) {
      return;
    }
    const std::scoped_lock lock(fftw_plan_mutex());
    if (plan_fwd_ != nullptr) {
      Tr::destroy(plan_fwd_);
      plan_fwd_ = nullptr;
    }
    if (plan_inv_ != nullptr) {
      Tr::destroy(plan_inv_);
      plan_inv_ = nullptr;
    }
  }

public:
  FftwEngine(int ny, int nx)
      : ny_(ny), nx_(nx), mx_((nx / 2) + 1),
        real_(
            Tr::alloc_real(static_cast<size_t>(ny) * static_cast<size_t>(nx))),
        complex_(reinterpret_cast<std::complex<T> *>(Tr::alloc_complex(
            static_cast<size_t>(ny) * static_cast<size_t>((nx / 2) + 1)))) {
    if (!real_ || !complex_) {
      throw std::bad_alloc();
    }
    const std::scoped_lock lock(fftw_plan_mutex());
    plan_fwd_ =
        Tr::r2c(ny_, nx_, real_.get(), reinterpret_cast<Cx *>(complex_.get()),
                kFftwPlannerFlags);
    plan_inv_ = Tr::c2r(ny_, nx_, reinterpret_cast<Cx *>(complex_.get()),
                        real_.get(), kFftwPlannerFlags);
  }

  ~FftwEngine() {
    destroy_plans();
  }

  FftwEngine(const FftwEngine &) = delete;
  FftwEngine &operator=(const FftwEngine &) = delete;

  FftwEngine(FftwEngine &&o) noexcept
      : ny_(o.ny_), nx_(o.nx_), mx_(o.mx_), real_(std::move(o.real_)),
        complex_(std::move(o.complex_)),
        plan_fwd_(std::exchange(o.plan_fwd_, nullptr)),
        plan_inv_(std::exchange(o.plan_inv_, nullptr)) {}

  FftwEngine &operator=(FftwEngine &&o) noexcept {
    if (this != &o) {
      destroy_plans();
      ny_ = o.ny_;
      nx_ = o.nx_;
      mx_ = o.mx_;
      real_ = std::move(o.real_);
      complex_ = std::move(o.complex_);
      plan_fwd_ = std::exchange(o.plan_fwd_, nullptr);
      plan_inv_ = std::exchange(o.plan_inv_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] int ny() const noexcept {
    return ny_;
  }
  [[nodiscard]] int nx() const noexcept {
    return nx_;
  }
  [[nodiscard]] int mx() const noexcept {
    return mx_;
  }

  [[nodiscard]] T *real_buf() noexcept {
    return real_.get();
  }
  [[nodiscard]] std::complex<T> *complex_buf() noexcept {
    return complex_.get();
  }
  [[nodiscard]] T inv_scale() const noexcept {
    return T(1) / (static_cast<T>(ny_) * static_cast<T>(nx_));
  }

  void exec_fwd() {
    Tr::exec(plan_fwd_);
  }
  void exec_inv() {
    Tr::exec(plan_inv_);
  }
};

template <std::floating_point T> using DefaultFftEngine = FftwEngine<T>;

#else

// ── Eigen/kissfft fallback backend ──────────────────────────────────────────

template <std::floating_point T> class KissFftEngine {
  using VC = Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1>;
  using VR = Eigen::Matrix<T, Eigen::Dynamic, 1>;

  int ny_;
  int nx_;
  int mx_;
  Eigen::FFT<T> fft_;
  Mat<T> real_;
  MatC<T> complex_;
  MatC<T> half_;
  VR row_re_;
  VC row_cx_;
  VC col_cx_;
  VC col_cx2_;

public:
  KissFftEngine(int ny, int nx)
      : ny_(ny), nx_(nx), mx_((nx / 2) + 1), real_(ny, nx),
        complex_(ny, (nx / 2) + 1), half_(ny, (nx / 2) + 1), row_re_(nx),
        col_cx_(ny) {
    fft_.SetFlag(Eigen::FFT<T>::HalfSpectrum);
  }

  ~KissFftEngine() = default;
  KissFftEngine(const KissFftEngine &) = delete;
  KissFftEngine &operator=(const KissFftEngine &) = delete;
  KissFftEngine(KissFftEngine &&) = default;
  KissFftEngine &operator=(KissFftEngine &&) = default;

  [[nodiscard]] int ny() const noexcept {
    return ny_;
  }
  [[nodiscard]] int nx() const noexcept {
    return nx_;
  }
  [[nodiscard]] int mx() const noexcept {
    return mx_;
  }

  [[nodiscard]] T *real_buf() noexcept {
    return real_.data();
  }
  [[nodiscard]] std::complex<T> *complex_buf() noexcept {
    return complex_.data();
  }
  // Eigen::FFT::inv already scales by 1/ny * 1/nx = 1/(ny*nx).
  [[nodiscard]] T inv_scale() const noexcept {
    return T(1);
  }

  void exec_fwd() {
    for (int i = 0; i < ny_; ++i) {
      row_re_ = real_.row(i).transpose();
      fft_.fwd(row_cx_, row_re_);
      half_.row(i) = row_cx_.head(mx_).transpose();
    }
    for (int j = 0; j < mx_; ++j) {
      col_cx_ = half_.col(j);
      fft_.fwd(col_cx2_, col_cx_);
      complex_.col(j) = col_cx2_;
    }
  }

  void exec_inv() {
    for (int j = 0; j < mx_; ++j) {
      col_cx_ = complex_.col(j);
      fft_.inv(col_cx2_, col_cx_);
      half_.col(j) = col_cx2_;
    }
    row_cx_.resize(mx_);
    for (int i = 0; i < ny_; ++i) {
      row_cx_ = half_.row(i).transpose();
      fft_.inv(row_re_, row_cx_);
      real_.row(i) = row_re_.transpose();
    }
  }
};

template <std::floating_point T> using DefaultFftEngine = KissFftEngine<T>;

#endif // SFW_HAVE_FFTW3

// ── Unified FFT2D<T, Engine> wrapper ────────────────────────────────────────

template <std::floating_point T, typename Engine = DefaultFftEngine<T>>
  requires FftEngine<Engine, T>
class FFT2D {
  Engine engine_;

public:
  FFT2D(int ny, int nx) : engine_(validate_dims(ny, nx), nx) {}

  [[nodiscard]] int ny() const noexcept {
    return engine_.ny();
  }
  [[nodiscard]] int nx() const noexcept {
    return engine_.nx();
  }
  [[nodiscard]] int mx() const noexcept {
    return engine_.mx();
  }

  // Direct scratch-buffer access for zero-copy hot paths.
  [[nodiscard]] T *real_buf() noexcept {
    return engine_.real_buf();
  }
  [[nodiscard]] std::complex<T> *complex_buf() noexcept {
    return engine_.complex_buf();
  }
  [[nodiscard]] Eigen::Map<Mat<T>> real_map() noexcept {
    return Eigen::Map<Mat<T>>(engine_.real_buf(), ny(), nx());
  }
  [[nodiscard]] Eigen::Map<MatC<T>> complex_map() noexcept {
    return Eigen::Map<MatC<T>>(engine_.complex_buf(), ny(), mx());
  }
  [[nodiscard]] T inv_scale() const noexcept {
    return engine_.inv_scale();
  }

  void exec_fwd() {
    engine_.exec_fwd();
  }
  void exec_inv() {
    engine_.exec_inv();
  }

  // High-level allocating transforms (for setup / cold paths).
  [[nodiscard]] MatC<T> rfft2(const Mat<T> &x) {
    const size_t n_real = static_cast<size_t>(ny()) * static_cast<size_t>(nx());
    std::memcpy(real_buf(), x.data(), n_real * sizeof(T));
    exec_fwd();
    MatC<T> out(ny(), mx());
    const size_t n_cx = static_cast<size_t>(ny()) * static_cast<size_t>(mx());
    std::memcpy(out.data(), complex_buf(), n_cx * sizeof(std::complex<T>));
    return out;
  }

  [[nodiscard]] Mat<T> irfft2(const MatC<T> &X) {
    const size_t n_cx = static_cast<size_t>(ny()) * static_cast<size_t>(mx());
    std::memcpy(complex_buf(), X.data(), n_cx * sizeof(std::complex<T>));
    exec_inv();
    Mat<T> out(ny(), nx());
    const T s = inv_scale();
    if (s == T(1)) {
      const size_t n_real =
          static_cast<size_t>(ny()) * static_cast<size_t>(nx());
      std::memcpy(out.data(), real_buf(), n_real * sizeof(T));
    } else {
      out = real_map() * s;
    }
    return out;
  }

private:
  static int validate_dims(int ny, int nx) {
    if (ny < 2 || nx < 2 || ny % 2 != 0 || nx % 2 != 0) {
      throw std::invalid_argument("Ny and Nx must be even");
    }
    return ny;
  }
};

// ── Thread-local LRU cache for FFT plans + PSF + scratch buffers ────────────

struct CtxKey {
  // Frame shape, and the zero border around it in the FFT grid.
  int ny = 0;
  int nx = 0;
  int pad_y = 0;
  int pad_x = 0;
  double gauche = 0.0;
  double droit = 0.0;
  double sigma = -1.0;
  // 0 for the analytic Gaussian PSF; FNV-1a hash (| 1) for a custom kernel.
  // The hash only speeds up lookup: PlanContext::matches compares the kernel.
  uint64_t psf_hash = 0;

  [[nodiscard]] bool operator==(const CtxKey &) const noexcept = default;
};

// The PSF as the forward model uses it. `stamp` is its value at integer
// offsets, centred on element (rows / 2, cols / 2): what the certificate
// correlates with. `coeffs` holds the cubic B-spline coefficients of a custom
// kernel, centred the same way; it is empty for the analytic Gaussian.
template <std::floating_point T> struct PsfStamps {
  Mat<T> stamp;
  Mat<T> coeffs;
};

template <std::floating_point T> struct PlanContext {
  CtxKey key;
  // Copy of the custom PSF kernel (empty for the analytic Gaussian), compared
  // on a hash hit so a hash collision can never reuse the wrong PSF.
  Mat<T> kernel;
  // The normalised PSF at integer offsets, centred on element (rows / 2,
  // cols / 2), its B-spline coefficients (custom kernels only) and the
  // stamp's spectrum over the padded grid (padded_ny(key) x padded_nx(key)).
  Mat<T> stamp;
  Mat<T> coeffs;
  FFT2D<T> f2d;
  MatC<T> h_f;
  // Reusable (ny, nx) residual scratch buffer (zero-alloc hot path).
  Mat<T> r_scratch;

  PlanContext(CtxKey k, Mat<T> kern, PsfStamps<T> psf, FFT2D<T> &&fft,
              MatC<T> &&psf_f)
      : key(k), kernel(std::move(kern)), stamp(std::move(psf.stamp)),
        coeffs(std::move(psf.coeffs)), f2d(std::move(fft)),
        h_f(std::move(psf_f)), r_scratch(k.ny, k.nx) {}

  [[nodiscard]] bool matches(const CtxKey &k,
                             const Mat<T> *custom_kernel) const {
    if (!(key == k)) {
      return false;
    }
    if (custom_kernel == nullptr) {
      return kernel.size() == 0;
    }
    return kernel.rows() == custom_kernel->rows() &&
           kernel.cols() == custom_kernel->cols() && kernel == *custom_kernel;
  }
};

// rfft2 of a PSF stamp embedded centred on pixel (0, 0) of the FFT grid, with
// wrap-around indexing (the zero border keeps the wrap out of the frame).
template <std::floating_point T>
[[nodiscard]] MatC<T> stamp_spectrum(const Mat<T> &stamp, FFT2D<T> &f2d) {
  const int py = f2d.ny();
  const int px = f2d.nx();
  const auto kh = static_cast<int>(stamp.rows());
  const auto kw = static_cast<int>(stamp.cols());
  Mat<T> h = Mat<T>::Zero(py, px);
  for (int a = 0; a < kh; ++a) {
    const int i = (((a - (kh / 2)) % py) + py) % py;
    for (int b = 0; b < kw; ++b) {
      const int j = (((b - (kw / 2)) % px) + px) % px;
      h(i, j) += stamp(a, b);
    }
  }
  return f2d.rfft2(h);
}

// Smallest even 2,3,5-smooth length >= n: FFTW and kissfft are fastest there.
[[nodiscard]] inline int fast_even_len(int n) noexcept {
  for (int m = std::max(2, n + (n % 2));; m += 2) {
    int r = m;
    for (const int p : {2, 3, 5}) {
      while (r % p == 0) {
        r /= p;
      }
    }
    if (r == 1) {
      return m;
    }
  }
}

[[nodiscard]] inline int padded_ny(const CtxKey &k) noexcept {
  return fast_even_len(k.ny + (2 * k.pad_y));
}
[[nodiscard]] inline int padded_nx(const CtxKey &k) noexcept {
  return fast_even_len(k.nx + (2 * k.pad_x));
}

// Small per-thread LRU cache (capacity 8) so alternating between
// reconstruction and rendering at different resolutions does not thrash
// FFTW plans.  Returns shared_ptr so live ForwardModels never dangle.
template <std::floating_point T> class PlanCache {
  static constexpr size_t kCapacity = 8;
  std::vector<std::shared_ptr<PlanContext<T>>> entries_;

public:
  // `build_psf_fn()` returns the PsfStamps; the stamp's spectrum over the
  // padded grid is computed here.
  template <typename BuilderFn>
  std::shared_ptr<PlanContext<T>> get_or_build(const CtxKey &key,
                                               const Mat<T> *custom_kernel,
                                               BuilderFn &&build_psf_fn) {
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i]->matches(key, custom_kernel)) {
        if (i != 0) {
          std::rotate(entries_.begin(),
                      entries_.begin() + static_cast<std::ptrdiff_t>(i),
                      entries_.begin() + static_cast<std::ptrdiff_t>(i + 1));
        }
        return entries_.front();
      }
    }
    // Build before mutating cache: a rejected PSF leaves existing entries
    // intact.
    PsfStamps<T> psf = build_psf_fn();
    FFT2D<T> f2d(padded_ny(key), padded_nx(key));
    MatC<T> h_f = stamp_spectrum(psf.stamp, f2d);
    auto ctx = std::make_shared<PlanContext<T>>(
        key, (custom_kernel != nullptr) ? *custom_kernel : Mat<T>(),
        std::move(psf), std::move(f2d), std::move(h_f));
    if (entries_.size() >= kCapacity) {
      entries_.pop_back();
    }
    entries_.insert(entries_.begin(), ctx);
    return ctx;
  }
};

template <std::floating_point T> inline PlanCache<T> &thread_plan_cache() {
  thread_local PlanCache<T> cache;
  return cache;
}

// FNV-1a over raw kernel bytes — cheap content id for custom PSF cache keys.
template <std::floating_point T>
[[nodiscard]] inline uint64_t fnv1a_hash(const Mat<T> &m) noexcept {
  uint64_t h = 1469598103934665603ULL;
  const auto *p = reinterpret_cast<const unsigned char *>(m.data());
  const size_t n = static_cast<size_t>(m.size()) * sizeof(T);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  h ^= (static_cast<uint64_t>(m.rows()) << 32ULL) ^
       static_cast<uint64_t>(m.cols());
  return h | 1ULL; // never 0 (0 is reserved for the Gaussian path)
}

} // namespace sfw

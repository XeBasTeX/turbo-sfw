// Forward / adjoint convolution model: PSF stamps, atom cells, a local data
// term and a padded-FFT certificate.
//
// The convolution is linear, not circular: the frame sits inside a zero
// border at least one PSF radius wide, and the data term compares only the
// frame. A circular model wraps a PSF tail across the frame, so an atom near
// one edge is penalised for light it would put on the opposite edge, which
// pulls it inward (half a pixel at 1 px from the edge, for sigma = 1.5 px).
// Atoms may also sit up to `Margin` pixels outside the frame, to explain the
// light a just-outside source spills into it.

#pragma once

#include "atoms.hpp"
#include "fft.hpp"
#include "grid.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace sfw {

// ── PSF stamps ──────────────────────────────────────────────────────────────
// A stamp is the normalised PSF in space, centred on element (rows/2, cols/2).
// The data term applies it locally around each atom; the certificate applies
// its spectrum over the padded FFT grid. Both see the same, finite PSF.

// Gaussian truncated at `reach` samples (4 sigma: the tail beyond is < 4e-4
// of the peak). Samples are spaced range_x / nx on both axes.
template <std::floating_point T>
[[nodiscard]] Mat<T> gaussian_stamp(const GridSpec &grid, double sigma,
                                    int reach) {
  const double step = grid.range_x() / static_cast<double>(grid.nx);
  const double two_s2 = 2.0 * sigma * sigma;
  const int n = (2 * reach) + 1;
  Mat<T> h(n, n);
  for (int a = 0; a < n; ++a) {
    const double ti = static_cast<double>(a - reach) * step;
    for (int b = 0; b < n; ++b) {
      const double tj = static_cast<double>(b - reach) * step;
      h(a, b) = static_cast<T>(std::exp(-((ti * ti) + (tj * tj)) / two_s2));
    }
  }
  h /= h.sum();
  return h;
}

template <std::floating_point T> void validate_kernel(const Mat<T> &kernel) {
  if (kernel.rows() < 1 || kernel.cols() < 1) {
    throw std::invalid_argument("custom PSF kernel must not be empty");
  }
  if (!kernel.allFinite()) {
    throw std::invalid_argument(
        "custom PSF kernel must contain only finite values");
  }
  if ((kernel.array() < T(0)).any()) {
    throw std::invalid_argument("custom PSF kernel must be non-negative");
  }
  if (!(kernel.sum() > T(0))) {
    throw std::invalid_argument("custom PSF kernel sums to zero");
  }
}

// ── Atom cells ──────────────────────────────────────────────────────────────
// An atom at continuous frame pixel (pi, pj) is spread bilinearly over the
// four pixels of its cell. Cells cover the atom domain: the frame extended by
// the model's margin. Outside it the position is clamped, so its partial
// derivative is 0 (otherwise L-BFGS keeps pushing atoms off the domain).

struct AtomCell {
  int i0;
  int j0;
  double di;
  double dj;
  double in_i; // 1 inside the atom domain along rows, else 0
  double in_j;
};

[[nodiscard]] inline AtomCell atom_cell(double pi, double pj, const GridSpec &g,
                                        Margin m) noexcept {
  const double lo_i = -m.y;
  const double hi_i = (g.ny - 1) + m.y;
  const double lo_j = -m.x;
  const double hi_j = (g.nx - 1) + m.x;
  const int i0 =
      std::clamp(static_cast<int>(std::floor(pi)), -m.y, (g.ny - 2) + m.y);
  const int j0 =
      std::clamp(static_cast<int>(std::floor(pj)), -m.x, (g.nx - 2) + m.x);
  return {
      .i0 = i0,
      .j0 = j0,
      .di = std::clamp(pi - i0, 0.0, 1.0),
      .dj = std::clamp(pj - j0, 0.0, 1.0),
      .in_i = (pi >= lo_i && pi <= hi_i) ? 1.0 : 0.0,
      .in_j = (pj >= lo_j && pj <= hi_j) ? 1.0 : 0.0,
  };
}

// ── Data-term evaluation result ─────────────────────────────────────────────

template <std::floating_point T> struct DataTermEval {
  T data_loss; // 0.5 * ||phi(a, x) - y||^2 over the frame
  // Per atom: adj(phi - y) at its position and the partials in frame pixels;
  // null when no gradient was requested. It points into the model's scratch,
  // so it is only valid until the model's next evaluation.
  const BilerpSample<T> *adj;
};

// ── ForwardOperator concept ─────────────────────────────────────────────────
// Everything the SFW loop and the objective evaluators need from a forward
// model.  Evaluations reuse internal scratch buffers: they are non-const, and
// one model must not be used from two threads at once.

template <typename Op, typename T>
concept ForwardOperator =
    std::floating_point<T> &&
    requires(Op &op, const Op &cop, const Mat<T> &img, const AtomSet<T> &atoms,
             const Eigen::Ref<const Vec<T>> &v, const PosMat<T> &x,
             Eigen::Index k, bool need_grad) {
      { cop.grid() } -> std::same_as<const GridSpec &>;
      // How far atoms may sit outside the frame, in pixels.
      { cop.margin() } -> std::same_as<Margin>;
      // adj(img) over the atom domain: (ny + 2 margin.y, nx + 2 margin.x),
      // element (margin.y, margin.x) being frame pixel (0, 0).
      { op.adj(img) } -> std::same_as<Mat<T>>;
      // phi(a, x) over the frame.
      { op.phi_fwd(atoms) } -> std::same_as<Mat<T>>;
      // Data term against acquisition `img` for amplitudes `v` at physical
      // positions `x`.
      { op.data_term(v, x, img, need_grad) } -> std::same_as<DataTermEval<T>>;
      // Same for the packed joint vector [a (k), uy_0, ux_0, ...] of
      // unit-normalised positions.
      {
        op.data_term_unit(v, k, img, need_grad)
      } -> std::same_as<DataTermEval<T>>;
    };

// ── ForwardModel ────────────────────────────────────────────────────────────
// Linear convolution with a finite PSF stamp, over the frame. The data term,
// called by every L-BFGS evaluation, works locally: each atom touches only
// its stamp's footprint, which for a few dozen atoms is far cheaper than FFTs.
// The certificate and full renders use the stamp's spectrum on the padded FFT
// grid, whose zero border keeps wrapped tails out of the frame.

template <std::floating_point T> class ForwardModel {
  GridSpec grid_;
  Margin margin_;
  std::shared_ptr<PlanContext<T>> ctx_;
  std::vector<BilerpSample<T>> samples_;

  [[nodiscard]] const Mat<T> &stamp() const noexcept {
    return ctx_->stamp;
  }

  // The rows/columns where a stamp centred on pixel (qi, qj) meets the frame.
  struct Overlap {
    int i_lo, i_hi; // frame rows, inclusive
    int j_lo, len;  // first frame column, and count
    int a_off;      // stamp row of frame row i is i + a_off
    int b_lo;       // stamp column of frame column j_lo
  };

  [[nodiscard]] Overlap overlap(int qi, int qj) const noexcept {
    const auto kh = static_cast<int>(stamp().rows());
    const auto kw = static_cast<int>(stamp().cols());
    const int cy = kh / 2;
    const int cx = kw / 2;
    const int j_lo = std::max(0, qj - cx);
    const int j_hi = std::min(grid_.nx - 1, qj + (kw - 1 - cx));
    return {
        .i_lo = std::max(0, qi - cy),
        .i_hi = std::min(grid_.ny - 1, qi + (kh - 1 - cy)),
        .j_lo = j_lo,
        .len = j_hi - j_lo + 1,
        .a_off = cy - qi,
        .b_lo = j_lo - qj + cx,
    };
  }

  // img += w * stamp centred on frame pixel (qi, qj), over the frame.
  void add_stamp(Mat<T> &img, int qi, int qj, T w) const {
    if (w == T(0)) {
      return;
    }
    const Overlap o = overlap(qi, qj);
    if (o.len <= 0) {
      return;
    }
    for (int i = o.i_lo; i <= o.i_hi; ++i) {
      img.row(i).segment(o.j_lo, o.len) +=
          w * stamp().row(i + o.a_off).segment(o.b_lo, o.len);
    }
  }

  // <img, stamp centred on frame pixel (qi, qj)> over the frame: adj(img) at
  // that pixel.
  [[nodiscard]] T dot_stamp(const Mat<T> &img, int qi, int qj) const {
    const Overlap o = overlap(qi, qj);
    T acc = T(0);
    if (o.len <= 0) {
      return acc;
    }
    for (int i = o.i_lo; i <= o.i_hi; ++i) {
      acc += img.row(i)
                 .segment(o.j_lo, o.len)
                 .dot(stamp().row(i + o.a_off).segment(o.b_lo, o.len));
    }
    return acc;
  }

  // Data term for atoms given by atom_at(k) -> (pi, pj, a_k), k < K.
  template <typename AtomAt>
  [[nodiscard]] DataTermEval<T> eval_local(Eigen::Index K, AtomAt &&atom_at,
                                           const Eigen::Ref<const Mat<T>> &acq,
                                           bool need_grad) {
    Mat<T> &r = ctx_->r_scratch;
    r.setZero();
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [pi, pj, ak] = atom_at(k);
      const AtomCell c = atom_cell(pi, pj, grid_, margin_);
      const double omi = 1.0 - c.di;
      const double omj = 1.0 - c.dj;
      const double a_d = static_cast<double>(ak);
      add_stamp(r, c.i0, c.j0, static_cast<T>(a_d * omi * omj));
      add_stamp(r, c.i0 + 1, c.j0, static_cast<T>(a_d * c.di * omj));
      add_stamp(r, c.i0, c.j0 + 1, static_cast<T>(a_d * omi * c.dj));
      add_stamp(r, c.i0 + 1, c.j0 + 1, static_cast<T>(a_d * c.di * c.dj));
    }
    r -= acq;
    const auto data_loss =
        static_cast<T>(0.5 * static_cast<double>(r.squaredNorm()));
    if (!need_grad) {
      return {.data_loss = data_loss, .adj = nullptr};
    }
    samples_.resize(static_cast<size_t>(K));
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [pi, pj, ak] = atom_at(k);
      const AtomCell c = atom_cell(pi, pj, grid_, margin_);
      const double p00 = dot_stamp(r, c.i0, c.j0);
      const double p10 = dot_stamp(r, c.i0 + 1, c.j0);
      const double p01 = dot_stamp(r, c.i0, c.j0 + 1);
      const double p11 = dot_stamp(r, c.i0 + 1, c.j0 + 1);
      const double omi = 1.0 - c.di;
      const double omj = 1.0 - c.dj;
      samples_[static_cast<size_t>(k)] = {
          .val = static_cast<T>((p00 * omi * omj) + (p10 * c.di * omj) +
                                (p01 * omi * c.dj) + (p11 * c.di * c.dj)),
          .d_pi = static_cast<T>(c.in_i *
                                 (((p10 - p00) * omj) + ((p11 - p01) * c.dj))),
          .d_pj = static_cast<T>(c.in_j *
                                 (((p01 - p00) * omi) + ((p11 - p10) * c.di))),
      };
    }
    return {.data_loss = data_loss, .adj = samples_.data()};
  }

  // ── Padded FFT path (certificate and renders) ──

  [[nodiscard]] int pad_y() const noexcept {
    return ctx_->key.pad_y;
  }
  [[nodiscard]] int pad_x() const noexcept {
    return ctx_->key.pad_x;
  }

  [[nodiscard]] T *padded(int i, int j) noexcept {
    return ctx_->f2d.real_buf() +
           (static_cast<size_t>(i + pad_y()) *
            static_cast<size_t>(ctx_->f2d.nx())) +
           static_cast<size_t>(j + pad_x());
  }

  void clear_padded() noexcept {
    std::memset(ctx_->f2d.real_buf(), 0,
                static_cast<size_t>(ctx_->f2d.ny()) *
                    static_cast<size_t>(ctx_->f2d.nx()) * sizeof(T));
  }

  void scatter_padded(const Eigen::Ref<const Vec<T>> &a, const PosMat<T> &x) {
    clear_padded();
    const double sc_y = grid_.pixel_scale_y();
    const double sc_x = grid_.pixel_scale_x();
    for (Eigen::Index k = 0; k < a.size(); ++k) {
      const AtomCell c = atom_cell(
          (static_cast<double>(x(k, 0)) - grid_.gauche) * sc_y,
          (static_cast<double>(x(k, 1)) - grid_.gauche) * sc_x, grid_, margin_);
      const double omi = 1.0 - c.di;
      const double omj = 1.0 - c.dj;
      const double a_d = static_cast<double>(a(k));
      *padded(c.i0, c.j0) += static_cast<T>(a_d * omi * omj);
      *padded(c.i0 + 1, c.j0) += static_cast<T>(a_d * c.di * omj);
      *padded(c.i0, c.j0 + 1) += static_cast<T>(a_d * omi * c.dj);
      *padded(c.i0 + 1, c.j0 + 1) += static_cast<T>(a_d * c.di * c.dj);
    }
  }

  void convolve_padded(bool adjoint) {
    ctx_->f2d.exec_fwd();
    if (adjoint) {
      ctx_->f2d.complex_map().array() *= ctx_->h_f.array().conjugate();
    } else {
      ctx_->f2d.complex_map().array() *= ctx_->h_f.array();
    }
    ctx_->f2d.exec_inv();
  }

  // The frame extended by (my, mx) pixels, read from the convolved buffer.
  [[nodiscard]] Mat<T> crop_padded(int my, int mx) {
    const T s = ctx_->f2d.inv_scale();
    Mat<T> out(grid_.ny + (2 * my), grid_.nx + (2 * mx));
    for (int i = 0; i < out.rows(); ++i) {
      const T *src = padded(i - my, -mx);
      for (int j = 0; j < out.cols(); ++j) {
        out(i, j) = src[j] * s;
      }
    }
    return out;
  }

public:
  ForwardModel(GridSpec grid, Margin margin,
               std::shared_ptr<PlanContext<T>> ctx)
      : grid_(grid), margin_(margin), ctx_(std::move(ctx)) {}

  // Copies would share scratch buffers; obtain one model per thread instead.
  ForwardModel(const ForwardModel &) = delete;
  ForwardModel &operator=(const ForwardModel &) = delete;
  ForwardModel(ForwardModel &&) noexcept = default;
  ForwardModel &operator=(ForwardModel &&) noexcept = default;
  ~ForwardModel() = default;

  [[nodiscard]] const GridSpec &grid() const noexcept {
    return grid_;
  }

  [[nodiscard]] Margin margin() const noexcept {
    return margin_;
  }

  [[nodiscard]] Mat<T> adj(const Mat<T> &y) {
    clear_padded();
    for (int i = 0; i < grid_.ny; ++i) {
      std::memcpy(padded(i, 0), y.row(i).data(),
                  static_cast<size_t>(grid_.nx) * sizeof(T));
    }
    convolve_padded(/*adjoint=*/true);
    return crop_padded(margin_.y, margin_.x);
  }

  [[nodiscard]] Mat<T> phi_fwd(const Eigen::Ref<const Vec<T>> &a,
                               const PosMat<T> &x) {
    scatter_padded(a, x);
    convolve_padded(/*adjoint=*/false);
    return crop_padded(0, 0);
  }

  [[nodiscard]] Mat<T> phi_fwd(const AtomSet<T> &atoms) {
    return phi_fwd(atoms.a, atoms.x);
  }

  [[nodiscard]] DataTermEval<T> data_term(const Eigen::Ref<const Vec<T>> &a,
                                          const PosMat<T> &x,
                                          const Eigen::Ref<const Mat<T>> &acq,
                                          bool need_grad) {
    const double sc_y = grid_.pixel_scale_y();
    const double sc_x = grid_.pixel_scale_x();
    const double g = grid_.gauche;
    return eval_local(
        a.size(),
        [&](Eigen::Index k) {
          return std::tuple{
              (static_cast<double>(x(k, 0)) - g) * sc_y,
              (static_cast<double>(x(k, 1)) - g) * sc_x,
              a(k),
          };
        },
        acq, need_grad);
  }

  [[nodiscard]] DataTermEval<T>
  data_term_unit(const Eigen::Ref<const Vec<T>> &params, Eigen::Index K,
                 const Eigen::Ref<const Mat<T>> &acq, bool need_grad) {
    const auto ny_m1 = static_cast<double>(grid_.ny - 1);
    const auto nx_m1 = static_cast<double>(grid_.nx - 1);
    return eval_local(
        K,
        [&](Eigen::Index k) {
          return std::tuple{
              static_cast<double>(params(K + (2 * k))) * ny_m1,
              static_cast<double>(params(K + (2 * k) + 1)) * nx_m1,
              params(k),
          };
        },
        acq, need_grad);
  }
};

static_assert(ForwardOperator<ForwardModel<double>, double>);
static_assert(ForwardOperator<ForwardModel<float>, float>);

// Obtain (or build and cache) a thread-local ForwardModel.
//
// The PSF's reach is its stamp's half-size: 4 sigma for the Gaussian. The
// FFT grid's zero border is at least that wide. Atoms may sit up to 2 sigma
// outside the frame (capped at that reach). A border of max(reach, margin + 1)
// keeps every wrapped PSF tail out of the frame: it needs border > (margin +
// reach) / 2.
template <std::floating_point T>
[[nodiscard]] ForwardModel<T> get_model(const GridSpec &grid, double sigma,
                                        const Mat<T> *custom_psf = nullptr) {
  const bool custom = custom_psf != nullptr;
  if (custom) {
    validate_kernel(*custom_psf);
  }
  if (!(sigma > 0.0) || !std::isfinite(sigma)) {
    throw std::invalid_argument("sigma must be finite and > 0");
  }
  const double sigma_px = sigma * static_cast<double>(grid.nx) / grid.range_x();
  const int gauss_reach =
      std::max(1, static_cast<int>(std::ceil(4.0 * sigma_px)));
  const int reach_y = std::max(
      1, custom ? static_cast<int>(custom_psf->rows()) / 2 : gauss_reach);
  const int reach_x = std::max(
      1, custom ? static_cast<int>(custom_psf->cols()) / 2 : gauss_reach);
  const int want = std::max(1, static_cast<int>(std::ceil(2.0 * sigma_px)));
  const Margin margin{
      .y = std::min(want, reach_y),
      .x = std::min(want, reach_x),
  };

  // A custom kernel is embedded in pixel units, so its spectrum depends only
  // on the frame shape: leave bounds and sigma out of its key.
  const CtxKey key{
      .ny = grid.ny,
      .nx = grid.nx,
      .pad_y = std::max(reach_y, margin.y + 1),
      .pad_x = std::max(reach_x, margin.x + 1),
      .gauche = custom ? 0.0 : grid.gauche,
      .droit = custom ? 0.0 : grid.droit,
      .sigma = custom ? 0.0 : sigma,
      .psf_hash = custom ? fnv1a_hash<T>(*custom_psf) : 0ULL,
  };
  auto ctx = thread_plan_cache<T>().get_or_build(key, custom_psf, [&] {
    return custom ? Mat<T>(*custom_psf / custom_psf->sum())
                  : gaussian_stamp<T>(grid, sigma, gauss_reach);
  });
  return ForwardModel<T>(grid, margin, std::move(ctx));
}

} // namespace sfw

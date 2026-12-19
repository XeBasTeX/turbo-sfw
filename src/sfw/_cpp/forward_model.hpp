// Forward / adjoint model: a smooth PSF evaluated at each atom's position, a
// local data term and a padded-FFT certificate.
//
// The image of an atom is a smooth function of its position, so the joint
// L-BFGS step sees a differentiable objective:
//   - Gaussian PSF: the Gaussian itself, evaluated separably at the atom's
//     continuous position (no interpolation);
//   - custom kernel: the cubic B-spline interpolant of the kernel (twice
//     continuously differentiable), which passes through its samples.
// At integer positions both equal the PSF stamp, which the certificate
// correlates with the residual. Interpolating the stamp bilinearly instead
// puts a kink at every pixel centre: the joint step then stops on pixel
// centres, and frames end "stalled" with a certificate above 1.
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
#include <array>
#include <cmath>
#include <concepts>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace sfw {

// ── Gaussian PSF ────────────────────────────────────────────────────────────
// A Gaussian of width sigma_px pixels, cut off smoothly at `reach` = 4 sigma:
// exp(-t^2 / 2 sigma^2) minus its value at reach + 1, so the profile reaches
// 0 continuously there (the offset is below 2e-5 of the peak). It is
// separable, and normalised so its samples at integer offsets sum to 1.

struct GaussianProfile {
  int reach = 0;
  double inv_two_s2 = 0.0;
  double floor = 0.0;
  double norm = 0.0;

  [[nodiscard]] static GaussianProfile from_sigma_px(double sigma_px) {
    GaussianProfile g;
    g.reach = std::max(1, static_cast<int>(std::ceil(4.0 * sigma_px)));
    g.inv_two_s2 = 0.5 / (sigma_px * sigma_px);
    const double r1 = g.reach + 1.0;
    g.floor = std::exp(-r1 * r1 * g.inv_two_s2);
    double sum = 0.0;
    for (int t = -g.reach; t <= g.reach; ++t) {
      sum += std::exp(-t * t * g.inv_two_s2) - g.floor;
    }
    g.norm = 1.0 / sum;
    return g;
  }

  // Value at offset t = pixel - position, and its derivative with respect
  // to the position.
  [[nodiscard]] std::pair<double, double> at(double t) const noexcept {
    const double e = std::exp(-t * t * inv_two_s2);
    if (e <= floor) {
      return {0.0, 0.0};
    }
    return {(e - floor) * norm, 2.0 * inv_two_s2 * t * e * norm};
  }

  // The 2-D stamp: the profile at integer offsets in [-reach, reach].
  template <std::floating_point T> [[nodiscard]] Mat<T> stamp() const {
    const int n = (2 * reach) + 1;
    Vec<T> v(n);
    for (int k = 0; k < n; ++k) {
      v(k) = static_cast<T>(at(static_cast<double>(k - reach)).first);
    }
    return v * v.transpose();
  }
};

// ── Custom kernel: cubic B-spline ───────────────────────────────────────────
// The model of an atom at p is sum over the 4 x 4 nodes c around it of
// beta3(p - c) * coeffs(. - c), where the coefficients are chosen so that the
// model at integer positions passes through the kernel. The kernel is first
// padded with kSplinePad zeros on each side, so the interpolant can decay to
// zero instead of ringing at the kernel's border.

inline constexpr int kSplinePad = 3;

// Cubic B-spline beta3(t) and its derivative.
[[nodiscard]] inline std::pair<double, double>
cubic_bspline(double t) noexcept {
  const double at = std::abs(t);
  const double sg = t < 0.0 ? -1.0 : 1.0;
  if (at < 1.0) {
    return {(2.0 / 3.0) - (at * at) + (0.5 * at * at * at),
            sg * ((-2.0 * at) + (1.5 * at * at))};
  }
  if (at < 2.0) {
    const double u = 2.0 - at;
    return {u * u * u / 6.0, sg * (-0.5 * u * u)};
  }
  return {0.0, 0.0};
}

// Solves (c[i-1] + 4 c[i] + c[i+1]) / 6 = m[i] down each column, with zero
// coefficients outside, in place (Thomas algorithm).
inline void bspline_prefilter_columns(Mat<double> &m) {
  const Eigen::Index n = m.rows();
  std::vector<double> cp(static_cast<size_t>(n));
  for (Eigen::Index i = 0; i < n; ++i) {
    const double b = 4.0 - (i > 0 ? cp[static_cast<size_t>(i - 1)] : 0.0);
    cp[static_cast<size_t>(i)] = 1.0 / b;
  }
  for (Eigen::Index j = 0; j < m.cols(); ++j) {
    auto col = m.col(j);
    col *= 6.0;
    col(0) *= cp[0];
    for (Eigen::Index i = 1; i < n; ++i) {
      col(i) = (col(i) - col(i - 1)) * cp[static_cast<size_t>(i)];
    }
    for (Eigen::Index i = n - 2; i >= 0; --i) {
      col(i) -= cp[static_cast<size_t>(i)] * col(i + 1);
    }
  }
}

// B-spline coefficients of a kernel padded by kSplinePad zeros, scaled to
// unit sum. The interpolant's total is the coefficients' sum at every
// position, so an atom's flux is its amplitude wherever it sits. (A kernel cut
// off where it is still bright would otherwise lose up to ~1e-3 of its flux.)
template <std::floating_point T>
[[nodiscard]] Mat<T> bspline_coefficients(const Mat<T> &kernel) {
  Mat<double> c = Mat<double>::Zero(kernel.rows() + (2 * kSplinePad),
                                    kernel.cols() + (2 * kSplinePad));
  c.block(kSplinePad, kSplinePad, kernel.rows(), kernel.cols()) =
      kernel.template cast<double>();
  bspline_prefilter_columns(c);
  c.transposeInPlace();
  bspline_prefilter_columns(c);
  c.transposeInPlace();
  c /= c.sum();
  return c.cast<T>();
}

// The interpolant at integer offsets: coeffs filtered by (1, 4, 1) / 6 along
// both axes, one element wider on each side. It is the padded kernel (to
// within the unit-sum scaling) plus a faint outer ring.
template <std::floating_point T>
[[nodiscard]] Mat<T> bspline_node_stamp(const Mat<T> &coeffs) {
  constexpr std::array<double, 3> w{1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
  const Eigen::Index h = coeffs.rows();
  const Eigen::Index wd = coeffs.cols();
  Mat<double> out = Mat<double>::Zero(h + 2, wd + 2);
  for (Eigen::Index i = 0; i < h; ++i) {
    for (Eigen::Index j = 0; j < wd; ++j) {
      const auto c = static_cast<double>(coeffs(i, j));
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          out(i + a, j + b) +=
              w[static_cast<size_t>(a)] * w[static_cast<size_t>(b)] * c;
        }
      }
    }
  }
  return out.cast<T>();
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

// ── Data-term evaluation result ─────────────────────────────────────────────

// adj(phi - y) at one atom's position, and its partials in frame pixels.
template <std::floating_point T> struct AtomSample {
  T val;
  T d_pi;
  T d_pj;
};

template <std::floating_point T> struct DataTermEval {
  T data_loss; // 0.5 * ||phi(a, x) - y||^2 over the frame
  // Per atom, null when no gradient was requested. It points into the
  // model's scratch, so it is only valid until the model's next evaluation.
  const AtomSample<T> *adj;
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
      { cop.stamp_squared_norm(0, 0) } -> std::same_as<T>;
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
// The data term, called by every L-BFGS evaluation, works locally: each atom
// touches only its PSF's footprint, which for a few dozen atoms is far
// cheaper than FFTs. The certificate correlates the residual with the stamp's
// spectrum on the padded FFT grid, whose zero border keeps wrapped tails out
// of the frame.

template <std::floating_point T> class ForwardModel {
  GridSpec grid_;
  Margin margin_;
  std::shared_ptr<PlanContext<T>> ctx_;
  GaussianProfile gauss_; // used when the context holds no B-spline coeffs
  std::vector<AtomSample<T>> samples_;
  Vec<T> gy_, dgy_, gx_, dgx_, tmp_;

  [[nodiscard]] const Mat<T> &stamp() const noexcept {
    return ctx_->stamp;
  }
  [[nodiscard]] bool analytic() const noexcept {
    return ctx_->coeffs.size() == 0;
  }

  // ── Stamps placed on integer pixels ──

  // The rows/columns where stamp `st` centred on pixel (qi, qj) meets the
  // frame.
  struct Overlap {
    int i_lo, i_hi; // frame rows, inclusive
    int j_lo, len;  // first frame column, and count
    int a_off;      // stamp row of frame row i is i + a_off
    int b_lo;       // stamp column of frame column j_lo
  };

  [[nodiscard]] Overlap overlap(const Mat<T> &st, int qi,
                                int qj) const noexcept {
    const auto kh = static_cast<int>(st.rows());
    const auto kw = static_cast<int>(st.cols());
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

  // img += w * st centred on frame pixel (qi, qj), over the frame.
  void add_stamp(Mat<T> &img, const Mat<T> &st, int qi, int qj, T w) const {
    if (w == T(0)) {
      return;
    }
    const Overlap o = overlap(st, qi, qj);
    if (o.len <= 0) {
      return;
    }
    for (int i = o.i_lo; i <= o.i_hi; ++i) {
      img.row(i).segment(o.j_lo, o.len) +=
          w * st.row(i + o.a_off).segment(o.b_lo, o.len);
    }
  }

  // <img, st centred on frame pixel (qi, qj)> over the frame.
  [[nodiscard]] T dot_stamp(const Mat<T> &img, const Mat<T> &st, int qi,
                            int qj) const {
    const Overlap o = overlap(st, qi, qj);
    T acc = T(0);
    if (o.len <= 0) {
      return acc;
    }
    for (int i = o.i_lo; i <= o.i_hi; ++i) {
      acc += img.row(i)
                 .segment(o.j_lo, o.len)
                 .dot(st.row(i + o.a_off).segment(o.b_lo, o.len));
    }
    return acc;
  }

  // ── Atoms at continuous positions ──

  // A position clamped to the atom domain (the frame extended by the margin)
  // along one axis. Outside it the partial derivative is 0, consistently
  // with the clamped value (otherwise L-BFGS keeps pushing atoms off).
  struct Axis {
    double p;
    double in; // 1 inside the atom domain, else 0
  };

  [[nodiscard]] static Axis clamp_axis(double p, int n, int m) noexcept {
    const double lo = -m;
    const double hi = (n - 1) + m;
    return {std::clamp(p, lo, hi), (p >= lo && p <= hi) ? 1.0 : 0.0};
  }

  // Frame indices [lo, lo + len) where the Gaussian profile centred on p is
  // non-zero, its values in g and their derivatives in p in dg.
  struct Window {
    int lo;
    int len;
  };

  [[nodiscard]] Window gaussian_1d(double p, int n, Vec<T> &g,
                                   Vec<T> &dg) const {
    const int c = static_cast<int>(std::floor(p));
    const int lo = std::max(0, c - gauss_.reach);
    const int hi = std::min(n - 1, c + gauss_.reach + 1);
    const int len = std::max(0, hi - lo + 1);
    g.resize(len);
    dg.resize(len);
    for (int k = 0; k < len; ++k) {
      const auto [v, d] = gauss_.at(static_cast<double>(lo + k) - p);
      g(k) = static_cast<T>(v);
      dg(k) = static_cast<T>(d);
    }
    return {.lo = lo, .len = len};
  }

  // The 4 B-spline nodes around p, from `base`, with their weights and the
  // weights' derivatives in p.
  struct SplineNodes {
    int base;
    std::array<double, 4> w;
    std::array<double, 4> dw;
  };

  [[nodiscard]] static SplineNodes spline_nodes(double p) noexcept {
    SplineNodes s{};
    s.base = static_cast<int>(std::floor(p)) - 1;
    for (int k = 0; k < 4; ++k) {
      const auto [w, dw] = cubic_bspline(p - (s.base + k));
      s.w[static_cast<size_t>(k)] = w;
      s.dw[static_cast<size_t>(k)] = dw;
    }
    return s;
  }

  // img += phi(atoms) for atoms given by atom_at(k) -> (pi, pj, a_k), k < K.
  template <typename AtomAt>
  void render(Mat<T> &img, Eigen::Index K, AtomAt &&atom_at) {
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [pi0, pj0, ak] = atom_at(k);
      const double pi = clamp_axis(pi0, grid_.ny, margin_.y).p;
      const double pj = clamp_axis(pj0, grid_.nx, margin_.x).p;
      if (analytic()) {
        const Window wy = gaussian_1d(pi, grid_.ny, gy_, dgy_);
        const Window wx = gaussian_1d(pj, grid_.nx, gx_, dgx_);
        if (wy.len > 0 && wx.len > 0) {
          img.block(wy.lo, wx.lo, wy.len, wx.len).noalias() +=
              (ak * gy_) * gx_.transpose();
        }
        continue;
      }
      const SplineNodes ny = spline_nodes(pi);
      const SplineNodes nx = spline_nodes(pj);
      for (size_t a = 0; a < 4; ++a) {
        for (size_t b = 0; b < 4; ++b) {
          add_stamp(
              img, ctx_->coeffs, ny.base + static_cast<int>(a),
              nx.base + static_cast<int>(b),
              static_cast<T>(static_cast<double>(ak) * ny.w[a] * nx.w[b]));
        }
      }
    }
  }

  // adj(r) at one atom's position, and its partials in frame pixels.
  [[nodiscard]] AtomSample<T> sample(const Mat<T> &r, double pi0, double pj0) {
    const Axis ay = clamp_axis(pi0, grid_.ny, margin_.y);
    const Axis ax = clamp_axis(pj0, grid_.nx, margin_.x);
    if (analytic()) {
      const Window wy = gaussian_1d(ay.p, grid_.ny, gy_, dgy_);
      const Window wx = gaussian_1d(ax.p, grid_.nx, gx_, dgx_);
      if (wy.len == 0 || wx.len == 0) {
        return {.val = T(0), .d_pi = T(0), .d_pj = T(0)};
      }
      const auto blk = r.block(wy.lo, wx.lo, wy.len, wx.len);
      tmp_.noalias() = blk * gx_;
      const T val = gy_.dot(tmp_);
      const T d_pi = dgy_.dot(tmp_);
      tmp_.noalias() = blk.transpose() * gy_;
      return {
          .val = val,
          .d_pi = static_cast<T>(ay.in) * d_pi,
          .d_pj = static_cast<T>(ax.in) * dgx_.dot(tmp_),
      };
    }
    const SplineNodes ny = spline_nodes(ay.p);
    const SplineNodes nx = spline_nodes(ax.p);
    double val = 0.0;
    double d_pi = 0.0;
    double d_pj = 0.0;
    for (size_t a = 0; a < 4; ++a) {
      for (size_t b = 0; b < 4; ++b) {
        const auto p = static_cast<double>(
            dot_stamp(r, ctx_->coeffs, ny.base + static_cast<int>(a),
                      nx.base + static_cast<int>(b)));
        val += ny.w[a] * nx.w[b] * p;
        d_pi += ny.dw[a] * nx.w[b] * p;
        d_pj += ny.w[a] * nx.dw[b] * p;
      }
    }
    return {
        .val = static_cast<T>(val),
        .d_pi = static_cast<T>(ay.in * d_pi),
        .d_pj = static_cast<T>(ax.in * d_pj),
    };
  }

  // Data term for atoms given by atom_at(k) -> (pi, pj, a_k), k < K.
  template <typename AtomAt>
  [[nodiscard]] DataTermEval<T> eval_local(Eigen::Index K, AtomAt &&atom_at,
                                           const Eigen::Ref<const Mat<T>> &acq,
                                           bool need_grad) {
    Mat<T> &r = ctx_->r_scratch;
    r.setZero();
    render(r, K, atom_at);
    r -= acq;
    const auto data_loss =
        static_cast<T>(0.5 * static_cast<double>(r.squaredNorm()));
    if (!need_grad) {
      return {.data_loss = data_loss, .adj = nullptr};
    }
    samples_.resize(static_cast<size_t>(K));
    for (Eigen::Index k = 0; k < K; ++k) {
      const auto [pi, pj, ak] = atom_at(k);
      samples_[static_cast<size_t>(k)] = sample(r, pi, pj);
    }
    return {.data_loss = data_loss, .adj = samples_.data()};
  }

  // ── Padded FFT path (certificate) ──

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
               std::shared_ptr<PlanContext<T>> ctx, GaussianProfile gauss)
      : grid_(grid), margin_(margin), ctx_(std::move(ctx)), gauss_(gauss) {}

  // Curvature for an integer-pixel insertion, including edge truncation.
  [[nodiscard]] T stamp_squared_norm(int row, int col) const {
    const Overlap o = overlap(stamp(), row, col);
    if (o.len <= 0 || o.i_hi < o.i_lo) {
      return T(0);
    }
    return stamp()
        .block(o.i_lo + o.a_off, o.b_lo, o.i_hi - o.i_lo + 1, o.len)
        .squaredNorm();
  }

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
    ctx_->f2d.exec_fwd();
    ctx_->f2d.complex_map().array() *= ctx_->h_f.array().conjugate();
    ctx_->f2d.exec_inv();
    return crop_padded(margin_.y, margin_.x);
  }

  [[nodiscard]] Mat<T> phi_fwd(const Eigen::Ref<const Vec<T>> &a,
                               const PosMat<T> &x) {
    Mat<T> img = Mat<T>::Zero(grid_.ny, grid_.nx);
    const double sc_y = grid_.pixel_scale_y();
    const double sc_x = grid_.pixel_scale_x();
    const double g = grid_.gauche;
    render(img, a.size(), [&](Eigen::Index k) {
      return std::tuple{
          (static_cast<double>(x(k, 0)) - g) * sc_y,
          (static_cast<double>(x(k, 1)) - g) * sc_x,
          a(k),
      };
    });
    return img;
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
  // PSF samples are range_x / nx apart on both axes (see Grid.sigma_from_px).
  const double sigma_px = sigma * static_cast<double>(grid.nx) / grid.range_x();
  const GaussianProfile gauss = GaussianProfile::from_sigma_px(sigma_px);
  // A custom kernel's node stamp is kSplinePad + 1 wider on each side.
  const int spline_extra = kSplinePad + 1;
  const int reach_y = std::max(
      1, custom ? (static_cast<int>(custom_psf->rows()) / 2) + spline_extra
                : gauss.reach);
  const int reach_x = std::max(
      1, custom ? (static_cast<int>(custom_psf->cols()) / 2) + spline_extra
                : gauss.reach);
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
    if (!custom) {
      return PsfStamps<T>{.stamp = gauss.stamp<T>(), .coeffs = {}};
    }
    Mat<T> coeffs = bspline_coefficients<T>(*custom_psf);
    Mat<T> stamp = bspline_node_stamp<T>(coeffs);
    return PsfStamps<T>{.stamp = std::move(stamp), .coeffs = std::move(coeffs)};
  });
  return ForwardModel<T>(grid, margin, std::move(ctx), gauss);
}

} // namespace sfw

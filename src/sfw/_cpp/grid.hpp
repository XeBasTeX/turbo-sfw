// Physical-to-pixel coordinate geometry and bilinear interpolation helpers.
//
// Frames are (ny, nx) row-major with isotropic pixel pitch: the column (x)
// axis spans [gauche, droit] and the row (y) axis spans
// [gauche, gauche + (droit - gauche) * ny / nx].

#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <utility>

namespace sfw {

// ── Margin: how far atoms may sit outside the frame ─────────────────────────
// A source just outside the field of view still puts light inside it, so the
// atom domain extends past the frame by a few pixels on every side.

struct Margin {
  int y = 0;
  int x = 0;
};

// ── GridSpec: single source of truth for frame geometry ─────────────────────

struct GridSpec {
  int ny = 0;
  int nx = 0;
  double gauche = 0.0;
  double droit = 1.0;

  [[nodiscard]] double range_x() const noexcept {
    return droit - gauche;
  }

  [[nodiscard]] double range_y() const noexcept {
    return range_x() * static_cast<double>(ny) / static_cast<double>(nx);
  }

  [[nodiscard]] double pixel_scale_x() const noexcept {
    return static_cast<double>(nx - 1) / range_x();
  }

  [[nodiscard]] double pixel_scale_y() const noexcept {
    return static_cast<double>(ny - 1) / range_y();
  }

  // Physical (y, x) -> continuous pixel (pi, pj) in [0, ny-1] x [0, nx-1].
  [[nodiscard]] std::pair<double, double>
  phys_to_pixel(double py, double px) const noexcept {
    return {(py - gauche) * pixel_scale_y(), (px - gauche) * pixel_scale_x()};
  }

  // Physical (y, x) -> unit-normalised (uy, ux) in [0, 1]^2.
  [[nodiscard]] std::pair<double, double>
  phys_to_unit(double py, double px) const noexcept {
    return {(py - gauche) / range_y(), (px - gauche) / range_x()};
  }

  // Unit-normalised (uy, ux) in [0, 1]^2 -> physical (y, x).
  [[nodiscard]] std::pair<double, double>
  unit_to_phys(double uy, double ux) const noexcept {
    return {gauche + (uy * range_y()), gauche + (ux * range_x())};
  }

  // Unit-normalised (uy, ux) -> continuous pixel (pi, pj) directly, avoiding
  // the gauche/range round-trip.
  [[nodiscard]] std::pair<double, double>
  unit_to_pixel(double uy, double ux) const noexcept {
    return {uy * static_cast<double>(ny - 1), ux * static_cast<double>(nx - 1)};
  }

  // Peak-detection pixel (ri, ci) -> physical candidate position.
  // Uses ri/ny (not ri/(ny-1)) to match the reference sfw4blasso / JAX grid.
  [[nodiscard]] std::pair<double, double>
  peak_pixel_to_phys(Eigen::Index ri, Eigen::Index ci) const noexcept {
    return {
        gauche +
            ((static_cast<double>(ri) / static_cast<double>(ny)) * range_y()),
        gauche +
            ((static_cast<double>(ci) / static_cast<double>(nx)) * range_x()),
    };
  }

  // Whether physical (y, x) lies in the frame extended by `margin` pixels.
  // NaN fails every comparison, so non-finite coordinates are rejected.
  [[nodiscard]] bool contains(double py, double px,
                              Margin margin = {}) const noexcept {
    const auto [pi, pj] = phys_to_pixel(py, px);
    const bool row_ok = pi >= -margin.y && pi <= (ny - 1) + margin.y;
    const bool col_ok = pj >= -margin.x && pj <= (nx - 1) + margin.x;
    return row_ok && col_ok;
  }

  // Unit-coordinate bounds [lo, hi] of the frame extended by `margin` pixels.
  [[nodiscard]] std::pair<double, double>
  unit_bounds_y(Margin margin) const noexcept {
    const double m = static_cast<double>(margin.y) / (ny - 1);
    return {-m, 1.0 + m};
  }
  [[nodiscard]] std::pair<double, double>
  unit_bounds_x(Margin margin) const noexcept {
    const double m = static_cast<double>(margin.x) / (nx - 1);
    return {-m, 1.0 + m};
  }

  void validate_even() const {
    if (ny < 2 || nx < 2 || ny % 2 != 0 || nx % 2 != 0) {
      throw std::invalid_argument("Ny and Nx must be even and at least 2");
    }
    if (!std::isfinite(gauche) || !std::isfinite(droit) || !(droit > gauche)) {
      throw std::invalid_argument(
          "droit must be finite and greater than gauche");
    }
  }

  void validate_positive() const {
    if (ny <= 0 || nx <= 0) {
      throw std::invalid_argument("N_out_y and N_out_x must be > 0");
    }
    if (!std::isfinite(gauche) || !std::isfinite(droit) || !(droit > gauche)) {
      throw std::invalid_argument("droit must be > gauche");
    }
  }
};

// ── Bilinear interpolation indices and sampling ─────────────────────────────

struct BilerpIdx {
  int i0;
  int j0;
  double di;
  double dj;
};

[[nodiscard]] inline BilerpIdx bilerp_idx(double pi, double pj, int ny,
                                          int nx) noexcept {
  const int i0 = std::clamp(static_cast<int>(pi), 0, ny - 2);
  const int j0 = std::clamp(static_cast<int>(pj), 0, nx - 2);
  const double di = std::clamp(pi - static_cast<double>(i0), 0.0, 1.0);
  const double dj = std::clamp(pj - static_cast<double>(j0), 0.0, 1.0);
  return {.i0 = i0, .j0 = j0, .di = di, .dj = dj};
}

template <std::floating_point T> struct BilerpSample {
  T val;
  T d_pi;
  T d_pj;
};

// Sample a row-major buffer `p` of shape (ny, nx) and its pixel-coord partials.
template <std::floating_point T>
[[nodiscard]] inline BilerpSample<T> bilerp(const T *p, double pi, double pj,
                                            int ny, int nx) noexcept {
  const auto idx = bilerp_idx(pi, pj, ny, nx);
  const auto row0 = static_cast<size_t>(idx.i0) * static_cast<size_t>(nx);
  const auto row1 = row0 + static_cast<size_t>(nx);
  const auto col0 = static_cast<size_t>(idx.j0);

  const double p00 = static_cast<double>(p[row0 + col0]);
  const double p01 = static_cast<double>(p[row0 + col0 + 1]);
  const double p10 = static_cast<double>(p[row1 + col0]);
  const double p11 = static_cast<double>(p[row1 + col0 + 1]);

  const double omi = 1.0 - idx.di;
  const double omj = 1.0 - idx.dj;

  // Outside [0, n-1] the sample is clamped to the edge, so the value is
  // constant along that axis: its derivative must be 0 to stay consistent
  // with the value (otherwise L-BFGS keeps pushing atoms off the grid).
  const double in_i =
      (pi >= 0.0 && pi <= static_cast<double>(ny - 1)) ? 1.0 : 0.0;
  const double in_j =
      (pj >= 0.0 && pj <= static_cast<double>(nx - 1)) ? 1.0 : 0.0;

  return {
      .val = static_cast<T>((p00 * omi * omj) + (p10 * idx.di * omj) +
                            (p01 * omi * idx.dj) + (p11 * idx.di * idx.dj)),
      .d_pi =
          static_cast<T>(in_i * (((p10 - p00) * omj) + ((p11 - p01) * idx.dj))),
      .d_pj =
          static_cast<T>(in_j * (((p01 - p00) * omi) + ((p11 - p10) * idx.di))),
  };
}

template <std::floating_point T>
[[nodiscard]] inline BilerpSample<T> bilerp(const Mat<T> &p, double pi,
                                            double pj) noexcept {
  return bilerp(p.data(), pi, pj, static_cast<int>(p.rows()),
                static_cast<int>(p.cols()));
}

} // namespace sfw

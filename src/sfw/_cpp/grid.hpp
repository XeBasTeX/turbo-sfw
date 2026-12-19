// Physical-to-pixel coordinate geometry.
//
// Frames are (ny, nx) row-major with isotropic pixel pitch: the column (x)
// axis spans [gauche, droit] and the row (y) axis spans
// [gauche, gauche + (droit - gauche) * ny / nx].

#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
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

  // Continuous pixel (pi, pj) -> physical (y, x); inverse of phys_to_pixel.
  [[nodiscard]] std::pair<double, double>
  pixel_to_phys(double pi, double pj) const noexcept {
    return {gauche + (pi / pixel_scale_y()), gauche + (pj / pixel_scale_x())};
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

  void validate_bounds() const {
    if (!std::isfinite(gauche) || !std::isfinite(droit) || !(droit > gauche)) {
      throw std::invalid_argument(
          "droit must be finite and greater than gauche");
    }
  }

  // A solver frame: the FFT model needs even sides.
  void validate_even() const {
    if (ny < 2 || nx < 2 || ny % 2 != 0 || nx % 2 != 0) {
      throw std::invalid_argument("Ny and Nx must be even and at least 2");
    }
    validate_bounds();
  }

  // A render target: any positive size.
  void validate_positive() const {
    if (ny <= 0 || nx <= 0) {
      throw std::invalid_argument("N_out_y and N_out_x must be > 0");
    }
    validate_bounds();
  }
};

} // namespace sfw

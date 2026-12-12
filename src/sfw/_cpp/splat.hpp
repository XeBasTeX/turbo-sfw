// Localised separable 2D Gaussian splat renderer (single frame + threaded
// batch).
//
// Exploits isotropy: exp(-(dy^2 + dx^2) / (2*sigma^2)) = wy(dy) * wx(dx),
// reducing std::exp calls from (2r+1)^2 to 2*(2r+1) per atom and removing the
// 2D scratch kernel buffer.

#pragma once

#include "grid.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace sfw {

template <std::floating_point OutT = float>
inline void render_splat_frame(OutT *out, const GridSpec &grid, double sigma,
                               std::span<const double> a_data,
                               std::span<const double> x_data,
                               double radius_sigmas) {
  const auto n_atoms = static_cast<int>(a_data.size());
  if (n_atoms <= 0) {
    return;
  }
  const double sc_x = grid.pixel_scale_x();
  const double sc_y = grid.pixel_scale_y();
  const double sigma_px = sigma * sc_x; // isotropic pitch
  const double inv_two_s2 = 0.5 / (sigma_px * sigma_px);
  const int r_px =
      std::max(1, static_cast<int>(std::ceil(radius_sigmas * sigma_px)));

  const size_t max_w = (2ULL * static_cast<size_t>(r_px)) + 2ULL;
  std::vector<double> wy;
  std::vector<double> wx;
  wy.reserve(max_w);
  wx.reserve(max_w);

  for (int k = 0; k < n_atoms; ++k) {
    const auto ku = static_cast<size_t>(k);
    const double cy_px = (x_data[2ULL * ku] - grid.gauche) * sc_y;
    const double cx_px = (x_data[(2ULL * ku) + 1] - grid.gauche) * sc_x;
    const double ak = a_data[ku];

    const int i0 = std::max(0, static_cast<int>(std::floor(cy_px)) - r_px);
    const int i1 =
        std::min(grid.ny - 1, static_cast<int>(std::ceil(cy_px)) + r_px);
    const int j0 = std::max(0, static_cast<int>(std::floor(cx_px)) - r_px);
    const int j1 =
        std::min(grid.nx - 1, static_cast<int>(std::ceil(cx_px)) + r_px);
    if (i0 > i1 || j0 > j1) {
      continue;
    }
    const int ni = (i1 - i0) + 1;
    const int nj = (j1 - j0) + 1;

    wy.resize(static_cast<size_t>(ni));
    double sum_y = 0.0;
    for (int ii = 0; ii < ni; ++ii) {
      const double dy = static_cast<double>(i0 + ii) - cy_px;
      const double v = std::exp(-(dy * dy) * inv_two_s2);
      wy[static_cast<size_t>(ii)] = v;
      sum_y += v;
    }

    wx.resize(static_cast<size_t>(nj));
    double sum_x = 0.0;
    for (int jj = 0; jj < nj; ++jj) {
      const double dx = static_cast<double>(j0 + jj) - cx_px;
      const double v = std::exp(-(dx * dx) * inv_two_s2);
      wx[static_cast<size_t>(jj)] = v;
      sum_x += v;
    }

    const double ksum = sum_y * sum_x;
    if (ksum <= 1e-300) {
      continue;
    }
    const double scale = ak / ksum;
    for (int ii = 0; ii < ni; ++ii) {
      const double row_scale = wy[static_cast<size_t>(ii)] * scale;
      OutT *orow =
          out + (static_cast<size_t>(i0 + ii) * static_cast<size_t>(grid.nx)) +
          static_cast<size_t>(j0);
      for (int jj = 0; jj < nj; ++jj) {
        orow[jj] += static_cast<OutT>(wx[static_cast<size_t>(jj)] * row_scale);
      }
    }
  }
}

// Render a stack whose atoms are stored flat: frame f owns atoms
// [offsets[f], offsets[f+1]) of `a` (M) and row-major `x` (M, 2).  Frames
// are written to consecutive (ny, nx) slices of `out`, in parallel.
template <std::floating_point OutT = float>
inline void render_splat_offsets(const double *a, const double *x,
                                 std::span<const int64_t> offsets, OutT *out,
                                 const GridSpec &grid, double sigma,
                                 int n_threads, double radius_sigmas) {
  const auto n_frames = static_cast<int>(offsets.size()) - 1;
  const size_t slice_stride =
      static_cast<size_t>(grid.ny) * static_cast<size_t>(grid.nx);

  detail::parallel_for(n_frames, n_threads, [&](int f) {
    const auto lo = static_cast<size_t>(offsets[static_cast<size_t>(f)]);
    const auto hi = static_cast<size_t>(offsets[static_cast<size_t>(f) + 1]);
    render_splat_frame<OutT>(
        out + (static_cast<size_t>(f) * slice_stride), grid, sigma,
        std::span<const double>(a + lo, hi - lo),
        std::span<const double>(x + (2 * lo), 2 * (hi - lo)), radius_sigmas);
  });
}

} // namespace sfw

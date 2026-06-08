#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sliding Frank-Wolfe algorithm for 2D SMLM reconstruction.

Simplified, fast implementation — covariance mode removed.
Only 'acquis' objective is supported.
"""

import torch

# Override this from calling code to force a specific device, e.g.:
#   import cudavenant; cudavenant.device = "cpu"
device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------


class Domain2D:
    def __init__(self, gauche, droit, ech, sigma_psf, dev="cpu"):
        self.x_gauche = gauche
        self.x_droit = droit
        self.N_ech = ech
        self.sigma = sigma_psf
        self.dev = dev
        grid = torch.linspace(gauche, droit, ech, device=dev)
        self.X_grid = grid
        self.X, self.Y = torch.meshgrid(grid, grid, indexing="ij")

    def size(self):
        return self.N_ech

    def to(self, dev):
        return Domain2D(self.x_gauche, self.x_droit, self.N_ech, self.sigma, dev=dev)

    def super_resolve(self, q=4, sigma=None):
        if sigma is None:
            sigma = self.sigma
        return Domain2D(
            self.x_gauche, self.x_droit, self.N_ech * q, sigma, dev=self.dev
        )


# ---------------------------------------------------------------------------
# Measure
# ---------------------------------------------------------------------------


class Mesure2D:
    def __init__(self, amplitude=None, position=None, dev="cpu"):
        if amplitude is None or position is None:
            self.a = torch.tensor([], dtype=torch.float32, device=dev)
            self.x = torch.tensor([], dtype=torch.float32, device=dev).reshape(0, 2)
        else:
            self.a = torch.as_tensor(amplitude, dtype=torch.float32, device=dev)
            self.x = torch.as_tensor(position, dtype=torch.float32, device=dev)
            if self.x.ndim == 1:
                self.x = self.x.reshape(-1, 2)
        self.N = len(self.a)
        self.dev = dev

    def __add__(self, m):
        a_new = torch.cat((self.a.cpu(), m.a.cpu()))
        x_new = torch.cat((self.x.cpu(), m.x.cpu()))
        return Mesure2D(a_new, x_new, dev="cpu")

    def __str__(self):
        return f"{self.N} δ-peaks\nAmplitudes: {self.a}\nPositions: {self.x}"

    def to(self, dev):
        return Mesure2D(self.a, self.x, dev=dev)

    def kernel(self, dom):
        """Vectorized forward operator: sum of normalised Gaussians."""
        if self.N == 0:
            return torch.zeros((dom.N_ech, dom.N_ech), device=dom.dev)
        a = self.a.to(dom.dev)
        x = self.x.to(dom.dev)
        amp = a[:, None, None]  # (N, 1, 1)
        x_pos = x[:, 0, None, None]  # (N, 1, 1)
        y_pos = x[:, 1, None, None]
        X = dom.X[None]  # (1, H, W)
        Y = dom.Y[None]
        sigma2 = 2.0 * dom.sigma**2
        expo = torch.exp(-((X - x_pos) ** 2 + (Y - y_pos) ** 2) / sigma2)
        # Normalise each spike's Gaussian to sum=1 (matches original behaviour)
        sums = expo.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)
        return (amp * expo / sums).sum(0)

    def prune(self, tol=1e-5):
        # The non-convex LBFGS step in SFW() can push amplitudes through zero
        # (loss uses .abs().sum()); filtering on raw `> tol` would silently
        # drop real atoms with small negative amplitudes.
        mask = self.a.abs() > tol
        return Mesure2D(self.a[mask], self.x[mask], dev=self.dev)

    def tv(self):
        return torch.norm(self.a, p=1)

    def energie(self, dom, acquis, regul):
        simul = self.kernel(dom)
        attache = 0.5 * torch.sum((acquis.to(dom.dev) - simul) ** 2)
        return attache + regul * self.tv()

    def _render_fft(self, dom, h_f=None):
        """Render measure onto grid via scatter + FFT convolution.

        Complexity O(H·W·log(H·W) + N) instead of the O(N·H·W) dense approach
        used by kernel().  Pass a precomputed *h_f = _psf_fft(dom)* to skip the
        PSF FFT recomputation.
        """
        with torch.no_grad():
            return _phi_fft_diff(self.a, self.x, dom, h_f)

    def export(self, dom, title=None):
        from sfw import render

        path = (
            "fig/reconstruction/experimentals.png"
            if title is None
            else f"fig/reconstruction/{title}.png"
        )
        render.save_super_resolved(
            self.a.cpu().numpy(),
            self.x.cpu().numpy(),
            path,
            N=dom.N_ech,
            sigma=float(dom.sigma),
            extent=(dom.x_gauche, dom.x_droit),
        )
        print(f"[+] Measure saved to {path}")

    def show(self, dom, acquis=None, title=None):
        import matplotlib.pyplot as plt

        from sfw import render

        render.plot_overlay(
            self.a.cpu().numpy(),
            self.x.cpu().numpy(),
            acquis.cpu().numpy() if acquis is not None else None,
            extent=(dom.x_gauche, dom.x_droit),
            title=title,
        )
        plt.show()


# ---------------------------------------------------------------------------
# Forward / adjoint operators
# ---------------------------------------------------------------------------


def _psf_kernel(dom):
    """Normalised periodic PSF kernel centred at 0, ready for FFT convolution."""
    N, dev = dom.N_ech, dom.dev
    t = torch.linspace(0, 1, N + 1, device=dev)[:-1]
    tc = torch.where(t > 0.5, t - 1.0, t) * (dom.x_droit - dom.x_gauche)
    Xc, Yc = torch.meshgrid(tc, tc, indexing="ij")
    h = torch.exp(-(Xc**2 + Yc**2) / (2.0 * dom.sigma**2))
    return h / h.sum()


def _psf_fft(dom):
    """PSF in frequency domain — precompute once per domain for reuse."""
    return torch.fft.rfft2(_psf_kernel(dom), s=(dom.N_ech, dom.N_ech))


def _phi_fft_diff(a, x, dom, h_f=None):
    """Differentiable FFT-based forward operator.

    Complexity O(N + H·W·log H·W) vs O(N·H·W) for Mesure2D.kernel().
    Gradients flow back to both *a* and *x* via bilinear interpolation.

    Note: uses a global PSF normalisation (h / h.sum()).  Per-atom differences
    are negligible when sigma ≪ domain size, as is typical for SMLM.
    """
    N_ech = dom.N_ech
    dev = dom.dev
    if h_f is None:
        h_f = _psf_fft(dom)
    if a.numel() == 0:
        return torch.zeros(N_ech, N_ech, device=dev)
    gauche, droit = dom.x_gauche, dom.x_droit
    idx = (x.to(dev) - gauche) / (droit - gauche) * (N_ech - 1)
    i0 = idx[:, 0].long().clamp(0, N_ech - 2)
    j0 = idx[:, 1].long().clamp(0, N_ech - 2)
    di = (idx[:, 0] - i0.float()).clamp(0.0, 1.0)
    dj = (idx[:, 1] - j0.float()).clamp(0.0, 1.0)
    amp = a.to(dev)
    # Bilinear weights
    w00 = amp * (1 - di) * (1 - dj)
    w10 = amp * di * (1 - dj)
    w01 = amp * (1 - di) * dj
    w11 = amp * di * dj
    # Non-inplace index_put for autograd compatibility
    flat = i0 * N_ech + j0
    sparse = torch.zeros(N_ech * N_ech, device=dev)
    sparse = sparse.index_put((flat,), w00, accumulate=True)
    sparse = sparse.index_put((flat + N_ech,), w10, accumulate=True)
    sparse = sparse.index_put((flat + 1,), w01, accumulate=True)
    sparse = sparse.index_put((flat + N_ech + 1,), w11, accumulate=True)
    sparse = sparse.reshape(N_ech, N_ech)
    return torch.fft.irfft2(h_f * torch.fft.rfft2(sparse), s=(N_ech, N_ech))


def phiAdjoint(acquis, dom, h_f=None):
    """FFT cross-correlation of `acquis` with the PSF — O(N² log N).

    Pass a precomputed `h_f = _psf_fft(dom)` to avoid recomputing it on
    every call (important when called in a tight loop such as SFW iterations).
    """
    if h_f is None:
        h_f = _psf_fft(dom)
    return torch.fft.irfft2(
        torch.fft.rfft2(acquis.to(dom.dev), s=(dom.N_ech, dom.N_ech)) * h_f,
        s=(dom.N_ech, dom.N_ech),
    )


def phi_vecteur(a, x, dom, h_f=None):
    return _phi_fft_diff(a, x, dom, h_f)


def etak(mesure, acquis, dom, regul, h_f=None):
    if h_f is None:
        h_f = _psf_fft(dom)
    with torch.no_grad():
        fwd = _phi_fft_diff(mesure.a, mesure.x, dom, h_f)
    residual = acquis.to(dom.dev) - fwd
    return (1.0 / regul) * phiAdjoint(residual, dom, h_f=h_f)


# ---------------------------------------------------------------------------
# Sliding Frank-Wolfe
# ---------------------------------------------------------------------------


def SFW(
    acquis,
    dom,
    regul=1e-5,
    nIter=5,
    mes_init=None,
    dev=None,
    printInline=True,
):
    """Sliding Frank-Wolfe for BLASSO minimisation.

    Returns (mesure_k, nrj_vecteur, max_eta) where max_eta is the final dual
    certificate value; max_eta < 1 indicates clean convergence.
    """
    if dev is None:
        dev = dom.dev
    acquis = acquis.to(dev)

    mesure_k = Mesure2D(dev=dev) if mes_init is None else mes_init.to(dev)

    # Precompute PSF FFT once — reused every iteration
    h_f = _psf_fft(dom)

    nrj_vecteur = torch.zeros(nIter)
    N_vecteur = [mesure_k.N]
    max_val = torch.tensor(0.0, device=dev)
    k = -1  # guards against nIter=0: `min(k+1, nIter)` below stays well-defined

    for k in range(nIter):
        if printInline:
            print(f"\nStep {k} | spikes={mesure_k.N}")

        # ---- 1. Dual certificate ----
        eta = etak(mesure_k, acquis, dom, regul, h_f=h_f)
        certif_abs = torch.abs(eta)
        max_val, max_idx_flat = certif_abs.reshape(-1).max(0)
        row, col = torch.unravel_index(max_idx_flat, eta.shape)

        if printInline:
            print(f"  max |eta| = {max_val:.3e} at ({row.item()}, {col.item()})")

        # Stopping condition
        if max_val < 1.0:
            with torch.no_grad():
                simul = _phi_fft_diff(mesure_k.a, mesure_k.x, dom, h_f)
                nrj_vecteur[k] = (
                    0.5 * torch.sum((acquis - simul) ** 2) + regul * mesure_k.tv()
                )
            if printInline:
                print("  Stopping condition met (max |η| < 1)")
            break

        # ---- 2. New Dirac candidate ----
        x_star = torch.tensor(
            [[row.item() / dom.N_ech, col.item() / dom.N_ech]],
            dtype=torch.float32,
            device=dev,
        )

        # ---- 3. Convex step: optimise amplitudes, fixed positions ----
        x_ext = torch.cat((mesure_k.x, x_star))
        a_param = torch.cat((mesure_k.a, torch.ones(1, device=dev))).detach().clone()
        a_param.requires_grad_(True)

        opt_a = torch.optim.LBFGS(
            [a_param], max_iter=20, history_size=10, line_search_fn="strong_wolfe"
        )

        def closure_a():
            opt_a.zero_grad()
            loss = (
                0.5 * torch.sum((acquis - phi_vecteur(a_param, x_ext, dom, h_f)) ** 2)
                + regul * a_param.abs().sum()
            )
            loss.backward()
            return loss

        opt_a.step(closure_a)
        a_demi = a_param.detach().clone()

        # ---- 4. Non-convex step: optimise amplitudes + positions ----
        a_nc = a_demi.clone().requires_grad_(True)
        x_nc = x_ext.clone().requires_grad_(True)

        opt_nc = torch.optim.LBFGS(
            [a_nc, x_nc],
            lr=1.0,
            max_iter=20,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def closure_nc():
            opt_nc.zero_grad()
            loss = (
                0.5 * torch.sum((acquis - phi_vecteur(a_nc, x_nc, dom, h_f)) ** 2)
                + regul * a_nc.abs().sum()
            )
            loss.backward()
            return loss

        opt_nc.step(closure_nc)

        # ---- 5. Update ----
        mesure_k = Mesure2D(a_nc.detach(), x_nc.detach(), dev=dev).prune()

        with torch.no_grad():
            simul = _phi_fft_diff(mesure_k.a, mesure_k.x, dom, h_f)
            nrj_vecteur[k] = (
                0.5 * torch.sum((acquis - simul) ** 2) + regul * mesure_k.tv()
            )
        if printInline:
            print(f"  Nk={mesure_k.N}  energy={nrj_vecteur[k]:.3e}")

        N_vecteur.append(mesure_k.N)
        # Early exit if spike count has been stable for 4 consecutive iterations
        # AND the dual certificate is close to its threshold (max_val < 1.5).
        # Without the certificate check, this fires prematurely when LBFGS
        # keeps pruning a new candidate while max|eta| is still well above 1
        # — there are genuinely more spikes to find but the heuristic stops early.
        if len(N_vecteur) >= 4 and len(set(N_vecteur[-4:])) == 1 and max_val < 1.5:
            if printInline:
                print("  Spike count stabilised — stopping early")
            break

    if printInline:
        print("\n---- End of SFW ----")

    k_done = min(k + 1, nIter)
    return (mesure_k, nrj_vecteur[:k_done], float(max_val))

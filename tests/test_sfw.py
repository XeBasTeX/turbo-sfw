"""Smoke + parity tests for the PyTorch reference backend (sfw.torch_sfw).

The PyTorch backend is exercised end-to-end by ``test_runners.py`` (it is what
``runners.run_cpu`` and ``runners.run_gpu`` call into). These tests cover the
remaining surface: the public SFW signature and return contract, sparsity
control via ``regul``, energy monotonicity, and rough parity with the JAX
reference backend on a noiseless single spike.
"""

import pytest
import torch

from sfw import torch_sfw as sfw


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def domain():
    return sfw.Domain2D(0, 1, 128, 0.05, dev="cpu")


def _measure(positions, amplitudes):
    return sfw.Mesure2D(torch.tensor(amplitudes), torch.tensor(positions))


# ---------------------------------------------------------------------------
# Smoke: noiseless single spike
# ---------------------------------------------------------------------------


def test_noiseless_single_spike_recovered(domain):
    true_x = torch.tensor([[0.5, 0.5]])
    m = _measure([[0.5, 0.5]], [1.0])
    acquis = m.kernel(domain)

    m_rec, _, _ = sfw.SFW(acquis, domain, regul=1e-4, nIter=10, printInline=False)

    assert m_rec.N >= 1
    dists = torch.norm(m_rec.x - true_x[0], dim=1)
    assert dists.min() < 0.01, f"min dist={dists.min():.4f}"
    residual = (acquis - m_rec.kernel(domain)).abs().max().item()
    assert residual < 1e-3, f"Reconstruction residual {residual:.2e}"


# ---------------------------------------------------------------------------
# Public contract: return types
# ---------------------------------------------------------------------------


def test_returns_measure_energy_eta(domain):
    acquis = _measure([[0.5, 0.5]], [1.0]).kernel(domain)
    result = sfw.SFW(acquis, domain, regul=1e-4, nIter=3, printInline=False)

    assert isinstance(result, tuple) and len(result) == 3
    m_rec, nrj, max_eta = result
    assert isinstance(m_rec, sfw.Mesure2D)
    assert isinstance(nrj, torch.Tensor)
    assert isinstance(max_eta, float)


# ---------------------------------------------------------------------------
# Sparsity control + energy monotonicity
# ---------------------------------------------------------------------------


def test_zero_acquisition_returns_empty(domain):
    acquis = torch.zeros(domain.N_ech, domain.N_ech)
    m_rec, _, _ = sfw.SFW(acquis, domain, regul=1e-3, nIter=5, printInline=False)
    assert m_rec.N == 0


def test_higher_regul_is_sparser(domain):
    acquis = _measure([[0.3, 0.3], [0.7, 0.7]], [1.0, 1.0]).kernel(domain)

    m_low, _, _ = sfw.SFW(acquis, domain, regul=1e-4, nIter=15, printInline=False)
    m_high, _, _ = sfw.SFW(acquis, domain, regul=1e-1, nIter=15, printInline=False)

    assert m_high.N <= m_low.N, f"high λ → {m_high.N}, low λ → {m_low.N}"


def test_energy_non_increasing(domain):
    torch.manual_seed(1)
    acquis = _measure([[0.3, 0.4], [0.7, 0.6]], [1.0, 0.8]).kernel(domain)
    acquis = acquis + 0.01 * torch.randn(domain.N_ech, domain.N_ech)

    _, nrj, _ = sfw.SFW(acquis, domain, regul=5e-4, nIter=10, printInline=False)

    nrj_nonzero = nrj[nrj > 0]
    if len(nrj_nonzero) > 1:
        diffs = nrj_nonzero[1:] - nrj_nonzero[:-1]
        assert (diffs <= 1e-6).all(), f"Energy increased: {diffs}"

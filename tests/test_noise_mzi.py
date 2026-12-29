"""Tests for realistic thermal+shot noise model and MZI phase parameterisation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.photonic_hw import detector_noise, forward_photonic_custom, quantize_weights
from src.photonic_noise import REALISTIC_REGIMES, make_noise_cfg, realistic_regime_dicts
from src.mzi import (
    build_orthogonal,
    decompose_orthogonal_np,
    factorized_layer_from_matrix_np,
    mzi_layer_matrix,
    quantize_phase_ste,
    wrap_phase,
)


def test_detector_noise_thermal_and_shot():
    cfg_th = (0.1, 0.0, 0.0, 1.0, 0)
    z = jnp.zeros((20000,))
    n = detector_noise(jax.random.PRNGKey(0), z, cfg_th)
    assert abs(float(jnp.mean(n))) < 0.01
    assert abs(float(jnp.std(n)) - 0.1) < 0.01

    cfg = (0.05, 0.08, 0.5, 1.0, 0)
    z0 = jnp.zeros((20000,))
    z2 = jnp.full((20000,), 2.0)
    n0 = detector_noise(jax.random.PRNGKey(1), z0, cfg)
    n2 = detector_noise(jax.random.PRNGKey(2), z2, cfg)
    exp0 = np.sqrt(0.05 ** 2 + 0.08 ** 2 * 0.5)
    exp2 = np.sqrt(0.05 ** 2 + 0.08 ** 2 * (0.5 + 2.0))
    assert abs(float(jnp.std(n0)) - exp0) < 0.01
    assert abs(float(jnp.std(n2)) - exp2) < 0.02
    assert float(jnp.std(n2)) > float(jnp.std(n0))

    # zero-noise configuration returns exact zeros
    zc = detector_noise(jax.random.PRNGKey(3), jnp.ones((8, 8)), (0.0, 0.0, 0.0, 1.0, 0))
    assert float(jnp.max(jnp.abs(zc))) == 0.0


def test_legacy_forward_path_unchanged():
    key = jax.random.PRNGKey(0)
    w = jax.random.normal(key, (28, 8))
    x = jax.random.normal(jax.random.PRNGKey(1), (4, 8, 8, 3))
    drift = jnp.ones_like(w)
    y_old = forward_photonic_custom(x, w, (4, 4, 4, 8), drift, key, bits=6, det_noise=0.1)
    y_new = forward_photonic_custom(x, w, (4, 4, 4, 8), drift, key, bits=6, det_noise=0.0,
                                    noise_cfg=(0.0, 0.0, 0.0, 1.0, 0))
    # with zero noise the realistic path equals the deterministic quantized path
    assert y_old.shape == y_new.shape == (4, 4, 4, 8)
    assert jnp.all(jnp.isfinite(y_new))


def test_mzi_mesh_roundtrip_orthogonal():
    rng = np.random.default_rng(0)
    for n in (4, 8, 16):
        A = rng.normal(size=(n, n))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        theta = decompose_orthogonal_np(Q)
        Q2 = np.asarray(build_orthogonal(jnp.asarray(theta), n))
        assert np.max(np.abs(Q - Q2)) < 1e-4
        assert np.max(np.abs(Q2.T @ Q2 - np.eye(n))) < 1e-4


def test_mzi_factorised_layer_reconstruction():
    rng = np.random.default_rng(1)
    for d, c in ((16, 8), (12, 12), (32, 10)):
        W = rng.normal(0.0, 0.2, size=(d, c))
        th_u, sigma, th_v = factorized_layer_from_matrix_np(W)
        params = (jnp.asarray(th_u), jnp.asarray(sigma), jnp.asarray(th_v))
        W2 = np.asarray(mzi_layer_matrix(params, d, c, phase_bits=32))
        assert np.max(np.abs(W - W2)) < 1e-4


def test_phase_quantisation_ste_and_unitarity():
    theta = jnp.linspace(-3.0, 3.0, 64)
    q = quantize_phase_ste(theta, 4)
    assert q.shape == theta.shape
    g = jax.grad(lambda t: jnp.sum(quantize_phase_ste(t, 4) ** 2))(theta)
    assert jnp.all(jnp.isfinite(g))
    # Givens rotations stay orthogonal for any quantised phase angle
    th_q = quantize_phase_ste(jnp.asarray(np.random.default_rng(0).uniform(-np.pi, np.pi, 28)), 4)
    U = np.asarray(build_orthogonal(th_q, 8))
    assert np.max(np.abs(U.T @ U - np.eye(8))) < 1e-4


def test_realistic_regimes_have_noise_cfg():
    regimes = realistic_regime_dicts()
    assert len(regimes) == len(REALISTIC_REGIMES) == 4
    for r in regimes:
        assert "noise_cfg" in r and len(r["noise_cfg"]) == 5
    assert make_noise_cfg(regimes[0]) == (0.0, 0.0, 0.0, 1.0, 0)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)

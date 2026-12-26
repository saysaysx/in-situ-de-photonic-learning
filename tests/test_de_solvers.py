"""Assert-based tests for the In-situ DE-DeltaY solver.

Run:
    PYTHONPATH=.pydeps: python3 tests/test_de_solvers.py

Checks:
  1. Antithetic population has exact zero pair-mean and normalised RMS = eps.
  2. Procrustes/MZI target is semi-orthogonal: R^T R = g^2 I (Stiefel manifold).
  3. Smooth orthogonal M-step moves the weights along the rotation manifold
     and obeys the clip bound.
  4. DE target selection mixes only improving candidates proportionally to
     their loss decrease and leaves Y unchanged when no candidate improves.
  5. The solver source contains no reverse/forward-mode differentiation or CG
     calls (strict forward-only constraint).
"""
from __future__ import annotations

import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.de_solvers import (
    de_select_delta_y,
    generate_antithetic_population,
    make_de_insitu_step,
    orthogonal_procrustes_target,
    update_conv_weights_orthogonal,
)
from src.model import im2col, init_weights, inv_leaky_relu


def test_antithetic_population():
    key = jax.random.PRNGKey(0)
    for mode in ("channel", "element"):
        for K in (2, 4, 8):
            eps = 0.7
            pop = generate_antithetic_population(key, (4, 8, 8, 16), K=K, eps=eps, mode=mode)
            assert pop.shape == (K, 4, 8, 8, 16)
            half = K // 2
            # exact antithetic pairing
            assert np.allclose(np.asarray(pop[:half]), -np.asarray(pop[half:]), atol=1e-6)
            # each candidate has per-example RMS equal to eps
            rms = jnp.sqrt(jnp.mean(pop ** 2, axis=(2, 3, 4), keepdims=True))
            assert np.allclose(np.asarray(rms), eps, atol=1e-5)
            # average of an antithetic pair is exactly zero
            pair_mean = 0.5 * (pop[:half] + pop[half:])
            assert np.allclose(np.asarray(pair_mean), 0.0, atol=1e-6)


def test_procrustes_semi_orthogonality():
    key = jax.random.PRNGKey(1)
    X = jax.random.normal(key, (64, 40))
    Z = jax.random.normal(jax.random.PRNGKey(2), (64, 12))
    for lam in (1e-3, 1.0, 10.0):
        for scale_mode in ("mean_norm", "fro", "none"):
            R, w_ana, g = orthogonal_procrustes_target(X, Z, lam, scale_mode=scale_mode)
            assert R.shape == (40, 12)
            gram = np.asarray(R.T @ R)
            expected = float(g) ** 2 * np.eye(12)
            assert np.allclose(gram, expected, atol=1e-4), (lam, scale_mode, gram)
            if scale_mode == "none":
                assert np.isclose(float(g), 1.0)
    # nearest-rotation property on a square matrix: R = U V^T from SVD(M)
    M = jax.random.normal(jax.random.PRNGKey(3), (16, 16))
    U, _, Vt = jnp.linalg.svd(M, full_matrices=False)
    R, _, _ = orthogonal_procrustes_target(jnp.eye(16), M, 1e-6, scale_mode="none")
    assert np.allclose(np.asarray(R.T @ R), np.eye(16), atol=1e-4)
    assert np.allclose(np.asarray(R), np.asarray(U @ Vt), atol=1e-4)


def test_orthogonal_update_bounds_and_manifold():
    key = jax.random.PRNGKey(4)
    weights = init_weights(key)
    w1, w2, w3, w_out = weights
    x = jax.random.normal(jax.random.PRNGKey(5), (4, 32, 32, 3))
    B = x.shape[0]
    y = jax.random.normal(jax.random.PRNGKey(6), (B, 16, 16, 32)) * 0.5
    w_new = update_conv_weights_orthogonal(x, y, w1, lam=5.0, beta=1.0, clip=3.0, scale_mode="mean_norm")
    assert np.all(np.asarray(w_new) <= 3.0 + 1e-6)
    assert np.all(np.asarray(w_new) >= -3.0 - 1e-6)
    # beta=1 gives the exact orthogonal target; with clip large enough:
    #   * D >= C (W2: 289x64): columns are orthogonal with equal norm,
    #   * D <  C (W1: 28x32):  rows are orthogonal with equal norm.
    y2 = jax.random.normal(jax.random.PRNGKey(8), (B, 8, 8, 64)) * 0.5
    w2_unclipped = update_conv_weights_orthogonal(y, y2, w2, lam=5.0, beta=1.0, clip=1e6,
                                                  scale_mode="mean_norm")
    gram = np.asarray(w2_unclipped.T @ w2_unclipped)
    col_norms = np.diag(gram)
    assert np.allclose(col_norms, col_norms[0], rtol=1e-4)
    off = gram - np.diag(col_norms)
    assert np.max(np.abs(off)) < 1e-3 * max(1.0, float(np.max(col_norms)))

    w1_unclipped = update_conv_weights_orthogonal(x, y, w1, lam=5.0, beta=1.0, clip=1e6,
                                                  scale_mode="mean_norm")
    gram_rows = np.asarray(w1_unclipped @ w1_unclipped.T)
    row_norms = np.diag(gram_rows)
    assert np.allclose(row_norms, row_norms[0], rtol=1e-4)
    assert np.max(np.abs(gram_rows - np.diag(row_norms))) < 1e-3 * max(1.0, float(np.max(row_norms)))
    # beta=0 keeps the old weights unchanged
    w_zero = update_conv_weights_orthogonal(x, y, w1, lam=5.0, beta=0.0, clip=3.0)
    assert np.allclose(np.asarray(w_zero), np.asarray(w1), atol=1e-6)


def test_de_selection_rules():
    key = jax.random.PRNGKey(7)
    y = jnp.zeros((2, 4, 4, 8))
    pop = generate_antithetic_population(key, y.shape, K=4, eps=1.0, mode="channel")
    l_base = jnp.array([2.0, 2.0])
    # candidate 0 improves sample 0 only; candidate 1 improves sample 1 only;
    # candidates 2,3 are worse everywhere.
    l_cand = jnp.array([
        [1.0, 3.0],
        [3.0, 1.0],
        [3.0, 3.0],
        [3.0, 3.0],
    ])
    target = de_select_delta_y(y, pop, l_base, l_cand, eta=1.0)
    # sample 0 should move exactly by pop[0], sample 1 by pop[1]
    assert np.allclose(np.asarray(target[0]), np.asarray(pop[0, 0]), atol=1e-6)
    assert np.allclose(np.asarray(target[1]), np.asarray(pop[1, 1]), atol=1e-6)

    # proportional mixing of improving candidates (gains 1,1,0,0 for sample 0
    # and 3,3,1,1 for sample 1)
    target2 = de_select_delta_y(y, pop, jnp.array([2.0, 4.0]), jnp.array([
        [1.0, 1.0], [1.0, 1.0], [3.0, 3.0], [3.0, 3.0]
    ]), eta=1.0)
    # sample 0: gains (1,1,0,0) -> 0.5*pop0 + 0.5*pop1
    exp0 = 0.5 * pop[0, 0] + 0.5 * pop[1, 0]
    assert np.allclose(np.asarray(target2[0]), np.asarray(exp0), atol=1e-6)
    # sample 1: gains (3,3,1,1) -> (0.375,0.375,0.125,0.125)
    exp1 = 0.375 * pop[0, 1] + 0.375 * pop[1, 1] + 0.125 * pop[2, 1] + 0.125 * pop[3, 1]
    assert np.allclose(np.asarray(target2[1]), np.asarray(exp1), atol=1e-6)

    # no improving candidates -> activation unchanged
    l_none = jnp.ones((4, 2)) * 5.0
    target_none = de_select_delta_y(y, pop, jnp.ones(2) * 2.0, l_none, eta=1.0)
    assert np.allclose(np.asarray(target_none), 0.0, atol=1e-6)

    # target is clipped to [-6, 6]
    y_big = jnp.ones((2, 4, 4, 8)) * 5.99
    pop_pos = jnp.abs(pop[:1]) * 2.0
    pop_big = jnp.concatenate([pop_pos, -pop_pos, pop_pos, -pop_pos], axis=0)
    target_clip = de_select_delta_y(y_big, pop_big, jnp.ones(2) * 2.0,
                                    jnp.zeros((4, 2)), eta=1.0)
    assert np.all(np.asarray(target_clip) <= 6.0 + 1e-6)
    assert np.all(np.asarray(target_clip) >= -6.0 - 1e-6)


def test_forward_only_source_constraint():
    """DE-DeltaY must not use vjp/jvp/cg/grad anywhere in its implementation."""
    src = Path(__file__).resolve().parents[1] / "src" / "de_solvers.py"
    code = src.read_text(encoding="utf-8")
    # Strip docstrings/comments crudely by checking call-site tokens only.
    for token in ("jax.vjp", "jax.jvp", "jax.grad", "jax.value_and_grad",
                  "sparse.linalg", "import cg", "cg("):
        assert token not in code, f"Forbidden autodiff/CG token found: {token}"

    # Smoke test: build and run a jitted step on a tiny batch (CPU).
    step = make_de_insitu_step(bits=32, det_noise=0.0, lam_scale=1.0, K=4, eps=0.5,
                               pop_mode="channel", weight_update="pseudoinverse")
    weights = init_weights(jax.random.PRNGKey(0))
    B = 8
    x = jax.random.normal(jax.random.PRNGKey(1), (B, 32, 32, 3))
    y_oh = jax.nn.one_hot(jnp.arange(B) % 10, 10)
    drifts = tuple(jnp.ones_like(w) for w in weights[:3])
    for choice in (0, 1, 2):
        new_weights, loss = step(x, y_oh, weights, drifts, jax.random.PRNGKey(2), choice, 0.05)
        assert np.isfinite(float(loss))
        assert len(new_weights) == 4
        for w_old, w_new in zip(weights, new_weights):
            assert w_new.shape == w_old.shape
            assert np.all(np.isfinite(np.asarray(w_new)))

    # Same for the orthogonal/MZI variant.
    step_orth = make_de_insitu_step(bits=32, det_noise=0.0, lam_scale=1.0, K=4, eps=0.5,
                                    pop_mode="channel", weight_update="orthogonal")
    new_weights, loss = step_orth(x, y_oh, weights, drifts, jax.random.PRNGKey(2), 2, 0.05)
    assert np.isfinite(float(loss))
    assert np.all(np.isfinite(np.asarray(new_weights[1])))


def run_all():
    tests = [
        test_antithetic_population,
        test_procrustes_semi_orthogonality,
        test_orthogonal_update_bounds_and_manifold,
        test_de_selection_rules,
        test_forward_only_source_constraint,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")


if __name__ == "__main__":
    run_all()

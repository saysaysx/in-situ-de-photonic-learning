"""Assert-based smoke tests for the residual-shortcut variant.

Run:
    PYTHONPATH=.pydeps: python3 tests/test_residual.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.model import init_weights
from src.photonic_hw import make_drifts
from src.residual_solvers import (
    ideal_forward_net_residual,
    photonic_forward_net_residual,
    residual_skip,
    make_de_insitu_step_residual,
    make_lm_insitu_step_residual,
    predict_ideal_residual,
    predict_photonic_residual,
)


def test_residual_skip_shapes_and_zero_mean():
    key = jax.random.PRNGKey(0)
    y1 = jax.random.normal(key, (2, 16, 16, 32))
    s2 = residual_skip(y1, (2, 8, 8, 64))
    assert s2.shape == (2, 8, 8, 64)
    assert np.all(np.isfinite(np.asarray(s2)))
    # constant input: avgpool keeps constant, channel repeat keeps value
    c = jnp.ones((2, 16, 16, 32)) * 3.0
    sc = residual_skip(c, (2, 8, 8, 64))
    assert np.allclose(np.asarray(sc), 3.0)
    # identity when shapes match
    assert np.allclose(np.asarray(residual_skip(y1, y1.shape)), np.asarray(y1))


def test_residual_forward_and_predictions():
    weights = init_weights(jax.random.PRNGKey(0))
    B = 4
    x = jax.random.normal(jax.random.PRNGKey(1), (B, 32, 32, 3))
    drifts = make_drifts(jax.random.PRNGKey(101), weights, 0.12)
    ones_drifts = tuple(jnp.ones_like(w) for w in weights[:3])
    z_id = ideal_forward_net_residual(x, weights)
    z_ph = photonic_forward_net_residual(x, weights, ones_drifts, jax.random.PRNGKey(2),
                                         bits=32, det_noise=0.0)
    assert np.allclose(np.asarray(z_id), np.asarray(z_ph), atol=1e-4)
    p_id = predict_ideal_residual(x, weights)
    p_ph = predict_photonic_residual(x, weights, ones_drifts, jax.random.PRNGKey(2),
                                     bits=32, det_noise=0.0)
    assert p_id.shape == (B,)
    assert np.array_equal(np.asarray(p_id), np.asarray(p_ph))


def test_residual_steps_finite():
    weights = init_weights(jax.random.PRNGKey(0))
    B = 4
    x = jax.random.normal(jax.random.PRNGKey(1), (B, 32, 32, 3))
    y = jax.nn.one_hot(jnp.arange(B) % 10, 10)
    drifts = make_drifts(jax.random.PRNGKey(102), weights, 0.12)

    step_lm = make_lm_insitu_step_residual(6, 0.10, 8.0)
    step_de = make_de_insitu_step_residual(6, 0.10, 8.0, K=4, eps=1.0, eta=1.0,
                                           weight_update="pseudoinverse")
    step_orth = make_de_insitu_step_residual(6, 0.10, 8.0, K=4, eps=1.0, eta=1.0,
                                             weight_update="orthogonal", orth_scale="none")
    for step, choices in ((step_lm, (0, 1)), (step_de, (0, 1, 2)), (step_orth, (0, 1, 2))):
        for choice in choices:
            new_w, loss = step(x, y, weights, drifts, jax.random.PRNGKey(3), choice, 0.02, 1.2)
            assert np.isfinite(float(loss))
            assert len(new_w) == 4
            for a, b in zip(weights, new_w):
                assert a.shape == b.shape
                assert np.all(np.isfinite(np.asarray(b)))


def run_all():
    for t in (test_residual_skip_shapes_and_zero_mean,
              test_residual_forward_and_predictions,
              test_residual_steps_finite):
        t()
        print("PASS", t.__name__)


if __name__ == "__main__":
    run_all()

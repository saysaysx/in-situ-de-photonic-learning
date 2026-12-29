"""Realistic photonic chip regimes with thermal + shot detector noise.

Legacy regimes use a single homoscedastic Gaussian ``det_noise`` std applied to
every pre-activation.  Physical photodetectors instead combine

  * thermal (Johnson-Nyquist / transimpedance-amplifier) noise -- a
    signal-independent Gaussian floor ``sigma_th``; and
  * shot noise from photon-counting statistics -- variance proportional to the
    detected optical power ``P(z) = p_scale * |z|`` plus local-oscillator /
    dark reference power ``P_ref``:
        Var(z) = sigma_th**2 + shot_coeff**2 * (P_ref + p_scale * |z|).

This yields a heteroscedastic noise that is larger at high optical power
(bright patches / large pre-activations) and lower in the dark, unlike the
legacy constant-Gaussian model.  The noise is added before the leaky-ReLU, as
in the legacy simulator.

``noise_cfg`` tuple layout (hashable, safe to capture in jitted closures):
    (thermal_std, shot_coeff, ref_power, p_scale, exact_poisson)
"""
from __future__ import annotations

from .photonic_hw import (
    evaluate_photonic_realistic,
    photonic_forward_net_realistic,
    predict_photonic_realistic,
)

# Calibrated so that at |z| = 1 the RMS detector noise matches the legacy
# regimes approximately (light ~0.04, typical ~0.10, harsh ~0.16).
REALISTIC_REGIMES = [
    {
        "regime": "ideal", "regime_id": 0, "name": "Ideal (32-bit, no noise)",
        "bits": 32, "drift": 0.00, "det_noise": 0.00, "lam_scale": 1.0,
        "thermal_std": 0.0, "shot_coeff": 0.0, "ref_power": 0.0, "p_scale": 1.0,
        "exact_poisson": 0,
    },
    {
        "regime": "light", "regime_id": 1, "name": "Light (8-bit, thermal+shot)",
        "bits": 8, "drift": 0.05, "det_noise": 0.04, "lam_scale": 3.0,
        "thermal_std": 0.02, "shot_coeff": 0.03, "ref_power": 0.5, "p_scale": 1.0,
        "exact_poisson": 0,
    },
    {
        "regime": "typical", "regime_id": 2, "name": "Typical (6-bit, thermal+shot)",
        "bits": 6, "drift": 0.12, "det_noise": 0.10, "lam_scale": 8.0,
        "thermal_std": 0.05, "shot_coeff": 0.08, "ref_power": 0.5, "p_scale": 1.0,
        "exact_poisson": 0,
    },
    {
        "regime": "harsh", "regime_id": 3, "name": "Harsh (5-bit, thermal+shot)",
        "bits": 5, "drift": 0.18, "det_noise": 0.15, "lam_scale": 15.0,
        "thermal_std": 0.05, "shot_coeff": 0.11, "ref_power": 1.0, "p_scale": 1.0,
        "exact_poisson": 0,
    },
]


def make_noise_cfg(regime):
    """Build the jittable tuple from a realistic regime dict."""
    return (
        float(regime.get("thermal_std", 0.0)),
        float(regime.get("shot_coeff", 0.0)),
        float(regime.get("ref_power", 0.0)),
        float(regime.get("p_scale", 1.0)),
        int(regime.get("exact_poisson", 0)),
    )


def realistic_regime_dicts(regimes=None):
    """Return copies of realistic regimes with an extra ``noise_cfg`` key."""
    out = []
    by_name = {r["regime"]: r for r in REALISTIC_REGIMES}
    for r in (regimes or REALISTIC_REGIMES):
        if isinstance(r, str):
            r = by_name[r]
        r = dict(r)
        r["noise_cfg"] = make_noise_cfg(r)
        out.append(r)
    return out


def effective_noise_std(z, noise_cfg):
    """RMS detector noise std as a function of pre-activation amplitude z."""
    import jax.numpy as jnp

    thermal_std, shot_coeff, ref_power, p_scale, _ = noise_cfg
    return jnp.sqrt(thermal_std ** 2 + shot_coeff ** 2 * (ref_power + p_scale * jnp.abs(z)))

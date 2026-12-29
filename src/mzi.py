"""MZI-mesh phase-angle parameterisation of linear layers.

A real linear map ``W`` of shape ``(D, C)`` with ``D >= C`` is factorised as

    W = U(theta_U)[:, :C] @ diag(sigma) @ V(theta_V)^T,

where ``U`` (D x D) and ``V`` (C x C) are orthogonal transforms produced by
Reck/Givens MZI meshes (unitary rotations, det=+1) and ``sigma`` are signed
singular-value gains (a phase shift of pi on one arm supplies the sign).
Every mesh angle is the physical phase of an MZI; training can therefore be
performed directly in the phase domain.

The module provides:
  * ``mesh_indices`` / ``build_orthogonal`` -- phase angles -> orthogonal matrix
  * ``decompose_orthogonal_np`` -- orthogonal matrix -> phase angles (NumPy)
  * ``init_mzi_params_np`` -- SVD/Xavier initialisation in the phase domain
  * ``mzi_linear_weights`` -- phase-domain layer matrix with optional phase
    quantisation (STE for QAT), thermal phase offsets and phase jitter
  * ``quantize_phase_ste`` / ``wrap_phase``
  * ``phase_sensitivity_metrics`` -- orthogonality error vs phase bit depth
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


# ----------------------------------------------------------------------------
# Reck/Givens mesh schedule (sequential QR order of disjoint Givens rotations)
# ----------------------------------------------------------------------------
def _mesh_pairs(n: int):
    """Givens rotation schedule in QR decomposition order.

    For column j = 0..n-2, rotations act on adjacent rows
    (n-2-t, n-1-t), t = 0..n-2-j, to zero the sub-diagonal entries.  With
    ``build_orthogonal`` applying the rotations in reverse order this yields
    any matrix in SO(n) exactly (det=+1).
    """
    pairs = []
    for j in range(n - 1):
        for t in range(n - 2 - j + 1):
            pairs.append((n - 2 - t, n - 1 - t))
    return pairs


@lru_cache(maxsize=None)
def mesh_indices(n: int):
    pairs = _mesh_pairs(int(n))
    i_idx = np.array([p[0] for p in pairs], dtype=np.int32)
    j_idx = np.array([p[1] for p in pairs], dtype=np.int32)
    return i_idx, j_idx


def mesh_num_params(n: int) -> int:
    return int(n) * (int(n) - 1) // 2


def build_orthogonal(theta, n: int):
    """Map a vector of ``n(n-1)/2`` MZI angles to an SO(n) matrix."""
    n = int(n)
    if n <= 1:
        return jnp.eye(n, dtype=jnp.float32)
    theta = jnp.asarray(theta, dtype=jnp.float32).reshape(-1)
    i_idx, j_idx = mesh_indices(n)
    # Apply in reverse QR order so the product reproduces the matrix whose
    # forward QR decomposition produced ``theta``.
    th = theta[::-1]
    ii = jnp.asarray(i_idx[::-1], dtype=jnp.int32)
    jj = jnp.asarray(j_idx[::-1], dtype=jnp.int32)

    def body(U, xs):
        th_s, i_s, j_s = xs
        c = jnp.cos(th_s)
        s = jnp.sin(th_s)
        ri = U[i_s]
        rj = U[j_s]
        U = U.at[i_s].set(c * ri - s * rj)
        U = U.at[j_s].set(s * ri + c * rj)
        return U, None

    U0 = jnp.eye(n, dtype=jnp.float32)
    U, _ = lax.scan(body, U0, (th, ii, jj))
    return U


def decompose_orthogonal_np(Q: np.ndarray):
    """Decompose an orthogonal matrix (det=+1) into Reck mesh phase angles."""
    Q = np.asarray(Q, dtype=np.float64)
    n = Q.shape[0]
    if np.linalg.det(Q) < 0:
        raise ValueError("decompose_orthogonal_np requires det(Q)=+1")
    M = Q.copy()
    thetas = []
    for j in range(n - 1):
        for t in range(n - 2 - j + 1):
            i = n - 2 - t
            k = n - 1 - t
            th = np.arctan2(M[k, j], M[i, j])
            thetas.append(th)
            c, s = np.cos(th), np.sin(th)
            ri = M[i].copy()
            rk = M[k].copy()
            M[i] = c * ri + s * rk
            M[k] = -s * ri + c * rk
    return np.asarray(thetas, dtype=np.float32)


def _fix_orthogonal_det(Q: np.ndarray, col_to_flip: int = -1):
    """Flip one column if needed so det=+1; returns (Q_fixed, flipped)."""
    Q = Q.copy()
    flipped = False
    if np.linalg.det(Q) < 0:
        Q[:, col_to_flip] *= -1.0
        flipped = True
    return Q, flipped


def factorized_layer_from_matrix_np(W: np.ndarray, dtype=np.float32):
    """Factor an arbitrary (D, C), D>=C, real matrix into MZI mesh params.

    Returns ``(theta_u, sigma, theta_v)`` where W = U[:, :C] @ diag(sigma)
    @ V.T, U in SO(D), V in SO(C).  Signs of negative singular values are
    carried by ``sigma``.
    """
    W = np.asarray(W, dtype=np.float64)
    d, c = W.shape
    if d < c:
        raise ValueError("factorized_layer_from_matrix_np expects D >= C")
    U, s, Vt = np.linalg.svd(W, full_matrices=True)
    V = Vt.T.copy()
    U = U.copy()
    s = s.copy()
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1.0
        s[0] *= -1.0
    if np.linalg.det(U) < 0:
        # Flip the last column of U. For D>C it is outside the used C columns
        # and changes nothing; for D==C it changes W, compensated by sigma.
        U[:, -1] *= -1.0
        if d == c:
            s[-1] *= -1.0
    theta_u = decompose_orthogonal_np(U)
    theta_v = decompose_orthogonal_np(V)
    return (theta_u.astype(dtype), s.astype(dtype), theta_v.astype(dtype))


def init_mzi_params_np(key, d: int, c: int, scale: float | None = None,
                       dtype=np.float32):
    """SVD/Xavier initialisation of MZI-mesh phase parameters.

    Returns a dict with ``theta_u``, ``sigma``, ``theta_v`` as float32 NumPy
    arrays (optionally also biases initialised to zero separately).
    """
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 31 - 1)))
    if scale is None:
        scale = np.sqrt(2.0 / float(d))
    W = rng.normal(0.0, scale, size=(d, c)).astype(np.float64)
    theta_u, sigma, theta_v = factorized_layer_from_matrix_np(W, dtype=dtype)
    return {"theta_u": theta_u, "sigma": sigma, "theta_v": theta_v}


# ----------------------------------------------------------------------------
# Phase quantization and thermal phase errors
# ----------------------------------------------------------------------------
def wrap_phase(theta):
    """Wrap phase to [-pi, pi)."""
    return (theta + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def quantize_phase(theta, bits: int = 6, ste: bool = False):
    """Uniform DAC quantisation of phase angles over [-pi, pi)."""
    if bits is None or bits >= 32:
        return wrap_phase(theta)
    levels = 2 ** int(bits)
    delta = 2.0 * jnp.pi / levels
    q = jnp.round(wrap_phase(theta) / delta) * delta
    q = wrap_phase(q)
    if ste:
        return theta + lax.stop_gradient(q - theta)
    return q


def quantize_phase_ste(theta, bits: int = 6):
    return quantize_phase(theta, bits=bits, ste=True)


# ----------------------------------------------------------------------------
# Phase-domain linear layer
# ----------------------------------------------------------------------------
def mzi_layer_matrix(params, d: int, c: int, phase_bits: int = 32,
                     phase_offsets_u=None, phase_offsets_v=None,
                     ste: bool = False, phase_jitter_key=None,
                     phase_jitter_std: float = 0.0):
    """Construct the physical layer matrix W from phase parameters.

    ``params`` is a tuple ``(theta_u, sigma, theta_v)``.  Phase angles pass
    through (optional) phase-shifter DAC quantisation and thermal phase
    offsets; ``ste=True`` gives straight-through gradients for QAT training.
    """
    theta_u, sigma, theta_v = params
    if phase_jitter_key is not None and phase_jitter_std > 0.0:
        ku, kv = jax.random.split(phase_jitter_key)
        ju = jax.random.normal(ku, theta_u.shape) * phase_jitter_std
        jv = jax.random.normal(kv, theta_v.shape) * phase_jitter_std
    else:
        ju = jnp.zeros_like(theta_u)
        jv = jnp.zeros_like(theta_v)
    tu = theta_u + ju
    tv = theta_v + jv
    if phase_offsets_u is not None:
        tu = tu + phase_offsets_u
    if phase_offsets_v is not None:
        tv = tv + phase_offsets_v
    tu_q = quantize_phase(tu, phase_bits, ste=ste)
    tv_q = quantize_phase(tv, phase_bits, ste=ste)
    U = build_orthogonal(tu_q, d)
    V = build_orthogonal(tv_q, c)
    return (U[:, :c] * sigma[None, :]) @ V.T


def mzi_layer_output(x, params, bias, d: int, c: int, phase_bits: int = 32,
                     phase_offsets_u=None, phase_offsets_v=None,
                     ste: bool = False, phase_jitter_key=None,
                     phase_jitter_std: float = 0.0):
    W = mzi_layer_matrix(params, d, c, phase_bits=phase_bits,
                         phase_offsets_u=phase_offsets_u,
                         phase_offsets_v=phase_offsets_v, ste=ste,
                         phase_jitter_key=phase_jitter_key,
                         phase_jitter_std=phase_jitter_std)
    return x @ W + bias


# ----------------------------------------------------------------------------
# Diagnostic: phase quantisation / thermal error impact on orthogonality
# ----------------------------------------------------------------------------
def phase_matrix_error(n: int, phase_bits: int, trials: int = 4,
                       seed: int = 0, phase_noise_std: float = 0.0):
    """Mean relative Frobenius deviation between intended and realised U(theta).

    Note: phase errors preserve exact unitarity of a Givens mesh (any real
    angle gives an orthogonal rotation); they rotate the transform away from
    the intended one.  Orthogonality ``||U^T U - I||`` therefore stays ~1e-6,
    while ``||U_realised - U_intended|| / ||U_intended||`` grows with phase
    quantisation / thermal phase error -- this is the meaningful metric.
    """
    rng = np.random.default_rng(seed)
    errs = []
    build_jit = jax.jit(lambda th: build_orthogonal(th, n))
    for _ in range(trials):
        theta = rng.uniform(-np.pi, np.pi, size=mesh_num_params(n)).astype(np.float32)
        U0 = np.asarray(build_jit(jnp.asarray(theta)))
        th_eff = theta
        if phase_noise_std > 0:
            th_eff = th_eff + rng.normal(0.0, phase_noise_std, size=theta.shape).astype(np.float32)
        U = np.asarray(build_jit(quantize_phase(jnp.asarray(th_eff), phase_bits)))
        errs.append(float(np.linalg.norm(U - U0, ord="fro") / np.linalg.norm(U0, ord="fro")))
    return float(np.mean(errs))


def phase_orthogonality_error(n: int, phase_bits: int, trials: int = 4,
                              seed: int = 0, phase_noise_std: float = 0.0):
    """Kept for diagnostics: orthogonality error stays near machine precision."""
    rng = np.random.default_rng(seed)
    errs = []
    build_jit = jax.jit(lambda th: build_orthogonal(th, n))
    for _ in range(trials):
        theta = rng.uniform(-np.pi, np.pi, size=mesh_num_params(n)).astype(np.float32)
        if phase_noise_std > 0:
            theta = theta + rng.normal(0.0, phase_noise_std, size=theta.shape).astype(np.float32)
        U = np.asarray(build_jit(quantize_phase(jnp.asarray(theta), phase_bits)))
        errs.append(float(np.linalg.norm(U.T @ U - np.eye(n), ord="fro")))
    return float(np.mean(errs))

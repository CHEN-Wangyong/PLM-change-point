#!/usr/bin/env python3
"""Formal semiparametric DGP for the frozen v103 method.

This module implements exactly the data-generating process described in the
Simulation Studies section of the v106 manuscript. It contains no inferential
or tuning logic.
"""
from __future__ import annotations
import math
import numpy as np
from sklearn.preprocessing import SplineTransformer


def toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return float(rho) ** np.abs(idx[:, None] - idx[None, :])


def covariance_rho(u: float, scenario: str) -> float:
    if scenario == "S1":
        return 0.30
    if scenario == "S2":
        return 0.30 + 0.15 * math.sin(2.0 * math.pi * u)
    if scenario == "S3":
        return 0.20 if u < 0.60 else 0.50
    raise ValueError(f"Unknown scenario: {scenario}")


def spline_basis(z: np.ndarray) -> np.ndarray:
    """Fixed cubic B-spline basis on [0,1] with six columns."""
    z = np.asarray(z, float).reshape(-1, 1)
    knots = np.array([[0.0], [1.0 / 3.0], [2.0 / 3.0], [1.0]])
    tr = SplineTransformer(
        degree=3,
        knots=knots,
        include_bias=True,
        extrapolation="constant",
    )
    return tr.fit_transform(z)


def residual_process(rng: np.random.Generator, n: int, p: int, scenario: str):
    rho_x = {"S1": 0.0, "S2": 0.35, "S3": 0.60}[scenario]
    U = np.zeros((n, p), dtype=float)
    Sigma = np.zeros((n, p, p), dtype=float)
    Omega = np.zeros((n, p, p), dtype=float)

    Q0 = toeplitz_cov(p, covariance_rho(0.0, scenario))
    U[0] = np.linalg.cholesky(Q0) @ rng.standard_normal(p)
    S = Q0.copy()
    Sigma[0] = S
    Omega[0] = np.linalg.inv(S)

    for t in range(1, n):
        u = t / max(n - 1, 1)
        Qt = toeplitz_cov(p, covariance_rho(u, scenario))
        U[t] = (
            rho_x * U[t - 1]
            + math.sqrt(1.0 - rho_x**2)
            * (np.linalg.cholesky(Qt) @ rng.standard_normal(p))
        )
        S = rho_x**2 * S + (1.0 - rho_x**2) * Qt
        Sigma[t] = S
        Omega[t] = np.linalg.inv(S)
    return U, Sigma, Omega, rho_x


def nuisance_paths(z: np.ndarray, n: int, p: int, scenario: str):
    z = np.asarray(z, float)
    u = np.arange(n) / max(n - 1, 1)
    j = np.arange(1, p + 1)
    phi = 2.0 * np.pi * (j - 1) / p

    if scenario == "S1":
        a1 = np.repeat((0.30 * np.cos(phi))[None, :], n, axis=0)
        a2 = np.repeat((0.20 * np.sin(phi))[None, :], n, axis=0)
    elif scenario in ("S2", "S3"):
        a1 = 0.30 * np.cos(phi)[None, :] + 0.10 * np.sin(
            2.0 * np.pi * u[:, None] + phi[None, :]
        )
        a2 = 0.20 * np.sin(phi)[None, :] + 0.08 * np.cos(
            2.0 * np.pi * u[:, None] + phi[None, :]
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    muX = a1 * np.sin(2.0 * np.pi * z)[:, None] + a2 * (z - 0.5)[:, None]

    if scenario == "S3":
        q = max(1, p // 3)
        jj = np.arange(1, q + 1)
        shift = 0.15 * ((-1.0) ** jj)
        muX[u >= 0.70, :q] += shift[None, :]

    g = 0.60 * np.sin(2.0 * np.pi * z) + 0.25 * (z - 0.5) ** 2
    if scenario in ("S2", "S3"):
        g = g + 0.20 * np.sin(2.0 * np.pi * u) * (z - 0.5)
    if scenario == "S3":
        g = g + 0.30 * (u >= 0.35) * np.sin(2.0 * np.pi * z)
        g = g - 0.25 * (u >= 0.75) * (z - 0.5)
    return muX, g


def standardized_errors(rng: np.random.Generator, n: int, scenario: str) -> np.ndarray:
    if scenario == "S1":
        return rng.standard_normal(n)
    if scenario == "S2":
        return rng.standard_t(5, n) / math.sqrt(5.0 / 3.0)
    if scenario == "S3":
        return rng.standard_t(3, n) / math.sqrt(3.0)
    raise ValueError(f"Unknown scenario: {scenario}")


def error_scale(u: np.ndarray, U: np.ndarray, scenario: str) -> np.ndarray:
    if scenario == "S1":
        return np.ones(len(u))
    if scenario == "S2":
        return 0.75 + 0.50 * np.sin(2.0 * np.pi * u) ** 2
    if scenario == "S3":
        return 0.75 + 0.18 * np.minimum(3.0, np.abs(U[:, 0]))
    raise ValueError(f"Unknown scenario: {scenario}")


def jump_direction(p: int, structure: str) -> np.ndarray:
    """Coefficient-change direction used in the formal simulation."""
    d = np.zeros(p, dtype=float)
    if structure in ("main", "s5"):
        if p < 5:
            raise ValueError("p must be at least 5 for structure='main'/'s5'")
        d[:5] = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    elif structure == "s1":
        d[0] = 1.0
    elif structure == "s10":
        if p < 10:
            raise ValueError("p must be at least 10 for structure='s10'")
        d[:10] = np.where(np.arange(10) % 2 == 0, 1.0, -1.0)
    elif structure == "new_support":
        if p < 10:
            raise ValueError("p must be at least 10 for structure='new_support'")
        d[5:10] = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    else:
        raise ValueError(f"Unknown change structure: {structure}")
    return d


def beta_path(
    n: int,
    p: int,
    tau0: float,
    C_delta: float,
    structure: str = "main",
):
    k0 = int(np.floor(n * tau0))
    beta1 = np.zeros(p, dtype=float)
    if p < 5:
        raise ValueError("p must be at least 5")
    beta1[:5] = 1.0
    delta = float(C_delta) * math.sqrt(math.log(p) / n) if C_delta > 0 else 0.0
    direction = jump_direction(p, structure)
    jump = delta * direction
    beta2 = beta1 + jump
    Bpath = np.tile(beta1, (n, 1))
    Bpath[k0:] = beta2
    beta_reference = tau0 * beta1 + (1.0 - tau0) * beta2
    return Bpath, beta1, beta2, beta_reference, direction, k0, delta


def generate_semiparametric_dataset(
    *, seed: int, scenario: str, n: int = 200, p: int = 100,
    tau0: float = 0.5, C_delta: float = 0.0, structure: str = "main",
):
    rng = np.random.default_rng(int(seed))
    u = np.arange(n) / max(n - 1, 1)

    U, Sigma, Omega, rho_x = residual_process(rng, n, p, scenario)
    z = rng.uniform(0.0, 1.0, n)
    Pi = spline_basis(z)
    muX, g = nuisance_paths(z, n, p, scenario)
    X = muX + U

    Bpath, beta1, beta2, beta_reference, direction, k0, delta = beta_path(
        n, p, tau0, C_delta, structure
    )
    e = standardized_errors(rng, n, scenario)
    h = error_scale(u, U, scenario)
    eps = h * e
    Y = np.einsum("tp,tp->t", X, Bpath) + g + eps
    muY = np.einsum("tp,tp->t", muX, Bpath) + g

    return {
        "seed": int(seed), "scenario": scenario, "n": int(n), "p": int(p),
        "tau0": float(tau0), "C_delta": float(C_delta), "delta": float(delta),
        "structure": structure,
        "k0": int(k0), "z": z, "Pi": Pi, "X": X, "Y": Y,
        "U": U, "muX": muX, "muY": muY, "g": g,
        "Sigma": Sigma, "Omega": Omega,
        "beta1": beta1, "beta2": beta2, "beta_reference": beta_reference,
        "jump_direction": direction,
        "eps": eps, "rho_x": float(rho_x),
    }

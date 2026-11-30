#!/usr/bin/env python3
"""Dependence-sensitivity extension for the frozen v106 semiparametric DGP.

The original src/dgp_semiparametric.py is NOT modified.

This module reproduces the original S2 DGP in the same random-number order,
except that rho_x can be specified explicitly.  In particular, rho_x=0.35
reproduces the original S2 DGP exactly for the same seed and C_delta.
"""

from __future__ import annotations

import math
import numpy as np

import dgp_semiparametric as base


def residual_process_rho(
    rng: np.random.Generator,
    n: int,
    p: int,
    scenario: str,
    rho_x: float,
):
    """Original residual process with rho_x externally fixed."""
    rho_x = float(rho_x)
    if not (0.0 <= rho_x < 1.0):
        raise ValueError("rho_x must lie in [0,1).")

    U = np.zeros((n, p), dtype=float)
    Sigma = np.zeros((n, p, p), dtype=float)
    Omega = np.zeros((n, p, p), dtype=float)

    Q0 = base.toeplitz_cov(p, base.covariance_rho(0.0, scenario))
    U[0] = np.linalg.cholesky(Q0) @ rng.standard_normal(p)

    S = Q0.copy()
    Sigma[0] = S
    Omega[0] = np.linalg.inv(S)

    for t in range(1, n):
        u = t / max(n - 1, 1)
        Qt = base.toeplitz_cov(p, base.covariance_rho(u, scenario))

        U[t] = (
            rho_x * U[t - 1]
            + math.sqrt(1.0 - rho_x**2)
            * (np.linalg.cholesky(Qt) @ rng.standard_normal(p))
        )

        S = rho_x**2 * S + (1.0 - rho_x**2) * Qt
        Sigma[t] = S
        Omega[t] = np.linalg.inv(S)

    return U, Sigma, Omega, rho_x


def generate_semiparametric_dataset_rho(
    *,
    seed: int,
    scenario: str,
    n: int = 200,
    p: int = 100,
    tau0: float = 0.5,
    C_delta: float = 0.0,
    structure: str = "main",
    rho_x: float = 0.35,
):
    """Frozen v106 DGP with only rho_x changed."""
    rng = np.random.default_rng(int(seed))
    u = np.arange(n) / max(n - 1, 1)

    # Only this step differs from the frozen DGP.
    U, Sigma, Omega, rho_used = residual_process_rho(
        rng=rng,
        n=n,
        p=p,
        scenario=scenario,
        rho_x=rho_x,
    )

    # Everything below follows the frozen DGP in the original order.
    z = rng.uniform(0.0, 1.0, n)
    Pi = base.spline_basis(z)
    muX, g = base.nuisance_paths(z, n, p, scenario)
    X = muX + U

    (
        Bpath,
        beta1,
        beta2,
        beta_reference,
        direction,
        k0,
        delta,
    ) = base.beta_path(
        n,
        p,
        tau0,
        C_delta,
        structure,
    )

    e = base.standardized_errors(rng, n, scenario)
    h = base.error_scale(u, U, scenario)
    eps = h * e

    Y = np.einsum("tp,tp->t", X, Bpath) + g + eps
    muY = np.einsum("tp,tp->t", muX, Bpath) + g

    return {
        "seed": int(seed),
        "scenario": scenario,
        "n": int(n),
        "p": int(p),
        "tau0": float(tau0),
        "C_delta": float(C_delta),
        "delta": float(delta),
        "structure": structure,
        "k0": int(k0),
        "z": z,
        "Pi": Pi,
        "X": X,
        "Y": Y,
        "U": U,
        "muX": muX,
        "muY": muY,
        "g": g,
        "Sigma": Sigma,
        "Omega": Omega,
        "beta1": beta1,
        "beta2": beta2,
        "beta_reference": beta_reference,
        "jump_direction": direction,
        "eps": eps,
        "rho_x": float(rho_used),
    }

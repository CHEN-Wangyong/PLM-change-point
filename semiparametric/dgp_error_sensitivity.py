
#!/usr/bin/env python3
"""Error-family extension for the frozen v106 semiparametric DGP.

This module leaves dgp_semiparametric.py unchanged.  It reproduces the original
generate_semiparametric_dataset() line-for-line in data-generation order, except
that the standardized innovation distribution can be selected explicitly.
"""
from __future__ import annotations
import math
import numpy as np
import dgp_semiparametric as base


def standardized_errors_family(
    rng: np.random.Generator,
    n: int,
    error_family: str,
) -> np.ndarray:
    fam = str(error_family).lower()

    if fam == "normal":
        return rng.standard_normal(n)

    if fam == "t5":
        return rng.standard_t(5, n) / math.sqrt(5.0 / 3.0)

    if fam == "t3":
        return rng.standard_t(3, n) / math.sqrt(3.0)

    if fam == "contaminated_normal":
        # 0.95 N(0,1) + 0.05 N(0,25); variance = 2.2.
        contam = rng.random(n) < 0.05
        z = rng.standard_normal(n)
        z[contam] *= 5.0
        return z / math.sqrt(2.2)

    raise ValueError(f"Unknown error_family: {error_family}")


def generate_semiparametric_dataset_error(
    *,
    seed: int,
    scenario: str,
    n: int = 200,
    p: int = 100,
    tau0: float = 0.5,
    C_delta: float = 0.0,
    structure: str = "main",
    error_family: str = "t5",
):
    """Original v106 DGP with only the innovation family replaced."""
    rng = np.random.default_rng(int(seed))
    u = np.arange(n) / max(n - 1, 1)

    U, Sigma, Omega, rho_x = base.residual_process(rng, n, p, scenario)
    z = rng.uniform(0.0, 1.0, n)
    Pi = base.spline_basis(z)
    muX, g = base.nuisance_paths(z, n, p, scenario)
    X = muX + U

    Bpath, beta1, beta2, beta_reference, direction, k0, delta = base.beta_path(
        n, p, tau0, C_delta, structure
    )

    # This is the only substantive change relative to the frozen v106 DGP.
    e = standardized_errors_family(rng, n, error_family)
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
        "rho_x": float(rho_x),
        "error_family": str(error_family),
    }

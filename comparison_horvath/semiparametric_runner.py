#!/usr/bin/env python3
"""Exact v103 feasible pipeline for the formal semiparametric simulation."""
from __future__ import annotations
import time
import numpy as np
from joblib import Parallel, delayed

import v103_core as v103
from dgp_semiparametric import generate_semiparametric_dataset


def _blocks_and_folds(n: int, p: int, R: int):
    m = v103.block_rule(n, p)
    blocks = v103.make_blocks_exact(n, m)
    G = len(blocks)
    buf = max(1, int(np.floor(n / (4 * R * G))))
    folds = v103.folds_within_blocks_exact(blocks, R, buf)
    return m, blocks, G, buf, folds


def run_conditions(seed: int, scenario: str, conditions, n=200, p=100, tau0=0.5,
                   R=5, Bboot=500, inner_jobs=1, mean_jobs=1):
    """Run several (C_delta, change-structure) conditions on paired innovations."""
    st = time.time()
    conditions = [(float(C), str(structure)) for C, structure in conditions]
    m, blocks, G, buf, folds = _blocks_and_folds(n, p, R)

    datasets = [
        generate_semiparametric_dataset(
            seed=seed, scenario=scenario, n=n, p=p, tau0=tau0,
            C_delta=C, structure=structure,
        ) for C, structure in conditions
    ]
    Pi, X = datasets[0]["Pi"], datasets[0]["X"]
    Ys = [d["Y"] for d in datasets]

    # The trend-filtering objective is column-separable. Stacking X and all Y
    # columns only reuses identical sparse systems and is algebraically identical
    # to fitting each condition separately with the frozen v103 procedure.
    M = np.column_stack([X] + Ys)
    mean = M.mean(axis=0)
    scale = np.sqrt(np.mean((M - mean) ** 2, axis=0))
    scale = np.maximum(scale, 1e-6)
    Ms = (M - mean) / scale

    def one_fold(r):
        tr, va = folds[r]
        sol = v103.CachedMaskedTrend(Pi, tr, rho=2.0)
        pred_by_eta = []
        L = np.zeros((len(conditions), len(v103.ETA_GRID)))
        for j, eta in enumerate(v103.ETA_GRID):
            _, coef, _ = sol.fit(Ms, float(eta))
            cc = v103.complete_coeff(coef, blocks, r, R, tr)
            pred = np.einsum("tk,tkm->tm", Pi, cc)
            pred_by_eta.append(pred)
            xloss = np.mean((Ms[va, :p] - pred[va, :p]) ** 2, axis=0)
            mx = float(np.max(xloss))
            for q in range(len(conditions)):
                yc = p + q
                yl = float(np.mean((Ms[va, yc] - pred[va, yc]) ** 2))
                L[q, j] = max(mx, yl) / R
        return pred_by_eta, L

    if mean_jobs == 1:
        fres = [one_fold(r) for r in range(R)]
    else:
        fres = Parallel(n_jobs=mean_jobs, prefer="threads")(
            delayed(one_fold)(r) for r in range(R)
        )
    fold_preds = [z[0] for z in fres]
    losses = sum((z[1] for z in fres), np.zeros((len(conditions), len(v103.ETA_GRID))))
    sel = np.argmin(losses, axis=1)

    full_by_j = {}
    for j in sorted(set(map(int, sel))):
        pred, coef, it = v103.full_trend_fit(Pi, Ms, float(v103.ETA_GRID[j]))
        full_by_j[j] = (pred, it)

    rng = np.random.default_rng(seed + 101101)
    xi = rng.standard_normal((Bboot, n - 1))
    precision_cache = {}
    rows = []

    for q, ((C, structure), d) in enumerate(zip(conditions, datasets)):
        j = int(sel[q])
        eta = float(v103.ETA_GRID[j])
        pred_full, _ = full_by_j[j]
        muXhat = mean[:p] + scale[:p] * pred_full[:, :p]
        yc = p + q
        muYhat = mean[yc] + scale[yc] * pred_full[:, yc]
        mu_full = np.column_stack([muYhat, muXhat])

        mu_folds = []
        for r in range(R):
            pr = fold_preds[r][j]
            mx = mean[:p] + scale[:p] * pr[:, :p]
            my = mean[yc] + scale[yc] * pr[:, yc]
            mu_folds.append(np.column_stack([my, mx]))

        bh, blam, _, Xr, Yr = v103.lasso_cv_foldresid(
            X, d["Y"], mu_folds, folds, mu_full, v103.LASSO_CS
        )
        if j not in precision_cache:
            precision_cache[j] = v103.omega_fixed(Xr, blocks, m, 1.0, inner_jobs)
        Oh, _ = precision_cache[j]
        if Oh is None:
            rows.append({
                "failed": 1, "seed": int(seed), "scenario": scenario,
                "C_delta": C, "structure": structure, "delta": d["delta"],
                "n": n, "p": p, "tau0": tau0,
            })
            continue

        score = np.einsum("tij,tj->ti", Oh, Xr) * (Yr - Xr @ bh)[:, None]
        T, crit, pv, kh = v103.calc_stat_boot(
            score, q0=v103.Q0_DEFAULT, B=Bboot, xi=xi
        )
        rows.append({
            "failed": 0, "seed": int(seed), "scenario": scenario,
            "C_delta": C, "structure": structure, "delta": float(d["delta"]),
            "reject": int(pv <= 0.05), "pvalue": float(pv),
            "T": float(T), "crit": float(crit), "khat": int(kh),
            "k0": int(d["k0"]), "locerr": abs(int(kh) - int(d["k0"])),
            "n": n, "p": p, "tau0": tau0, "R": R, "Bboot": Bboot,
            "m": int(m), "G": int(G), "buffer": int(buf),
            "rho_x": float(d["rho_x"]),
            "eta": eta,
            "eta_boundary": int(eta in (v103.ETA_GRID[0], v103.ETA_GRID[-1])),
            "beta_lambda": float(blam),
            "beta_l2": float(np.linalg.norm(bh - d["beta_reference"])),
            "omega_mse": float(np.mean((Oh - d["Omega"]) ** 2)),
            "muX_mse": float(np.mean((muXhat - d["muX"]) ** 2)),
            "muY_mse": float(np.mean((muYhat - d["muY"]) ** 2)),
        })

    runtime = float(time.time() - st)
    for row in rows:
        row["runtime"] = runtime
    return rows


def run_family(seed: int, scenario: str, Cs, n=200, p=100, tau0=0.5,
               R=5, Bboot=500, inner_jobs=1, mean_jobs=1):
    conditions = [(float(C), "main") for C in Cs]
    return run_conditions(
        seed, scenario, conditions, n=n, p=p, tau0=tau0,
        R=R, Bboot=Bboot, inner_jobs=inner_jobs, mean_jobs=mean_jobs,
    )


def run_change_structures(seed: int, scenario: str = "S2", C_delta: float = 5.0,
                          structures=("s1", "s5", "s10", "new_support"),
                          n=200, p=100, tau0=0.5, R=5, Bboot=500,
                          inner_jobs=1, mean_jobs=1):
    conditions = [(float(C_delta), s) for s in structures]
    return run_conditions(
        seed, scenario, conditions, n=n, p=p, tau0=tau0,
        R=R, Bboot=Bboot, inner_jobs=inner_jobs, mean_jobs=mean_jobs,
    )

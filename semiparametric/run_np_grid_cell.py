#!/usr/bin/env python3
"""Run ONE (sample size, dimension, DGP) cell for the v106 semiparametric study.

The signal grid is C_delta = 0,2,...,8.  C_delta=0 is the null and its
empirical rejection probability is the empirical size; C_delta>0 gives power.
All nine signal levels within a replication use the same underlying innovations
and the same bootstrap multipliers through semiparametric_runner.run_conditions.

This script is intentionally cell-wise.  Run one n/p/scenario combination at a
time so intermediate results can be inspected before continuing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for v in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from semiparametric_runner import run_conditions

SIGNALS = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
SCENARIO_CODE = {"S1": 1, "S2": 2, "S3": 3}
RECOMMENDED_N = (150, 200, 300, 400)
RECOMMENDED_P = (50, 100, 200)


def seed_base(n: int, p: int, scenario: str) -> int:
    """Non-overlapping deterministic seed bank for one n/p/DGP cell."""
    return 100_000_000 + SCENARIO_CODE[scenario] * 20_000_000 + n * 100_000 + p * 1_000


def enrich(rows, rep: int, n: int, p: int, scenario: str, tau0: float):
    for row in rows:
        C = float(row["C_delta"])
        row["rep_index"] = int(rep)
        row["experiment"] = "np_grid"
        row["has_change"] = int(C > 0)
        row["tau_true"] = float(tau0) if C > 0 else np.nan
        row["k_true"] = int(row["k0"]) if C > 0 and "k0" in row else np.nan
        if int(row.get("failed", 0)) == 0 and "khat" in row:
            row["tauhat"] = float(row["khat"]) / float(n)
            row["abs_tau_error"] = (
                abs(float(row["khat"]) - float(row["k0"])) / float(n)
                if C > 0 else np.nan
            )
        else:
            row["tauhat"] = np.nan
            row["abs_tau_error"] = np.nan
        row["grid_n"] = int(n)
        row["grid_p"] = int(p)
        row["grid_scenario"] = str(scenario)
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for C, allg in df.groupby("C_delta", sort=True):
        g = allg[allg.failed == 0].copy()
        q = float(g.reject.mean()) if len(g) else np.nan
        alt = g if float(C) > 0 else g.iloc[0:0]
        altr = alt[alt.reject == 1]
        out.append({
            "n": int(g.grid_n.iloc[0]) if len(g) else int(allg.grid_n.iloc[0]),
            "p": int(g.grid_p.iloc[0]) if len(g) else int(allg.grid_p.iloc[0]),
            "scenario": str(g.grid_scenario.iloc[0]) if len(g) else str(allg.grid_scenario.iloc[0]),
            "tau0": float(g.tau0.iloc[0]) if len(g) else float(allg.tau0.iloc[0]),
            "C_delta": float(C),
            "delta": float(g.delta.iloc[0]) if len(g) else np.nan,
            "metric": "size" if float(C) == 0 else "power",
            "attempts": int(allg.rep_index.nunique()),
            "reps": int(g.rep_index.nunique()) if len(g) else 0,
            "failures": int((allg.failed == 1).sum()),
            "rejection": q,
            "mcse": float(np.sqrt(q * (1.0 - q) / len(g))) if len(g) else np.nan,
            "mean_tauhat": float(alt.tauhat.mean()) if len(alt) else np.nan,
            "median_tauhat": float(alt.tauhat.median()) if len(alt) else np.nan,
            "mean_abs_tau_error": float(alt.abs_tau_error.mean()) if len(alt) else np.nan,
            "median_abs_tau_error": float(alt.abs_tau_error.median()) if len(alt) else np.nan,
            "q90_abs_tau_error": float(alt.abs_tau_error.quantile(0.90)) if len(alt) else np.nan,
            "median_abs_tau_error_rejected": float(altr.abs_tau_error.median()) if len(altr) else np.nan,
            "prob_abs_tau_error_le_005": float((alt.abs_tau_error <= 0.05).mean()) if len(alt) else np.nan,
            "median_runtime_sec": float(g.runtime.median()) if len(g) else np.nan,
            "eta_boundary_rate": float(g.eta_boundary.mean()) if len(g) and "eta_boundary" in g else np.nan,
            "omega_mse": float(g.omega_mse.mean()) if len(g) and "omega_mse" in g else np.nan,
            "muX_mse": float(g.muX_mse.mean()) if len(g) and "muX_mse" in g else np.nan,
            "muY_mse": float(g.muY_mse.mean()) if len(g) and "muY_mse" in g else np.nan,
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--scenario", choices=["S1", "S2", "S3"], required=True)
    ap.add_argument("--tau0", type=float, default=0.50)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=None,
                    help="run only this many new replications, then stop; rerun without it to resume")
    ap.add_argument("--outdir", default=str(ROOT / "results" / "np_grid"))
    args = ap.parse_args()

    if not (0 < args.tau0 < 1):
        raise ValueError("tau0 must lie in (0,1)")
    if args.n not in RECOMMENDED_N or args.p not in RECOMMENDED_P:
        print(
            f"WARNING: recommended formal grid is n={RECOMMENDED_N}, p={RECOMMENDED_P}; "
            f"running requested n={args.n}, p={args.p}.", flush=True,
        )

    outdir = Path(args.outdir) / f"n{args.n}_p{args.p}"
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / f"{args.scenario}_raw.csv"
    sum_path = outdir / f"{args.scenario}_summary.csv"
    old = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()

    conditions = [(C, "main") for C in SIGNALS]
    needed = set(SIGNALS)
    target = int(args.reps)
    base = seed_base(args.n, args.p, args.scenario)

    def complete(rep: int) -> bool:
        if len(old) == 0:
            return False
        h = old[(old.rep_index == rep) & (old.structure.astype(str) == "main")]
        if "failed" in h.columns and (h.failed == 1).any():
            return False
        return needed.issubset(set(map(float, h.C_delta.tolist())))

    todo = [r for r in range(target) if not complete(r)]
    if args.max_new is not None:
        todo = todo[: int(args.max_new)]

    print(
        f"v106 np-grid cell: n={args.n}, p={args.p}, scenario={args.scenario}, "
        f"tau0={args.tau0}, C_delta={SIGNALS}, reps={target}, B={args.B}, "
        f"jobs={args.jobs}; remaining={len(todo)}",
        flush=True,
    )

    def one(rep: int):
        rows = run_conditions(
            seed=base + rep,
            scenario=args.scenario,
            conditions=conditions,
            n=args.n,
            p=args.p,
            tau0=args.tau0,
            R=args.R,
            Bboot=args.B,
            inner_jobs=1,
            mean_jobs=1,
        )
        return enrich(rows, rep, args.n, args.p, args.scenario, args.tau0)

    for a in range(0, len(todo), args.batch_size):
        batch = todo[a:a + args.batch_size]
        if not batch:
            break
        t0 = time.time()
        vals = Parallel(n_jobs=args.jobs, batch_size=1, backend="loky")(
            delayed(one)(r) for r in batch
        )
        new = pd.DataFrame([row for rows in vals for row in rows])
        old = pd.concat([old, new], ignore_index=True) if len(old) else new
        key = ["rep_index", "C_delta", "structure"]
        old = old.sort_values(["rep_index", "C_delta"]).drop_duplicates(key, keep="last")
        old.to_csv(raw_path, index=False)
        summarize(old).to_csv(sum_path, index=False)
        done = sum(complete(r) for r in range(target))
        print(
            f"saved reps {batch[0]}..{batch[-1]}; complete={done}/{target}; "
            f"wall={time.time()-t0:.1f}s; summary={sum_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()

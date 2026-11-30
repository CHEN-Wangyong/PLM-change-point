#!/usr/bin/env python3
"""Dependence sensitivity for the frozen v106 semiparametric simulation.

Fixed design:
    scenario = S2
    n = 200
    p = 100
    tau0 = 0.50
    standardized t5 innovations
    original S2 smooth time-varying covariance Q_t
    original S2 smooth nuisance and heteroskedasticity

Only rho_x changes.

Formal rho grid:
    rho_x = 0.00, 0.35, 0.60

The original S2 experiment already provides rho_x=0.35, so normally only
rho_x=0.00 and rho_x=0.60 need to be run.

Formal signals:
    C_delta = 0, 2, 3, 4, 5, 6, 7, 8

Outputs:
    results/dependence_grid/rho0p00_raw.csv
    results/dependence_grid/rho0p00_summary.csv
    results/dependence_grid/rho0p60_raw.csv
    results/dependence_grid/rho0p60_summary.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Outer Monte Carlo parallelism only.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import semiparametric_runner as frozen_runner
from dgp_dependence_sensitivity import generate_semiparametric_dataset_rho


# ---------------------------------------------------------------------------
# Frozen formal design
# ---------------------------------------------------------------------------
SCENARIO = "S2"
N = 200
P = 100
TAU0 = 0.50

SIGNALS = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)

MC_DEFAULT = 500
B_DEFAULT = 500
R_DEFAULT = 5

RHO_CHOICES = (0.0, 0.35, 0.60)

# Same seed base for rho=0 and rho=0.60 so that the underlying Gaussian
# innovations, z values, and t5 innovations are paired across dependence levels.
SEED_BASE = 8_300_000


def rho_tag(rho: float) -> str:
    return f"rho{rho:.2f}".replace(".", "p")


def summarize(df: pd.DataFrame, rho: float) -> pd.DataFrame:
    rows = []

    for C, allg in df.groupby("C_delta", sort=True):
        g = allg[allg["failed"] == 0].copy()

        attempts = int(allg["rep_index"].nunique())
        reps = int(g["rep_index"].nunique()) if len(g) else 0
        failures = int((allg["failed"] == 1).sum())

        if len(g):
            q = float(g["reject"].mean())
            mcse = float(np.sqrt(q * (1.0 - q) / len(g)))
        else:
            q = np.nan
            mcse = np.nan

        row = {
            "scenario": SCENARIO,
            "rho_x": float(rho),
            "n": N,
            "p": P,
            "tau0": TAU0,
            "C_delta": float(C),
            "delta": float(g["delta"].iloc[0]) if len(g) else np.nan,
            "metric": "size" if float(C) == 0.0 else "power",
            "attempts": attempts,
            "reps": reps,
            "failures": failures,
            "rejection": q,
            "mcse": mcse,
            "median_runtime_sec": (
                float(g["runtime"].median()) if len(g) else np.nan
            ),
            "eta_boundary_rate": (
                float(g["eta_boundary"].mean())
                if len(g) and "eta_boundary" in g.columns
                else np.nan
            ),
            "omega_mse": (
                float(g["omega_mse"].mean())
                if len(g) and "omega_mse" in g.columns
                else np.nan
            ),
            "muX_mse": (
                float(g["muX_mse"].mean())
                if len(g) and "muX_mse" in g.columns
                else np.nan
            ),
            "muY_mse": (
                float(g["muY_mse"].mean())
                if len(g) and "muY_mse" in g.columns
                else np.nan
            ),
        }

        if float(C) > 0.0 and len(g):
            loc = g["locerr"].astype(float)
            row.update({
                "median_locerr": float(loc.median()),
                "q90_locerr": float(loc.quantile(0.90)),
                "median_abs_tau_error": float((loc / N).median()),
                "q90_abs_tau_error": float((loc / N).quantile(0.90)),
            })

            gr = g[g["reject"] == 1].copy()
            if len(gr):
                loc_r = gr["locerr"].astype(float)
                row.update({
                    "median_locerr_rejected": float(loc_r.median()),
                    "q90_locerr_rejected": float(loc_r.quantile(0.90)),
                    "median_abs_tau_error_rejected": float(
                        (loc_r / N).median()
                    ),
                    "q90_abs_tau_error_rejected": float(
                        (loc_r / N).quantile(0.90)
                    ),
                    "prob_abs_tau_error_le_005_rejected": float(
                        ((loc_r / N) <= 0.05).mean()
                    ),
                })
            else:
                row.update({
                    "median_locerr_rejected": np.nan,
                    "q90_locerr_rejected": np.nan,
                    "median_abs_tau_error_rejected": np.nan,
                    "q90_abs_tau_error_rejected": np.nan,
                    "prob_abs_tau_error_le_005_rejected": np.nan,
                })
        else:
            row.update({
                "median_locerr": np.nan,
                "q90_locerr": np.nan,
                "median_abs_tau_error": np.nan,
                "q90_abs_tau_error": np.nan,
                "median_locerr_rejected": np.nan,
                "q90_locerr_rejected": np.nan,
                "median_abs_tau_error_rejected": np.nan,
                "q90_abs_tau_error_rejected": np.nan,
                "prob_abs_tau_error_le_005_rejected": np.nan,
            })

        rows.append(row)

    return pd.DataFrame(rows).sort_values("C_delta").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run one v106 dependence-sensitivity rho cell."
    )

    ap.add_argument(
        "--rho",
        type=float,
        required=True,
        choices=RHO_CHOICES,
        help=(
            "Temporal dependence rho_x. Normally run only 0.0 and 0.60; "
            "rho=0.35 is already available from the original S2 experiment."
        ),
    )

    ap.add_argument("--jobs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--reps", type=int, default=MC_DEFAULT)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--R", type=int, default=R_DEFAULT)

    ap.add_argument(
        "--max-new",
        type=int,
        default=None,
        help=(
            "Run at most this many unfinished replication indices. "
            "Use --max-new 10 for a smoke run."
        ),
    )

    ap.add_argument(
        "--outdir",
        default=str(ROOT / "results" / "dependence_grid"),
    )

    args = ap.parse_args()

    rho = float(args.rho)
    tag = rho_tag(rho)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    raw_path = outdir / f"{tag}_raw.csv"
    summary_path = outdir / f"{tag}_summary.csv"

    old = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()

    if len(old) and "C_delta" in old.columns:
        old = old[old["C_delta"] != 1.0].copy()

    needed_C = set(SIGNALS)

    def complete(rep: int) -> bool:
        if len(old) == 0:
            return False

        h = old[
            (old["rep_index"] == rep)
            & (np.isclose(old["rho_design"].astype(float), rho))
        ]

        observed = set(map(float, h["C_delta"].tolist()))
        return needed_C.issubset(observed)

    target = int(args.reps)
    todo_all = [rep for rep in range(target) if not complete(rep)]
    todo = list(todo_all)

    if args.max_new is not None:
        todo = todo[: int(args.max_new)]

    conditions = [(C, "main") for C in SIGNALS]

    def one(rep: int):
        # Patch only the data-generator symbol used by the frozen runner.
        # The statistical pipeline itself remains unchanged.
        def _generate(**kwargs):
            return generate_semiparametric_dataset_rho(
                **kwargs,
                rho_x=rho,
            )

        frozen_runner.generate_semiparametric_dataset = _generate

        rows = frozen_runner.run_conditions(
            seed=SEED_BASE + rep,
            scenario=SCENARIO,
            conditions=conditions,
            n=N,
            p=P,
            tau0=TAU0,
            R=args.R,
            Bboot=args.B,
            inner_jobs=1,
            mean_jobs=1,
        )

        for row in rows:
            row["rep_index"] = int(rep)
            row["rho_design"] = float(rho)

            if row.get("failed", 1) == 0:
                row["tau_hat"] = float(row["khat"]) / float(N)

                if float(row["C_delta"]) > 0.0:
                    row["abs_tau_error"] = (
                        abs(float(row["khat"]) - float(row["k0"])) / float(N)
                    )
                else:
                    row["abs_tau_error"] = np.nan
            else:
                row["tau_hat"] = np.nan
                row["abs_tau_error"] = np.nan

        return rows

    print(
        "v106 dependence sensitivity\n"
        f"  rho_x = {rho:.2f}\n"
        f"  S2, n={N}, p={P}, tau0={TAU0}\n"
        f"  error = standardized t5\n"
        f"  C_delta = {SIGNALS}\n"
        f"  target reps = {target}, B={args.B}, R={args.R}\n"
        f"  jobs={args.jobs}, batch_size={args.batch_size}\n"
        f"  already complete = {target - len(todo_all)}/{target}\n"
        f"  this invocation will run = {len(todo)} replications",
        flush=True,
    )

    if not todo:
        print("Nothing to run. This rho cell is already complete.", flush=True)
        if len(old):
            summarize(old, rho).to_csv(summary_path, index=False)
        return

    for a in range(0, len(todo), int(args.batch_size)):
        batch = todo[a : a + int(args.batch_size)]
        if not batch:
            break

        t0 = time.time()

        vals = Parallel(
            n_jobs=int(args.jobs),
            batch_size=1,
            backend="loky",
        )(
            delayed(one)(rep)
            for rep in batch
        )

        new = pd.DataFrame(
            [row for rows in vals for row in rows]
        )

        old = (
            pd.concat([old, new], ignore_index=True)
            if len(old)
            else new
        )

        key = [
            "rho_design",
            "rep_index",
            "C_delta",
            "structure",
        ]

        old = (
            old.sort_values(["rep_index", "C_delta"])
            .drop_duplicates(key, keep="last")
        )

        old = old[old["C_delta"] != 1.0].copy()

        old.to_csv(raw_path, index=False)
        summarize(old, rho).to_csv(summary_path, index=False)

        # Count from the in-memory dataframe just written.
        completed = 0
        for rep in range(target):
            h = old[
                (old["rep_index"] == rep)
                & (np.isclose(old["rho_design"].astype(float), rho))
            ]
            if needed_C.issubset(set(map(float, h["C_delta"].tolist()))):
                completed += 1

        print(
            f"[rho={rho:.2f}] reps {batch[0]}..{batch[-1]} saved; "
            f"completed={completed}/{target}; "
            f"wall={time.time() - t0:.1f}s",
            flush=True,
        )

    print(
        f"\nCompleted output:\n  {raw_path}\n  {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

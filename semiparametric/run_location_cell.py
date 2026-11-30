#!/usr/bin/env python3
"""Run ONE (DGP, change location) cell for the v106 location study.

Formal location grid: n=200, p=100, tau0 in {0.25,0.50,0.75}, DGP in
{S1,S2,S3}, C_delta=0,2,3,...,8.  By default this script runs C_delta=1,...,8 only.
The null (C_delta=0) does not possess a true change location, so its size should
be taken once from the n=200,p=100 np-grid cell for the same DGP and reused in
all three location rows.  Use --include-null only for a diagnostic rerun.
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

SCENARIO_CODE = {"S1": 1, "S2": 2, "S3": 3}
ALLOWED_TAU = (0.25, 0.50, 0.75)


def tau_tag(tau: float) -> str:
    return f"{tau:.2f}".replace(".", "p")


def seed_base(scenario: str, tau0: float) -> int:
    return 300_000_000 + SCENARIO_CODE[scenario] * 20_000_000 + int(round(100 * tau0)) * 100_000


def enrich(rows, rep: int, n: int, p: int, scenario: str, tau0: float):
    for row in rows:
        C = float(row["C_delta"])
        row["rep_index"] = int(rep)
        row["experiment"] = "location_grid"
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
            "n": 200,
            "p": 100,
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
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["S1", "S2", "S3"], required=True)
    ap.add_argument("--tau0", type=float, required=True)
    ap.add_argument("--include-null", action="store_true",
                    help="diagnostic only; formally C=0 is reused from n=200,p=100 np-grid")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results" / "location_grid"))
    args = ap.parse_args()

    if not any(abs(args.tau0 - x) < 1e-12 for x in ALLOWED_TAU):
        raise ValueError(f"formal tau0 grid is {ALLOWED_TAU}")

    Cs = [0, 2, 3, 4, 5, 6, 7, 8] if args.include_null else [2, 3, 4, 5, 6, 7, 8]
    conditions = [(float(C), "main") for C in Cs]
    needed = set(map(float, Cs))
    target = int(args.reps)
    n, p = 200, 100

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = tau_tag(args.tau0)
    raw_path = outdir / f"{args.scenario}_tau{tag}_raw.csv"
    sum_path = outdir / f"{args.scenario}_tau{tag}_summary.csv"
    old = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    base = seed_base(args.scenario, args.tau0)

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
        f"v106 location cell: scenario={args.scenario}, tau0={args.tau0}, "
        f"n=200, p=100, C_delta={Cs[0]}..8, reps={target}, B={args.B}, "
        f"jobs={args.jobs}; remaining={len(todo)}",
        flush=True,
    )

    def one(rep: int):
        rows = run_conditions(
            seed=base + rep,
            scenario=args.scenario,
            conditions=conditions,
            n=n,
            p=p,
            tau0=args.tau0,
            R=args.R,
            Bboot=args.B,
            inner_jobs=1,
            mean_jobs=1,
        )
        return enrich(rows, rep, n, p, args.scenario, args.tau0)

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
        old = old.sort_values(["rep_index", "C_delta"]).drop_duplicates(
            ["rep_index", "C_delta", "structure"], keep="last"
        )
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

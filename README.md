# Change-Point Inference in High-Dimensional Partially Linear Models with Nonstationary Nuisance Components

Replication materials for the manuscript by **Wangyong Chen and Yao Hu** (Guizhou University). These materials correspond to the manuscript's Section 6 and supplementary Appendix B, as of submission draft v223. The experiments use synthetic data; no external or confidential data are required.

## Repository layout

| Path | Purpose |
| --- | --- |
| `semiparametric/` | Original data generators, estimation/test implementation, main simulation and sensitivity/timing drivers |
| `comparison_horvath/` | Original Python implementations for the proposed method and the Horváth et al. (2024) comparison; paired linear DGP and software tests |
| `comparison_liu/` | Original independent Python reconstruction of the Liu et al. (2026) Bootstrap-II test and comparison driver |
| `archived_results/` | Original replication-level CSVs from the formal experiments and comparison configurations, retained without altering the saved records |
| `reported_results/` | Summary CSVs calculated from the archived data using the metrics in the current manuscript |
| `reference_figures/` | The six exact PDF figure files from manuscript v223 |
| `reproduce.py` | Recompute all reported summaries and regenerate six figures from archived or newly simulated results |
| `run_simulations.py` | Run the original simulation drivers with the formal settings |
| `requirements.txt` | Python dependencies |
| `requirements-tested.txt` | Versions used for the packaging tests |
| `SHA256SUMS` | File-integrity manifest |

The original estimator modules (`v103_core.py`, `semiparametric_runner.py`, `dgp_semiparametric.py`) appear in both the semiparametric and Horváth comparison directories intentionally. The copies are byte-identical; retaining them keeps each original experiment self-contained. The two linear comparison directories also contain byte-identical copies of `common_dgp.py`.

## Installation

Use Python in a virtual environment on Linux or macOS. The Horváth Brownian-bridge cache uses POSIX file locking (`fcntl`), so use WSL on Windows.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The packaging checks were run under Python 3.13.5 with the versions in `requirements-tested.txt`. These are not a record of the original simulation environment (which was not supplied). To use the checked dependency versions, install `requirements-tested.txt` instead; Python 3.13 is recommended for that exact set. Floating-point differences, solver versions and hardware may affect a fresh simulation or timing study.

## Reproduce the reported numerical results from the saved outputs

From the repository root:

```sh
python reproduce.py
```

This command reads the original CSVs, verifies the reported grids and replication counts, checks that the three linear methods share the same observation identifiers and seeds, and writes figures and summaries to `reproduced/` without modifying the original data. It does not refit the estimators or perform any new Monte Carlo simulation. The figures have the same numerical definitions and panel layout as the manuscript; the plotting implementation was reconstructed during packaging, so the regenerated appearance is not guaranteed to be pixel-identical to the original PDFs. The exact manuscript figures are retained separately in `reference_figures/`.

| Manuscript result | Regenerated file(s) in `reproduced/` |
| --- | --- |
| Figure 1: PLM size and power | `semiparametric_rejection.pdf`, `semiparametric_rejection.csv` |
| Figure 2: PLM localization | `localization_performance.pdf`, `location_by_n.csv`, `location_by_tau.csv` |
| Figure 3: linear-model size and power | `linear_rejection_size_power.pdf`, `linear_comparison.csv` |
| Figure 4: linear-model localization | `linear_mean_localization.pdf`, `linear_comparison.csv` |
| Appendix B: error and dependence sensitivity | `error_dependence_rejection.pdf`, `error_rejection.csv`, `dependence_rejection.csv` |
| Appendix B: location rejection table | `location_rejection_table.csv` |
| Appendix B: runtime | `runtime_scalability.pdf`, `runtime_summary.csv` |

For a Monte Carlo cell, rejection probability is the mean of the rejection indicators. For positive signals, localization error is `abs(khat - k0) / n`, averaged over **all** replications, not only rejected replications. Null localization is undefined. The table uses the central experiment's null size for all three change locations. Sensitivity plots reuse the S2 main experiment for standardized t5 errors and for rho=0.35, as in the manuscript.

The formal signal grid is `0,2,3,4,5,6,7,8`. Some original main-grid CSVs also contain extra records at signal 1 (9,010 records in total). They are preserved for provenance but excluded from the reported results by `reproduce.py`. Historical summary files that used a different localization metric were omitted from the public package; the original simulation drivers may still produce those legacy summaries, so use `reproduce.py` for the manuscript's statistics.

## Run new simulations

A full experiment can be computationally demanding. Start with the existing outputs, or check the command list without running anything:

```sh
python run_simulations.py --study all --dry-run
```

To run the formal experiments, select one study at a time:

```sh
python run_simulations.py --study main --jobs 4
python run_simulations.py --study location --jobs 4
python run_simulations.py --study error --jobs 4
python run_simulations.py --study dependence --jobs 4
python run_simulations.py --study runtime
python run_simulations.py --study horvath --jobs 4
python run_simulations.py --study liu --jobs 4
```

Outputs are stored under `runs/`, separate from the archived records. Worker count is a computational setting; choose it according to available memory and CPU resources. For the timing study, the original sequential driver is used. The formal settings are:

| Study | Grid | Replications and calibration |
| --- | --- | --- |
| Main PLM | n=150,200,300,400; p=50,100,200; S1–S3; tau=0.5 | 500; B=500; R=5 |
| Location | n=200, p=100; S1–S3; tau=0.25,0.75; positive signals | 500; B=500; R=5 |
| Error | S2, n=200, p=100; normal, t3, contaminated normal | 500; B=500; R=5 |
| Dependence | S2, n=200, p=100; rho=0,0.60 | 500; B=500; R=5 |
| Runtime | S2, n and p as main grid; signal=5 | 30; B=500; R=5 |
| Horváth vs proposed | n=200,300; p=100; rho=0,0.35,0.60 | 500; 10,000 Brownian bridges on grid 1,000; proposed B=500 |
| Liu | Same linear grid and DGP | 500; Bootstrap-II B=100; nodewise and segmentwise constants both 1 |

Once all formal runs finish, use:

```sh
python reproduce.py --input runs --out reproduced_fresh
```

Original drivers support resuming with the same settings and output directory. Do not mix pilot settings or modified code with formal results. For a quick demonstration (not a formal experiment), use a separate directory:

```sh
python semiparametric/run_np_grid_cell.py --n 80 --p 10 --scenario S2 --reps 1 --B 19 --R 2 --jobs 1 --batch-size 1 --outdir runs/smoke
```

## Verification and interpretation

- The original proposed-method and comparator Python sources have been preserved byte-for-byte. No change was made to their statistical algorithms, seed formulas, tuning, or formal designs.
- The independent comparator implementations are not the original authors' official software. In particular, the Liu Bootstrap-II reconstruction uses the penalty constants specified in our Appendix A; those constants are implementation choices.
- Formal archived results have been checked for completeness and alignment. All 72 entries of the location-rejection table match the manuscript; the reported linear size values and localization findings checked against the text agree with the archived output.
- The original main-grid, location, sensitivity and runtime summaries were checked against the recomputed statistics before removing redundant summary files. All reported rejection rates and mean timing values checked agree.
- Software tests: `cd comparison_horvath && python verify_setup.py && python -m pytest -q` (12 tests passed during packaging). A small proposed-method run and a small direct Liu statistic run also passed. These tests are not a new execution of the complete formal Monte Carlo study.
- `SHA256SUMS` can be checked from the repository root using `sha256sum -c SHA256SUMS` (Linux) or `shasum -a 256 -c SHA256SUMS` (macOS).
- The original machine and exact package versions used to generate the archived timing values were not supplied; new timing results are machine-dependent.

## Citation and contact

Chen, W. and Hu, Y. (2026). *Change-Point Inference in High-Dimensional Partially Linear Models with Nonstationary Nuisance Components*. Manuscript.

Corresponding author: Yao Hu (yhu1@gzu.edu.cn).

This is a pre-publication research replication package. No journal DOI or publication acceptance is implied.

## License

Copyright (c) 2026 Wangyong Chen and Yao Hu.

Original materials in this repository are made available under the [Academic Research License](LICENSE) for non-commercial academic research, educational purposes, and reproducibility studies. Retain the copyright and license notices and cite the associated manuscript when using these materials in research outputs.

Commercial use, commercial redistribution, and redistribution of modified versions require prior written permission from the relevant copyright holders. Third-party software and materials remain subject to their respective licenses.

For permissions beyond this license, please contact the corresponding author.

# MPC-Depression-Control

Companion code and simulation outputs for **Computational trade-offs in capacity-constrained predictive control: Independently calibrated nominal and robust MPC in a depression population model** (Seyedehzahra Paylakhi and Robbee Wedow).

The seven-compartment model is adapted from Nivetha et al., Scientific Reports (2025), https://doi.org/10.1038/s41598-025-90357-w. All scenarios are synthetic. Capacity limits are hypothetical normalized model thresholds, not measured clinical capacities.

## Environment

Python 3.11.7, NumPy 1.26.4 and SciPy 1.11.4 were documented on Purdue Negishi. The historical pandas and Matplotlib versions were not recorded in the supplied environment report; compatible ranges are provided. For comparable timing, use a dedicated compute allocation and record the actual hardware and thread configuration.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Reproduce the experiments

Run from the repository root. The following commands use fresh output directories under `reproduction/`, preserving the included historical CSV and JSON files. Full experiments are computationally expensive. The baseline uses 10 closed-loop scenarios and 200 open-loop scenarios; the separate extension uses 100 scenarios per uncertainty level.

```bash
python run_baseline.py --n-test 10 --open-loop-test 200 --out reproduction/paper_results
python run_mpc_depression_extensions.py --full --out reproduction/paper_results_extensions_full
python run_mpc_calibrated_margin.py --full --extensions-dir reproduction/paper_results_extensions_full --out reproduction/paper_results_calibrated_margin
python run_mpc_robust_margin_calibration.py --extensions-dir reproduction/paper_results_extensions_full --margin-dir reproduction/paper_results_calibrated_margin --out reproduction/paper_results_robust_margin_calibration
python run_mpc_robust_scenario_calibration.py --extensions-dir reproduction/paper_results_extensions_full --margin-dir reproduction/paper_results_calibrated_margin --out reproduction/paper_results_robust_calibration
python run_mpc_lambda_closed_loop_sensitivity.py --n 100 --extensions-dir reproduction/paper_results_extensions_full --out reproduction/paper_results_lambda_sensitivity
python validate_mpc_normalization.py --out reproduction/normalization_validation
python run_mpc_numerical_convergence.py --extensions-dir reproduction/paper_results_extensions_full --robust-dir reproduction/paper_results_robust_margin_calibration --out reproduction/paper_results_numerical_convergence
python analyze_mpc_exceedance_severity.py --margin-dir reproduction/paper_results_calibrated_margin --out reproduction/paper_results_severity_analysis
python update_mpc_figures_3_4_5.py --root reproduction
```

The numerical refinement script checks that the reproduced calibration selects the published limits before proceeding. Use `--resume` only with compatible configurations and complete checkpoints from the same run. The included historical outputs omit checkpoints and logs; they are for inspection and figure regeneration, not resumption. The original baseline and numerical refinement scripts are preserved byte-for-byte because archived configurations record their SHA-256 fingerprints. Use `run_baseline.py` to avoid the baseline's historical absolute default output path.

## Regenerate figures from archived outputs

```bash
python run_baseline.py --figures-only
python run_mpc_depression_extensions.py --figures-only --out paper_results_extensions_full
python update_mpc_figures_3_4_5.py
python analyze_mpc_exceedance_severity.py --out regenerated_severity
python summarize_four_controllers.py
```

The first two commands regenerate figures in their corresponding result directories. The third regenerates manuscript Figures 3–5. Figure 6 and Supplementary Figure S7 are produced by the robust margin and numerical refinement experiments, respectively; archived figure files are included. The additional summary script exports four-controller tolerance and severity tables and Supplementary Figure S4 from the archived matched runs.

## Experiment mapping

| Script | Purpose |
| --- | --- |
| run_mpc_depression_paper.py | Model, objective, SLSQP, RK4/DOP853, baseline experiments; Figure 1 and Supplementary Figures S1, S5, S6 |
| run_mpc_depression_extensions.py | Uncertainty, physical-capacity, long-horizon and tolerance sensitivity; Figure 2, Supplementary Figures S2–S3 |
| run_mpc_calibrated_margin.py | Independent nominal calibration and post-hoc nominal frontier |
| run_mpc_robust_margin_calibration.py | Independent robust calibration, matched four-controller results and paired bootstrap; Figure 6 |
| run_mpc_robust_scenario_calibration.py | Exploratory 5/11/21 design-scenario count calibration |
| analyze_mpc_exceedance_severity.py | Original three-controller severity analysis and paired bootstrap |
| update_mpc_figures_3_4_5.py | Final four-controller Figures 3–5 |
| run_mpc_lambda_closed_loop_sensitivity.py | Recruitment scaling, 100 scenarios per controller and assumption |
| validate_mpc_normalization.py | Uncontrolled normalization and scale-equivalence checks |
| run_mpc_numerical_convergence.py | Numerical refinement, 20 matched scenarios; Supplementary Figure S7 and Table S9 |
| summarize_four_controllers.py | Additional archived-output summary and Supplementary Figure S4 |

## Protocol

Prediction and simulation horizons: 12 months for the main comparison; six-month feedback; 11 robust design scenarios. Both margin calibrations use 100 scenarios (seed 20270223), 12 candidate limits and a 5% empirical exceedance target. The selected limits are 0.023850 and 0.023950 for nominal and robust MPC, respectively. The common reference is 0.024, physical threshold 0.0245 and classification tolerance 1e-6. Severity is the positive departure without tolerance. The extension design and test seeds depend on uncertainty magnitude; at ±20% they are 714300 and 20272101, distinct from the baseline seeds 42 and 20261120. The scenario-count experiment uses a separate calibration seed 20270317. Numerical refinement holds margins fixed and compares (1,9), (2,33), (4,65) RK4 substeps and within-month sample counts.

## Archived results

CSV and JSON outputs are organized by experiment. The original full-precision scenario-count archive was not available. Rounded peak and burden values for all 300 calibration runs were recovered from the historical terminal log and are labeled accordingly. Its script is included for full regeneration. No clinical or participant-level data are included. Timing values are historical measurements and will vary on other machines.

## Manuscript navigation

See [RESULT_INDEX.md](RESULT_INDEX.md) for every numbered figure and table, and [UPLOAD_ORDER.md](UPLOAD_ORDER.md) for the recommended upload sequence.

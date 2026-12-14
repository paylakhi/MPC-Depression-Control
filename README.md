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

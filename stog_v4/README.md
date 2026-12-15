# Timing Changes the Winner: reproducibility package (v4)

Code, frozen protocol definitions, result tables, figure source data, and Lean 4
sources for the manuscript

**Timing Changes the Winner: A Feedback-Causal Evaluation of Adaptive Forecast Mixtures**
Yong Qin (Dongguan University of Technology) and Xuwen Qin (The University of Melbourne)

The manuscript sources are under `manuscript/` (`main_v4.tex`, `supplement_v4.tex`,
`abstract_v4.tex`, `results_text_v4.tex`, `si_tables_v4.tex`, `references_v4.bib`).
The compiled PDFs are `manuscript/build_v4/main_v4.pdf` and
`manuscript/build_v4/supplement_v4.pdf`.

## Contents

| Path | Content |
|---|---|
| `experiments/` | Experiment and analysis scripts for the electricity-price study, the three-series cross-domain check, and the follow-up diagnostics |
| `experiments/CAUSAL_PROTOCOL.md` | Frozen timing and analysis rules for the two feedback-causal protocols |
| `experiments/results/anchor_router_v3/` | Static router metrics for five seeds and five markets, frozen configurations, and paired intervals |
| `experiments/results/causal_protocols/` | 650-row metrics table (2 protocols x 5 markets x 5 seeds x 13 methods), 110 paired intervals, concentration and switching diagnostics, validated configuration records |
| `experiments/results/cross_domain/` | 360-row metrics table (3 series x 2 protocols x 5 seeds x 12 methods), 18 paired intervals, configurations, and the linear adaptation diagnostic |
| `experiments/results/v4_extension/` | Fixed-cadence delay scan (875 rows, 105 intervals, 175 configuration records), validation grid (2,000 rows), validation summary (50), bounded-transform statistics (50), taxonomy (50), seed dispersion (130), Hedge stability (10), router precondition (10), Holm tests (20), block-length sensitivity (160), cross-domain anchor audit (210), daily-recalibrated LEAR (10), price parameter adaptation (10), exogenous audit (5), validation curve (80) |
| `figures/` | Figures 1-7 in PDF, SVG, and 400-dpi PNG, `figure_manifest.json`, and one CSV per source-data panel |
| `manuscript/` | LaTeX sources, generated fragments, bibliography, and compiled main text and supplement |
| `proofs/` | `AnchoredRegret.lean` and its axiom audit |
| `checks/` | Build logs, unit-test log, analysis run logs, Lean compilation and axiom logs, and the consistency summary |
| `prediction_pipeline/` | Scripts that fit the base experts and statistical pool members on the price data and save per-origin forecasts |

## Environment

- Python 3.14.8, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0,
  matplotlib 3.11.2, torch 2.15.0 with CUDA 13.4. The neural experts in
  `prediction_pipeline/` were trained on one NVIDIA RTX 4080 SUPER (16 GB).
- Lean 4 toolchain `leanprover/lean4:v4.35.0-rc3` with Mathlib at commit
  `c20717e` for `proofs/AnchoredRegret.lean`.
- LaTeX: Tectonic 0.16.9, compiled from `manuscript/main_v4.tex` and
  `manuscript/supplement_v4.tex`.

## Directory layout expected by the scripts

The scripts resolve their own location, so the name of the package folder does
not matter. They expect a workspace with an `Experiments/` folder next to the
package folder:

```
workspace/
  Experiments/
    dataset/epf/{NP,PJM,BE,FR,DE}.csv
    dataset/Long-term multivariate dataset/{ETT-small/ETTm1.csv, weather/weather.csv, traffic/traffic.csv}
    results/preds_v3/               # cached forecasts (about 0.8 GB, not stored here)
  stog_v4/                          # copy of this folder
```

To set up the workspace:

```bash
git clone https://github.com/mmcqinyong-github/STOG-v4.git
mkdir -p stog-workspace/Experiments/results
cp -r STOG-v4/stog_v4 stog-workspace/stog_v4
```

The public price data (Lago et al., 2021) go to `Experiments/dataset/epf/`, and
the ETTm1, Weather, and Traffic files to
`Experiments/dataset/Long-term multivariate dataset/`.

## Building the forecast cache

`prediction_pipeline/` reads `./dataset/epf/` and writes `./results/preds_v3/`.
Place or link the five price CSV files at `prediction_pipeline/dataset/epf/` and
run, from `prediction_pipeline/`:

```bash
python run_statistical_baselines.py          # MSTL, LEAR, naive24
python run_preds.py --time-budget 1e9        # 19 neural experts, 5 seeds, resume-capable
cp -r results/preds_v3 ../../Experiments/results/
```

`run_preds.py` trains 19 neural experts for five seeds and five markets, which
gives 495 forecast files. `run_statistical_baselines.py` adds `MSTL`, `LEAR`,
and `naive24` files for each market, and `run_preds.py` writes window metadata
and the twelve router statistics. The compressed per-origin arrays are rebuilt
by these commands and are not stored in this repository.

## Reproducing the reported tables and figures

From `stog-workspace/stog_v4/experiments/`:

```bash
# protocol unit tests (15 tests)
python -m unittest -v test_causal_aggregation_v3 test_anchor_router_protocol test_fusion_baselines

# static router, fusion baselines, then the two feedback-causal protocols
python run_anchor_router_v3.py --seeds 2021 42 3407 7 12345
python run_fusion_baselines.py --seeds 2021 42 3407 7 12345
python run_causal_protocols.py
python analyze_causal_protocols.py

# v4 follow-up analyses
python v4_router_cache.py
python v4_delay_scan.py
python v4_diagnostics.py
python v4_recalibrated_lear.py
python v4_adaptation_price.py
python v4_exogenous_audit.py

# cross-domain replication on ETTm1, Weather, and Traffic
python cross_domain_timing.py --stage all
python adaptation_diagnostic.py

# numeric LaTeX fragments and all seven figures
python manuscript_numbers_v4.py
python make_v4_figure_data.py
python plot_figures_v4.py
```

`run_fusion_baselines.py` fits the static TimeFuse-lite comparator whose
per-origin errors are read by `run_causal_protocols.py`. `v4_router_cache.py`
recreates the frozen router outputs used by the validation, taxonomy, and Hedge
diagnostics. `manuscript_numbers_v4.py` reads the validated result files and
checks the consistency conditions behind every number quoted in the text.
`make_v4_figure_data.py` and `plot_figures_v4.py` write the source-data CSV
files before drawing. `checks/` stores the logs of these runs for the reported
results.

## Main result files

- `experiments/results/causal_protocols/causal_metrics.csv`: 2 protocols x 5 markets x 5 seeds x 13 methods.
- `experiments/results/causal_protocols/paired_block_bootstrap.csv`: 110 paired intervals.
- `experiments/results/causal_protocols/aggregation_diagnostics.csv`: effective-expert count and switching diagnostics.
- `experiments/results/anchor_router_v3/anchor_router_metrics_all_seeds.csv`: static router and anchor metrics for all seeds.
- `experiments/results/cross_domain/cross_domain_metrics.csv`: 3 series x 2 protocols x 5 seeds x 12 methods.
- `experiments/results/cross_domain/intervals.csv`: 18 paired intervals.
- `experiments/results/cross_domain/adaptation_diagnostic.csv`: frozen versus online ridge backbone.
- `experiments/results/v4_extension/delay_scan_metrics.csv`: 7 delays (1, 2, 3, 5, 7, 14, 24) x 5 markets x 5 seeds x 5 methods, with `delay_scan_intervals.csv` and `delay_scan_configs.json`.
- `experiments/results/v4_extension/validation_grid.csv`, `validation_sensitivity_summary.csv`: validation surfaces and selection outcomes for 50 market-protocol-seed units.
- `experiments/results/v4_extension/holm_tests.csv`: family-wise adjusted tests for the primary and secondary families.
- `experiments/results/v4_extension/block_sensitivity.csv`: interval zero-exclusion under four block lengths for four comparisons.
- `experiments/results/v4_extension/cross_domain_anchor_audit.csv`: validation-to-test anchor regret for the three external series.
- `experiments/results/v4_extension/taxonomy.csv`, `seed_dispersion.csv`, `bounded_transform_stats.csv`, `hedge_stability.csv`, `router_precondition.csv`, `recalibrated_lear_metrics.csv`, `adaptation_price.csv`, `exogenous_audit.csv`.

## Lean 4 development

`proofs/AnchoredRegret.lean` proves the one-step potential inequality and the
static-expert regret bound for bounded losses with arbitrary positive priors.
`proofs/AnchoredRegret_Audit.lean` prints the axioms of the five main
declarations; the recorded output in `checks/lean_axioms.log` is
`[propext, Classical.choice, Quot.sound]` for each, with no `sorryAx`. To check,
place both files in a Lean 4 project that depends on Mathlib at commit
`c20717e` and run `lake env lean AnchoredRegret_Audit.lean`. The same Lean files
are in `https://github.com/mmcqinyong-github/STOG-lean4-v4`.

## License

MIT, see `LICENSE`.

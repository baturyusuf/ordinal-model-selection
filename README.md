# Ordinal model selection with certified endpoint recall: code and results

Code, sealed protocols and derived results for the paper *Protecting the extreme categories in ordinal
model selection: criteria, class weighting and certified endpoint recall*: which criterion should
choose the model in tabular ordinal classification, what class weighting does to the endpoint
categories, and how to certify a floor on the recall of the two endpoint categories.

The repository holds no data. Every source is public; the scripts download or read the original files
and record their SHA-256 hashes, and the derived tables, splits and stored predictions stay outside the
repository (`local/`, see `.gitignore`).

## Quick start

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt        (Windows: .venv\Scripts\pip install -r requirements.txt)
    .venv/bin/python tools/make_paper_numbers.py paper_numbers
    .venv/bin/python tools/verify_freeze.py

The first script regenerates every number, table and figure of the paper that comes from this
repository (stage 6, the certified rules and their comparisons) from the derived results in the `out/`
folders, without data or model fits; its output is identical to the files of the submitted manuscript.
The second checks the sealed and registered files against their hash records. Rerunning the analyses
from the original data is described under *Reproducing the results*.

## Data

No data are stored here. The sources are public and are obtained from their distributors:

- stage 6 (nine sources): `stage3c/fetch_3c.py` downloads the files listed with their URLs and SHA-256
  hashes in `stage3c/RAW_MANIFEST_3C.json` (terms in Section 1.2 of `stage3c/PROTOCOL_3C.md`); the
  MEPS and NHAMCS files are used under the data use agreements of their distributors;
- stages 1–5: the loaders of the original study (below) read the UCI files, the NCHS files of NHANES and NHIS and the Vanderbilt copy of SUPPORT2; the
  Sushi and MovieLens-100k data permit research use but not redistribution and must be requested from
  their providers.

Online Resource 1 of the paper lists every source with its licence, target, predictors and grouping.

## Terms used in the paper

The code names the selection rules by codes; the paper names them in words.

| Code | Paper |
|---|---|
| R1 | QWK selection |
| R2 | recall floor with the AMAE fallback (the criterion QWK-floor of stages 1–5) |
| R3 | recall floor with the max--min fallback ("the floor") |
| R4 | the floor on the pool augmented with prior-corrected candidates |
| R5, R6 | adaptive floor; soft constraint |
| R7 | certified floor (Proposition 5) |
| R8, R9 | certified floor on the augmented pool (exact bounds; cluster-adjusted bounds) |
| R10 | certified threshold shift, also called the certified shift or common shift (Proposition 6) |
| R11 | plug-in shift (the shift without certification) |
| R12 | certified shift of the QWK-selected candidate only, at the full level delta |
| R13 | directional certified shifts (exploratory, not reported in the paper) |
| R14q | decoupled certified shift: the certified pair with the largest inner QWK (Proposition 7) |
| R14 | decoupled certified shift with the smallest certified shifts (the variant not chosen) |
| NP | Neyman--Pearson thresholds per endpoint |
| NP-C | the same thresholds with the cluster adjustment of the certified rules ("cluster-adjusted") |
| QT | QWK-tuned shift |
| PE | per-endpoint multipliers |

A rule makes a *claim* when its selected model meets the floor on the inner (validation) predictions
or is certified; a claim *fails* when the smaller endpoint recall is below the floor on the evaluation
data (outer test fold, test set or true recall). Defaults: floor r0 = 0.2 or 1/K, delta = 0.10, grid of
shifts 0 to 4 in steps of 0.25. The *development data* are the stored stage-5 predictions; the
*confirmatory stage* is stage 6.

## Relation to the original study

Stages 1–5 of the study (criteria, weighting, robustness and validation on new sources) were run with
the code in `research/ordinal_selection_y1/` of
[baturyusuf/XAI-thesis-work-1](https://github.com/baturyusuf/XAI-thesis-work-1) at commit `8fd8fe5`.
The stage-5 protocol was pushed there in commit `66e426e` before any stage-5 model was fitted. This
repository reads the outputs of that code and never changes them. In the commands below:

- `<study dir>` is `research/ordinal_selection_y1/` at that commit; the scripts read the analysis
  outputs of stages 1–5 from its single `manuscript_*/analysis/out` folder;
- `<y1 dir>` is the same folder and `<validation_m5 dir>` its `validation_m5/` subfolder;
- `<runs dir>` holds the stored stage-5 predictions (`<study dir>/local/validation_m5/runs`), which
  `validation_m5/run.py` of the original study regenerates from the data;
- `<PO source dir>` is the source snapshot of the proportional-odds model listed with its hashes in
  `SOURCE_MANIFEST.json` of the original study, taken from
  [baturyusuf/employee-performance-with-XAI](https://github.com/baturyusuf/employee-performance-with-XAI)
  at commit `c7f7729` (not redistributed here).

## Contents

Folder names follow the order in which the analyses were run, not the stage numbers of the paper.

| Folder | Analysis | Paper | Status |
|---|---|---|---|
| `stage1/analysis/` | Why MMAE selects class-balanced candidates; brute-force check of the AMAE decision rule | Sections 3.2, 5.3 | Exploratory |
| `stage2/analysis/` | Numerical checks of the propositions on weighting and prior correction; weighting versus prior correction on the stored stage-5 predictions; random forests at small n; ties under a strong penalty | Sections 3.2, 5.6; Online Resource 1, S4 | Exploratory |
| `stage3/` | Selection rules R1–R9 (`ecs.py`), including the certified floor R7; the rules on the stored stage-5 predictions (`run_3a.py`, the development data) and in simulation (`run_3b.py`); `preview/` is the analysis of floor failures that motivated the rules | Section 5.7; Online Resource 1, S5 | Exploratory; protocol `PROTOCOL_3AB.md` sealed locally by hash (`FREEZE_3AB.json`) before the rules were evaluated |
| `stage3c/` | Stage 6 of the paper: confirmatory test of the certified rules on nine new sources | Sections 4.5, 5.8; Online Resource 1, S6 | Registered before any fit in [baturyusuf/ordinal-selection-confirmatory-test](https://github.com/baturyusuf/ordinal-selection-confirmatory-test) (tag `prereg-v1`) |
| `novelty/` | The certified threshold shift R10 and its plug-in counterpart R11 (rules in `stage3c/shift_rule.py`); the decoupled certified shift R14q (`decoupled_shift.py`); sensitivity, simulation, refitting gap, operating curve; comparison with per-endpoint Neyman–Pearson thresholds, with and without the cluster adjustment, with per-endpoint multipliers and a QWK-tuned shift; the rules at floors from 0.1 to 0.5; a simulation of the effect of refitting; fixed models with a separate calibration set | Sections 3.4–3.5, 5.7–5.8; Online Resource 1, S5, S10, S11 | Exploratory, except where the paper reports a sealed evaluation (below) |
| `tools/` | `verify_freeze.py`: checks the files against the hash records | | |

Every `out/` folder holds derived results only: decisions and metrics per task, fold and rule, and
simulation output; no row of any data source. The paper's numbers, tables and figures are generated
from these files by the `make_numbers_*.py` and `make_figure_*.py` scripts; none is typed by hand.

### Sealed and registered files

- `stage3c/PROTOCOL_3C.md`, `config_3c.json`, the loaders, runner and analysis, and `FREEZE_3C.json`:
  identical to the registered files of the confirmatory repository, whose public commit history shows
  that they were published before the first fit. `PROTOCOL_3C_DRAFT.md` is the draft that preceded
  it; the changes are listed in Section 9 of the protocol. The one deviation is described in
  `DEVIATIONS_3C.md`, and every hypothesis is reported in `RESULTS_3C.md`.
- `stage3/PROTOCOL_3AB.md` and `stage3/FREEZE_3AB.json`: protocol of the development analyses, sealed
  locally before any rule was evaluated. The rules were motivated by known results, so every result of
  these analyses is exploratory.
- `novelty/FIXED_CALIBRATION.md` and `novelty/FIXEDCAL_FREEZE.json`: design and hash record of the
  analysis with fixed models and a separate calibration set (record created 2026-12-08 15:21 UTC, before
  its fits). The analysis was designed after the stage-6 results were known and is exploratory.
- `novelty/DECOUPLED_SHIFT.md` and `novelty/DCS_FREEZE.json`: the decoupled certified shift, its
  development results and its evaluation plan (predictions D1–D5 on the stage-6 runs and F1–F3 with
  fixed models), sealed before it was evaluated on those data (record created 2026-12-08 20:32 UTC).
  `novelty/out/dcs_dev_3a.csv` was hashed with Windows line endings.

The records of the development protocol, the fixed-model analysis and the decoupled shift were
committed to the authors' private working repository before the analyses they cover. This repository
was assembled afterwards from that work, so its commit history does not show when those records were
made, and their time stamps cannot be verified independently. Only the stage-5 protocol (in the
original study) and the stage-6 protocol (in the confirmatory repository) have publicly verifiable
time stamps.

Check the files against the records:

    python tools/verify_freeze.py [--y1 <y1 dir> --m5 <validation_m5 dir>]

Files under `local/` (tables, splits) are reported as absent unless they have been regenerated.

## Reproducing the results

Python 3.13 with NumPy, pandas, SciPy, scikit-learn and joblib (versions in `stage3c/FREEZE_3C.json`);
pyreadstat for the source loaders and matplotlib for the figures.

Weighting, MMAE and the propositions:

    python stage1/analysis/mmae_mechanism.py <study dir> stage1/analysis/out
    python stage1/analysis/check_amae_bayes.py 200000
    python stage2/analysis/theory_checks.py stage2/analysis/out
    python stage2/analysis/multi_arm.py <study dir> stage2/analysis/out
    python stage2/analysis/rf_small_n.py stage2/analysis/out
    python stage2/analysis/ties_check.py <study dir> stage2/analysis/out

Selection rules on the development data and in simulation:

    python stage3/check_ecs.py
    python stage3/preview/floor_failure_preview.py <study dir> stage3/preview/out
    python stage3/run_3a.py <study dir> stage3/out3a
    python stage3/run_3b.py stage3/out3b <PO source dir> all
    python stage3/summarize_3a.py stage3/out3a
    python stage3/summarize_3b.py stage3/out3b
    python stage3/compare_rules.py stage3/out3a

Confirmatory stage (stage 6):

    python stage3c/fetch_3c.py local/stage3c/raw stage3c/RAW_MANIFEST_3C.json docs
    python stage3c/fetch_3c.py local/stage3c/raw stage3c/RAW_MANIFEST_3C.json data
    python stage3c/run_3c.py build
    python stage3c/run_3c.py split  --y1 <y1 dir> --m5 <validation_m5 dir>
    python stage3c/run_3c.py verify --y1 <y1 dir> --m5 <validation_m5 dir>
    python stage3c/run_3c.py fit    --y1 <y1 dir> --m5 <validation_m5 dir> --workers 14
    python stage3c/assemble_3c.py   --y1 <y1 dir> --m5 <validation_m5 dir>
    python stage3c/analyze_3c.py local/stage3c/runs local/stage3c/tables stage3c/out
    python stage3c/write_results_summary.py stage3c/out/results_3c.json stage3c/RESULTS_3C.md

Certified threshold shift and comparisons (on the stage-5 runs with `novelty/out/tasks_3a.csv`, and on
the stage-6 runs `local/stage3c/runs` with `stage3c/out/tasks_3c.csv`):

    python novelty/shift_dev_3a.py <runs dir> stage3/out3a novelty/out
    python novelty/shift_sens_3a.py <runs dir> novelty/out/tasks_3a.csv novelty/out/shift_sens_3a.csv
    python novelty/operating_curve.py <runs dir> <tasks csv> novelty/out/operating_curve_<3a|3c>.csv
    python novelty/refit_gap.py <runs dir> novelty/out/refit_gap_<3a|3c>.csv
    python novelty/shift_variants.py <runs dir> <tasks csv> novelty/out/shift_variants_<3a|3c>.csv
    python novelty/shift_directions.py <runs dir> <tasks csv> novelty/out/shift_directions_<3a|3c>.csv
    python novelty/compare_baselines.py <runs dir> <tasks csv> novelty/out/baselines_<3a|3c>.csv
    python novelty/np_cluster.py <runs dir> <tasks csv> novelty/out/np_cluster_<3a|3c>.csv
    python novelty/extra_baselines.py <runs dir> <tasks csv> novelty/out/extra_baselines_<3a|3c>.csv
    python novelty/floor_curve.py <runs dir> <tasks csv> novelty/out/floor_curve_<3a|3c>.csv
    python novelty/sim_np_refit.py novelty/out/sim_np_refit.csv <PO source dir> 150
    python novelty/np_conflict.py <runs dir> <tasks csv> novelty/out/np_conflict_<3a|3c>.csv
    python novelty/sim_shift.py novelty/out/sim_shift.json 2000
    python novelty/sim_shift_3b.py novelty/out <PO source dir> all
    python novelty/check_prop6.py 20000

Decoupled certified shift (development, simulation, the two evaluations and the check of the refits):

    python novelty/check_dcs.py 3000
    python novelty/dcs_eval.py <runs dir> novelty/out/tasks_3a.csv novelty/out/dcs_dev_3a.csv
    python novelty/sim_dcs.py novelty/out <PO source dir> 30 100
    python novelty/dcs_eval.py local/stage3c/runs stage3c/out/tasks_3c.csv novelty/out/dcs_conf_3c.csv
    python novelty/dcs_confirm.py novelty/out/dcs_conf_3c.csv novelty/out/dcs_confirm_3c.json
    python novelty/fixedcal_dcs.py refit --y1 <y1 dir> --m5 <validation_m5 dir> --workers 12
    python novelty/fixedcal_dcs.py verify
    python novelty/fixedcal_dcs.py analyze

Fixed models and a separate calibration set (`split` and `freeze` were run once, before the fits; the
`freeze` action rewrites the hash record):

    python novelty/fixedcal_build.py
    python novelty/fixed_calibration.py verify  --y1 <y1 dir> --m5 <validation_m5 dir>
    python novelty/fixed_calibration.py fit     --y1 <y1 dir> --m5 <validation_m5 dir> --workers 14
    python novelty/fixed_calibration.py analyze

Numbers, tables and figures of the paper (written into a manuscript folder; the scripts that need no
data can be run directly on the `out/` folders of this repository):

    python stage2/analysis/make_numbers_stage2.py stage2/analysis/out <manuscript dir>/numbers_stage2.tex
    python stage3/make_numbers_stage3.py stage3 <manuscript dir>
    python stage3c/make_numbers_3c.py stage3c/out <manuscript dir>
    python stage3c/make_figure_confirm.py novelty/out stage3c/out <manuscript dir>
    python novelty/make_numbers_novelty.py novelty/out <manuscript dir>
    python novelty/make_numbers_fixedcal.py novelty/out <manuscript dir>
    python novelty/make_numbers_npc.py novelty/out <manuscript dir>         (after make_numbers_novelty.py)
    python novelty/make_numbers_rev.py novelty/out <manuscript dir>         (after make_numbers_npc.py)
    python novelty/make_numbers_dcs.py novelty/out <manuscript dir>         (after make_numbers_rev.py and make_numbers_fixedcal.py)

The macros, tables and figures they write are identical to those of the submitted manuscript. The
numbers of stages 1–5 (`numbers.tex` and the tables and figures of those stages) come from the
original study at commit `8fd8fe5`.

## Licence

Code: MIT (see `LICENSE`). The data sources have their own terms, listed in Section 1.2 of
`stage3c/PROTOCOL_3C.md`, in Online Resource 1 of the paper and in the original study.

# Decoupled certified shift (R14): design and evaluation plan

Status: written on 2026-12-08 after development on the stored stage-5 predictions (development data) and before
any evaluation on the stage-6 sources or in the design with fixed models. This note and the code are sealed with
SHA-256 hashes in `DCS_FREEZE.json` and pushed before evaluations A and B are run. The stage-6 sources and the
fixed-model design have been used for other rules, so the evaluations are not a registered confirmatory test;
the rule, its variant and the predictions below are fixed before the rule is applied to these data.

## Motivation
The certified shift (R10) multiplies both endpoint probabilities by one factor. When only one endpoint is short
of the floor it also moves the other, which raises false alarms. Neyman-Pearson thresholds per endpoint move each
endpoint separately, but they are certified one endpoint at a time and then combined; at higher floors the
combined rule missed the floor even on the validation data (np_conflict.py).

## Rule
`decoupled_shift.py`. Endpoint e is predicted when its probability, multiplied by e^{b_e}, beats every interior
category and its raw probability beats the other endpoint. The region of each endpoint depends only on its own
shift and grows with it (checked numerically in `check_dcs.py`); b0 = bK reproduces R10. Each endpoint is
certified by fixed-sequence testing over the grid of R10 (0 to 4 in steps of 0.25) from the largest shift down,
at level delta/(2M), with the bounds of R10 (cluster-adjusted in nested cross-validation, exact with fixed models).
Every pair (b0, bK) at or above the certified shifts is certified simultaneously.
- R14q (primary): among candidates certified at both endpoints, the certified pair with the largest validation QWK.
- R14 (secondary): the smallest certified shifts.
- Fallback: as R10.

## Development (stored stage-5 predictions, primary tasks; `dcs_eval.py`, `out/dcs_dev_3a.csv`)
At r0 = 0.2: R14q made a claim in 78% of the decisions (R10 81%), 3.8% of its claims failed (R10 4.8%), mean QWK
0.431 (R10 0.422), smaller endpoint recall 0.448 (0.441), false-alarm rate 0.179 (0.193), endpoint F1 0.392
(0.386). R14q was chosen over R14 because R14 lowered the smaller endpoint recall (0.419). A simulation of the
guarantee in the holdout and nested designs (`sim_dcs.py`) is development evidence and is reported whatever it
shows.

## Evaluation A: stage-6 runs, nested cross-validation (`dcs_eval.py`, then `dcs_confirm.py`)
Nine sources, 36 task-family cells, 216 decisions per rule and floor; floors 0.1 to 0.5 and 1/K; R10, R14, R14q.
Predictions at r0 = 0.2 (source bootstrap, 2000 resamples of the nine sources):
- D1 V(R14q) <= delta.
- D2 QWK of R14q above that of R10 (lower end of the interval for the difference > 0).
- D3 false-alarm rate of R14q below that of R10 (upper end < 0).
- D4 smaller endpoint recall of R14q not lower than that of R10 by more than 0.02 (lower end >= -0.02).
- D5 claim rate of R14q at least that of R10 minus 0.10.
R14q is called an improvement over R10 on these data if D1-D4 are supported. Other floors, R14, the comparison
with the Neyman-Pearson thresholds and the 1000-row tables are descriptive.

## Evaluation B: fixed models and a separate calibration set (`fixedcal_dcs.py`)
The candidates of `fixed_calibration.py` are refitted on its frozen splits; the refitted calibration
probabilities must equal the stored ones (`verify`). Exact Clopper-Pearson bounds; calibration sizes 2500 and
1000; floors 0.2 and 1/K.
- F1 V(R14q) <= delta in all four combinations of calibration size and floor.
- F2 false-alarm rate of R14q below that of R10 at 2500 cases and r0 = 0.2 (upper end of the interval < 0).
- F3 QWK of R14q above that of R10 at 2500 cases and r0 = 0.2 (lower end > 0).
Comparison with the Neyman-Pearson thresholds per endpoint is descriptive.

All results are reported whatever they show.

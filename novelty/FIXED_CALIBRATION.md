# Certified rules with fixed models and a separate calibration set

Status: exploratory. Designed on 2026-12-08, after the stage-6 results were known. This note, the code,
the population tables and the split records were sealed with SHA-256 hashes in `FIXEDCAL_FREEZE.json`
and pushed before any model of this analysis was fitted. The code was checked beforehand on a copy of
one population table with randomly permuted labels.

## Question

Propositions 5 (certified floor) and 6 (certified threshold shift) bound the probability that a
certified selection has an endpoint recall below the floor by delta, for candidates that do not depend
on the validation cases and for independent validation cases. In the nested cross-validation of stages
5 and 6 these conditions hold only approximately: grouped cases enter through an approximate effective
sample size, the inner out-of-fold predictions come from inner-fold models with overlapping training
sets, and the selected configuration is refitted on the whole outer training set. Here the rules are
applied in a design that meets the conditions, on the nine sources of stage 6.

## Population

All labelled rows of each source, prepared with the stage-6 loaders (`stage3c/data_3c.py`) without the
row cap of 5000 rows, with the stage-6 groups and the stage-6 NSCH target (K2Q01_D). One case per group
is drawn at random (seed 20261211), so that cases from different groups can be treated as independent
(`fixedcal_build.py`; counts in `out/fixedcal_population.json`).

## Splits

Twenty repeats per source. In repeat r the cases are permuted (seed 20261212, source, r, attempt): the
first 2500 cases are the training set, the next 2500 the calibration set and all remaining cases the
test set (5202 to 96525 cases). A split is redrawn, at most 100 times, if a category is missing from the
training set, an endpoint category is missing from the first 1000 calibration cases or from the test
set, or a feature has no observed value in the training set. The first 1000 calibration cases form a
second, smaller calibration set.

## Candidates

The 32 candidates of stages 5 and 6 (proportional odds, random forest, gradient boosting and
Frank-Hall gradient boosting, four settings each, with and without class-balanced weights), fitted on
the training set with the stage-5 code and the seed 20261212 + r. They are never refitted. As in stage
6, every rule selects within a family (M = 8 candidates).

## Rules (applied to the calibration predictions)

- R1: largest calibration QWK.
- R3: floor with the max-min fallback (calibration recalls).
- R7: certified floor, exact one-sided Clopper-Pearson bounds at delta/M.
- R10: certified threshold shift, exact bounds at delta/M, fixed-sequence testing on the stage-6 grid.
- R11: plug-in shift.
- NP: Neyman-Pearson umbrella thresholds per endpoint at delta/(2M) (`compare_baselines.py`).

delta = 0.10; floors r0 = 0.2 (stage 6) and r0 = 1/K. Each rule is run with both calibration sets.

## Outcomes (test set)

For every decision (source, family, repeat): the endpoint recalls, QWK, and the endpoint precision, F1
and false-alarm rate of the selected rule. A claim (floor met or certified) fails if the smaller
endpoint recall on the test set is below r0. Because the test set is finite, this share overstates the
probability bounded by the propositions when a true recall lies just above the floor; we therefore also
count clear failures, claims for which the one-sided 95% Clopper-Pearson upper bound of an endpoint
recall on the test set is below r0. Shares are pooled over sources, families and repeats; intervals are
source-bootstrap 95% intervals (2000 resamples, seed 20261213). Cell means average the repeats within
a source-family cell and then the cells.

## Reading

For R7, R10 and NP the propositions imply that, in expectation over the calibration draws, at most a
share delta of the certified decisions has a true smaller endpoint recall below r0. The failure shares
are compared with delta and with the stage-6 shares under nested cross-validation (R7 1.1%, R10 1.1%,
NP 4.2% at r0 = 0.2). R1, R3 and R11 make no certified claim and are reported for comparison. No other
analysis is planned; any analysis added after the fits will be labelled as such.

## Reproduce

    python novelty/fixedcal_build.py                                    (pandas, pyreadstat)
    python novelty/fixed_calibration.py split
    python novelty/fixed_calibration.py freeze
    python novelty/fixed_calibration.py fit --y1 <y1 dir> --m5 <validation_m5 dir> --workers 14
    python novelty/fixed_calibration.py analyze

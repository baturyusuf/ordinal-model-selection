# Stage 3A/3B protocol: endpoint-certified model selection (exploratory)

Written and sealed (SHA-256 in `FREEZE_3AB.json`) before any rule below was evaluated on data. The
rules are motivated by results that are already known (stages 1-5 and the Stage 3 preview), so every
result of 3A/3B is exploratory. A confirmatory test on new sources (3C) needs separate approval.

## Notation
For a candidate j and endpoint e in {0, K-1}: R_ej = recall of j on the inner out-of-fold cases of
category e (n_e cases in g_e groups), QWK_j its inner QWK, m_j = min(R_0j, R_(K-1)j), pi_c the class
shares of the training data. r0 = 0.2 (floor), delta = 0.10, lambda = 1. Ties within 1e-12 are broken
by candidate order (unweighted, balanced, prior-corrected within each hyperparameter setting).

## Candidate pools (per family)
- base: the study's candidates (stored stage 5: 4 settings x {unweighted, balanced} = 8).
- aug: base plus the prior-corrected version (m_c = 1/(K pi_c), pi from the outer training fold) of each
  unweighted candidate (12). Inner probabilities of PC candidates use the outer-training shares, an
  approximation to the shares of the inner training parts.

## Rules
| Id | Rule | Pool |
|---|---|---|
| R1 qwk | max QWK | base |
| R2 floor_amae | max QWK s.t. m_j >= r0; else min AMAE | base |
| R3 floor_maxmin | max QWK s.t. m_j >= r0; else max m_j (then QWK) | base |
| R4 floor_maxmin_aug | as R3 | aug |
| R5 adaptive | tau = min(m*, max(c, m* - SE*)), c = max(pi_0, pi_(K-1)), m* = max m_j, SE* = binomial SE of the recall attaining m* at its endpoint; max QWK s.t. m_j >= tau | base |
| R6 soft | max QWK_j - lambda * sum_e max(0, r0 - R_ej) | base |
| R7 cert_grp | certified rule (below), cluster-adjusted bounds, M = 8 | base |
| R8 cert_cp_aug | certified rule, exact Clopper-Pearson bounds (cases treated as independent), M = 12 | aug |
| R9 ECS | certified rule, cluster-adjusted bounds, M = 12 (the proposed method) | aug |

Certified rule: L_ej = one-sided lower confidence bound for R_ej at level delta / M (Bonferroni over
the M candidates; no correction over the two endpoints, an intersection-union test). Certified set
C = {j : L_0j >= r0 and L_(K-1)j >= r0}. If C is non-empty select max QWK in C (reported "certified");
otherwise select max_j min_e L_ej, then QWK ("not certified").

Bounds. Exact Clopper-Pearson: Beta^{-1}(delta/M; x, n - x + 1) (0 if x = 0). Cluster-adjusted: the
ratio-estimator variance over the g groups containing category-e cases,
V = g/(g-1) * sum_h (x_h - r n_h)^2 / n^2, design effect d = max(1, V / (r(1-r)/n)) (d = 1 if r is 0 or
1), effective size n' = n/d, x' = r n', bound Beta^{-1}(delta/M; x', n' - x' + 1) (Korn-Graubard type).

## 3A: stored stage-5 predictions (no refits)
18 tasks x 4 families x 2 repeats x 3 outer folds; primary tasks analysed, controls reported
separately. Outer evaluation pools the three folds of a repeat and averages the two repeats.
Outcomes per rule: QWK, normalized MAE, AMAE, MMAE, macro-F1, R_0, R_(K-1), R_min = min, R_end = mean;
certification / feasibility rate; fold-level violation (outer test-fold R_min < r0) among certified
(R7-R9) or feasible (R2-R4) decisions; selection stability (mean pairwise agreement of the selected
candidate over the six decisions of a cell); time per decision. Contrasts with R1 per task-family cell:
Delta R_end, Delta R_min, Delta QWK (median, worst cell, cells below -0.02).
Sensitivity (reported only): R4 and R9 at r0 in {0.1, 0.3}; R9 at delta in {0.05, 0.2}.
Stress test: inner endpoint evidence reduced to g in {10, 20, 40} randomly chosen groups per endpoint
(20 draws; only where more groups exist), all rules re-applied, outer evaluation unchanged;
MovieLens-100k reported separately. Wine endpoints already have 3-13 inner cases, below all stress
levels; the real-data results are their stress test.

## 3B: simulation (new fits; seeds fixed)
Latent model of the manuscript (five N(0,1) covariates, beta ~ (1, .7, -.4, 0, 0), signal lambda),
K classes from population thresholds with endpoint shares p (both ends) and equal middle shares.
Candidates per family (2 settings x {unweighted, balanced}; aug adds 2 PC): PO (study estimator,
C in {0.1, 1}), RF (100 trees, min leaf 2, depth {4, None}), HGB (lr 0.1, 200 iterations, depth {3, None}).
(a) Holdout: train 1000, validation n_val, test 20000 (truth). Core grid K {3,5,7} x p {.03,.08,.20} x
    lambda {.5,1,2} x n_val {300,1000} x family {PO,RF,HGB}, 100 replications. Sub-study (K = 5,
    p {.03,.08}, lambda = 1, n_val = 1000, three families): calibration distortion of all candidates'
    probabilities by temperature T in {0.5, 2} (argmax unchanged; affects PC candidates), and label noise
    0.1 (move to an adjacent category), 100 replications.
(b) Nested CV with refit: K = 5, p {.03,.08}, lambda {1,2}, family {PO,RF}, n = 1500, 3 outer x 2 inner
    folds, 50 replications; truth of the refitted selected model from the test set.
Cases are independent in 3B, so R7/R9 use exact bounds there (R7 = cert base, R9 = cert aug).
Outcomes: as in 3A on the test set, plus the certified violation rate (selected certified model with
true R_min < r0) and certification power.

## Gates (decided after 3A/3B)
- G1a validity, holdout: pooled certified-violation rate <= delta + 2 SE; and <= 2 delta in every cell
  with >= 30 certified selections. G1b nested CV: pooled rate <= 1.5 delta.
- G2 problem: R3 violation among feasible selections > 2 delta in cells with p = 0.03.
- G3 power: certification rate >= 0.5 in holdout cells with n_val = 1000 whose best candidate has true
  R_min >= r0 + 0.1.
- G4 real data (3A, primary): R9 worst-cell Delta R_end vs R1 >= -0.02 or better than R3's worst cell;
  fold-level violation among certified decisions below R3's among feasible decisions; QWK loss median
  <= 0.01 and max <= 0.05.
- G5 novelty (desk) and G6 confirmation data (>= 8 eligible new sources): assessed in the report.
Decision: G1a, G3 and G4 pass -> R9 is presented as the proposed rule with exploratory evidence and 3C
is recommended; otherwise R4 (floor + max-min on the augmented pool) is recommended and R9 is reported
as tested but not recommended. All rules are reported in all cells, including failures.

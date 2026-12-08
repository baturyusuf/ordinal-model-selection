# Stage 3C protocol: confirmatory test of the certified recall floor on new sources (DRAFT)

**Status:** draft, written 2026-12-07 before any 3C data were downloaded. Not frozen.

**Before the freeze:**
- The source-specific targets and feature lists are fixed from each source's documentation.
- The data are then downloaded and prepared. Only label marginals and group counts are inspected at this point, as the eligibility rules allow.

**Freeze:**
- The freeze record (`FREEZE_3C.json`) hashes:
  - this protocol (final version) and the config;
  - the code: `stage3c/`, `stage3/ecs.py`, and the frozen study modules it imports;
  - the raw archives, the prepared tables and the splits.
- The frozen protocol is registered publicly (OSF registration, or a separate public repository) **before the first model fit**.
- The runner refuses to start if any frozen file has changed.

**What the authors know:** The authors know all results of the original study (stages 1–5) and of revision stages 1–3 (3A, 3B). The certified rule R7 was identified post hoc in 3A. This stage tests it on sources that played no part in its development.

## 1. Sources

### 1.1 Eligibility (unchanged from the original study, stage 5)

| Rule | Requirement |
|---|---|
| E1 | The source states terms that permit research use. An open licence, an explicit distributor statement or a data-use agreement is accepted, and the type is labelled. |
| E2 | Naturally ordered outcome whose order is documented by the source. |
| E3 | K ≥ 3; no merging; no dropping of endpoint classes. Non-substantive codes (don't know, refused, not applicable, "not sure", "none of these") are excluded as unlabelled rows. |
| E4 | Real observations; no synthetic, oversampled or rule-generated labels. |
| E5 | At least 20 distinct groups in each endpoint class of the analysed table. |
| E6 | Documented person, household or case id as group when present, otherwise exact-predictor groups. |
| E7 | Features exclude identifiers, weights, the target, anything derived from it, and other items of the same scale or question battery as the target. |
| E8 | The existing `make_nested` gives support-valid grouped nested splits within 100 seed offsets for both seeds. |

**Row cap:**
- A source with more than 5,000 analysed rows is reduced by the original rule.
- Groups are ordered by SHA-256 of `'ORD-3C-v1|<task>|<group>'`, and the longest prefix of whole groups with at most 5,000 rows is kept.

**Target choice:**
- Each source lists one or two targets in a fixed order.
- The first listed target whose documented marginals imply at least 20 groups in each endpoint after the cap is used. This is a label-marginal rule; no model is fitted.
- A source that fails any rule is excluded and reported. It is not replaced.

### 1.2 Candidate sources (fixed order)

One task per source. Variable names marked "(to confirm)" are checked against the documentation before the freeze. A wrong name is corrected only if it is the same item; otherwise the next listed target applies.

| # | Task | Source and terms | Target (rank 0 → K−1) | Group |
|---|---|---|---|---|
| 1 | `stats19_sev` | UK DfT road safety data 2025 (STATS19), Open Government Licence v3.0 | Casualty severity: slight < serious < fatal (K = 3). Casualty file linked to collision and vehicle records. | Collision index |
| 2 | `acs_eng` | US Census ACS 2023 1-year PUMS, California person file. Census open-data statement. | ENG, ability to speak English: very well < well < not well < not at all (K = 4). Persons who speak another language at home. | SERIALNO (housing unit) |
| 3 | `meps_mh` | AHRQ MEPS 2022 Full Year Consolidated File HC-243. AHRQ data use agreement (statistical analysis only). | MNHLTH53, perceived mental health: excellent < … < poor (K = 5) | DUID (dwelling unit) |
| 4 | `ces_econ` | Cooperative Election Study 2022, Harvard Dataverse, CC0 1.0 | National economy over the past year: gotten much better < … < gotten much worse (K = 5; "not sure" excluded). Variable CC22_302 (to confirm). | caseid |
| 5 | `so_jobsat` | Stack Overflow Developer Survey 2024, ODbL 1.0 | JobSat, satisfaction with current professional role, 0 … 10 (K = 11) | ResponseId |
| 6 | `afro_econ` | Afrobarometer Round 10 merged data (38 countries). Distributor statement: free to use, citation required. | Present economic condition of the country: very bad < … < very good (K = 5). Variable Q4A (to confirm). | respno |
| 7 | `nhamcs_triage` | NCHS NHAMCS 2022 emergency department public-use file. NCHS data use agreement. | IMMEDR, immediacy with which the patient should be seen: immediate < emergent < urgent < semi-urgent < nonurgent (K = 5). "No triage" and blank/unknown excluded. Codes to confirm. | Exact predictors (no patient id) |
| 8 | `nsch_health` | Census/HRSA National Survey of Children's Health 2023, topical file. Census open-data statement. | (a) K2Q01, child's general health, excellent < … < poor (K = 5). (b) If (a) fails the marginal rule: K2Q01_D, condition of teeth (K = 5). | HHID |
| 9 | `recs_hardship` | US EIA Residential Energy Consumption Survey 2020 public file. EIA reuse statement. | SCALEB, frequency of reducing or forgoing basic necessities to pay energy bills: never < 1–2 months < some months < almost every month (K = 4). Codes to confirm. | DOEID |
| 10 | `yrbs_grades` | CDC Youth Risk Behavior Survey 2023, national high school data. CDC statement: may be downloaded and used as is. | Grades in school during the past 12 months: mostly A's < … < mostly F's (K = 5; "none of these grades" and "not sure" excluded). Item to confirm. Excluded if the files cannot be obtained by a standard request. | Student record |

**Not candidates** (screened 2026-12-07, before any download):
- **FARS (NHTSA)** and **BRFSS (CDC):** no terms of use stated on the distributor pages (E1). The original study blocked a BRFSS-derived table for the same reason.
- **NSDUH (SAMHSA):** terms pages not accessible.
- **Household Pulse Survey:** dataset page withdrawn.
- **Municipal crash data (Chicago, Montgomery County):** fatal class far below 20 cases after the cap (E5).
- **Remaining TOC-UCO tasks:** underlying sources unverified in the original audit, or E5 failures (SWD, LEV, ERA, ESL).
- **GSS, eucalyptus, thyroid, maternal health, CDC diabetes, heart disease:** blocked in the original study.

**Survey weights:** Not used. The tasks serve a methodological comparison, not population estimates.

**Raw data:** Raw files, prepared tables, ids and predictions stay in the ignored `local/stage3c/` folder and are never committed.

## 2. Design (identical to the original stage 5)

**Splits:**
- 3 outer × 2 inner grouped folds, 2 repeats.
- Seeds 20261208 and 20261209.
- Splits come from the existing `make_nested` (100 support-valid attempts).

**Candidates:**
- 32 candidates in four families: proportional odds, random forest, histogram gradient boosting, and Frank–Hall gradient boosting.
- Each family has 4 settings × class weights none/balanced.
- Code, grids and preprocessing are the original stage-5 code (`validation_m5/run.py`, `y1/`), imported read-only.
- 576 fits per task; one thread per fit.

**Saved locally:** inner out-of-fold probabilities and outer predictions of every candidate (same format as the original `runs/<task>/`).

## 3. Selection rules

- Rules R1–R9 are exactly as in `stage3/PROTOCOL_3AB.md` and `stage3/ecs.py` (hash-frozen).
- Parameters: r0 = 0.2, δ = 0.10, λ = 1.
- The cluster adjustment uses the task's groups.
- The prior-corrected pool uses the outer-training class shares.

## 4. Definitions

| Term | Definition |
|---|---|
| Decision | Task × family × repeat × outer fold (24 per task). |
| Claim | Floor met on inner predictions (R3), or certified (R7, R9). |
| Outer *R*_min | The smaller of the two endpoint recalls of the selected candidate on the outer test fold. |
| Violation | Claim and outer *R*_min < r0. |
| *V*(rule) | Total violations / total claims over all decisions of all eligible tasks. |
| Cell | Task × family. Cell metrics (QWK, *r*_min, *r*_end) are computed as in `stage3/run_3a.py`. |
| Source | Each task is its own source. |
| Source bootstrap | 2,000 resamples of sources, seed 20261210, percentile 95% intervals. |

## 5. Primary hypotheses (R7 versus R3)

| | Prediction | Supported if |
|---|---|---|
| **C1** reliability | Certification lowers the rate of false floor claims. | The upper end of the bootstrap interval of *V*(R7) − *V*(R3) is below 0. **Not testable** if R3 has fewer than 10 violations or R7 fewer than 20 claims. |
| **C2** no endpoint loss | R7 does not lower the smaller endpoint recall. | The lower end of the bootstrap interval of the source mean of *r*_min(R7) − *r*_min(R3) is at least −0.01. |
| **C3** cost | R7 costs little QWK. | Over cells, qwk(R3) − qwk(R7) has median ≤ 0.01 and maximum ≤ 0.05. |

**Decision:**
- R7 is called **confirmed** only if C1, C2 and C3 are all supported. The joint claim is an intersection, so no multiplicity correction is needed.
- If C1 is not testable, R7 is reported as *not confirmed; reliability untested on the new sources*, with C2 and C3.

## 6. Secondary analyses (reported, not part of the decision)

| | Analysis | Criterion |
|---|---|---|
| **S1** | R9 versus R3 | C1–C3 |
| **S2** | R7 conditional violation rate | ≤ δ (descriptive check of Proposition 5 in new data) |
| **S3** | Certification rate of R7 and R9 by smallest endpoint count | Descriptive |
| **S4** | Replication of the original claims on the new sources | As defined in the original stage-5 protocol: V1 (balanced-choice proportions), V2 (sign agreement ≥ 0.75 and ρ < 0), V2b (Proposition 2: recall(balanced) − recall(none) ≥ 0 for rarest endpoints, all families and settings), V4 (*R*_end(floor\*) − *R*_end(QWK) ≥ −0.02 in every cell) |
| **S5** H-PC1 | In the pool {unweighted, prior-corrected} of each family, the proportion of prior-corrected choices | Below 0.20 for MAE and RPS, above 0.80 for MMAE |
| **S6** H-PC2 | R4 (floor + max–min on the augmented pool) | *R*_end(R4) − *R*_end(QWK) ≥ −0.02 in every cell |
| **S7** H-PC3 | Sign agreement of endpoint-recall changes, prior correction versus weighting (fixed setting) | ≥ 0.90 |
| **S8** H-MMAE | MMAE selects a balanced candidate when the worst class of the best unweighted candidate has *K*π < 1 | Proportion ≥ 0.80. The *K*π ≥ 1 group is reported descriptively. Definitions as in `stage1/analysis/mmae_mechanism.py`. |
| **S9** reduced size | Each eligible task re-capped at 1,000 rows (a prefix of the same hash order); new splits with the same seeds; C1–C3 reported | E5 is not re-applied. A task failing E8 at 1,000 rows is reported as not run. |

Everything else is exploratory and labelled as such.

## 7. Reporting

- Every hypothesis is reported as supported, not supported or not testable, with all numbers.
- The manuscript receives a separate section on this stage whatever the outcome. Results of earlier stages are not altered.
- No source, candidate, rule, parameter or hypothesis is changed after any 3C fit. Deviations are logged with reasons.

## 8. Planning power (from 3A, not part of the protocol's decision)

- **Method:** Resampling whole 3A sources (1,000 simulated studies; `stage3c/planning/power_from_3a.py`).
- **Joint probability that C1–C3 are all met:**

  | Sources | Probability |
  |---|---|
  | 6 | 0.63 |
  | 8 | 0.77 |
  | 10 | 0.89 |

- **C1 is the binding criterion.** C2 and C3 were met in every simulated study.
- **For R9 versus R3 (S1):** about 0.43, limited by the QWK maximum.
- **Caveat:** The new tasks are larger (cap 5,000) and have fewer small endpoints than the 3A tasks. The power of C1 is therefore probably lower than these figures, and "not testable" more likely.

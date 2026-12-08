# Stage 3C protocol: confirmatory test of the certified endpoint-recall floor on new sources

**Status:** final. Written on 2026-12-07 after the sources were downloaded and prepared and before any
Stage 3C model was fitted. The draft of the same day (`PROTOCOL_3C_DRAFT.md`, in the history of this
repository) was written before any download; Section 9 lists every change from it.

**Freeze:**
- `FREEZE_3C.json` holds SHA-256 hashes of this protocol, the config, the code (`stage3c/`,
  `stage3/ecs.py`, and the original study modules that the runner imports), the raw archives, the
  analysed tables and the splits, together with the runtime versions.
- The frozen files are published in a separate public repository before the first fit. The runner
  refuses to fit or assemble if any frozen file or runtime version has changed.

**What the authors know:**
- All results of the original study (stages 1–5) and of revision Stages 1–3 (3A, 3B).
- The certified rule R7 was identified post hoc in Stage 3A; this stage tests it on sources that
  played no part in its development.
- From the 3C data, only label marginals, group counts and feature missingness have been inspected,
  as the eligibility rules require.

## 1. Sources

### 1.1 Eligibility (the original stage-5 rules, with E3, E4 and E7 made explicit)

| Rule | Requirement |
|---|---|
| E1 | The source states terms that permit research use: an open licence, an explicit distributor statement or a data-use agreement (type labelled). |
| E2 | Naturally ordered outcome whose order is documented by the source. |
| E3 | K ≥ 3; no merging; no dropping of endpoint classes. Non-substantive codes (don't know, refused, not applicable, not sure, no triage) are unlabelled rows and are excluded. |
| E4 | Real observations. Rows whose target the source flags as imputed or allocated are excluded. |
| E5 | At least 20 distinct groups in each endpoint class of the analysed table. |
| E6 | Documented person, household or case id as group when present, otherwise exact-predictor groups. |
| E7 | Features exclude identifiers, weights, the target, anything derived from it, and other items of the same question battery as the target. |
| E8 | The original `make_nested` gives support-valid grouped nested splits within 100 seed offsets for both seeds, and every feature has at least one observed value in every training set. |

**Row cap:** a table with more than 5,000 analysed rows keeps the longest prefix of whole groups in
SHA-256 order of `'ORD-3C-v1|<task>|<group>'`.

**Target choice:** each source lists one or two targets in a fixed order; the first whose endpoint
groups after the cap reach 20 is used. A source that fails a rule is excluded and reported, not replaced.

### 1.2 Sources and tasks

Ten sources were screened before any download (draft protocol). Nine were obtained and all nine are
eligible. Counts are from `PREPARATION_3C.json` and `AUDIT_3C.json`.

| Task | Source and terms | Target (rank 0 → K−1) | Group | Labelled rows → analysed | Endpoint groups |
|---|---|---|---|---|---|
| `stats19_sev` | UK DfT road safety data 2025 (STATS19), Open Government Licence v3.0 | casualty_severity: slight < serious < fatal (K = 3); casualty records linked to their vehicle and collision | collision_index | 127,883 → 5,000 | 3,132 / 57 |
| `acs_eng` | US Census ACS 2023 1-year PUMS, California persons; Census open-data statement | ENG: very well < well < not well < not at all (K = 4); persons aged 5+ who speak another language at home; allocated values (FENGP = 1) excluded | SERIALNO | 136,778 → 4,999 | 1,683 / 241 |
| `meps_mh` | AHRQ MEPS HC-243 (2022 full-year consolidated); AHRQ data use agreement | MNHLTH53 perceived mental health: excellent < … < poor (K = 5) | DUID | 22,064 → 5,000 | 860 / 70 |
| `ces_econ` | Cooperative Election Study 2022 (Harvard Dataverse doi:10.7910/DVN/PR4L8P), CC0 1.0 | CC22_302 nation's economy over the past year: gotten much better < … < gotten much worse (K = 5); not sure excluded | caseid | 58,076 → 5,000 | 196 / 2,145 |
| `so_jobsat` | Stack Overflow Developer Survey 2024, ODbL 1.0 | JobSat 0 < 1 < … < 10 (K = 11) | ResponseId | 29,126 → 5,000 | 56 / 397 |
| `afro_econ` | Afrobarometer Round 10 merged data (38 countries); distributor statement: free to use with citation | Q4A country's present economic condition: very bad < … < very good (K = 5); refused, don't know, missing excluded | RESPNO | 50,442 → 5,000 | 1,673 / 379 |
| `nhamcs_triage` | NCHS NHAMCS 2022 emergency department public-use file; NCHS data use agreement | IMMEDR: immediate < emergent < urgent < semi-urgent < nonurgent (K = 5); codes 0, 7, −8, −9 excluded | exact predictors | 10,207 → 5,000 | 69 / 155 |
| `nsch_health` | Census/HRSA NSCH 2023 topical file; Census open-data statement | Target (a) K2Q01 failed E5 (6 groups in "poor" after the cap); target (b) K2Q01_D condition of teeth: excellent < … < poor (K = 5) is used | HHID | 53,591 → 5,000 | 2,578 / 28 |
| `recs_hardship` | US EIA RECS 2020 public file; EIA reuse statement | SCALEB, reducing or forgoing basic necessities to pay energy bills: never < 1–2 months < some months < almost every month (K = 4); imputed values (ZSCALEB = 1) excluded | DOEID | 18,167 → 5,000 | 4,118 / 235 |

**Not obtained:** `yrbs_grades` (CDC YRBS 2023). The CDC server returned HTTP 403 to standard requests
for the data file, the questionnaire and the data user's guide (2026-12-07). Excluded, as the draft stated.

**Not candidates** (screened before any download): FARS and BRFSS (no terms of use stated, E1); NSDUH
(terms pages not accessible); Household Pulse Survey (dataset page withdrawn); municipal crash data
(fatal class far below 20 after the cap); remaining TOC-UCO tasks; sources blocked in the original study.

### 1.3 Features (fixed from the documentation; `data_3c.py`)

Numeric source codes for blank, unknown or not applicable are set to missing; categorical codes are
kept as categories, as in the original loaders. Missing values are imputed inside the training folds
by the original preprocessing (median / most frequent, then scaling and one-hot coding).

| Task | Numeric | Categorical | Excluded under E7 besides ids and weights |
|---|---|---|---|
| `stats19_sev` | casualty age, driver age, engine capacity, vehicle age, speed limit, numbers of vehicles and casualties, hour | casualty class, sex, type, IMD decile, pedestrian location and movement, car and bus passenger; vehicle type, manoeuvre, first point of impact, skidding, objects hit, leaving carriageway, driver sex, propulsion; road type, light, weather, surface, urban/rural, junction detail, first road class, day of week | collision severity, enhanced and adjusted severities, injury-based flags, police attendance |
| `acs_eng` | age, education (SCHL), hours worked, personal income, income-to-poverty ratio, year of entry | sex, marital status, citizenship, nativity, world area of birth, race, Hispanic origin, employment status, disability, health insurance | LANX, LANP and their allocation flags |
| `meps_mh` | age, poverty level, family income, office visits, ER visits, inpatient discharges, prescriptions | sex, race/ethnicity, marital status, highest degree, region, insurance coverage, employment (round 5/3), twelve ever-diagnosed conditions, ADHD diagnosis, walking, activity, cognitive and social limitations (round 3/1) | perceived health (RTHLTH31/42/53), earlier rounds of the target, K6, PHQ-2, SF-12 general health |
| `ces_econ` | birth year | gender, race, Hispanic, education, marital status, employment, family income, party ID (7), ideology (5), news interest, religion, importance of religion, urbanicity, region, union, home ownership, investor, children under 18, 2020 vote | CC22_303 (household income over the past year), CC22_304 (prices over the past year) |
| `so_jobsat` | years coding, years coding professionally, work experience, converted yearly compensation | main branch, age band, remote work, education, developer type, organisation size, purchase influence, country, IC or manager, industry, AI use, AI sentiment, AI threat, time searching, time answering, Stack Overflow visit frequency, account, community membership | JobSatPoints_1–11 |
| `afro_econ` | age, lived-poverty items Q7A–E | country, urban/rural, gender, education, employment, religion, ownership of radio, TV, vehicle, computer, bank account, mobile phone, mobile money; mains electricity; closeness to a party | Q3–Q6 (direction of the country; present, past and future economic and living conditions) |
| `nhamcs_triage` | age, temperature, pulse, respiratory rate, systolic and diastolic pressure, pulse oximetry, pain scale, number of chronic conditions, arrival hour | month, weekday, residence, sex, race/ethnicity, ambulance arrival, payment source, seen in last 72 h, episode of care, injury, region, MSA | waiting time, length of visit and all post-triage items (diagnoses, services, disposition) |
| `nsch_health` | child's age, family poverty ratio (first implicate), family size | sex, race, Hispanic origin, highest adult education, state, insurance, usual place of care, birth weight, parental nativity, ADHD, depression, anxiety, autism, asthma, epilepsy, neighbourhood safety, handling demands of parenting, adult 1 physical and mental health | K2Q01 / K2Q01_D (whichever is not the target) |
| `recs_hardship` | rooms, square footage, household size, children, respondent age, income band, education, year built, days at home, heating and cooling degree days, total energy cost | region, division, climate zone, urban type, housing type, tenure, sex, employment, Hispanic, race, telework, main heating fuel | all other energy-insecurity items (SCALEE, SCALEG, energy assistance, unaffordable repairs, medical attention) |

**Survey weights:** not used. The tasks serve a methodological comparison, not population estimates.

**Raw data:** raw files, analysed tables, ids and predictions stay in the ignored `local/stage3c/` folder
and are never committed or published; `RAW_MANIFEST_3C.json` records their URLs, sizes and hashes.

### 1.4 Reduced-size tasks (S9)

Each eligible task is also analysed at 1,000 rows: the longest prefix of whole groups of the same hash
order. E5 is not re-applied. All nine reduced tasks pass E3 and E8.

## 2. Design (the original stage 5, unchanged)

- 3 outer × 2 inner grouped folds, 2 repeats; seeds 20261208 and 20261209; splits from the original
  `make_nested` (100 support-valid attempts). All 18 tables obtained valid splits at the first offset.
- 32 candidates in four families (proportional odds, random forest, histogram gradient boosting,
  Frank–Hall gradient boosting), each with 4 settings × class weights none/balanced; code, grids,
  preprocessing and seeds of `validation_m5/run.py` (fit seed = repeat seed + 100 × fold + inner fold,
  or + 99 for the outer fit); one thread per fit.
- 576 fits per task (10,368 for the 18 tasks).
- The runner parallelises over task × repeat × outer fold. Every fit has the seed it would have in the
  original sequential runner, so the predictions do not depend on the order of execution.
- Saved locally: inner out-of-fold probabilities and outer predictions of every candidate, and the
  objective-based selections of the original runner (`schedule.json`).

## 3. Selection rules

- Rules R1–R9 exactly as in `stage3/PROTOCOL_3AB.md` and `stage3/ecs.py` (hash-frozen); rules R10
  and R11 as in Section 6.1 and `shift_rule.py` (hash-frozen).
- Parameters: r0 = 0.2, δ = 0.10, λ = 1. The cluster adjustment uses the task's groups. The
  prior-corrected candidates use the class shares of the outer training fold.
- Decoding: argmax of the (corrected) probabilities.
- `analyze_3c.py` reproduces the Stage 3A decisions exactly when applied to the stage-5 runs
  (checked on twelve tasks: identical candidates, violations and cell metrics).

## 4. Definitions

| Term | Definition |
|---|---|
| Decision | Task × family × repeat × outer fold (24 per task). |
| Claim | Floor met on the inner predictions (R3), or certified (R7, R9). |
| Outer *R*_min | The smaller of the two endpoint recalls of the selected candidate on the outer test fold. |
| Violation | Claim and outer *R*_min < r0. |
| *V*(rule) | Total violations / total claims over all decisions of all eligible full-size tasks. |
| Cell | Task × family; cell metrics are means over repeats of the metrics of the pooled outer predictions. |
| Source | Each task is its own source (nine sources). |
| Source bootstrap | One matrix of 2,000 resamples of the nine sources, seed 20261210, used for every interval; percentile 95% intervals. A resample in which a rule has no claim gives no value for C1 and is dropped; the number used is reported. |

## 5. Primary hypotheses (R7 versus R3, full-size tasks)

| | Prediction | Supported if |
|---|---|---|
| **C1** reliability | Certification lowers the rate of false floor claims. | The upper end of the bootstrap interval of *V*(R7) − *V*(R3) is below 0. **Not testable** if R3 has fewer than 10 violations or R7 fewer than 20 claims. |
| **C2** no endpoint loss | R7 does not lower the smaller endpoint recall. | The lower end of the bootstrap interval of the source mean of *r*_min(R7) − *r*_min(R3) (cells averaged within source) is at least −0.01. |
| **C3** cost | R7 costs little QWK. | Over the 36 cells, qwk(R3) − qwk(R7) has median ≤ 0.01 and maximum ≤ 0.05. |

**Decision:**
- R7 is **confirmed** only if C1, C2 and C3 are all supported (an intersection; no multiplicity correction).
- If C1 is not testable, R7 is reported as *not confirmed; reliability untested on the new sources*.

## 6. Secondary analyses (reported; not part of the decision)

| | Analysis | Criterion |
|---|---|---|
| **S1** | R9 versus R3 | C1–C3 |
| **S2** | Conditional violation rate of R7 | *V*(R7) ≤ δ = 0.10 |
| **S3** | Certification rate of R7 and R9 by the smallest endpoint count of the outer training fold (bins < 20, 20–39, 40–79, 80–159, ≥ 160) | Descriptive |
| **S4** | Replication of the original stage-5 claims on the new sources | V1: pooled over PO, RF, HGB and all decisions, balanced share < 0.20 for MAE and RPS and > 0.80 for MMAE. V2: Δ_w (mean over settings of recall(balanced) − recall(none)) on task × endpoint × family (PO, RF, HGB), agreement with the predicted sign (+ if Kπ < 1, − if Kπ > 1; zeros fail) ≥ 0.75 and Spearman ρ(Δ_w, log Kπ) < 0. V2b: every comparison (four families, four settings) at an endpoint that is a rarest class has recall(balanced) − recall(none) ≥ 0. V4: *R*_end(R3) − *R*_end(R1) ≥ −0.02 in every cell. |
| **S5** H-PC1 | Selection from {unweighted, prior-corrected} of each family by inner MAE, RPS and MMAE | Prior-corrected share < 0.20 for MAE and RPS, > 0.80 for MMAE |
| **S6** H-PC2 | R4 (floor + max–min on the augmented pool) | *R*_end(R4) − *R*_end(R1) ≥ −0.02 in every cell |
| **S7** H-PC3 | Sign agreement of recall(PC) − recall(U) and recall(W) − recall(U) over task × family × setting × endpoint, both nonzero | ≥ 0.90 |
| **S8** H-MMAE | MMAE selects a balanced candidate when the worst class of the best unweighted candidate has Kπ < 1 (Kπ on the outer training fold; definitions of `stage1/analysis/mmae_mechanism.py`) | Proportion ≥ 0.80; the Kπ ≥ 1 group is reported descriptively |
| **S9** | Reduced-size tasks (1,000 rows) | C1–C3 for R7 and for R9 versus R3 |
| **S10** | Certified threshold shift R10 (Section 6.1) | S10a: *V*(R10) ≤ δ. S10b: lower end of the source-bootstrap interval of the mean *r*_min(R10) − *r*_min(R7) above 0. S10c: claim rate of R10 above that of R7. S10d (descriptive): QWK cost of R10 relative to R7, median and maximum over cells. C1–C3 for R10 versus R3 are also reported. |

Everything else is exploratory and labelled as such.

### 6.1 The certified threshold shift (R10) and its plug-in counterpart (R11)

Defined in `shift_rule.py` (hash-frozen) and developed on the Stage 3A data on 2026-12-07, before this
protocol was frozen (`novelty/shift_dev_3a.py`).
- For each of the eight candidates of a family, the probabilities of the lowest and the highest class
  are multiplied by exp(*b*) for *b* on the grid 0, 0.25, …, 4, and the class with the largest adjusted
  probability is predicted. With one shift for both endpoints, both endpoint recalls are
  non-decreasing in *b*.
- The shifts are tested from the largest down (fixed-sequence testing), each at level δ/8:
  *H_b*: min(recall_low(*b*), recall_high(*b*)) < r0 is rejected when both cluster-adjusted
  Clopper–Pearson lower bounds reach r0. Testing stops at the first non-rejection; the smallest rejected
  shift is the candidate's certified shift.
- Among candidates with a certified shift, the largest inner QWK after the shift is chosen (claim =
  certified). Otherwise the rule falls back to R7's fallback with *b* = 0.
- The chosen shift is applied to the outer predictions of the chosen candidate.
- R11 is the same search with the inner recalls in place of the lower bounds (claim = floor met after
  the shift); it is reported with R10.
- On the Stage 3A primary tasks (13 sources), R10 claimed in 81% of decisions (R7: 58%), with 13
  violations in 272 claims (4.8%; R7: 2.6%, R3: 11.8%, R11: 15.9%), a mean smaller endpoint recall of
  0.44 (R7: 0.39; R1: 0.34) and a QWK cost relative to R1 of median 0 and maximum 0.18.

## 7. Reporting

- Every hypothesis is reported as supported, not supported or not testable, with all numbers.
- The manuscript receives a separate section on this stage whatever the outcome. Results of earlier
  stages are not altered.
- No source, candidate, rule, parameter or hypothesis is changed after any 3C fit. Deviations are
  logged with reasons.

## 8. Planning power (from 3A; not part of the decision)

- Resampling whole 3A sources (`planning/power_from_3a.py`, 1,000 simulated studies), the joint
  probability that C1–C3 are met was 0.77 with 8 sources and 0.89 with 10; about 0.83 is expected for
  nine. C1 is the binding criterion.
- The new tasks are larger and several have well-populated endpoints, so false floor claims of R3 may
  be rarer than in 3A; "not testable" is then more likely than these figures suggest.

## 9. Changes from the draft (all made before any fit)

1. YRBS could not be obtained (HTTP 403) and is excluded; nine sources remain.
2. NSCH: target (a) failed E5 (6 groups in the "poor" class after the cap), so target (b) applies, as specified.
3. E4 now states that source-imputed or allocated targets are excluded (ACS FENGP, RECS ZSCALEB).
4. MEPS: the limitation items exist only for round 3/1 in HC-243; the round 3/1 versions are used.
5. CES: the questionnaire labels the national-economy item CC19_302; the guide and the data file use CC22_302 (same wording and codes).
6. E8 also requires an observed value of every feature in every training set (the original preprocessing rejects empty columns).
7. S3 bins, the treatment of bootstrap resamples without claims, and the single bootstrap matrix are fixed.
8. Feature lists are fixed per source (Section 1.3).
9. Secondary analysis S10 (certified threshold shift, Section 6.1) was added.

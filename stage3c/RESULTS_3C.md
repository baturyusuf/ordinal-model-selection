# Stage 3C results

Analysis of the registered protocol (`stage3c/PROTOCOL_3C.md`, tag `prereg-v1`), run after all fits. Every hypothesis is reported as supported, not supported or not testable. Full numbers: `stage3c/out/results_3c.json`.

Full-size tasks: acs_eng, afro_econ, ces_econ, meps_mh, nhamcs_triage, nsch_health, recs_hardship, so_jobsat, stats19_sev.

### Primary: certified floor (R7) versus floor (R3)

**Decision: confirmed.**

| | Result | Numbers |
|---|---|---|
| C1 reliability | supported | V(R7_cert_grp) = 1.1% (1/88), V(R3_floor_maxmin) = 13.7% (19/139); difference -0.125, 95% interval -0.209 to -0.052 |
| C2 smaller endpoint recall | supported | source mean difference 0.011, 95% interval 0.004 to 0.018 |
| C3 QWK cost | supported | median 0.000, maximum 0.021 (('recs_hardship', 'rf')) |

### S1: certified floor on the augmented pool (R9) versus R3

**Decision: not confirmed.**

| | Result | Numbers |
|---|---|---|
| C1 reliability | supported | V(R9_ECS) = 0.9% (1/117), V(R3_floor_maxmin) = 13.7% (19/139); difference -0.128, 95% interval -0.214 to -0.053 |
| C2 smaller endpoint recall | supported | source mean difference 0.048, 95% interval 0.025 to 0.074 |
| C3 QWK cost | not supported | median 0.016, maximum 0.061 (('nsch_health', 'rf')) |

### Secondary analyses

| | Result | Numbers |
|---|---|---|
| S2 V(R7) <= delta | supported | V = 1.1% |
| S4 V1 | supported | balanced share: MAE 0.0%, RPS 0.0%, MMAE 100.0% |
| S4 V2 | supported | 54 points, agreement 94.4%, rho -0.677 |
| S4 V2b | not supported | 128 comparisons, 4 negative, minimum -0.014 |
| S4 V4 | supported | 36 cells, minimum -0.014, 0 below -0.02 |
| S5 H-PC1 | supported | corrected share: MAE 0.0%, RPS 0.0%, MMAE 100.0% |
| S6 H-PC2 | not supported | minimum -0.086, 1 cells below -0.02 |
| S7 H-PC3 | supported | 277 points, agreement 98.2% |
| S8 H-MMAE | supported | K*pi < 1: 216 decisions, balanced 100.0%; K*pi >= 1: 0 decisions, balanced n/a |
| S10a V(R10) <= delta | supported | V = 1.1% |
| S10b r_min(R10) - r_min(R7) > 0 | supported | 0.105, 95% interval 0.057 to 0.154 |
| S10c claim rate R10 > R7 | supported | 81.0% vs 40.7% |
| S10d QWK cost vs R7 (descriptive) | -- | median 0.000, maximum 0.141 |

### S10: certified shift (R10) versus R3, criteria C1-C3

**Decision: not confirmed.**

| | Result | Numbers |
|---|---|---|
| C1 reliability | supported | V(R10_shift_cert) = 1.1% (2/175), V(R3_floor_maxmin) = 13.7% (19/139); difference -0.125, 95% interval -0.211 to -0.049 |
| C2 smaller endpoint recall | supported | source mean difference 0.115, 95% interval 0.068 to 0.163 |
| C3 QWK cost | not supported | median 0.003, maximum 0.141 (('nhamcs_triage', 'hgb')) |

### S9: reduced size (1,000 rows), R7 versus R3

**Decision: confirmed.**

| | Result | Numbers |
|---|---|---|
| C1 reliability | supported | V(R7_cert_grp) = 4.2% (1/24), V(R3_floor_maxmin) = 30.2% (29/96); difference -0.260, 95% interval -0.488 to -0.118 |
| C2 smaller endpoint recall | supported | source mean difference 0.005, 95% interval -0.004 to 0.015 |
| C3 QWK cost | supported | median 0.000, maximum 0.029 (('acs_eng_n1000', 'fh')) |

### S9: reduced size (1,000 rows), R9 versus R3

**Decision: not confirmed.**

| | Result | Numbers |
|---|---|---|
| C1 reliability | supported | V(R9_ECS) = 4.7% (2/43), V(R3_floor_maxmin) = 30.2% (29/96); difference -0.256, 95% interval -0.507 to -0.081 |
| C2 smaller endpoint recall | supported | source mean difference 0.064, 95% interval 0.041 to 0.090 |
| C3 QWK cost | not supported | median 0.004, maximum 0.107 (('nsch_health_n1000', 'rf')) |

### Rules on the full-size tasks (descriptive)

| Rule | QWK | smaller endpoint recall | claim rate | violations / claims |
|---|---|---|---|---|
| R10_shift_cert | 0.313 | 0.392 | 81.0% | 2/175 (1.1%) |
| R11_shift_plugin | 0.322 | 0.325 | 91.2% | 28/197 (14.2%) |
| R1_qwk | 0.340 | 0.193 | -- | -- |
| R2_floor_amae | 0.332 | 0.268 | 64.4% | 19/139 (13.7%) |
| R3_floor_maxmin | 0.330 | 0.277 | 64.4% | 19/139 (13.7%) |
| R4_floor_maxmin_aug | 0.329 | 0.304 | 84.7% | 22/183 (12.0%) |
| R5_adaptive | 0.324 | 0.309 | -- | -- |
| R6_soft | 0.331 | 0.272 | -- | -- |
| R7_cert_grp | 0.328 | 0.287 | 40.7% | 1/88 (1.1%) |
| R8_cert_cp_aug | 0.322 | 0.325 | 54.2% | 1/117 (0.9%) |
| R9_ECS | 0.322 | 0.325 | 54.2% | 1/117 (0.9%) |

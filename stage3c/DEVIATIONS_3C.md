# Deviations from the Stage 3C protocol

## 1. Assembly of the fitted blocks (2026-12-08, after all fits, before any analysis)

**What happened:**
- All 108 blocks (10,368 fits) completed without error.
- The frozen `run_3c.py assemble` stopped at the first task, before writing any output. The fitted
  blocks store inner out-of-fold probabilities in single precision, as the original stage-5 runner did.
  The original metric function (`y1.metrics.score`) rejects probability rows whose sum differs from one
  by more than 1e-9; single-precision rows differ by up to 5.2e-8.

**What was done:**
- `assemble_3c.py` (new, not frozen) repeats the frozen assembly. It verifies every frozen file
  first, and its only change is to renormalize each inner row in double precision before the
  objective-based scores of the original runner are computed.
- The largest row-sum deviation per task is recorded in each `run.json`.

**Consequences:**
- Argmax decisions do not change under row renormalization. Rules R1–R11 and hypotheses C1–C3, S1–S3,
  S9 and S10 are therefore unaffected.
- The objective-based selections in `schedule.json` (used for S4 V1) and the RPS values of S5 can
  differ from double-precision values by at most rounding in near ties. The original stage-5 analysis
  reported the same situation (one decision in its whole run).
- No frozen file was changed, and no source, candidate, rule, parameter or hypothesis was changed.

# Phase 8 Protocol: Risk-Adaptive Control (RQ5 / H4)

Status: **pre-registered 2026-12-11, before any Phase 8 episode was run; executed the same day**
(run `20261211-172727_phase8`, results in [results.md](results.md#phase-8--risk-adaptive-control-rq5--h4)). Changes after this
date are logged in §8 with a reason. Benchmark v2, policies model B H=4 seeds 0–2 (unchanged
from Phases 5–7), introspection heads from Phase 6 (unchanged).

## 1. Question

Does acting on the calibrated failure probability reduce failures without excessive
interventions, and is the gain due to the introspection signal rather than to driving slower?

H4 (research plan §3) is **supported** only if model D has a lower failure-episode rate than
**both** C and the matched constant slowdown S, with the paired 95% bootstrap CI of each
difference below 0. Otherwise H4 is not supported (reported as such).

## 2. Arms

All arms use the same policy and controller; only the target speed passed to the controller
changes. Positions of the predicted path are never changed (as in the C++ safety gate).

| Arm | Trigger | Speed rule |
|---|---|---|
| C | none | policy target speed (identical to B; must reproduce Phase 5 exactly) |
| D | introspection head (Phase 6, Platt-calibrated) | risk-adaptive planner (§3) |
| S | none | policy target speed × k, k matched to D's mean speed (§5) |
| H | best non-privileged heuristic of Phase 6 ("all heuristics": speed + command, novelty, inconsistency, predicted turn; logistic, Platt) | same planner as D |
| O | privileged oracle of Phase 6 (TTC, gap, lateral offset, junction, speed; logistic, Platt) | same planner as D; **reference only, not deployable** |

H and O are refitted with exactly the Phase 6 procedure (intro_train fit, intro_cal Platt and
threshold), and their test AUROC must match Phase 6 (sanity check).

## 3. Risk-adaptive planner

- Alarm: calibrated probability above the trigger's threshold for 2 consecutive steps (the
  Phase 6 alarm rule).
- On alarm: mode CAUTION immediately; target speed = min(policy target, response cap).
- Release: back to NOMINAL only after the alarm has been off for 1.0 s without interruption
  (the C++ gate's hysteresis).
- Thresholds are set per trigger at a frame-level false-positive rate on intro_cal, so that D,
  H and O are compared at the **same false-alarm budget**, not at the same raw threshold.

## 4. Operating point (item "earlier reaction"), chosen on validation only

Grid, applied to the introspection trigger:

- threshold at intro_cal frame FPR ∈ {5%, 10% (the Phase 6 operating point), 20% (earlier)};
- response cap ∈ {5 m/s, 3 m/s, 0 m/s (stop)}.

Selection set: `val` (30 routes) + `intro_val` (40 routes) = 70 routes × 3 seeds. Neither
was used to fit thresholds or to evaluate anything reported on test. **Rule:** the
configuration with the highest mean driving score, pooled over seeds; ties (within 0.005)
go to fewer interventions per km. The chosen FPR and cap are then used for D, H and O alike.
The full grid is reported (cost–benefit curve), not only the winner.

## 5. Matched slowdown

On the selection set, C is run with k ∈ {0.5, 0.6, 0.7, 0.8, 0.9}; k for S is interpolated so
that S's mean speed equals the chosen D's mean speed (pooled over seeds). The achieved mean
speeds on test are reported for both.

## 6. Test evaluation and metrics

`test_id` (150 routes) × seeds 0–2, every arm, paired per (route, seed): 450 pairs.

- **Primary:** failure-episode rate: the episode ends in a failure event (collision, off-road,
  route deviation, red light, stall), the label definition of Phase 6.
- Secondary: collision-episode rate; route completion; driving score; mean speed;
  interventions per km (alarm onsets that change the target speed); fraction of time in
  CAUTION; **unnecessary-intervention rate**: interventions per km on routes that C completed
  without any failure (paired proxy, no counterfactual needed).
- Paired differences D−C, D−S, D−H, D−O with bootstrap 95% CIs over the 450 pairs (10,000
  resamples, seed 0); per-seed values are reported as well.

## 7. Known limitations (stated in advance)

- One weak policy (route completion 39–46%); failures are frequent, which favours prediction.
- The planner only slows down; it cannot steer away from a hazard.
- "Unnecessary intervention" is a proxy: an intervention on a route C completed cleanly might
  still have prevented a near miss.

## 8. Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-11 | Slowdown grid extended by k ∈ {0.925, 0.95, 0.975}; the interpolated k is run on the selection set and refined once if its mean speed misses D's by more than 3%. | Smoke run (3 routes, seed 0, before any reported episode): slowing this policy compounds (it conditions on its own speed), so k = 0.9 already loses ~40% of the mean speed and interpolation between 0.9 and 1.0 was too coarse to match. |
| 2026-12-11 | Failure episode = the episode **contains** a failure event (collision, off-road, route deviation, red light, stall), not "ends in". | Red-light violations are not terminal in the simulator; "contains" is the Phase 6 label definition the protocol refers to. |
| 2026-12-11 | Exploratory test grid covers D only (all FPR × cap), not the slowdown grid. | Compute: slow arms run to the 150 s time limit; S is only needed at the matched k. |

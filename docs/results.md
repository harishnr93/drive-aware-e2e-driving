# Results Log

Each section reports one completed experiment. Numbers are copied from committed summaries in
`docs/results/` (generated from run directories, never typed by hand), and every number is
labelled with the split it comes from.

## Phase 4 — Model A (single-frame CNN behaviour cloning)

Summary file: [`docs/results/phase4_model_a.json`](results/phase4_model_a.json).

### Setup

| Item | Value |
|---|---|
| Model | Compact CNN encoder (1.07 M) + speed/command MLP + waypoint MLP head; 1.15 M parameters in total |
| Inputs | Current 96×160 RGB image, ego speed, navigation command (no privileged state) |
| Output | 10 waypoints at 0.2 s spacing (2 s) in the ego frame |
| Data | `expert_v1` train (75,488 samples) |
| Loss / optimiser | L1 on waypoints; AdamW 3e-4, weight decay 1e-4, cosine schedule, 12 epochs, batch 64, ±10% brightness/contrast jitter |
| Sampling | Frames that stay stationary for the whole 2 s window are weighted 0.3 (22.5% of samples) |
| Selection | Best validation ADE (val split only) |
| Seeds | 3 training seeds (0, 1, 2) |
| Closed loop | Predicted waypoints → target speed \|w₂ − w₀\| / 0.4 s → the expert's pure-pursuit + PID controller |
| Test set | `test_id`: maps 3000–3009, 5 routes each (50 scenarios), routes/traffic not seen in the dataset, identical for all agents |

### Training cost (GTX 1650 Ti, FP32)

| Measure | Value |
|---|---|
| Time per seed | 761–796 s (12 epochs, ~1,200–1,290 samples/s, data-loading bound) |
| Peak GPU memory | 744 MiB allocated / 1,350 MiB reserved (includes batch-256 validation) |
| Training process RSS | 1.5–1.7 GiB |
| Inference, batch 1 | GPU 3.4 ms p50; CPU (1 thread, 4 parallel evaluation workers) 8.6–9.3 ms p50, 12.6–14.0 ms p95 |

### Open loop (`test_id`, 17,137 samples; mean ± sd over 3 seeds)

| Predictor | ADE (m) | FDE (m) |
|---|---|---|
| Stand still | 4.399 | 8.026 |
| Constant velocity, straight | 0.768 | 1.963 |
| **Model A** | **0.162 ± 0.002** | **0.409 ± 0.006** |

By command (ADE, m): LANE_FOLLOW 0.192, LEFT 0.169, RIGHT 0.109, STRAIGHT 0.125. Moving
frames: 0.199. Stationary frames: 0.040.
Validation ADE at the selected epoch: 0.157 / 0.161 / 0.161.

### Closed loop (`test_id`, 50 scenarios)

| Metric | Expert | Model A (mean ± sd, 3 seeds) |
|---|---|---|
| Route completion | 1.000 | 0.413 ± 0.011 |
| Success rate (route completed) | 1.00 | 0.087 ± 0.023 |
| Episodes with a collision | 0.00 | 0.180 ± 0.020 |
| Driving score (secondary) | 1.000 | 0.323 ± 0.014 |
| Collisions / km | 0 | 1.39 ± 0.18 |
| Red-light violations / km | 0 | 4.05 ± 0.13 |
| Off-road / km | 0 | 2.41 ± 0.12 |
| Lane departures / km | 0 | 8.78 ± 0.79 |
| Route deviations / km | 0 | 3.28 ± 0.12 |

Paired difference in route completion, model A − expert (per-seed bootstrap 95% CI over the 50
scenarios): −0.578 [−0.649, −0.502], −0.599 [−0.662, −0.532], −0.584 [−0.658, −0.504].

Terminal outcomes pooled over the 3 seeds (150 episodes): 13 route complete, 63 route
deviation, 47 off-road, 27 collisions (22 with vehicles, 5 with pedestrians).

![Closed-loop results](assets/closed_loop_model_a_light.png)

### Diagnosis

1. **The learned policy fails, not the pipeline.** An oracle feeds privileged route waypoints
   through the *same* target-speed rule and controller. On the 30 val scenarios it completes
   30/30 with |lateral error| ≤ 0.44 m.
2. **Failures concentrate at junctions.** 76% of failure-terminated episodes (104/137) end on a
   junction connector: LEFT 40, STRAIGHT 37, RIGHT 21, LANE_FOLLOW 6. Rendered rollouts show
   the cause: inside the large, unmarked junction discs the camera sees nearly uniform
   asphalt. The policy predicts a curved path even under STRAIGHT and drifts out of the route.
   Once off the expert's line, nothing in the input pulls it back. This is the compounding-error
   failure of behaviour cloning, amplified by a stylised junction design in the simulator.
3. **Signals are rarely obeyed** (about 4 red-light violations per km). Signal heads are about 3×5 px at
   160×96 (a limitation flagged in Phase 2), and a single frame gives no cue about the phase.
4. **Open-loop error does not predict closed-loop performance.** ADE is 4.7× better than
   constant velocity, yet only 8.7% of routes are completed. Seeds agree closely, so this is
   systematic, not seed noise.

### Assessment against the Phase 4 acceptance criterion

"The learned model can complete basic driving routes in closed loop, and its performance is
measured against a baseline." **Partially met.** The model completes some routes (13/150) and
41% of route distance on average, and is measured against the expert on paired scenarios. But
it is not a competent driver. Under the protocol this is reported as-is.

### Implications for later phases

- For RQ2 (temporal model), model A is a weak but well-measured baseline. A temporal model
  could plausibly help with signal phase and with recovery inside junctions.
- For introspection (Phase 6), model A fails often (about 1.4 collisions/km plus frequent route
  deviations). That gives many failure events, but a policy this weak makes "predicting
  failure" partly trivial (e.g. "at a junction → risky"). The heuristic baselines in the
  protocol (§6) must include such context cues.
- Options that change the *benchmark* or the *training method* (junction markings, DAgger,
  route target points) are listed in the README's open decisions and require sign-off before
  use. None has been applied.

## Phase 5 — Model B (temporal) vs. model A

Summary file: [`docs/results/phase5_temporal.json`](results/phase5_temporal.json)
(generated by `scripts/summarize_phase5.py` from closed-loop run
`20261102-124917_closed_loop_test_id` and the training runs).

### Design (fixed before results)

| Item | Value |
|---|---|
| Model B | Model A's compact CNN encoder, **frozen** → per-frame 256-d features → GRU(256) over H frames (oldest first) → MLP head that also gets [current speed, command]. 1.55 M parameters, 0.48 M trainable |
| Primary history | H = 4 frames at 10 Hz (0.3 s span), the protocol default. Speed history **not** fed (copycat risk) |
| Control | **B (H=1)**: identical architecture and training recipe without history. Separates "temporal context" from "retrained head" |
| Pairing | B seed k and B(H=1) seed k use model A seed k's encoder. All agents drive the same scenarios |
| Training | Cached features (computed once per split, eval mode). 30 epochs, AdamW 1e-3, cosine, batch 256, same stationary weighting as A, no photometric jitter (features are fixed) |
| Selection | Best val ADE |
| Test set | `test_id`, **150 routes** (10 maps × 15), fixed after the Phase 4 pilot. Phase 4's 50 scenarios are a subset |

### Closed loop (`test_id`, 150 routes; mean ± sd over 3 seeds)

| Metric | Expert | Model A | Model B (H=1) | **Model B (H=4)** |
|---|---|---|---|---|
| Route completion | 1.000 | 0.431 ± 0.002 | 0.473 ± 0.016 | 0.463 ± 0.026 |
| Success rate | 0.993 | 0.113 ± 0.018 | 0.151 ± 0.010 | 0.138 ± 0.025 |
| Episodes with a collision | 0.000 | 0.209 ± 0.010 | 0.236 ± 0.020 | 0.233 ± 0.012 |
| Driving score | — | 0.346 ± 0.006 | 0.362 ± 0.010 | 0.361 ± 0.019 |
| Collisions / km | 0 | 1.55 ± 0.07 | 1.59 ± 0.09 | 1.62 ± 0.17 |
| Red-light violations / km | 0 | 3.53 ± 0.15 | 3.68 ± 0.40 | 3.75 ± 0.18 |
| Off-road / km | 0 | 2.08 ± 0.10 | 1.92 ± 0.31 | 1.93 ± 0.35 |
| Route deviations / km | 0 | 2.97 ± 0.10 | 2.24 ± 0.15 | 2.43 ± 0.29 |
| Lane departures / km | 0 | 8.08 ± 0.66 | 8.43 ± 0.70 | 8.34 ± 0.20 |
| CPU latency p50 (6 parallel workers) | — | 11.5 ms | 12.4 ms | 15.0 ms |

The expert's single non-completion over 150 routes is a timeout (success 0.993, completion
0.9999).

**Paired differences** (per scenario, bootstrap 95% CI; "pooled" concatenates the 3 seed pairs
and ignores seed clustering, so per-seed CIs are given as well):

| Comparison | Route completion, pooled | per seed | Collision episodes, pooled | Red lights per episode, pooled |
|---|---|---|---|---|
| **B(H=4) − B(H=1)** (effect of history) | **−0.010 [−0.026, 0.006]** | −0.033 [−0.059, −0.007], +0.009 [−0.026, 0.045], −0.005 [−0.024, 0.013] | −0.002 [−0.027, 0.022] | −0.002 [−0.036, 0.031] |
| B(H=1) − A (effect of retrained head) | +0.042 [0.023, 0.061] | +0.046, +0.055, +0.024 (lower bounds 0.014, 0.015, −0.000) | +0.027 [−0.004, 0.058] | +0.069 [0.036, 0.104] |
| B(H=4) − A | +0.032 [0.014, 0.050] | +0.014, +0.064, +0.018 | +0.024 [−0.004, 0.051] | +0.067 [0.036, 0.100] |

Per-episode red-light counts rise with route completion (more junctions are reached). The
per-km rates are similar across models.

![Closed-loop results, Phase 5](assets/closed_loop_phase5_light.png)

### Open loop (`test_id`, 17,137 samples; mean ± sd over 3 seeds)

| ADE (m) | All | Start from rest (n=543) | Stopping (n=344) | Cruising (n=12,842) | Holding (n=3,408) |
|---|---|---|---|---|---|
| Constant velocity | 0.768 | 0.485 | 1.147 | 0.972 | 0.007 |
| Model A | 0.162 ± 0.002 | 0.287 ± 0.029 | 0.077 ± 0.010 | 0.192 ± 0.001 | 0.036 ± 0.014 |
| Model B (H=1) | 0.162 ± 0.003 | 0.266 ± 0.034 | 0.073 ± 0.005 | 0.190 ± 0.001 | 0.050 ± 0.015 |
| Model B (H=4) | 0.163 ± 0.004 | 0.254 ± 0.037 | 0.073 ± 0.009 | 0.188 ± 0.002 | 0.061 ± 0.019 |

Situations are defined in `data/labels.py::motion_situations` from the current speed and the 2 s
label.

![Open-loop ADE by situation](assets/situations_phase5_light.png)

### History ablations (val ADE, seed 0, frozen encoder unless stated)

| Variant | Val ADE (m) |
|---|---|
| Model A (reference) | 0.157 |
| B, H=1 | 0.157 |
| B, H=2 | 0.155 |
| **B, H=4 (primary)** | 0.154 |
| B, H=8 | 0.155 |
| B, H=4, stride 2 (0.6 s span) | 0.155 |
| B, H=4 + speed history | **0.149** |
| B, H=4, end-to-end (encoder initialised from A and fine-tuned, 12 epochs, 55 min) | 0.160 (epoch 4; val is noisy early, 0.163 at the last epoch) |

The speed-history gain comes mostly from *cruising* frames (0.169 vs 0.177 m), not from the
situations that need temporal reasoning (start from rest 0.335 vs 0.334). That is consistent
with an inertia shortcut, so it was not adopted as the primary model.

![History ablation](assets/history_ablation_light.png)

### Cost

| | Model A | Model B (H=4) |
|---|---|---|
| Training | 761–796 s (end to end, GPU) | 52–64 s + 43 s one-off feature caching per encoder |
| Peak GPU memory (training) | 744 MiB | 233 MiB |
| GPU inference, batch 1 (p50) | 3.4 ms | 3.4 ms (incremental: encode newest frame + GRU); 3.3 ms full 4-frame forward |
| Parameters (trainable) | 1.15 M (1.15 M) | 1.55 M (0.48 M) |

### Findings

1. **H1 (temporal representations improve closed-loop driving) is not supported in this
   setup.** Against its proper control (same frozen features, same head training, no
   history), B(H=4) changes neither route completion (pooled −0.010 [−0.026, 0.006]) nor
   collisions nor red-light violations. The history ablation (H = 1…8) moves val ADE by at most
   0.003 m.
2. **The apparent B > A gain is a training-recipe effect, not a temporal one.** B(H=1) beats A
   by +0.042 route completion, the same as B(H=4). Without the H=1 control this would have
   been misread as evidence for H1.
3. **Where history might help, the effect is small and uncertain.** Start-from-rest ADE goes
   0.287 → 0.266 → 0.254 m (A → B(H=1) → B(H=4)), which is within one seed sd. Holding gets
   slightly worse with history (0.036 → 0.061 m): the model occasionally predicts creeping
   forward while stopped.
4. **Failure modes are unchanged.** 76–79% of failure-terminated episodes still end at junctions
   (A 308/399, B(H=1) 291/382, B(H=4) 307/388), and the
   red-light violation rate stays near 3.5–3.8 / km.
5. **Scope.** The encoder was trained single-frame and then frozen, and the history is short
   (0.3 s by default, up to 0.7 s). The negative result applies to *temporal aggregation of
   single-frame features*. It is not a statement about temporal models in general.
6. **Freezing the encoder is not the bottleneck** (single seed). Fine-tuning the encoder
   jointly with the GRU (H=4, end to end) reaches val ADE 0.160 / test ADE 0.167. On the same
   150 routes it completes 0.436 of the route distance, vs 0.447 for frozen B seed 0 (paired
   −0.012 [−0.054, 0.032]) and 0.433 for A seed 0 (+0.002 [−0.039, 0.044]). Its training loss
   keeps falling (0.086) while val ADE plateaus, i.e. mild overfitting. It costs 55 min vs about 1
   min for the cached-feature model (run `20261102-142523_closed_loop_test_id`, summarised
   under `ablation_closed_loop` in the summary file).

### Assessment against the Phase 5 acceptance criterion

"The temporal model has been trained and evaluated under the same conditions as the
single-frame baseline." **Met.** Same data, the same 150 paired test routes, 3 seeds, the same
controller and metrics, plus a control that isolates the temporal effect. Training and inference
overhead were measured. Prediction failures were analysed by motion situation and by failure
location.

## Phase 6 — Failure prediction (self-introspection)

Summary file: [`docs/results/phase6_introspection.json`](results/phase6_introspection.json)
(run `20261102-161901_introspection`, generated by `scripts/run_introspection.py` and
`scripts/analyze_introspection.py`).

### Design (fixed before results)

| Item | Value |
|---|---|
| Policy under study | Model B (H=4), seeds 0–2. **C = B + introspection head**, so C drives exactly like B |
| Label | y_t = 1 iff a collision, off-road, route deviation, red-light violation or stall occurs in (t, t + 2 s]. Lane departure is excluded (ablation below) |
| Head inputs (non-privileged, time ≤ t) | Detached GRU state (256), speed, command, predicted waypoints (20) |
| Head | MLP 284 → 128 → 64 → 1, class-weighted BCE, up to 40 epochs; the epoch with the best intro_val PR-AUC is kept |
| Calibration | Platt scaling (scale + intercept) on intro_cal, applied to **every** predictor |
| Alarm threshold | Fixed on intro_cal at a 10% frame-level false-positive rate; an alarm needs 2 consecutive steps above it |
| Non-privileged baselines | Logistic models on: speed; **context** (speed + command, i.e. "near a junction"); novelty (Mahalanobis distance of encoder features to the expert data); prediction inconsistency between steps; all heuristics combined (+ predicted turn) |
| Privileged reference | Logistic model on time-to-collision along the route, gap, lateral offset, junction flag and speed. **Not deployable**; a simple privileged reference, not an upper bound |
| Splits (by map) | intro_train 4000–4015 (160 episodes), intro_val 4016–4019 (40), intro_cal 5000–5005 (60), test = the 150 test_id routes from Phase 5 |

Ensemble-disagreement baselines (protocol §6, item 2) need Phase 7's uncertainty models and
are deferred to Phase 7.

**Determinism check.** For every seed, the 150 recorded test rollouts reproduce the Phase 5
closed-loop episodes of model B exactly (maximum completion difference 0.0). The
introspection test set is literally the driving test set.

**Causality.** Recording the same scenario with a shorter time limit gives identical
introspection inputs for the shared prefix (`tests/introspection/test_rollouts.py`).

### Data (per seed; test_id)

About 47–50k decision steps per seed, positive rate 8.4–9.0%, and 208–214 failure events in
135–136 of 150 episodes. Events per seed: collision 33–36, off-road 37–49, route deviation
47–58, red light 78–83, stall 0.

### Test results (mean ± sd over 3 policy seeds)

| Predictor | AUROC | PR-AUC | Brier | ECE | Events detected | Median lead time | False alarms / km |
|---|---|---|---|---|---|---|---|
| **Introspection (C)** | **0.971 ± 0.003** | **0.796 ± 0.012** | **0.033** | **0.011** | **98.7%** | 2.1 s | 19.2 |
| All heuristics | 0.828 ± 0.021 | 0.307 ± 0.018 | 0.069 | 0.020 | 70.3% | 1.0 s | 19.2 |
| Context (speed + command) | 0.780 ± 0.013 | 0.194 ± 0.020 | 0.073 | 0.036 | 36.8% | 4.5 s | 4.6 |
| Novelty | 0.745 ± 0.048 | 0.220 ± 0.032 | 0.073 | 0.018 | 76.6% | 0.6 s | 17.0 |
| Inconsistency | 0.668 ± 0.022 | 0.144 ± 0.015 | 0.078 | 0.039 | 44.5% | 0.6 s | 39.5 |
| Speed | 0.559 ± 0.023 | 0.087 ± 0.001 | 0.079 | 0.061 | 3.2% | — | 9.6 |
| Oracle (privileged) | 0.865 ± 0.015 | 0.364 ± 0.011 | 0.067 | 0.035 | 59.7% | 1.9 s | 9.0 |

Introspection AUROC 95% CIs (episode bootstrap): [0.962, 0.978], [0.967, 0.980],
[0.960, 0.977]. Prevalence is 0.084–0.090, which is the PR-AUC of a random predictor.

**H2 (introspection beats the best non-privileged heuristic).** The best heuristic is "all
heuristics" for every seed. Paired differences, episode bootstrap 95% CI:

| Seed | ΔAUROC (C − heuristics) | ΔPR-AUC |
|---|---|---|
| 0 | +0.166 [0.145, 0.189] | +0.509 [0.451, 0.558] |
| 1 | +0.138 [0.119, 0.160] | +0.485 [0.432, 0.535] |
| 2 | +0.124 [0.108, 0.141] | +0.473 [0.415, 0.522] |

![ROC and PR curves](assets/introspection_roc_pr_light.png)
![Metrics across seeds](assets/introspection_metrics_light.png)

### Anticipation vs. recognition

Some events register only once the situation is visibly bad (route deviation > 5 m, footprint
off the road), so a predictor could score well by *recognising* an ongoing failure. The analysis
stratifies with privileged state, used for analysis only:

| Stratum (share of all positives) | Introspection AUROC / PR-AUC | All heuristics | Context | Oracle |
|---|---|---|---|---|
| All frames (100%) | 0.971 / 0.796 | 0.828 / 0.307 | 0.780 / 0.194 | 0.865 / 0.364 |
| Nominal frames, \|lateral\| < 1 m (55%) | 0.975 / 0.748 | 0.801 / 0.156 | 0.774 / 0.126 | 0.862 / 0.224 |
| **Anticipation**: positives 1–2 s ahead and nominal, vs nominal negatives (32%) | **0.972 / 0.570** | 0.752 / 0.067 | 0.769 / 0.078 | 0.824 / 0.106 |

By failure type (AUROC, mean of 3 seeds): collision 0.890 (heuristics 0.739, oracle 0.808);
red light 0.953 (0.750 / 0.806); off-road 0.938 (0.826 / 0.812); route deviation 0.959
(0.923 / 0.945).

### Calibration and warnings

- **Calibration:** the weighted-BCE head is miscalibrated as expected (ECE 0.037–0.076).
  Platt scaling on intro_cal brings test ECE to 0.006–0.014.
- **Warnings:** at the intro_cal threshold, 98.7% of failure events have an active alarm within
  the 2 s before them. The median lead time is 2.1 s; it peaks near the 2 s training horizon,
  and persistent alarms reach up to about 6 s. The price is about 19 false alarm onsets per km at
  this operating point. Phase 8 must choose thresholds by the cost of interventions, not by
  this fixed FPR.

![Calibration](assets/introspection_reliability_light.png)
![Lead time](assets/introspection_lead_time_light.png)

### Ablations (introspection head, mean of 3 seeds; context heuristic for comparison)

| Label | Prevalence | AUROC | PR-AUC | Context AUROC |
|---|---|---|---|---|
| Failure within 1 s | 0.043 | 0.979 | 0.735 | 0.763 |
| **Failure within 2 s (primary)** | 0.087 | 0.971 | 0.796 | 0.780 |
| Failure within 3 s | 0.130 | 0.958 | 0.805 | 0.802 |
| Within 2 s, lane departure counted as failure | 0.152 | 0.970 | 0.849 | 0.768 |

### Findings

1. **RQ3 / H2 supported in this setting.** A small head on the frozen policy's own GRU state
   and predictions anticipates failures far better than every non-privileged heuristic and
   than the simple privileged reference. AUROC is 0.971 vs 0.828, and PR-AUC 0.80 vs 0.31.
   This holds for every seed with tight CIs, and it holds in the anticipation stratum.
2. **It is not just "junctions are risky".** The context heuristic (speed + command)
   captures the junction prior (AUROC 0.78). The learned head adds most of its value in the
   cases the prior cannot separate: PR-AUC 0.57 vs 0.08 in the anticipation stratum.
3. **Why it works so well here, and why that is a limitation.** Model B fails often and
   systematically: 135 of 150 test episodes contain a failure, and red-light runs are common
   because it rarely stops. Its internal state therefore carries much of the information
   needed to predict its own failures (e.g. approaching a stop line without slowing; drifting
   inside a junction). With a more competent policy, failures will be rarer and less
   systematic, and these numbers should not be expected to transfer. H5 (degradation under
   shift) is tested in Phase 9.
4. **Calibration requires a held-out step.** Raw head probabilities are not calibrated.
   Calibration on intro_cal transfers to test, so the probabilities can be used for
   thresholding (H3 is tested in Phase 8).
5. **High recall comes with frequent alarms.** At the 10%-FPR operating point there are about
   19 alarm onsets per km. Whether acting on them helps more than it costs (RQ5) is Phase 8's
   question.

### Assessment against the Phase 6 acceptance criterion

"The introspection model produces evaluated future-failure probabilities without using future
information as input." **Met.**
- **Inputs:** strictly causal, with a test.
- **Labels:** strictly future.
- **Evaluation:** AUROC, PR-AUC, Brier, ECE, reliability, lead time and false alarms, against
  four heuristics plus a privileged reference, with 3 seeds and episode-level CIs.

## Phase 7 — Trajectory uncertainty

Summary file: [`docs/results/phase7_uncertainty.json`](results/phase7_uncertainty.json)
(run `20261102-183652_uncertainty`, `scripts/run_uncertainty.py`).

### Design (fixed before results)

| Item | Value |
|---|---|
| Aleatoric | Model B with a probabilistic head: mean + Laplace scale b per waypoint coordinate, trained with Laplace NLL (variance 2b²) |
| Epistemic | Deep ensemble, M = 5 probabilistic GRU heads per encoder seed (15 in total), each on model A seed k's **frozen** encoder |
| Baseline | MC dropout on deterministic model B (20 passes, dropout p = 0.1 in the head) |
| Combined | Ensemble + Laplace: total variance = mean aleatoric + variance of member means |
| Uncertainty summary | Mean over waypoints of √(var_x + var_y) (m). High error = ADE above the 90th percentile of the ensemble's clean val ADE (0.39–0.41 m) |
| Calibration | One σ-scale per method, fitted on clean val so that 68.3% of coordinates satisfy \|e\| ≤ s·σ |
| Shift preview | test_id images with Gaussian noise (σ = 20), 9-px motion blur, or a 25% black occlusion; seeded, same frames for every method. The full suite is Phase 9 |
| Failure link | Uncertainty recomputed offline on the recorded Phase 6 rollouts. Histories are rebuilt from the recorded features and reproduce B's recorded predictions to ≤ 0.6 mm (float16 rounding). Each signal is used alone (logistic + Platt) and as extra input to the introspection head |

Ensemble members reach val ADE 0.155–0.161, the same as deterministic B (0.154–0.160), so
NLL training costs no accuracy.

### Open loop, clean test_id (mean ± sd, 3 seeds)

| Method | ADE (m) | Mean σ raw (m) | Spearman ρ(σ, error) | AUROC (high error) | AUSE ↓ | σ-scale (val) | 1σ / 2σ coverage after scaling |
|---|---|---|---|---|---|---|---|
| MC dropout | 0.167 | 0.138 | 0.46 ± 0.01 | 0.61 ± 0.01 | 0.385 | ×1.27–1.64 | 0.66 / 0.82 |
| Laplace head | 0.162 | 0.230 | 0.57 ± 0.03 | 0.70 ± 0.02 | 0.291 | ×0.43–0.45 | 0.67 / 0.82 |
| Ensemble | **0.160** | 0.022 | 0.57 ± 0.05 | 0.69 ± 0.05 | 0.301 | ×3.9–4.2 | 0.68 / 0.83 |
| Ensemble + Laplace | **0.160** | 0.232 | 0.57 ± 0.04 | 0.70 ± 0.01 | 0.299 | ×0.42 | 0.68 / 0.82 |

Deterministic model B: ADE 0.163 ± 0.004.

- **Raw scales are badly off in opposite directions.** The ensemble is about 4× over-confident;
  its 1σ covers 33% of residuals. The Laplace head is about 2× too wide (1σ covers 85%). A single
  scale on val fixes 1σ coverage on test (0.66–0.68).
- **2σ coverage stays at about 0.82 instead of 0.95.** Errors are heavy-tailed, so a Gaussian
  interval calibrated at 1σ is too narrow in the tails. Because of the same tails, the
  scale that fixes 1σ coverage *raises* the Gaussian NLL for the Laplace-based methods
  (−1.14 → +1.51). One scalar cannot calibrate both the centre and the tails.

![Uncertainty vs error](assets/uncertainty_vs_error_light.png)
![Sparsification](assets/uncertainty_sparsification_light.png)

### Under image corruptions (preview of Phase 9; mean of 3 seeds)

| Condition | Ensemble-mean ADE | Calibrated σ, Ensemble | Calibrated σ, Laplace | ρ(σ, error), Ensemble + Laplace | 1σ coverage, Ensemble + Laplace |
|---|---|---|---|---|---|
| clean | 0.160 | 0.09 | 0.10 | 0.57 | 0.68 |
| noise | 0.374 (×2.3) | 0.11 | 0.11 | 0.76 | 0.45 |
| blur | 0.208 (×1.3) | 0.10 | 0.11 | 0.42 | 0.60 |
| occlusion | 0.674 (×4.2) | 0.16 | 0.13 | 0.45 | 0.30 |

![Corruptions](assets/uncertainty_corruptions_light.png)

**Uncertainty under-reacts to distribution shift.** Errors grow 1.3–4.2× while calibrated
uncertainty grows only 1.0–1.8×, so interval coverage collapses (to 0.30 under occlusion).
*Within* a shifted condition, σ still ranks errors (ρ 0.42–0.76). The most likely cause is that
every ensemble member shares the frozen encoder: corrupted images are mapped to features on
which the heads agree. This is a central limitation for Phase 9.

### Uncertainty as a failure predictor (test_id rollouts of model B; 3 seeds)

| Predictor | AUROC | PR-AUC |
|---|---|---|
| Ensemble disagreement (epistemic) | 0.662 ± 0.029 | 0.160 ± 0.042 |
| Laplace scale (aleatoric) | 0.521 ± 0.011 | 0.084 ± 0.005 |
| MC dropout variance | 0.630 ± 0.021 | 0.107 ± 0.004 |
| All three uncertainty signals | 0.741 ± 0.036 | 0.216 ± 0.054 |
| Introspection (C), retrained here | 0.971 ± 0.003 | 0.796 ± 0.012 |
| Introspection + uncertainty inputs | 0.970 ± 0.003 | 0.796 ± 0.001 |

Adding uncertainty to the introspection head changes AUROC by −0.004 [−0.007, 0.001],
−0.003 [−0.004, −0.001] and +0.004 [0.000, 0.007] for the three seeds. That is no consistent
gain. PR-AUC CIs all include 0.

![Failure link](assets/uncertainty_failure_link_light.png)

### Cost (batch 1, p50; encoder on the newest frame + temporal heads)

| | GPU | CPU (1 thread) |
|---|---|---|
| Deterministic B | 3.1–3.5 ms | 6.1 ms |
| Laplace head | 3.2–3.5 ms | 6.0–6.1 ms |
| Ensemble, 5 heads (shared encoder) | 6.8–7.1 ms | 8.8–9.4 ms |
| MC dropout, 20 passes | 21.6–24.0 ms | 19.3–28.9 ms |

(One outlier: deterministic B on GPU for seed 1 measured 7.0 ms, likely a transient.)

### Findings

1. **RQ4 (trajectory part).** Uncertainty from the Laplace head or the head ensemble ranks
   prediction errors moderately well (ρ ≈ 0.57, AUROC ≈ 0.70). MC dropout is weaker. Raw scales
   are wrong by 2–4×, and a single val-fitted scale fixes central coverage but not the tails.
2. **Ensembling gives a small accuracy gain** (ADE 0.160 vs 0.163) for about 2× head latency. The
   encoder is shared, so the overhead stays small.
3. **Epistemic uncertainty does not track distribution shift here.** It rises far less than the
   error under image corruptions, so intervals become badly over-confident. With a frozen
   shared encoder, "ensemble disagreement" mostly measures head disagreement, not unfamiliar
   input.
4. **Failure probability and trajectory uncertainty are different quantities.** Uncertainty
   signals predict failures poorly (best AUROC 0.74 combined), and they add nothing on top of the
   introspection head. The uncertainty GIF shows this directly: in the run-up to a collision,
   ensemble disagreement stays flat while P(failure) rises to 0.94. Introspection captures
   *what the policy is about to do* in a risky context. Trajectory uncertainty captures *how
   precisely the next 2 s can be predicted*, and those diverge.

### Assessment against the Phase 7 acceptance criterion

"Uncertainty estimates are evaluated quantitatively and their limitations are documented."
**Met.**
- **Evaluated:** ranking quality, sparsification, NLL, coverage before and after calibration,
  shift sensitivity, failure-prediction value and latency, for 3 methods plus the combination
  over 3 seeds.
- **Limitations documented:** shared encoder, heavy tails, and under-reaction to shift.

## Benchmark v2 — the same pipeline on realistic junctions and signals

Pre-registration: [`docs/benchmark_v2.md`](benchmark_v2.md), decision D52. v2 changes only
map rendering and kerb geometry:
- chamfered junctions instead of 29 m discs;
- guide markings through junctions;
- larger signal heads plus near-side heads.

The same seeds, splits, models, training recipes and analysis scripts were re-run
(`scripts/run_v2_pipeline.sh`). v1 results above are unchanged.

**Gate (passed).** The expert completes 99/100 routes on maps 200–209 with zero infractions,
identical to v1. The expert dataset `expert_v2` has exactly the same episodes, poses and
labels as `expert_v1`; only the images differ (all sampled frames). The comparison therefore
isolates the effect of what the camera sees.

![v1 vs v2](assets/benchmark_v1_v2.png)

### Driving (test_id, 150 paired routes; mean ± sd over 3 seeds)

Summary file: [`docs/results/phase5_temporal_v2.json`](results/phase5_temporal_v2.json).

| | v1 completion | **v2 completion** | v2 success | v2 collision episodes | v2 off-road / km (v1) | v2 route deviation / km (v1) | v2 red light / km (v1) | Failures in junctions, v1 → v2 |
|---|---|---|---|---|---|---|---|---|
| Expert | 1.000 | **1.000** | 0.993 | 0.00 | 0 (0) | 0 (0) | 0 (0) | — |
| Model A | 0.431 ± 0.002 | **0.409 ± 0.035** | 0.096 | 0.182 | 4.00 (2.08) | 1.71 (2.97) | 3.24 (3.53) | 77% → 83% |
| Model B (H=1) | 0.473 ± 0.016 | **0.411 ± 0.031** | 0.089 | 0.193 | 3.92 (1.92) | 1.71 (2.24) | 3.54 (3.68) | 76% → 85% |
| Model B (H=4) | 0.463 ± 0.026 | **0.388 ± 0.034** | 0.064 | 0.193 | 4.61 (1.93) | 1.61 (2.43) | 3.62 (3.75) | 79% → 84% |

Open-loop test ADE is unchanged (0.163 for all three; v1 0.162–0.163). Val ADE is
0.150–0.157, marginally lower than v1.

Paired differences on v2 (pooled over seeds, 95% bootstrap CI):
- B(H=4) − B(H=1) route completion −0.024 [−0.042, −0.006];
- B(H=1) − A +0.002 [−0.015, 0.019];
- B(H=4) − A −0.022 [−0.042, −0.002].

### What changed and why

1. **The policies did not become more competent.** Route completion is slightly *lower* on v2
   (−0.02 to −0.08), even though open-loop error is identical and the expert is unaffected.
2. **Failure modes moved, they did not disappear.** For model B (all seeds), terminal outcomes
   went from 125 off-road / 158 route deviations (v1) to 248 off-road / 86 route deviations
   (v2). The policy still drifts inside junctions. On v1's wide disc the drift usually ended
   as a route deviation while still on asphalt; v2's kerbs end it sooner as an off-road
   event.
3. **Right turns became the main failure point.** Junction failures ending on a right-turn
   connector rose from 84–97 to 135–139 per model. The chamfered kerb leaves little room
   inside the right-turn path. The expert follows the path exactly and never touches it,
   but the learned policies cut the corner slightly.
4. **The visual aids helped only marginally.** Collision episodes fell (about 0.21–0.24 →
   0.18–0.19) and red-light violations per km dropped slightly (3.5–3.8 → 3.2–3.6). The
   guide lines did not stop junction drift.
5. **The temporal model is now slightly worse than its control** (−0.024 [−0.042, −0.006]),
   consistent with H1 not being supported on either benchmark.

**Assessment.** The pre-registered changes made the benchmark *stricter* (realistic kerbs
penalise corner cutting) but did not make behaviour cloning more competent. The dominant
problem is compounding error in junctions, not the absence of visual cues. As registered,
this is reported as a negative result. The remedy listed as the fallback in the
pre-registration, DAgger, addresses compounding error directly.

### Failure prediction on v2 (Phase 6 pipeline, unchanged)

Summary file: [`docs/results/phase6_introspection_v2.json`](results/phase6_introspection_v2.json).
For all three seeds, the v2 test rollouts reproduce the v2 closed-loop episodes exactly
(maximum completion difference 0.0; checked post hoc, see the note in the summary). The test
data covers 38–46k decision steps per seed, positive rate 8.8–10.9%, and 203–210 failure
events in 140–147 of 150 episodes. Off-road is now the most common event (71–90 per seed),
then red light (64–66).

| Predictor (v2, mean ± sd, 3 seeds) | AUROC | PR-AUC | ECE | Events detected | Median lead | False alarms / km |
|---|---|---|---|---|---|---|
| **Introspection (C)** | **0.973 ± 0.006** | **0.815 ± 0.033** | 0.014 | 99.2% | 2.3 s | 20.2 |
| All heuristics | 0.821 ± 0.022 | 0.327 ± 0.027 | 0.035 | 62.7% | 2.6 s | 14.9 |
| Context (speed + command) | 0.771 ± 0.010 | 0.210 ± 0.024 | 0.059 | 49.2% | 3.8 s | 7.9 |
| Novelty | 0.727 ± 0.044 | 0.198 ± 0.041 | 0.031 | 60.1% | 0.7 s | 15.8 |
| Oracle (privileged) | 0.857 ± 0.009 | 0.353 ± 0.066 | 0.045 | 69.2% | 1.6 s | 9.4 |
| *v1 introspection, for comparison* | *0.971 ± 0.003* | *0.796 ± 0.012* | *0.011* | *98.7%* | *2.1 s* | *19.2* |

- **H2 on v2:** ΔAUROC (C − all heuristics) is +0.173 [0.149, 0.195], +0.148 [0.127, 0.167] and
  +0.133 [0.114, 0.152]. ΔPR-AUC is +0.511, +0.515 and +0.435, all CIs above 0.
- **Anticipation stratum** (positives 1–2 s ahead, car still within 1 m of its lane centre;
  35% of positives): introspection AUROC 0.972 / PR-AUC 0.582, vs heuristics 0.752 / 0.087 and
  oracle 0.805 / 0.108.
- **By failure type (AUROC):** collision 0.880, red light 0.945, off-road 0.959, route
  deviation 0.933. The privileged oracle is slightly better on route deviation only (0.955).
- **Calibration:** raw ECE is 0.038–0.060, and 0.014 after Platt scaling.
- **Ablations:** AUROC 0.981 at a 1 s horizon, 0.962 at 3 s, and 0.976 with lane departure
  counted as a failure.

**The introspection result replicates on a benchmark with different failure modes.**
Off-road now dominates where route deviations did before, yet AUROC, PR-AUC, calibration and
the anticipation analysis are within seed noise of v1. This is the most robust finding so far.
The caveat from v1 still applies: the policy fails in 93–98% of episodes, so its failures
remain systematic and predictable.

### Trajectory uncertainty on v2 (Phase 7 pipeline, unchanged)

Summary file: [`docs/results/phase7_uncertainty_v2.json`](results/phase7_uncertainty_v2.json).
The 15 ensemble members reach val ADE 0.154 on average (v1 0.158). Rollout reconstruction is
≤ 0.6 mm.

| Ensemble + Laplace (mean of 3 seeds) | v1 ADE | v2 ADE | v1 ρ(σ, error) | v2 ρ | v1 1σ coverage | v2 1σ coverage |
|---|---|---|---|---|---|---|
| clean | 0.160 | 0.162 | 0.57 | 0.51 | 0.68 | 0.68 |
| noise | 0.374 | 0.285 | 0.76 | 0.67 | 0.45 | 0.49 |
| blur | 0.208 | 0.186 | 0.42 | 0.45 | 0.60 | 0.62 |
| occlusion | 0.674 | 0.591 | 0.45 | 0.53 | 0.30 | 0.32 |

- **Shift sensitivity is unchanged.** Under occlusion the error grows ×3.6 while calibrated σ
  grows ×2.0 (ensemble) and ×1.2 (Laplace), so coverage collapses as on v1. v2 images are
  somewhat more robust to noise and occlusion (lower ADE), plausibly because the guide lines
  and kerbs give more redundant cues.
- **Failure prediction from uncertainty** (AUROC): ensemble disagreement 0.726, Laplace scale
  0.531, MC dropout 0.555, all signals combined 0.768. Introspection reaches 0.973.
- **Added to introspection:** ΔAUROC of +0.003 [0.001, 0.005], −0.001 [−0.002, 0.001] and
  +0.001 [−0.001, 0.003]. No practically relevant gain, as on v1.

### Conclusion of the v1 → v2 comparison

Comparison file: [`docs/results/benchmark_v1_v2.json`](results/benchmark_v1_v2.json).

![v1 vs v2 results](assets/benchmark_v1_v2_results_light.png)

| Claim | v1 | v2 | Status |
|---|---|---|---|
| Expert solves the task | 99.3% routes, 0 infractions | same | robust |
| BC policies drive competently (RQ1) | completion 0.43–0.47 | 0.39–0.41 | **not achieved on either** |
| Temporal context helps (H1) | −0.010 [−0.026, 0.006] | −0.024 [−0.042, −0.006] | **not supported on either** |
| Introspection beats heuristics (H2) | ΔAUROC +0.12 to +0.17 | +0.13 to +0.17 | **supported on both** |
| Calibrated failure probabilities (RQ4) | ECE 0.011 | 0.014 | supported on both |
| Trajectory uncertainty ≠ failure risk | adds ±0.004 | adds ≤ +0.003 | robust |
| Uncertainty under-reacts to image shift | coverage 0.30 under occlusion | 0.32 | robust |

The redesign did not achieve what it was meant to: a more competent policy before Phase 8.
Behaviour cloning still fails inside junctions on both benchmarks; v2's kerbs only change
how those failures register (off-road instead of route deviation, mostly on right turns). The
introspection and uncertainty findings, by contrast, hold on both benchmarks. Phase 8 can run
on v2 (gate passed), but the policy-competence problem is unchanged. The pre-registered
fallback, DAgger, targets it directly.

## Phase 8 — Risk-adaptive control (RQ5 / H4)

Summary file: [`docs/results/phase8_risk_adaptive.json`](results/phase8_risk_adaptive.json)
(run `20261211-172727_phase8`, generated by `scripts/run_phase8.py`). Protocol, written before
any episode: [`docs/phase8_protocol.md`](phase8_protocol.md), including its deviation log.

### Design (fixed before results)

| Item | Value |
|---|---|
| Policy | Model B (H=4) v2, seeds 0–2, unchanged. Only the target speed handed to the controller changes; the predicted path never does |
| D | Phase 6 introspection head → alarm (p > threshold for 2 steps) → **risk-adaptive planner**: CAUTION immediately on alarm, target speed capped, release after 1.0 s without alarm (the C++ safety gate's rule) |
| C | The plain policy. Reproduces the Phase 5 episodes exactly (max completion difference 0.0, all seeds) |
| S | **Matched slowdown**: target speed × k for the whole episode, k chosen so that S's mean speed equals D's on the selection set (k = 0.869: 2.14 vs 2.18 m/s; test 2.14 vs 2.24 m/s) |
| H / O | Same planner, triggered by the Phase 6 "all heuristics" model / the privileged oracle, refitted with the Phase 6 procedure. The refit reproduces the Phase 6 Platt parameters and thresholds exactly |
| Thresholds | Per trigger at a frame-level FPR on intro_cal, so all triggers spend **the same false-alarm budget** |
| Operating point | Chosen on val + intro_val (70 routes × 3 seeds) by maximum driving score over FPR ∈ {5, 10, 20%} × cap ∈ {5, 3, 0 m/s}: **5% FPR, cap 0 (stop)** |
| Test | `test_id`, 150 routes × 3 seeds = 450 pairs; bootstrap CIs over pairs (10,000 resamples) |
| Primary metric | Failure episode: the episode contains a collision, off-road, route deviation, red-light violation or stall |

### Test results (450 paired episodes)

![Phase 8 arms](assets/risk_adaptive_phase8_light.png)

| Arm | Failure episodes | Collision episodes | Completion | Success | Driving score | Mean speed | Interventions / km | Time in CAUTION |
|---|---|---|---|---|---|---|---|---|
| C policy | 95.8% | 19.3% | 0.388 | 6.4% | 0.312 | 4.34 | – | – |
| **D introspection + planner** | **78.4%** | 16.2% | **0.516** | **20.2%** | **0.488** | 2.24 | 21.5 | 38% |
| S matched slowdown | 98.0% | 14.0% | 0.299 | 2.0% | 0.275 | 2.14 | – | – |
| H heuristic + planner | 96.0% | 23.1% | 0.344 | 3.1% | 0.277 | 3.06 | 22.5 | 43% |
| O oracle + planner | 96.2% | 18.0% | 0.340 | 4.4% | 0.284 | 2.93 | 11.9 | 45% |

Paired differences (mean [95% CI], percentage points for rates):

| | Failure episodes | Collision episodes | Completion | Driving score |
|---|---|---|---|---|
| **D − C** | **−17.3 [−20.9, −13.8]** | −3.1 [−7.8, 1.6] | +0.129 [0.101, 0.157] | +0.176 [0.148, 0.204] |
| **D − S** | **−19.6 [−23.3, −15.8]** | +2.2 [−2.0, 6.7] | +0.217 [0.189, 0.246] | +0.213 [0.184, 0.243] |
| D − H | −17.6 [−21.3, −13.8] | −6.9 [−11.6, −2.2] | +0.173 [0.148, 0.198] | +0.212 [0.186, 0.238] |
| D − O | −17.8 [−21.8, −13.8] | −1.8 [−6.4, 2.7] | +0.176 [0.147, 0.205] | +0.204 [0.174, 0.233] |
| S − C | +2.2 [0.0, 4.4] | −5.3 [−10.0, −0.7] | −0.088 [−0.113, −0.064] | −0.038 [−0.061, −0.014] |

**H4 is supported** under the pre-registered rule: D has fewer failure episodes than both C and
the matched slowdown S, with both CIs below zero.

### What D changes: failure types (share of episodes containing each event)

| Arm | Off-road | Route deviation | Red light | Collision | Stall |
|---|---|---|---|---|---|
| C | 55.1% | 19.6% | 40.4% | 19.3% | 0.0% |
| D | **3.6%** | 8.0% | **2.2%** | 16.2% | **50.9%** |
| S | 56.2% | 27.8% | 5.6% | 14.0% | 0.2% |

### Earlier or stronger reaction (exploratory: all 9 operating points on test)

![Cost vs benefit](assets/risk_adaptive_tradeoff_light.png)

| Threshold (frame FPR) | Response | Failure episodes | Driving score | Mean speed | Interventions / km | Unnecessary interventions / km* |
|---|---|---|---|---|---|---|
| 5% | cap 5 m/s | 88.0% | 0.380 | 4.18 | 7.8 | 4.7 |
| 5% | cap 3 m/s | 84.0% | 0.424 | 3.74 | 12.6 | 5.5 |
| **5%** | **stop** | **78.4%** | **0.488** | 2.24 | 21.5 | 7.1 |
| 10% | cap 5 m/s | 88.9% | 0.386 | 4.11 | 10.0 | 8.6 |
| 10% | cap 3 m/s | 84.0% | 0.426 | 3.60 | 15.2 | 8.8 |
| 10% | stop | 82.4% | 0.435 | 1.94 | 27.1 | 12.8 |
| 20% | cap 5 m/s | 87.3% | 0.408 | 3.95 | 13.1 | 10.4 |
| 20% | cap 3 m/s | 86.4% | 0.413 | 3.45 | 19.2 | 11.8 |
| 20% | stop | 90.0% | 0.325 | 1.42 | 47.3 | 36.4 |

\* Interventions per km on the 19 routes (of 450) that C drove to completion without any
failure event: a proxy, because an intervention there may still have prevented a near miss.
The small number of such routes makes this the least certain column.

### Milder constant slowdowns (exploratory, test, 450 paired episodes)

The matched slowdown S uses k = 0.869, chosen so that S drives as slowly as D on average. A
reviewer may ask whether a *gentler* constant slowdown already helps. Two extra arms were run
on test after the main analysis, with the internal controller and the same 3 seeds:

| Arm | Failure episodes | Driving score | Completion | Mean speed |
|---|---|---|---|---|
| C policy | 95.8% | 0.312 | 0.388 | 4.34 |
| S, k = 0.975 | 82.2% | 0.467 | 0.519 | 3.74 |
| S, k = 0.950 | 80.7% | 0.491 | 0.512 | 3.32 |
| S, k = 0.869 (matched) | 98.0% | 0.275 | 0.299 | 2.14 |
| **D** | **78.4%** | 0.488 | 0.516 | 2.24 |

Paired differences (mean [95% CI], percentage points for rates):

| | Failure episodes | Collision episodes | Driving score |
|---|---|---|---|
| S(0.975) − C | −13.6 [−17.3, −9.8] | – | +0.154 |
| S(0.950) − C | −15.1 [−18.9, −11.6] | – | – |
| D − S(0.975) | −3.8 [−7.3, −0.2] | +7.6 [+3.3, +11.6] | +0.021 [−0.006, 0.049] |
| D − S(0.950) | −2.2 [−5.8, +1.3] | +8.9 [+4.9, +12.9] | −0.002 |

**Reading.** Slowing down a little everywhere already removes most of the failures that D
removes, and with fewer collisions. The speed-matched slowdown fails because at k = 0.869 the
policy (trained at normal speed) leaves its training distribution and stalls or drifts. So the
fair statement is narrower than the pre-registered H4 test suggests: D beats a slowdown of the
same mean speed by a wide margin, but its advantage over a well-chosen mild slowdown is small
(−3.8 points at k = 0.975) or not significant (k = 0.950), and it costs more collisions. The
pre-registered result stands; this is a limit on how much of it is due to *timing*.

### Findings

- **Acting on the introspection signal helps.** At the same mean speed, slowing down
  everywhere (S) is no better than not reacting at all; stopping when the head warns cuts
  failure episodes by 17 points against C and 20 against S. But a *mild* constant slowdown
  (k = 0.95–0.975) gets most of the same benefit with fewer collisions (see above), so the part
  that is clearly due to timing is small.
- **The learned head is the useful trigger.** With the same planner and the same 5%
  false-alarm budget, the heuristic and the privileged oracle triggers do not reduce failures.
  Their Phase 6 AUROCs were lower (0.80 / 0.86 vs 0.97), and the oracle's features describe
  the lead vehicle, while most failures here are lane-keeping failures (off-road, route
  deviation) that it cannot see coming.
- **What D buys is a different failure mode.** Off-road exits (55% → 4%) and red-light
  violations (40% → 2%) almost vanish, and route completion rises from 39% to 52%. But about half
  of D's episodes end in a **stall**: the car stops on the alarm, the alarm does not clear,
  and the simulator's stall detector (stopped for 40 s) ends the episode. A stop in a risky state is the intended minimal-risk
  behaviour, but it is still a failure under the protocol, and it is the main limit of a
  planner that can only slow down. Collisions do not change significantly.
- **Reacting earlier does not pay off.** A 20% budget warns earlier but loses most of the
  benefit and multiplies unnecessary interventions (36 per km with stop). The strict 5% budget
  with a strong response is best on validation and on test.
- **Cost:** with the chosen setting the car is in CAUTION 38% of the time and intervenes 21
  times per km, 7 per km even on routes the policy drove cleanly. Acceptable for a weak policy
  that fails on 96% of routes; not for a competent one. Phase 9 (DAgger) tests the monitor
  on a better driver.

### Assessment against the Phase 8 acceptance criterion

H4 (risk-adaptive control reduces failures beyond a matched slowdown) is **supported** on
benchmark v2, with four stated limits: one weak policy; the improvement mostly converts
off-road and red-light failures into stops; the intervention rate is high; and a mild
constant slowdown (exploratory, not pre-registered) reaches nearly the same failure rate.

### Robustness: Autoware-style actuation (mini stack, exploratory)

Does H4 depend on the project's own controller and its ideal vehicle? The same arms were re-run
with the car driven by the Autoware-style mini stack (D66, `src/driveaware/interop/mini_stack.py`):
the trajectory the ROS monitor publishes, restricted in CAUTION as the C++ safety gate does
(cap reached at ≤ 2.5 m/s²), tracked by pure pursuit + PID at 30 Hz on a vehicle with 0.1 s
dead time and 0.1 s lag on steering and acceleration (Autoware's `simple_planning_simulator`
settings in `simulator.param.yaml`), with 0.2 s delay compensation in the tracker.
Deterministic and offline, so the 450 episodes stay paired (`scripts/eval_mini_stack.py
--seeds 0 1 2`; summary [`docs/results/phase8_mini_stack.json`](results/phase8_mini_stack.json)).
S keeps Phase 8's k = 0.869; it is not re-matched to D's speed on this stack.

| Mini stack, test_id, 450 paired episodes | Episodes with a failure | Collision | Driving score | Completion | Mean speed |
|---|---|---|---|---|---|
| C, the policy | 79.1% | 15.3% | 0.489 | 0.559 | 4.44 m/s |
| **D, head trigger, 5% FPR, stop** | **70.4%** | 13.1% | **0.554** | 0.587 | 3.03 m/s |
| S, constant slowdown k = 0.869 | 88.0% | 11.1% | 0.399 | 0.425 | 2.77 m/s |

| Paired difference (95% CI) | Failure | Driving score | Completion |
|---|---|---|---|
| D − C | **−8.7 [−13.1, −4.2] points** | +0.065 [+0.036, +0.094] | +0.028 [+0.001, +0.055] |
| D − S | **−17.6 [−22.0, −13.1] points** | +0.154 [+0.119, +0.189] | +0.162 [+0.130, +0.194] |

Per seed, D − C is −4.6, −20.7 and −0.6 points: the pooled effect is real but uneven.
Failure types (share of episodes): off-road 43% → 13%, red light 25% → 8%, route deviation
18% → 7%, but stall 0% → 36%. D intervenes 14.1 times per km (7.2 per km on routes C drove
cleanly) and is in CAUTION 34% of the time.

**Reading.** The direction of H4 holds with Autoware-style actuation: acting on the warning
lowers failures and beats the slower car clearly, with the same trade of failures for stalls.
The size halves (−8.7 vs −17.3 points), mainly because the delay-compensated tracker already
drives this policy better (C fails in 79% instead of 96% of episodes): part of what the gate
caught before were tracking errors. The real-time ROS runs of the same stack are not used as
measurements (monitor deadline misses under CPU load, see `ros2/README.md`).

## Phase 9 — A competent driver: target points + DAgger

Phase 8's finding came with a caveat: the policy fails in 96% of test episodes, which makes
failures easy to predict and leaves "is the monitor useful for a good driver?" open. Phase 9
fixes the driver first. Run: `experiments/20261211-234043_dagger` (seed 0); summary file
[`docs/results/phase9_dagger.json`](results/phase9_dagger.json).

### Design

- **Target point (D64).** A sparse GPS-style route point (every 25 m along the route, the next
  one at least 5 m ahead, ego frame) as an extra input next to the command. Iteration 0 (B-TP)
  is model B trained with it on the unchanged expert data (`scripts/add_target_points.py`).
- **DAgger (D65), 3 iterations × 120 routes** on reserved maps (7000+), disjoint from every
  evaluation set. The policy drives; every 3rd visited state is labelled with the expert's own
  2 s trajectory, obtained by restoring a simulator snapshot in a second, non-rendering
  simulator and letting the expert drive (labels whose look-ahead contains a failure are
  dropped). Near failure the expert takes over for 1.5 s (|lateral offset| > 1 m, or it wants
  to be > 2.5 m/s slower) so collection reaches later parts of the route (HG-DAgger style).
  Each iteration retrains on expert data + all DAgger data so far (aggregation).
- Model, training recipe, controller and evaluation are unchanged from Phases 5–8.

| Iteration | New labels | Takeover time while collecting | val completion | val failure episodes | val driving score |
|---|---|---|---|---|---|
| 0 (B-TP, expert data only) | — | — | 0.441 | 0.90 | 0.358 |
| 1 | 30,033 | 10.8% | 0.865 | 0.40 | 0.797 |
| 2 | 32,226 | 5.7% | 0.885 | 0.30 | 0.847 |
| 3 | 31,335 | 4.9% | 0.909 | 0.23 | 0.871 |

(val = 30 routes; aggregated training set after iteration 3: 170,080 labelled frames.)

### Test results (`test_id`, the same 150 routes as Phases 5–8; seed 0)

| Driver | Route completion | Success | Episodes with a failure | Collision episodes | Driving score | Mean speed |
|---|---|---|---|---|---|---|
| Expert (v2, Phase 5) | 1.000 | 0.993 | — | 0.00 | — | — |
| Model B (H=4), seed 0 (Phase 5) | 0.373 | 0.053 | 0.960 | 0.187 | 0.299 | 4.20 m/s |
| B-TP (iteration 0) | 0.415 | 0.093 | 0.940 | 0.220 | 0.326 | 4.27 m/s |
| **DAgger, iteration 3** | **0.965** | **0.920** | **0.120** | **0.047** | **0.942** | 4.19 m/s |

Paired differences on the 150 routes (95% bootstrap CI):

| | Route completion | Episodes with a failure | Driving score |
|---|---|---|---|
| DAgger i3 − model B | **+0.592 [+0.543, +0.638]** | **−0.840 [−0.893, −0.780]** | **+0.642 [+0.597, +0.686]** |
| DAgger i3 − B-TP (i0) | +0.551 [+0.499, +0.601] | −0.820 [−0.880, −0.760] | +0.615 [+0.568, +0.661] |
| B-TP (i0) − model B | +0.041 [+0.018, +0.067] | −0.020 [−0.047, 0.000] | +0.027 [+0.005, +0.050] |

The 12 remaining failed episodes: 7 collisions, 3 route deviations, 2 off-road. Per km:
collisions 0.15 (model B: about 1.7), red-light violations 0.17 (3.5), off-road 0.04 (4.4).

### Findings

1. **DAgger fixes the driver.** Completion goes from 0.37 to 0.97 and failure episodes from 96%
   to 12% at the same mean speed. Phases 4–5 had diagnosed compounding error (the policy never
   sees its own mistakes in expert data); expert labels on the policy's own states remove it.
2. **The target point alone does almost nothing** (+0.04 completion). Knowing where the route
   goes was not the bottleneck; recovering from its own deviations was.
3. **Most of the gain comes in the first iteration** (val driving score 0.36 → 0.80), with
   diminishing returns after (0.85, 0.87), and the expert's takeover time falls from 10.8% to
   4.9%: the driver needs the expert less and less.

### Does the monitor still work on the competent driver?

The unchanged Phase 6 pipeline, pointed at the DAgger policy (`scripts/run_introspection.py
--suffix _v2 --policy-glob "*_model_b_dagger_i3_seed{seed}" --tag _dagger`; run
`experiments/20261213-184913_introspection_v2_dagger`, summary
[`docs/results/phase9_introspection_dagger.json`](results/phase9_introspection_dagger.json)).
The head is retrained for the new policy, as D57 foresees; same sets, labels (failure within
2 s), calibration and the pre-registered alarm rule (10% frame FPR on intro_cal).

| test_id, seed 0 | Weak driver (benchmark v2, mean of 3 seeds) | **DAgger driver** |
|---|---|---|
| Failure events (episodes with one) | 203–210 (140–147 of 150) per seed | **20 (18 of 150)** |
| Positive frames (prevalence) | 8.8–10.9% | **0.33%** |
| Failure events in the head's training data (intro_train) | hundreds | **19** |
| AUROC, introspection head | 0.973 | **0.954 [0.907, 0.981]** |
| AUROC, all heuristics / privileged oracle | 0.821 / 0.857 | 0.808 / 0.897 |
| PR-AUC, introspection head | 0.815 | **0.106 [0.050, 0.219]** |
| PR-AUC, all heuristics / privileged oracle | 0.327 / 0.353 | 0.050 / 0.371 |
| Calibration error (ECE) | 0.014 | 0.001 |
| Events warned in time / median lead | 99.2% / 2.3 s | **95% (19 of 20) / 2.4 s** |
| False alarms per km at that threshold | 20.2 | **20.4** |

H2 on the new driver: introspection − all heuristics AUROC **+0.147 [+0.085, +0.214]**
(significant); PR-AUC +0.055 [−0.007, +0.165] (not significant).

Alarm trade-off on the test predictions (exploratory: thresholds set at a frame FPR on the
test frames themselves, because only the test predictions were stored):

| Frame FPR | Failure events warned | Median lead | False alarms per km |
|---|---|---|---|
| 10% | 95% | 2.4 s | 22.5 |
| 5% | 95% | 2.0 s | 14.0 |
| 2% | 90% | 1.5 s | 5.8 |
| 1% | 85% | 1.3 s | 3.0 |
| 0.5% | 45% | 1.0 s | 1.5 |

**Reading.** The monitor still *ranks* dangerous moments well on a competent driver (AUROC 0.95,
clearly above every deployable heuristic), learned from only 19 failure events. Its value as an
*alarm* drops with the base rate: 0.44 failure events per km against about 20 alarms per km at
the pre-registered threshold; PR-AUC falls from 0.82 to 0.11, below the privileged oracle
(0.37). A stricter threshold buys a usable point (1% FPR: 85% warned, 1.3 s lead, 3 false
alarms/km), but that has to be fixed on calibration data, not test. The caveat "a weak driver
makes failures easy to predict" was right about PR-AUC and the alarm budget, not about the
ranking.

### Acting on the warning on the competent driver (exploratory, seed 0, test)

Phase 8's planner on the DAgger driver, with triggers refitted from its own introspection run
(`scripts/eval_phase8_dagger.py`, `docs/results/phase9_acting_dagger.json`). Not pre-registered:
one seed, five arms compared on test, so the best arm is optimistically selected.

| Arm | Failure episodes | Collision episodes | Driving score | Mean speed | Interventions / km | Unnecessary / km* | Time in CAUTION |
|---|---|---|---|---|---|---|---|
| C DAgger policy | 12.0% | 4.7% | 0.942 | 4.19 | – | – | – |
| D 5% FPR, stop (Phase 8 choice) | 12.7% | 2.0% | 0.923 | 3.43 | 12.1 | 10.8 | 13% |
| **D 5% FPR, cap 3 m/s** | **4.7%** | **0.7%** | **0.979** | 3.97 | 7.9 | 7.1 | 7% |
| D 1% FPR, stop | 6.7% | 2.7% | 0.974 | 3.98 | 2.5 | 2.0 | 2% |
| D 1% FPR, cap 3 m/s | 8.7% | 4.0% | 0.960 | 4.08 | 1.9 | 1.5 | 2% |
| S constant slowdown k = 0.95 | 8.7% | 3.3% | 0.951 | 3.76 | – | – | – |

\* On routes C completed without any failure event.

Paired differences (150 routes, mean [95% CI], percentage points for rates):

| | Failure episodes | Driving score |
|---|---|---|
| D 5% stop − C | +0.7 [−6.7, +7.3] | −0.019 [−0.061, +0.023] |
| **D 5% cap 3 − C** | **−7.3 [−12.7, −2.0]** | **+0.037 [+0.007, +0.070]** |
| D 1% stop − C | −5.3 [−10.0, −1.3] | +0.032 [+0.009, +0.057] |
| D 1% cap 3 − C | −3.3 [−8.0, +0.7] | +0.019 [−0.007, +0.045] |
| S k = 0.95 − C | −3.3 [−9.3, +2.7] | +0.009 [−0.018, +0.037] |
| D 5% cap 3 − S | −4.0 [−9.3, +1.3] | +0.028 [−0.004, +0.061] |

**Reading.** On a driver that rarely fails, the Phase 8 setting (stop at 5% FPR) no longer pays:
most alarms are false, and stopping on them costs speed without preventing failures. A milder
response (cap at 3 m/s) or a stricter alarm (1% FPR, stop) does: failing episodes fall from
12.0% to 4.7% (cap) or 6.7% (strict stop), collisions from 4.7% to 0.7% with the cap, at a
higher driving score. A constant 5% slowdown is not significantly better than C, and the best
D arm is 4 points better than it, but that CI includes zero at 150 routes. The response has to
match the alarm budget: a strong response needs a strict alarm, a loose alarm needs a mild
response. Because the arm was picked on test, the −7.3 points is an upper estimate; a
validation-selected rerun with seeds 1–2 is the confirmatory test.

### Limits

- Seed 0 is the reported run. Seeds 1 and 2 (same pipeline, run
  `experiments/20261213-202503_dagger`, summary
  [`docs/results/phase9_dagger_seeds12.json`](results/phase9_dagger_seeds12.json)) reproduce it
  on test: completion 0.984 / 0.986, failure episodes 9.3% / 5.3%, collision 3.3% / 2.0%, driving
  score 0.960 / 0.973. Over the 3 seeds: completion 0.978 ± 0.012, failure episodes
  8.9 ± 3.4%, driving score 0.958 ± 0.016 (seed 0 is the weakest). The monitor and acting
  results above are seed 0 only.
- The expert labels need privileged simulator state (snapshot restore). On a real vehicle the
  equivalent is a safety driver's corrections or a planner with map access as the teacher.
- The target point assumes noise-free localisation.
- Still a 2D simulator with one low-resolution camera; the comparison with NAVSIM or
  Bench2Drive scores remains open.

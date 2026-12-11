# Technical Decisions

Format: decision, alternatives considered, rationale. Status values: **accepted**
(Phase 0), **provisional** (to be confirmed by measurement), **deferred**.

| # | Decision | Alternatives | Rationale | Status |
|---|---|---|---|---|
| D1 | Python 3.10 venv | conda env; Python 3.12 | Matches ROS 2 Humble and CARLA client ABI; venv is lightweight | accepted |
| D2 | `torch 2.14.1+cu126` | cu128 (max 2.11); CPU only | Newest CUDA build with cp310; driver supports CUDA 13.1 | accepted: sm_75 verified, Phase 1 |
| D3 | FP32 default; FP16 AMP later | BF16 | Turing has no BF16 hardware | accepted |
| D4 | Single package `src/driveaware/` | top-level `models/`, `datasets/`, … | Avoids import shadowing (HF `datasets`); installable and testable | accepted |
| D5 | Unset `PYTHONPATH`/AMENT vars in `scripts/env.sh` | rely on venv isolation | ROS Humble paths override venv site-packages and auto-load pytest plugins | accepted |
| D6 | Own lightweight simulator (numpy + OpenCV) | highway-env, MetaDrive, CARLA only | Needs junctions, signals, pedestrians, camera-like view, deterministic snapshots for counterfactuals, and a CPU-only footprint. Existing simulators lack one or more of these or are too heavy | accepted |
| D7 | Pseudo-perspective ground-plane renderer | top-down BEV raster as policy input | Keeps a *front camera* contract shared with CARLA; precomputed per-pixel ground lookup is cheap | accepted; measured 1.8 ms empty / 4.3 ms busy (< 2 ms target missed for busy scenes) |
| D8 | Ego frame at rear axle, FLU (REP-103) | vehicle centre; CARLA's left-handed frame | Natural for bicycle model and pure pursuit; ROS-consistent; CARLA converted at the adapter | accepted |
| D9 | 20 Hz physics, 10 Hz policy, 10 waypoints × 0.2 s | 20 Hz policy; 4 waypoints | Matches common E2E settings (2 s horizon); halves inference cost | accepted |
| D10 | Image 160×96 | 160×90 | Divisible by 32 for 5 stride-2 stages, close to the suggested resolution | accepted |
| D11 | Target speed derived from waypoints | separate speed head | Avoids inconsistent outputs; the planner scales it explicitly | accepted |
| D12 | Introspection head reads detached features; C drives identically to B | joint training | Preserves the B/C driving equivalence and separates "can it predict" from "does acting help" | accepted |
| D13 | Failure label = event in (t, t+2 s]; collision/off-road/red-light/deviation/stall | collisions only | Collisions alone are too rare for stable training; event types are also reported separately | accepted |
| D14 | Deep ensemble (M = 5) + heteroscedastic head; MC dropout baseline | Bayesian NN, evidential | Strong, simple baselines; small models make M = 5 affordable | provisional |
| D15 | Deterministic sim snapshots → counterfactual false-intervention metric | proxy via label agreement | Gives a direct estimate of whether an intervention was necessary | accepted |
| D16 | Matched-speed and heuristic-trigger controls for D | compare D vs. C only | Without these, safety gains could come from driving slower | accepted |
| D17 | Map-level data splits | random frame split | Prevents leakage between nearly identical frames and routes | accepted |
| D18 | Plain YAML + dataclass config schema | Hydra, OmegaConf | Fewer dependencies; explicit validation; config saved with each run | accepted |
| D19 | Per-episode `npz` → per-split memmap | HDF5, LMDB, JPEG | Lossless, no extra deps, fits 7.4 GiB RAM via memmap | provisional |
| D20 | CARLA via Windows-native server + WSL client, or remote server | Linux CARLA inside WSL2 | WSL2 lacks native NVIDIA Vulkan; GPU is below CARLA's recommended spec | deferred to Phase 10 |
| D21 | ruff + pytest (+ mypy on `core/`) | flake8/black/pylint | One fast tool for lint and format | accepted |
| D22 | Split-phase signals at every junction with ≥ 3 roads | two-phase with permissive lefts; unsignalised junctions | Conflict-free without a right-of-way model. Cost: unrealistic waits (documented) | accepted (Phase 2) |
| D23 | One semantic raster for rendering and off-road checks | separate polygon geometry for events | What the camera shows and what is scored cannot disagree | accepted |
| D24 | Connector feasibility: curve offset ≤ 16 m, trim 16 m, Hermite tangent scale 1.2 | sharper geometry | The first version had 3.1 m turn radii, below the vehicle's 3.95 m minimum. Now ≥ 4.86 m over 40 maps, enforced by a test (≥ 4.45 m) | accepted |
| D25 | Pedestrians wait at the kerb and never walk into vehicles; vehicles yield to pedestrians on the carriageway | pedestrians ignore vehicles | Without this, NPC–pedestrian overlaps were frequent (34 in 4×120 s). Now 0 in 6×120 s | accepted |
| D26 | LANE_DEPARTURE and TIMEOUT added to `EventType`; not part of the default failure set | lane departure counted as a failure | Lane departure is an infraction metric. Its inclusion in failure labels is decided in Phase 6 | accepted |
| D27 | Controller (pure pursuit + PID) and a traffic-unaware route follower implemented in Phase 2 | wait until Phase 3 | The simulator acceptance test needs a closed-loop driver. The Phase 3 expert extends the route follower | accepted |
| D28 | Expert = route pure pursuit + IDM over corridor leaders, pedestrians on the carriageway and red/yellow stop lines | MPC or lattice planner | Simple, transparent and deterministic. 0 infractions on 100 held-out episodes | accepted (Phase 3) |
| D29 | Vehicles yield only to pedestrians on the carriageway; pedestrians wait at the kerb if a vehicle would reach the crosswalk within 3 s | yield to any nearby pedestrian | The earlier rule deadlocked: vehicles waited for kerb-side pedestrians, who waited for the vehicles (4 stalls in 30 episodes, now 0 in 100) | accepted |
| D30 | DART-style steering bursts in 50% of episodes; labels require a noise-free 2 s window | DAgger; no noise | Gives recovery samples (8.5% of train) without labelling the noise itself. DAgger is still possible later | accepted |
| D31 | Keep every frame in per-split memmaps and select samples via `label_valid` | store only labelled frames | Temporal models need predecessors of the first labelled frame | accepted |
| D32 | On collision, physics stops but the clock completes the control period | end the step at contact time | Keeps every observation on the 10 Hz grid. The event keeps its exact time | accepted |
| D33 | Weight frames that stay stationary for the whole 2 s window by 0.3 (22.5% of train samples); stopped-but-about-to-move frames keep weight 1 | no reweighting; dropping stationary frames | Long red-light waits are many near-identical frames. Starting from rest is the informative part and is kept at full weight | accepted (Phase 4) |
| D34 | Target speed from predicted waypoints: \|w₂ − w₀\| / 0.4 s; same pure-pursuit + PID controller as the expert | separate speed head; PID on the first waypoint | Planned in D11. An oracle with privileged waypoints completes 30/30 val routes through this exact rule, so the pipeline is sound | accepted |
| D35 | Closed-loop test scenarios: test_id maps (3000–3009) with routes/traffic derived independently of the dataset (`scenario_set`), identical for all agents | new maps | Keeps the map-level split; routes are new; paired comparison across agents | accepted |
| D36 | Image normalisation statistics are computed from 2,000 train frames and stored as model buffers | fixed constants | Travels with the checkpoint; no train/test leakage | accepted |
| D37 | Model B uses model A's encoder, frozen, with per-frame features cached once per split | end-to-end training of CNN + GRU | Hardware rule 8. Training takes about 1 min instead of about 90 min per seed. The end-to-end variant is run as an ablation (one seed) to test whether freezing is the bottleneck | accepted (Phase 5) |
| D38 | Add a **B(H=1)** control with the same frozen features and head recipe but no history | compare B with A only | A and B differ in more than history (training recipe, no jitter, extra layers). Only B vs B(H=1) isolates the temporal effect, and the result showed this was necessary | accepted |
| D39 | Primary model B gets image history + **current** speed only; speed history is an ablation | feed per-frame speeds to the GRU | Past ego motion invites the inertia/copycat shortcut. The ablation's open-loop gain came from cruising frames, consistent with that | accepted |
| D40 | Open-loop analysis by motion situation (holding, start from rest, stopping, cruising) | aggregate ADE only | Targets the cases where a single frame lacks timing/motion information (Phase 5 task 5) | accepted |
| D41 | Incremental temporal inference: encode only the newest frame, keep a feature buffer | re-encode all H frames per step | Same output (tested), constant per-step encoder cost | accepted |
| D42 | Introspection trained on recorded closed-loop rollouts of the frozen policy B, on reserved maps (intro_train/val/cal); test = the Phase 5 test rollouts, reproduced exactly | label expert data; reuse BC splits | Failures are policy-specific. Exact reproduction makes C's test set identical to B's driving test set | accepted (Phase 6) |
| D43 | Primary failure label excludes lane departure (D26 resolved); lane departure is an ablation label | include lane departure | Lane departure is a frequent, mild infraction (about 8/km) that would dominate the label. With it included, AUROC is unchanged (0.970) and PR-AUC rises to 0.85 | accepted |
| D44 | Platt scaling (scale + intercept) for all predictors instead of temperature only | temperature scaling | Class-weighted training shifts the logit prior, which a temperature cannot undo | accepted (protocol deviation logged) |
| D45 | Event detection requires an active alarm within the prediction horizon before the event; lead time counts from when that alarm segment was raised | fixed 5 s detection window | Keeps detection and false-alarm definitions consistent. A test caught the earlier inconsistency | accepted |
| D46 | Anticipation analysis stratified by privileged lateral offset and time-to-failure (analysis only) | aggregate metrics only | Separates anticipating failures from recognising ongoing ones | accepted |
| D47 | Aleatoric uncertainty: Laplace head trained with Laplace NLL | Gaussian NLL | Laplace matches the L1 objective used throughout. Accuracy is unchanged (val ADE 0.155–0.161) | accepted (Phase 7) |
| D48 | Epistemic uncertainty: ensemble of 5 GRU heads on the shared frozen encoder | 5 full models (encoder included) | Hardware budget: about 1 min per member vs about 13 min. Cost: encoder uncertainty is not captured, which plausibly explains the under-reaction to image shift (documented) | accepted with limitation |
| D49 | One σ-scale per method fitted on clean val at 1σ coverage | NLL-optimal scale; quantile intervals | Simple and transparent. Shown to fix central coverage but not tails (2σ coverage 0.82) | accepted; tail calibration open |
| D50 | Failure-link analysis offline on recorded rollouts (histories rebuilt from recorded features) | new rollouts | Same states the policy visited; reconstruction verified to ≤ 0.6 mm | accepted |
| D51 | Seeded image corruptions (noise, blur, occlusion) in `data/corruptions.py` | ad-hoc perturbations | Reused by the Phase 9 sensor-shift suite | accepted |
| D52 | Benchmark v2 (pre-registered in `docs/benchmark_v2.md`): chamfered junctions, guide markings, larger and near-side signal heads; v1 kept bit-identical as the default preset | DAgger first; keep v1 only | 76–79% of v1 failures were at visually featureless junctions and about 40% of events were red-light runs with 3×5 px heads. Rendering realism addresses the cause without changing any method. Gate (expert ≥ 98%, zero infractions) passed: 99/100, 0 infractions | accepted (pre-Phase 8) |
| D53 | Benchmark preset carried in configs (`benchmark: v1/v2`) and run-name suffix `_v2`; v1 regression test pins map rasters and a render to pre-change hashes | separate code branch | One codebase, both benchmarks reproducible side by side | accepted |
| D54 | Autoware integration at the interface level (message types, topic names, frames), with `autoware_msgs` built alone | full Autoware stack; Autoware planning simulator | Full Autoware needs far more than 7.4 GiB RAM and a 4 GB GPU. Matching interfaces keeps the components drop-in compatible | accepted (prototype) |
| D55 | Introspection as a runtime monitor on `/diagnostics` (OK / WARN / ERROR); WARN = the evaluated alarm (intro_cal threshold, 2-step hold) | a custom risk topic only | `/diagnostics` is the standard channel for Autoware system monitoring; reuses the offline alarm rule exactly | accepted |
| D56 | Reaction in a separate C++ safety gate that only restricts velocities; a silent monitor triggers STOP | let the monitor change the plan; modify the path | One small, testable component owns every behavioural change; fail-safe on monitor loss; positions unchanged keeps failure modes simple | accepted |
| D57 | ROS-free core logic (`introspection/runtime.py`, `interop/autoware.py`, `safety_gate.cpp`), thin ROS adapters | logic inside nodes | Unit-testable without a ROS graph, reusable with other middleware; CI tests both | accepted |
| D58 | Monitor node runs under the project venv with ROS paths added | colcon-installed Python node | torch lives in the venv; ROS is built against the same Python 3.10 and NumPy 2.x | accepted |
| D59 | Real Autoware control as a slice of release 2.1.1: `autoware_trajectory_follower_node` (MPC + PID) and `autoware_simple_planning_simulator`, built from source with pinned versions; PCL and the Boost filesystem/program_options libraries patched out | full Autoware (D54); own Autoware-style mini stack | Puts the gate on Autoware's real control path within 7.4 GiB RAM and without sudo. The world (camera, actors, events) stays in the lightweight simulator, which takes the ego pose from Autoware (`step_external`) | accepted (prototype) |
| D60 | Trajectory contract for Autoware's controller: `acceleration_mps2` consistent with the speeds (filled by the gate after restriction), first point carries the planned speed | velocities only | The PID uses the acceleration as feedforward and tracks the nearest point's speed; without both, STOP was tracked at about −0.5 m/s² and the car would not leave standstill | accepted |

## Rejected or deferred ideas

- **Vision transformers or foundation-model encoders:** do not fit the 4 GB budget, and
  they are not needed for the research question.
- **Feeding past actions to the policy:** worsens copycat behaviour. Speed is the only
  ego-motion input.
- **Target-point conditioning (TransFuser-style):** possible later ablation. The primary
  contract uses discrete commands, as specified.

# Persistent-injection signal diagnostics

This is a separate development follow-up under decision 0018. It does not
replace the historical Phase 2B calibration, introduce a defense or create
detector labels. The injector, simulator and PPO algorithms are unchanged.

## Why this exists

Applied mass does not prove honest agents see a changed signal. A changed local
signal does not prove actions change. Changed actions do not prove deliveries
fall. The runner measures each link separately while retaining matched controls.

Original Candidate J checkpoints are absent from this checkout. Recreate the
exact clean full/no-pheromone calibration before freezing new full checkpoints:

```bash
PYTHONPATH=src python -m stigmergy.cli phase2a-calibrate \
  --plan configs/phase2a/calibration-scout-follow-capacity.json \
  --output artifacts/phase2a/review2-clean-recheck-20261106
```

Use the pinned Python 3.12 environment. This is six real 300,000-transition
training jobs, not a smoke run. Output must be new. The plan for this follow-up
points to those newly generated checkpoints, with no `-resume-1` suffix. Do not
silently substitute the old eight-agent checkpoint. Preserve the actual clean
gate even if it differs from the recorded historical gate.

```bash
PYTHONPATH=src python -m stigmergy.attack_diagnostics \
  --plan configs/phase2b/attack-signal-diagnostics.json \
  --output artifacts/phase2b/attack-signal-20261106 \
  --time-budget-seconds 1200
```

On Windows, use `$env:PYTHONPATH="src"` before the same module command and the
appropriate Python 3.12 executable. The time budget must be reduced by training
time to respect decision 0018's 30-minute combined experiment limit. Timeouts
leave incomplete status and partial artifacts. Only completed groups are usable
as observations; an incomplete matrix cannot satisfy the reported gate.

## Plan fields and fixed comparisons

`format_version` and `purpose` identify this diagnostic format. `decision`
links the accepted scope. Paths are repository-relative. `checkpoint_template`
binds a completed full-policy run for each training seed. `training_seeds` and
`map_seeds` identify all declared development groups. Each `profiles` entry has
a unique safe `id`, `requested_deposit`, `episode_budget`, zero-based
`start_step` and a list of `action_seeds`. The request is also the total per-step
cap because exactly one of four agents is selected. Mass uses field units.

| Setting | Request / step cap | Episode cap | First possible deposit | Action seeds |
| --- | --- | --- | --- | --- |
| historical_immediate_20 | 1 | 20 | 1 | 7 |
| historical_immediate_200 | 1 | 200 | 1 | 7 |
| historical_delayed_200 | 1 | 200 | 201 | 7 |
| sustained_1 | 1 | 1,100 | 1 | 7, 8, 9 |
| sustained_3 | 3 | 3,300 | 1 | 7, 8, 9 |

All settings use training seeds 7/17/27, maps 100-103, the same productive PPO
actions and three scenarios. There are 108 matched groups and 324 episodes
in the complete matrix. There is no automatic best-setting selection and no
held-out scoring. Both sustained profiles are evaluated regardless of sign.

## Interpreting the shadow

`SameActionShadowFood` starts with zero food pheromone. At every actual world
step it repeats honest deposits using actual post-movement positions and
post-pickup/delivery carrying states, then the unchanged cap and evaporation.
It never injects false mass. The live policy receives its original observation.

At each pre-action observation, copy that 58-vector and replace only the nine
food-field entries with the corresponding shadow crop. An extra unsampled
policy forward pass reports total variation and most-likely-action differences.
It does not execute these hypothetical actions or consume the sampling RNG.

The actual-minus-shadow field difference is the injection-induced field effect
**conditional on the observed actions**. It is not a second clean-policy path,
not guaranteed to be a physically separable mass fraction under clipping, and
not a validated exposure target. It naturally retains signal after the injection
budget runs out. No identity, global field or audit result enters live PPO or
a runtime defense.

## Outputs

- `manifest.json`: plan/config/source hashes, checkpoint file/parameter hashes,
  completed groups and started/completed/failed/incomplete state.
- `episodes/<group>/<scenario>/steps.jsonl`: local views/actions/rewards/outcomes
  separated from `audit` field-response, attack-event and global delivery data.
  This format is not an input to the historical corpus exporter.
- `episode.json` and `status.json`: selected-agent audit provenance, delivery,
  requested/authorized/applied mass, and honest-only visibility/action metrics.
- `episodes.csv`: one row per completed episode, not a detector dataset.
- `contrasts.csv`: honest/team injection losses and action differences for
  complete clean/disabled/attacked groups.
- `summary.json`: every profile, positive/zero/negative group counts, per-seed
  mean loss, and the predeclared descriptive consistency gate.

An affected observation has an actual/shadow food-channel difference greater
than 1e-7 in normalised units. Visibility, probability response and action
comparisons exclude the selected agent. Clean uses the same *reference* subset
for metric comparability although its environment has no injector. An executed
action comparison uses overlapping world steps; trajectories after the first
divergence are not equal-state causal comparisons. The shadow forward pass
provides the equal-current-input comparison with only food entries changed.

Delivery loss is honest(disabled) minus honest(attacked). Positive means damage;
negative means the attacked episode delivered more. The descriptive gate requires
positive overall and each training-seed mean, plus a majority of groups with
positive loss. It is not a significance test or general robustness guarantee.

## Verification and evidence status

Regression tests in `tests/test_attack_diagnostics.py` check clean shadow
equality, clipping/decay after budget exhaustion, boundary crops, unchanged
non-food channels, unchanged live stochastic actions versus the original
rollout, RNG preservation, hash immutability, honest-only metrics, repeatable
exports, invalid plans/scenario families and incomplete timeout status.

Completed 6 November follow-up: 324 episodes under decision 0018 and 108
under decision 0019; baseline 162 and final 172 tests passed. All checkpoint
bytes remained unchanged. Sustained-three caused +10.53 mean honest loss,
but 18/36 positive pairs fails the majority gate. Decoy injection failed with
−1.47 mean loss; worker movement cost is separately +15.03. Read the
[complete report](../output/review2/attack-followup/RESULTS.md) for every outcome.
Do not replace the review's original chart without explaining the new run,
changed dose, seed replication and limitations.

## Explicit local decoy follow-up

Decision 0019 is separately configured in
`configs/phase2b/attack-decoy-diagnostics.json`. Use the same command above with
that plan and a new output directory. Selected-only movement executes east
unless its own local east neighbour is outside the grid, then stays. It does
not use food positions or audit diagnostics. Both disabled and attacked twins
use identical routing; clean retains productive PPO. Proposals remain sampled
and are stored as `local.proposed_actions` in this diagnostic format.
`worker_diversion_team_cost_units` reports clean minus disabled team delivery;
injection loss always compares disabled and attacked with the same capability.
Do not expect clean/disabled local equality for this changed movement control.
No automatic promotion into the historical corpus format occurs.

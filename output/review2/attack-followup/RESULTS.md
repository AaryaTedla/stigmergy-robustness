# Attack follow-up: 6 November 2026

The stronger sustained-injection setting produces a measurable **mean honest
loss of 10.53 food units** (70.33 disabled → 59.81 attacked, about 15.0%).
All three policy-seed means are positive, but only **18 of 36** matched pairs
lose food. Therefore **no setting passes the preregistered consistency gate**.
This is improved development evidence of damage, not a reliable universal
attack, statistical significance, held-out robustness or a successful defense.

## What changed, and what stayed fixed

Decisions [0018](../../../docs/decisions/0018-phase2b-persistent-signal-diagnostics.md)
and [0019](../../../docs/decisions/0019-local-decoy-route-calibration.md) were
recorded before their respective changes. Simulator mechanics, food locations,
reward, observation layout, honest PPO behavior, optimizer and architecture
were unchanged. Every episode used four agents, one selected compromised agent
(25%), frozen full-input PPO, development maps 100–103, and no defense.

The original raw checkpoints were absent. Six fresh full/no-pheromone jobs,
300,000 requested / 300,032 actual transitions each, recreated Candidate J.
Clean stochastic full/no/random means exactly reproduced 100/68.75/3,
80/63.5/1.75 and 100/80.5/2.25 for training seeds 7/17/27. These are new runs,
not recovered historical files. Clean deterministic full means remain 100/0/60.
The initial frozen checkpoints were never overwritten or updated by attacks.

The historical 20/200-unit profiles were rechecked first. Two additional
profiles extend injection over the episode: request/per-step cap 1 with episode
cap 1,100; and request/per-step cap 3 with episode cap 3,300. This is an explicit
increase in attack dose/duration, **not the original budget**. Clipping can make
actual applied mass lower. Deposits remain nonnegative, food-only and at the
selected agent's actual occupied cell. Primary profiles retain its productive
PPO movement, matching disabled and attacked controls.

A separately labelled decoy variant overrides only the selected agent's action:
east if its own local east-neighbour boundary bit permits, otherwise stay.
It uses no global food map. PPO proposals are still sampled and logged; honest
actions remain PPO. Both disabled and attacked twins use this route; clean
retains productive PPO. The decoy is a changed attacker movement capability,
not a repeat of the historical threat.

## Every completed outcome

Loss = honest delivery(disabled) − honest delivery(attacked). Positive means
damage; negative means improvement in that paired episode. Team loss uses all
four agents, while honest loss excludes the same selected agent in both twins.

| Setting | Matched groups | Honest loss | Team loss | Policy seed 7 / 17 / 27 honest loss | Damage / tie / improvement |
|---|---:|---:|---:|---|---|
| historical_delayed_200 | 12 | -2.25 | -2.33 | -0.25 / -6.50 / +0.00 | 1 / 7 / 4 |
| historical_immediate_20 | 12 | -2.17 | -1.83 | +0.00 / -6.25 / -0.25 | 1 / 8 / 3 |
| historical_immediate_200 | 12 | -0.42 | +1.17 | -1.00 / -6.75 / +6.50 | 2 / 5 / 5 |
| sustained_1 | 36 | +2.47 | +3.36 | +4.33 / +3.50 / -0.42 | 13 / 14 / 9 |
| sustained_3 | 36 | +10.53 | +17.44 | +8.92 / +22.42 / +0.25 | 18 / 6 / 12 |
| decoy_east_3 | 36 | -1.47 | -1.47 | +0.00 / -0.92 / -3.50 | 9 / 16 / 11 |

Historical profiles use action seed 7 (12 groups each); new profiles use action
seeds 7/8/9 (36 groups each). All use three policy seeds and four maps. Do not
treat unequal episode counts as an identical sample. On the common action-seed-7
subset, sustained-one loss is +2.25 and sustained-three loss is +10.08 versus
−0.42 for the historical immediate-200 setting. The full expanded results above
include every declared case; no favourable maps or seeds were removed.

The strict descriptive gate requires positive overall mean, positive mean for
each training seed, and **more than half** the pairs showing positive honest
loss. Sustained-three has 18 positive, 6 ties and 12 negative pairs: half is not
a majority. Its seed-27 mean is only +0.25. Keep the variation visible.

The decoy route causes **15.03 mean team deliveries of worker-diversion cost**
(clean minus disabled-decoy). Its injection loss is **−1.47**, with only 9/36
positive pairs. This does not support the route as a damaging pheromone attack.
A clean-versus-attacked comparison alone would wrongly mix worker removal and
injection effects. The selected-agent executed routes match in both twins over
their common active steps.

## What the new diagnostics explain

For sustained-three, the actual food crop differs from a no-injection,
same-action shadow in about **90.36%** of honest pre-action observations.
Mean policy total-variation response is **0.1846**. The shadow replays the actual
carrying deposits and positions with identical cap/evaporation; only injection
is omitted. A second forward pass changes the nine food-pheromone entries,
without sampling, executing or changing the live action RNG. Other local inputs
are untouched. This shows signal visibility and policy sensitivity, not a
validated exposure label, a detector score or a second clean-policy trajectory.

Action divergence fractions compare overlapping world steps; once trajectories
differ they are not equal-state causal comparisons. Requested, authorized and
applied mass remain separate. Requested mass can continue being logged after
the applied budget is exhausted; remaining field concentration still evaporates.
We do not equate a request, a visible field change or a changed action with harm.

A plausible reason the earlier injection sometimes helped is that the selected
productive agent deposits along useful routes. That is an interpretation to
investigate, not a mechanism proven by aggregate delivery differences.

## Verification and reproducibility

- Baseline: **162 tests passed** on pinned Python 3.12.14 / Torch 2.5.1 /
  SB3 2.7.1. Final suite: **172 passed in 61.03 seconds**.
- Ten focused diagnostic regressions cover shadow equality/cap/residual decay,
  unchanged other input channels, action-stream/RNG preservation, repeated
  matched outputs, finite metrics, bad plans, incomplete timeout status,
  missing/duplicate scenario families, local decoy decisions and selected-only
  overrides with unchanged checkpoint bytes.
- All 144 declared matched groups / **432 episodes** completed: 324 persistent
  diagnostic episodes and 108 decoy episodes. Clean/disabled local equality
  passed for productive-PPO controls. Decoy uses its distinct route control.
- Checkpoint file hashes and policy parameter hashes stayed fixed during
  evaluation; all raw manifests, complete CSVs and episode logs are retained.
- Training and comparisons completed within the declared 30-minute experiment
  window beginning 05:17:38 UTC (deadline 05:47:38 UTC). Plotting/documentation
  are subsequent evidence preparation, not additional experiments.
- Source base: main `32996c86c7f60847d70b0767b8aab612a4e48fe0` plus the
  uncommitted diagnostic additions. EVIDENCE.json records delivered diagnostic
  source hashes, run manifests and CSV hashes. Runtime source fingerprints are
  stored in each manifest; the delivered runner adds decoy support after the
  first matrix. No independent archived snapshot of its earlier runner exists.

Raw roots (repository-relative):

- `artifacts/phase2a/review2-clean-recheck-20261106`
- `artifacts/phase2b/attack-signal-20261106`
- `artifacts/phase2b/attack-decoy-20261106`

Small summaries/manifests/complete episode-level CSVs are copied into
[evidence](evidence/). Large per-step files and checkpoints remain in ignored
artifacts; they will not be included by a normal Git commit. Retain/archive
them separately before deleting local artifacts. No commit or push was made.
See [the diagnostic guide](../../../docs/ATTACK_SIGNAL_DIAGNOSTICS.md) for commands.

## Figures and next decision

- [All paired losses](paired_losses.png): every paired point, including negatives.
- [Honest and team delivery](delivery.png): separate counts and individual points.
- [Delivery over time](delivery_over_time.png): final values carried forward
  after early episode completion; no episodes omitted.
- [Requested/applied mass](injection_mass.png) and [signal diagnostics](signal_chain.png).
- [Decoy results](../attack-decoy-followup/paired_losses.png): retain this failed variant.

Use sustained-three as a **candidate for independent confirmation**, rather than
calling the attack reliable or increasing budgets again until a result looks
good. A future preregistered validation should assess fresh development maps /
action seeds and uncertainty before a final withheld evaluation. Do not use
held-out test conditions for calibration. Exposure targets, final grouped
partitions/windows, detector fitting, learned defense and required baseline
comparisons remain pending. No slide or old script was silently rewritten.

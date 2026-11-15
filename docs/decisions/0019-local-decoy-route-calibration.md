# Decision 0019: Local east-edge decoy-route calibration

**Status:** Accepted; completed negative development follow-up

**Date:** 2026-11-06

**Owners and reviewers:** Capstone team; user-authorized attack investigation

## Context and decision

Decision 0018's completed sustained-one-unit profile has mean honest loss
+2.47 over 36 paired groups, but seed 27's mean is -0.42 and only 13 groups
lose deliveries. Thus continued deposition can matter, but productive attacker
movement plus more signal is not consistently damaging. Earlier recorded
20/200-unit settings also retain productive movement and non-degrading means.

Test one explicit decoy movement rule: the selected compromised agent proposes
normal PPO actions for RNG matching but executes east whenever its own local
east boundary bit permits it; otherwise it stays. It uses only its own local
view, not food coordinates, a global map or a destination selected from a run.
The distant-food layout makes the upper-edge route a plausible misleading
branch, but the runner must still measure actual placement rather than assume
an effect. Retain bounded nonnegative false-food injection at the actual occupied
post-movement cell with request/per-step cap 3 and episode cap 3,300, immediate
onset. No negative field, erasure, reward/food changes or policy-weight edits.

This is **a separate attacker-movement capability**, not the earlier productive
PPO attack. It must never be described as the same historical threat setting.
Honest agents continue to execute the unchanged full PPO policy. Both
injection-disabled and attacked twins execute the identical decoy rule for the
selected agent. An additional clean productive-PPO condition measures worker
diversion cost. Compare honest delivery(disabled decoy) minus honest delivery
(attacked decoy) for injection damage, and clean team minus disabled-decoy team
for movement cost. Do not attribute removed-worker effects to pheromone.

## Declared matrix and interpretation

Use all three recreated frozen full policies, maps 100-103 and action seeds
7/8/9, 36 families and 108 episodes. No map/attacker/policy selection or further
movement-rule tuning is authorised by this decision. Preserve every result.
Use the same audit-only shadow and original live local inputs. The diagnostic
does not use its shadow field to choose attacker or honest actions.

Require actual disabled/attacked selected-agent action traces to match, clean
and disabled zero injected mass, field-cap/budget compliance and checkpoint
immutability. Clean/disabled local equality is intentionally NOT expected now;
the selected movement differs. Keep their worker-cost contrast explicit.
The same descriptive gate as 0018 applies: positive overall and each seed mean,
plus a majority of paired groups with positive honest injection loss. It is
development evidence only, not significance or a successful defense.

This follow-up shares 0018's 30-minute combined training/evaluation deadline.
If it cannot finish, preserve incomplete outputs instead of presenting selected
completed episodes as a finished matrix. No detector fitting, final partition,
held-out evaluation or automatic review-slide changes are included.

## Alternatives and validation

Do not move food, select a destination from the global food array, replace
honest PPO actions, increase attacker count or omit the disabled-decoy control.
Test the local boundary rule on different positions, assert only the selected
agent's action can change, compare disabled/attacked attacker traces, retain
proposals separately from executed actions and verify RNG/checkpoint hashes.


## Executed outcome — 2026-11-06

Completed all 36 groups / 108 episodes before the combined deadline. Mean
honest injection loss −1.47, seed means 0/−0.92/−3.50; 9 positive / 16 ties /
11 negative. Disabled-decoy worker-diversion team cost +15.03 is separate.
The movement variant failed the declared gate. Checkpoint bytes stayed fixed;
selected-only overrides and paired routing passed regression/integration
checks. All 172 tests passed. See
[all evidence](../../output/review2/attack-followup/RESULTS.md).

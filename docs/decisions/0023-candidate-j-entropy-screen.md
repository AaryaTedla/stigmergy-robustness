# Decision 0023 — Candidate J clean entropy screen

**Status:** Accepted clean development protocol  
**Date:** 2026-12-06

## Decision

Test whether a PPO entropy bonus helps recover food search on development
policy seeds 67 and 77. Keep seed 97 as a guard against degrading a working
full-input policy. Use coefficients 0.01 and 0.03, both full and masked
observations, and the original Candidate J 300,000-transition settings.
Reuse the six verified coefficient-zero checkpoints from Decision 0022.
The simulator, delivery reward, input shape, mask, training map seeds,
network architecture and optimizer settings follow Decision 0022.

## Comparison and advancement

Evaluate all 18 checkpoints on the 12 development layouts and action
seeds 811, 1811 and 2811 from Decision 0022. Require each key exactly once.
Count first food sighting in the 3-by-3 local view, first pickup, first
delivery, unique cells visited across the four agents, blocked actions and
delivered food. Keep the PPO entropy training curves. For the original
600k snapshots, reproduce the archived totals on development maps 1042,
1065, 1069 and 1079 with action seed 811. Evaluate the three channel ablations
on the same frozen full-input policies and report them as diagnostics.

A coefficient advances only if full PPO reaches a pickup in at least 80%
of sampled episodes for each of seeds 67 and 77, their mean delivery is at
least 20 each, and seed 97's mean drops by at most five against its
coefficient-zero control. Among passing coefficients, maximize the weaker
seed's mean across 67 and 77, then the mean across all three seeds, then
favor the lower coefficient. This screen is complete once all jobs, episode
keys, checkpoint hashes and the decision are verified. Reserve the fresh
confirmation layouts and the final evaluation layouts for their later
protocols. The delivery-harm and detector dataset decisions remain pending.

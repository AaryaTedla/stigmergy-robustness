# Decision 0018: Persistent-injection visibility and dose follow-up

**Status:** Accepted; completed development follow-up, consistency gate failed

**Date:** 2026-11-06

**Owners and reviewers:** Capstone team; user-authorized actual attack investigation

## Decision

Recreate the unchanged Candidate J clean calibration because the original full
checkpoints are absent, then freeze every completed full checkpoint before
measuring injection. Retain all six full/no-pheromone jobs, training seeds
7/17/27, 300,000 requested agent transitions, training maps 0-15 and diagnostic
maps 100-103. Preserve the new clean gate result, even if it differs from the
historical result. Failed clean gates cannot become accepted robustness bases.

Use the same four-agent grid, one fixed selected attacker (25%), ordinary PPO
movement, occupied-cell-only nonnegative persistent false-food deposits and
shared clipping/evaporation. No action steering, global writes, field erasure,
policy/reward changes, detector or defense is introduced.

Evaluate five predeclared settings. The first three repeat the historical
settings with action seed 7: request/step cap 1, episode cap 20 immediate;
request/step cap 1, cap 200 immediate; and request/step cap 1, cap 200 delayed
until transition 201. Two follow-ups test sustained signal: request/step cap 1,
episode cap 1,100; and request/step cap 3, episode cap 3,300, both immediate.
Their action seeds are 7/8/9. Both follow-ups are run and reported regardless
of their first result. This is 324 development episodes if all jobs finish.

The hypothesis is that the earlier short budgets disappear before repeated
retrieval, or inject too little signal relative to honest deposits. Sustained
injection tests duration; the three-unit setting separately tests intensity.
It is not assumed either will damage delivery. Report every group and seed.
Do not select favourable maps, attackers, policies or action seeds.

## Diagnostic measurement and information boundary

In addition to paired honest/team delivery, requested/applied mass and action
differences, maintain an audit-only no-injection shadow food field. Replay the
same actual positions and honest deposits, applying identical clipping and
evaporation but no injected mass. Compare the actual food field against this
shadow in each honest agent's pre-action local crop. This isolates the field
effect under the observed action sequence; it is not the alternate trajectory
that an independently acting no-attack team would have followed.

For input-response diagnostics only, evaluate the frozen policy a second time
with its local food channel replaced by the corresponding shadow crop. Record
probability total-variation and most-likely-action changes. Never execute these
counterfactual actions or feed audit state to the live policy. No target labels,
detector data partitions or temporal windows are created. Logs remain explicitly
development-only and separate local actions from audit diagnostics.

## Context and alternatives

Decisions 0013-0015 record losses -2.17/-0.42/-2.25. The injector leaves worker
movement unchanged, so it may reinforce productive routes rather than divert
them. We do not establish that explanation merely from the negative mean.
Changing movement to a crafted decoy would add a separate intervention and
worker-cost confound; defer it until diagnostics support a new decision.
Reusing eight-agent old review checkpoints would not reproduce Candidate J.
Changing PPO, maps and attack simultaneously would obscure interpretation.

## Validation, compute and reporting

Use pinned Python 3.12; establish the existing suite baseline and rerun after
the diagnostic module/tests. Check shadow zero effect in clean/disabled runs,
residual decay after budget exhaustion, clipping, unchanged home fields,
honest-only metric counts, complete paired families, RNG-repeatability and
unchanged checkpoint bytes/parameters. Output directories are new and manifests
retain started/completed/failed/incomplete states and source/config hashes.

Bound training/evaluation compute to 30 minutes total, preserving partial
artifacts if interrupted. No uncompleted checkpoint enters an evaluation.
Diagnostics report individual and per-training-seed effects. Describe an attack
as consistently damaging in this development matrix only if its overall mean
and all three per-training-seed mean honest losses are positive and a majority
of paired groups lose honest deliveries. This descriptive gate is not
statistical significance, held-out robustness, or permission for detector work.
If it fails, retain the negative result and identify what remains unexplained.
Update context/changelog only after executed validation. Do not change slides
or older learning materials to replace their historical results automatically.


## Executed outcome — 2026-11-06

Completed 108 groups / 324 episodes. Historical mean honest losses reproduced
−2.17/−0.42/−2.25; sustained-one +2.47 and sustained-three +10.53. The latter has
seed means +8.92/+22.42/+0.25, 18 positive / 6 ties / 12 negative groups. None
passes the declared majority gate. Checkpoint bytes unchanged; 172 final tests
passed including the decoy follow-up regressions. See
[all evidence](../../output/review2/attack-followup/RESULTS.md).

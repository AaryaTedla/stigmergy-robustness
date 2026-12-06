# Decision 0032 — Candidate J motion-aligned detector pilot

**Status** Accepted exploratory protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Scope and protocol

Replay the same 50 fit and 60 validation families as Decision 0031. Use
one clean and one perturbed episode per family, following the verified
archived actions. Keep the 1% pre-action exposure target and the frozen
physical partition from Decision 0029. Validation is a previously examined
development cohort and includes a shift in policy training.

At each decision, compare a fitted visible food-pheromone maximum with
two regularized logistic models. Fit all three using the existing
Decision 0031 L2 penalty. Predeclare the feature order as follows.

1. **Strength** uses the maximum of the visible current crop.
2. **Aligned change** adds the maximum and mean positive residual across
   valid overlapping cells and the product of strength and maximum residual.
   Align consecutive 3×3 crops using the agent's last executed move and
   current blocked flag. The expected value of an old cell is its previous
   value times one minus the simulator's known evaporation rate. Take the
   positive part of current minus expected. Exclude padding and cells that
   just entered the crop. Use zero residual summaries at reset.
3. **Aligned change with progress** adds the existing normalized time
   since pickup or delivery and the episode-local revisit fraction. It
   includes each progress feature's products with strength and maximum
   residual. These products let the score respond differently to trail
   strength and change depending on an agent's own progress.

Use train-layout folds, fold-local standardization, the 98% decision
and 95% observable-period recall targets, and the training-only threshold
rule from Decision 0031. Compare all three at every decision at the
frozen thresholds. Keep the original requirement of at least the
baseline's decision recall, no baseline-detected periods lost, median
extra delay of at most eight steps, feasible training calibration, and
fewer clean alarm decisions. Also require no increase in clean alarm
bursts. Report differences per policy, benign stratum, and for exposed
decisions with or without new applied mass in the local crop on the
preceding transition. Visibility of a fresh deposit is an audit stratum.

## Cadence and matched strength

Reuse the all-step strength scores and threshold at cadences 1, 2, 4,
and 8. Include the fixed 1% visible-strength rule as a coverage reference.
Use zero-based decision indices cadence minus one, twice cadence minus
one, and so on. A period is detected by an alarm queried during it.
For clean alarm duration hold the latest queried result until the next
query or episode end, starting inactive. Count bursts separately for
each agent and clean episode. Keep all exposure periods in the denominator.

Report descriptive validation comparisons at matched decision recall from
95% through 100% using the four targets in Decision 0031. Also compare
clean and exposed decisions at exactly identical float32 visible strength.
For each shared value, compute the probability that an exposed decision
scores higher than a clean decision, counting ties as half. Weight each
strength by its smaller class count. Report exact-match coverage and
separate the legitimate saturation, crowding and depleted-revisit cases
in the benign alarm summary. The exact-strength comparison characterizes
the shared support of the two classes. It does not select an operating
threshold or generalize to all decisions.

## Consequences and verification

Advance any passing model to a fresh development confirmation under a
separate freeze. Keep the twelve final layouts and reserved scenario
sealed. Use audit targets and strata for comparison only. Publish aggregate
results, frozen model parameters, archive provenance and checksums. Verify
pre-action observations, outcomes and replay parity against Decision 0031.
Test alignment for displacement, blocked moves, padding, and decay-only
transitions, then run the pinned suite and reproduce aggregate outputs.

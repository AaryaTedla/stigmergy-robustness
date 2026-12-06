# Decision 0031 — Candidate J multi-seed detector pilot

**Status** Accepted exploratory protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Cohorts and scope

Use the existing Decision 0029 label and physical split. Score anchor
decisions 7, 15 and every eight decisions thereafter using zero-based
pre-action indexing. Use complete saved episodes and the matched honest
subset. The archived injection-disabled twin verifies provenance. The
clean trajectory represents both controls when fitting or scoring.

Fit and calibrate on 50 complete matched families from the Decision 0027
curriculum benchmark. Cross archived policy seeds 157, 167, 177, 187 and
197 with all five training layouts 1132, 1187, 1188, 1296 and 1329 and
action seeds 801 and 1801.

Score 60 different matched families from the earlier Decision 0020
confirmation archive. Cross independently trained seeds 7, 17, 27, 37
and 47 with validation layouts 1002, 1006, 1007, 1008, 1011 and 1012 and
action seeds 701 and 1701. These six physical layouts exclude the two
from the earlier detector pilot. This measures transfer across both
layouts and the older policy cohort under the same fixed perturbation.
The 12 final layouts and reserved profile stay sealed. Work from the
archives and publish evidence aggregates and model parameters.

## Compare detectors at high recall

Use the existing regularized logistic model with fold-only normalization.
Compare maximum visible food pheromone, all 58 local observations, the
70 observation and history values, and the same 70 values with weight
three on clean anchors in the existing saturation, nest-crowding and
depleted-patch strata. A clean anchor that belongs to multiple strata
still has weight three. Audit strata serve only as training weights and
reporting groups. Also evaluate two-consecutive-anchor confirmation
using the history model. Score persistence by the minimum of the two
successive scores within each agent's episode. Its first anchor cannot
trigger an alarm. Report the fixed 1% visible-food rule for context.

Select each threshold from pooled leave-one-training-layout-out scores.
Use the highest threshold with at least 98% pre-action anchor recall
and at least 95% recall of exposure periods containing a scoring
anchor. Use zero as the no-alarm score for persistence's first anchor,
and calibrate above zero. If no feasible threshold exists, report
the lowest admissible threshold and record that the calibration
failed. Refit on all 50 fit families and transfer the chosen threshold
directly to the validation cohort. Report threshold-free average
precision, exposure-anchor recall, clean false alarms per 1,000 anchors
and per episode, missed periods, delays, and benign-stratum counts.
Count short exposure periods without an anchor separately, and report
them in the all-period denominator. Validation-only matched-recall
points at 95%, 98%, 99% and 100% describe the trade-off curve and are
exploratory. They cannot select an operating threshold.

A candidate qualifies to continue only if it lowers clean false
alarms versus the fitted strength model at the frozen operating point,
matches or exceeds the strength model's exposure-anchor recall and
misses zero exposure periods detected by that baseline. Limit median
additional detection delay to at most eight steps on periods detected
by both. Also require that training recall calibration was feasible.
Report both gained and newly missed exposure anchors and periods.
These pilot criteria measure detector behavior. Closed-loop mitigation
and final release remain separate milestones.

## Verification

Check raw episode observations and signed outcomes against the saved
records. Reconcile physical coordinates, split membership, same-scenario
keys, local hashes and checkpoints recorded in the archive. Keep
provenance out of the detector feature matrices. Verify deterministic
results, run the pinned tests and retain failed comparisons.

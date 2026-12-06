# Decision 0040 — Phase-specific timeout and alarm calibration

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Closed-loop comparison

Replay all 195 Decision 0038 families under three opt-in conditions.
The first enables the stricter timeout before an agent's own first
pickup and suppresses overrides thereafter. The second enables the
existing repeated-search behavior after an agent's own first delivery.
Both track local history throughout. The third applies the full
stricter rule only when the frozen Decision 0032 strength alarm fires
on the agent's current local observation. The existing progress,
carrying, revisit and one-move cooldown checks still apply.

Use the same checkpoints, map/action keys, clean and disabled controls,
and fixed simulator perturbation. Score 1,755 new episodes. Reuse the
verified Decision 0038 undefended, gentler and stricter rows as matched
references. Require the same recovery, uncertainty and clean-cost
gates. Report per-seed comparisons, honest pickups or their first
milestone, clean override decisions, carrying checks, and perturbed
recovery relative to undefended and full stricter timeout.

## Search and carry thresholds

Recreate the leave-one-training-layout-out strength scores from
Decision 0032. Freeze its original pooled baseline. Calibrate a pair
of thresholds using only the training layouts and the current
carrying bit. At each search threshold, select the highest carry
threshold preserving the baseline's exposed-decision count and
every detected exposure period. Consider 101 evenly spaced quantiles
of exposed search scores, the fixed baseline, and both endpoint
thresholds. Among feasible pairs with no increase in clean alarm
bursts, choose the lowest clean alarm-step count and then the fewest
bursts. Preserve the pooled threshold when tied.

Transfer the chosen pair without adjustment to all Decision 0032
validation episodes. A pair qualifies only with no loss in exposed
decisions or baseline-detected periods, fewer saturation alarms,
fewer clean alarm decisions and no increase in bursts. Run the same
bounded search on validation as a descriptive check of what the
threshold pair can accomplish at matched coverage. Keep that
diagnostic pair out of runtime use. Report delay, exposure counts,
bursts and benign strata. No thresholds, scenario profiles or
layouts from the reserved panel are used. Full labelled collection
remains pending.

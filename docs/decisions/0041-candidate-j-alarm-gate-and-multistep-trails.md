# Decision 0041 — Alarm-gate transfer and multi-step local trail changes

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Freeze the rule and change the policy seeds

Train full-input mixed-curriculum PPO with independent seeds 307, 317,
327, 337 and 347. Preserve the Decision 0037 settings, including the
500,224 realized transition budget and the training-only medium
layout at one in four late resets. Retain every policy seed and
report its clean retrieval.

Run undefended PPO, the stricter timeout and the unchanged
Decision 0040 alarm-gated timeout on the new checkpoints. Reuse
all 13 layout coordinates, three action seeds per layout and the
fixed clean, injection-disabled and perturbed conditions, for
195 matched families and 1,755 episodes. This comparison changes the
policy-training seeds and retains the development layouts. Verify
checkpoint fingerprints, fixed alarm cutoff, clean and disabled
parity, and audit subset identity. Report recovery, clean delivery
cost, overrides, and per-seed and per-band results. Require the
existing recovery gate for comparisons with undefended PPO.

## Multi-step aligned trail features

Reuse the Decision 0032 training and validation archives and the
frozen pooled strength baseline. Extract at every decision. Use the
agent's executed moves and blocked flags to match the same physical
cells between its current observation and its local crop at lags
1, 2, 4 and 8. Use only valid cells visible at both endpoints.
Subtract the earlier value multiplied by the corresponding passive
decay factor, and summarize the positive residual by maximum and mean.
Use zero summaries when no valid pair exists. No simulator coordinates
or attribution enter the features.

Compare the frozen pooled strength baseline and the previous one-step
change and progress feature family with an extension that adds the
two-, four- and eight-step residuals and their interactions with
current strength and the agent's own progress. Use the existing
regularized logistic fit with layout-blocked training folds.
At the out-of-fold baseline coverage, choose the highest candidate
threshold retaining at least the same exposed-decision count and
every baseline-detected period. Transfer frozen thresholds to the
validation cohort. A candidate qualifies with at least baseline
decision recall, zero baseline periods lost, fewer legitimate
saturation alarms and fewer clean alarm decisions without more
bursts. A separate retrospective threshold on validation describes
the matched-coverage trade-off and does not select a runtime model.

Publish aggregate scores, alarm strata and reproducibility evidence.
Leave the reserved final evaluations and full labelled collection
pending.

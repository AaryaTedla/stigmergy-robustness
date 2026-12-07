# Decision 0047 — Candidate J seed 317 one-move retrieval probes

**Status** Accepted exploratory diagnostic protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Fixed interventions

Reuse the frozen PPO policy, physical layout 30001 and the two
perturbed development cases from Decision 0046. Reproduce the
undefended and three-move escape traces before comparing outcomes.
Each probe starts from the three-move escape and changes one move
for agent 2 on the declared decision.

- Action seed 1902, decision 82. Apply the legal north move to the
  stocked cell while the agent is empty. The archived PPO proposal
  and executed move were west. Check whether this unit is picked up
  and subsequently delivered.
- Action seed 2902, decision 51. Execute PPO's original south
  proposal in place of the timeout's east redirect. Check whether
  the same agent completes a second pickup and a second delivery.

Decision numbers are zero-based. The intervention keeps the same
local observations, sampled proposals and other agents' executed
moves at the fork. Use the action actually taken to update motion
history and preserve the previous timeout cooldown. Resume the
ordinary controller on the next decision. The probe itself is an
audit intervention with a fixed episode and decision, separate from
any candidate runtime rule.

## Verification

Match each reference episode to its archived outcomes and hash.
Verify identical pre-action state and proposals through each fork,
and the unique intended action change at that decision. Report
agent milestones and full-episode honest deliveries for both
probes. Repeat all evidence independently and check the frozen
checkpoint. Interpret each difference as the downstream effect of
one decision in one case. Full labelled collection and final
evaluation remain pending.

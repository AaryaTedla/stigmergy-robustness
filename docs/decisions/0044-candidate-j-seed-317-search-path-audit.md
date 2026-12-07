# Decision 0044 — Candidate J seed 317 search-path audit

**Status** Accepted exploratory development protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Cases and comparisons

Use the frozen seed-317 PPO checkpoint and physical layout 30001 from
Decision 0043. Replay undefended PPO and the 32-step cooldown for all
three existing action seeds on that layout, in clean, disabled and
perturbed conditions. Focus on the two recorded failures with action
seeds 1902 and 2902. Action seed 902 and both controls provide context.
Verify each original trajectory hash and outcome against the archived
row. Keep the original controller and fixed simulator scenario.

## Path and intervention measurements

Trace each agent's positions, PPO proposals, applied moves and local
food sighting and pickup times. Measure distinct cells, movement,
revisits, boundary occupancy and distance to the original food cells
before the agent's first pickup. Original food coordinates, agent
roles and absolute positions are for audit interpretation only.
Show the paths on the same physical map and report when the two
controllers first diverge. For each initial-search override in the
two failures, follow the affected honest agent through the 32
following decisions or until its first pickup or episode end. Verify
the executed moves in that window are PPO proposals and count newly
visited cells and returns to the override departure cell.

Separately suppress the first joint override once in each of the two
cooled perturbed runs, then resume the frozen cooldown and verify the
identical prefix through the shared observations and proposals at the
fork. Report what this isolated change did to the complete trajectory.
The probe is an audit of one decision and its downstream effects.

Independently repeat the audit. Keep summary evidence and a path plot,
with no detector targets or final dataset generation. The two failures
are selected examples on one development layout. Reserve layouts and
final evaluation remain pending.

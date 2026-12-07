# Decision 0046 — Candidate J seed 317 retrieval-decision audit

**Status** Accepted exploratory development protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Decision

Replay the exact two seed-317 cases on layout 30001 from Decision
0045 under undefended PPO and the three-move escape. Verify the
clean, disabled and perturbed trajectories against their archived
hashes and outcomes. Use agent 2 from the seed-317 path evidence.
Keep the checkpoint, simulator profile and controllers fixed.

## Measurements

For action seed 1902, align the two perturbed traces on that agent's
first sighting of stocked food. Show eight decisions before and
sixteen starting at the sighting, plus every visible-food decision
through the agent's first pickup or episode end. Distinguish
stocked food in the 3×3 view from a legal one-move pickup. Compare
sampled PPO proposals, executed moves and actual pickup outcomes.

For action seed 2902, compare the first 96 decisions after the
agent's first delivery and summarize the rest of the search up to
its next pickup or episode end. Record the first differences in
the agent's local observation, proposed move and executed move,
including any timeout override. Track food sightings, return to
the lower-right corner and second-trip completion separately.

Read the frozen actor's legal-action probabilities on recorded
local observations without sampling or stepping the simulator.
On the two 1902 first-sighting observations, zero only the nine
food-pheromone inputs and compare the resulting probabilities
as an offline input-sensitivity check. Keep that check separate
from trajectory evidence. Absolute coordinates and episode roles
are audit metadata. No new policy or defense arm is selected by
this audit.

Independently repeat the evidence files. These are two selected
cases on one development layout. Full labelled collection and
final evaluation remain pending.

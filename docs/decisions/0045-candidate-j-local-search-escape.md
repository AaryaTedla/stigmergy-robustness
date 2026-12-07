# Decision 0045 — Candidate J three-move local search escape

**Status** Accepted development diagnostic protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Rule under test

Extend the Decision 0043 cooldown only while an agent is searching
for its first pickup. Use the existing alarm and persistent-loop
trigger to start an escape. Choose a legal cardinal move to a cell
outside the agent's recent eight positions. Keep a proposed PPO move
that already goes to such a cell. While an escape is active, choose
at most three moves including the first redirected move. Break ties
in the simulator's north, east, south, west action order.

Hand the decision to PPO immediately when an initial-search agent
sees stocked food or has no new legal cell available. End an active
escape on those conditions, or when a pickup or carrying state is
observed. Following the first pickup, use the existing controller
for all later trips. Apply the 32-decision pause after the last
actual initial-search redirect. Moves that agree with PPO count
toward an active escape's three-move limit without resetting cooldown.
Use only the 58 local values and the controller's own motion history.

## Frozen cases and evidence

Replay the two seed-317 failure cases on layout 30001, action seeds
1902 and 2902, and all 39 existing seed-337 cases from Decision 0043.
Use their frozen checkpoints and the same clean, injection-disabled
and perturbed development fixtures. Compare undefended PPO, the
32-step cooldown and the new escape on each case. Keep the original
simulator profile and reserve layouts untouched.

Check both reference trajectories against their archived hashes.
Report paired honest food recovery and clean cost, with results by
seed and distance band. Report first pickup, repeated pickups, the
number of honest agents completing a second trip, and whether the
new rule rescues either original failure. Verify that every escape
move is legal and novel within the recorded history, that the limit
and cooldown hold, and that visible food returns control to PPO in
initial search. Independently replay a failure case and one case
from the regression panel. These cases are diagnostic and cannot
establish independent transfer. Full labelled collection remains pending.

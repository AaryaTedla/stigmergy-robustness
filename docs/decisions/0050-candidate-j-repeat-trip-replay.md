# Decision 0050 — Trace repeat trips for seed 427

**Accepted protocol · 2026-12-12 · Capstone team**

## Decision and evidence

[Decision 0049](0049-candidate-j-direct-pickup-confirmation.md) recorded
568 fewer repeat pickups with direct pickup than with undefended PPO on
seed 427 under the fixed development perturbation. Episode totals cannot
distinguish a missed sighting from a failed approach. Replay all eight
layouts × three action seeds × three scenarios × three archived arms.
Require exact agreement on all episode fields including trajectory digests,
frozen weights and the same honest subset. Repeat the first layout independently.

## Alternatives and consequences

Two extreme cases alone could exaggerate the problem. Keep every case.
Record all four agents' movements, actions, visible and reachable stock,
carrying and outcomes. Summarize honest agents separately for initial
search, search after each delivery and carrying. Separate intervals with
stock from depletion, retain unfinished searches and account for every
pickup and return. A coincident redirect alone cannot establish causation.
Coordinates, roles and future events stay in the audit. No training,
controller changes, held-out use, new fixtures, labels or dataset work.
Freeze any intervention in a separate decision before scoring it.

## Validation

Check complete keys, control parity, stock accounting, trip identities and
a repeat replay. Record results and limitations in the context and changelog.

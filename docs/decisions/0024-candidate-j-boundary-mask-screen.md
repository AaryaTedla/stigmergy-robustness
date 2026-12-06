# Decision 0024 — Candidate J boundary-action mask

**Status:** Accepted clean development protocol  
**Date:** 2026-12-06

## Decision

Train six fresh Candidate J policies at 300,000 requested agent transitions
with zero entropy bonus and the original training maps, food placement,
delivery-only reward, and PPO settings. Use seeds 67, 77 and 97 with full
and masked pheromone inputs. For both modes, stay is always legal. For
north, east, south and west, mask only a move whose destination is marked
as out of bounds in the agent's existing local observation. Use the same
mask for sampling, log probabilities during PPO, and evaluation. Compare
against the six previously verified 300k checkpoints from Decision 0022.

## Comparison and advancement

Use the 12 development layouts from Decision 0022 with action seeds 811,
1811 and 2811. Track selected boundary violations, food sighting, pickup,
delivery and coverage. Verify one score per condition and episode key.
Advance if each of full-input seeds 67 and 77 picks up food in at least
80% of episodes and averages at least 20 deliveries, and full-input seed
97's mean drops by at most 5 relative to its original 300k control.

If the screen passes, confirm the chosen treatment on training seeds 107,
117, 127, 137 and 147, with both input modes and both action-mask conditions.
Use development layouts 1087, 1092, 1113, 1120, 1134, 1146, 1213 and 1258,
action seeds 919, 1919 and 2919, and one deterministic trial per
checkpoint/layout. Include a seeded random reference. Require a gain of at
least five deliveries, positive mean gain on at least four seeds, an
exploratory paired interval above zero, full greater than masked and random
per seed, and pickup reach of at least 80% for each new full policy. If the
screen falls short, document which phase of retrieval failed and prepare the
short-distance curriculum as a separate development decision. The reserved
final layouts and separate delivery-harm requirement remain in effect.

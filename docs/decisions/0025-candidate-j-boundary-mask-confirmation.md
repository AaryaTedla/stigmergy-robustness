# Decision 0025 — Candidate J boundary-mask confirmation

**Status:** Accepted clean evaluation protocol  
**Date:** 2026-12-06

Decision 0024's development screen passed. Train full and masked pheromone
policies both with and without the boundary-action mask on fresh seeds 107,
117, 127, 137 and 147 at the original 300k training settings. Each job starts
from scratch with zero entropy bonus and the original delivery-only reward.
Record actual rounded transitions, initial and final tensor hashes, and
checkpoint roundtrip results for all 20 jobs. The action-mask treatment is
identical to Decision 0024. The confirmation remains clean.

Score on eight prior-unused development layouts, 1087, 1092, 1113, 1120,
1134, 1146, 1213 and 1258, with action seeds 919, 1919 and 2919. Include one
deterministic trial per policy and layout and a uniform boundary-legal random
reference (24 sampled episodes). Physical layout identities must be disjoint
from training, development screens, and reserved final evaluation. Keep all
case keys and use sampled outcomes for the decision.

The selected full policies must gain at least five mean food deliveries over
their matched unmasked-action controls, with positive mean gains in at least
four of five policy seeds and an exploratory 95% crossed bootstrap interval
above zero. Use 20,000 draws and RNG seed 20261206, pairing differences by
policy seed, layout and action seed. Each full selected policy must also beat
its matched masked-input policy and the random reference, and achieve pickup
reach of at least 80%. Preserve the original reference if the confirmation
falls short. The separate delivery-harm decision governs detector dataset
readiness, and the 12 final layouts remain reserved.

# Decision 0029 — Candidate J labelled exposure pilot

**Status** Accepted pilot protocol  
**Date** 2026-12-06

Freeze the 48 training, 12 validation and 12 reserved final physical
layouts proposed in Decision 0028. Use physical layout identity for all
episode variants, policy seeds and action seeds. Preserve all final
reservations and leave that partition unopened for scoring.

An honest agent is exposed at decision time when the maximum normalized
injected source component in its current 3 × 3 food-pheromone view is
at least 0.01. Use the simulator's source attribution before applying
the current action. Count residual exposure after injection stops until
the component drops below the cutoff. Use the same eligible agent set
for clean, injection-disabled and perturbed twins. Record the cutoff as
an operational label for visible exposure. Delivery harm is measured
separately under Decision 0027.

Use frozen curriculum policy 157 and action seed 801 throughout. Replay
the accepted benchmark triplets for training layouts 1132 and 1187.
Collect the same three fixed-case variants on validation layouts 1000 and
1001 with the unchanged Decision 0027 simulator settings. Use the first
128 decisions of each complete episode. Form nonoverlapping windows of
eight consecutive decisions for each eligible agent, starting at decision
zero. The window target is the label at its last decision. Compute the
58 observation values and 12 existing local history features before
the last decision's action. Keep targets, audit data and window
provenance separate from the feature tensors.

Check for exact float32 window duplicates across partitions. Keep
validation unchanged. If a training window matches any validation
window, omit that training agent/anchor from all three matched variants
and record how many windows were omitted. Same-partition twins are
expected to share some windows. Physical grouping precedes all windowing.

Use a separate scripted benign control on each pilot layout to realize
legitimate trail saturation, co-location and food depletion under zero
injection. Reduce each cell to one food unit in this fixture to exercise
depletion without exhaustive collection. Also reuse the single-deposit
decay fixture to check onset and residual labels. These fixture rows
are excluded from the model arrays.

Proceed to full dataset generation if the earlier clean and delivery-harm
gates are verified, all 12 trace replays and matched controls reconcile,
the scripted benign checks yield zero exposure, the timing checks pass,
both pilot partitions retain both classes, and no layout or exact window
crosses partitions. This verdict allows collection under the frozen
protocol. Confirm coverage and rerun integrity checks on the full
collection before detector training.

# Decision 0020 — Candidate J confirmation on fresh layouts

**Status:** Accepted evaluation protocol. Results are recorded separately.

**Date:** 2026-12-06

## Question and design

Can Candidate J's clean pheromone advantage and the previously recorded delivery
loss be reproduced on unused layouts and additional independently trained
policies? Keep the original Candidate J grid, rewards, shared PPO settings,
300,000 requested agent transitions, training maps 0–15, and historical
training diagnostics 100–103. Use the three saved policy pairs (7, 17, 27).
After their clean check, train full and masked PPO on seeds 37 and 47.

Inventory physical layouts using grid size, nest cells and sorted food
coordinates. Enumerate distinct layouts by sampling map seeds in ascending
order from 1000 and keeping the first seed for each geometry. Flag layouts
represented by seeds 0–15 and 100–103 as previously used, including aliases.
Stratify the remaining layouts by horizontal/vertical food pair and nearest
food-to-nest Manhattan distance (12–13 versus 14 or greater). Within each
stratum order by representative seed, reserve the first two for confirmation
and the next three for final testing. The rest remain available for future
development. Save and hash the resulting manifest before scoring any policy.
Final maps stay outside every confirmation stage. Reserve an unused delayed
variant of the already implemented sustained-one profile for a future final
evaluation (start step 200). This reservation does not authorize running it.

On the eight confirmation layouts evaluate full PPO and separately trained
masked PPO with action seeds 701, 1701 and 2701, plus one deterministic
evaluation per policy and layout. Use one shared seeded-random reference on
the same stochastic map/action keys. Compare each seed's mean against both
references. Log milestones, including time to first pickup, first delivery,
and deliveries 50 and 100, plus revisits and longest interval with no pickup
or delivery. Missing milestones are recorded as missing.

For the confirmation of the already implemented sustained-three setting, use
its existing configuration, productive policy movement, all five full-input
checkpoints, eight confirmation maps, and the same three action seeds. Run
120 complete matched families (360 episodes). Keep all outcomes. Replay the
November 6 audit logs for existing seed comparisons without pooling them
with confirmation. Record mean, median, every policy and layout mean, and
harmed/tied/improved counts. Use a percentile 95% paired bootstrap with 20,000
draws and RNG seed 20261206, resampling policies and maps on their crossed axes
and action repetitions within each selected cell. Treat this interval as
exploratory with five sampled policy seeds. Include leave-one-policy-out means.

## Acceptance and downstream decisions

Require a positive overall and per-policy mean loss, more than half of pairs
harmed, a mean of at least five honest food units (5% of team food capacity),
and a lower interval endpoint above zero. The five-unit cutoff is a
predeclared practical threshold for this experiment, rather than a literature
constant. Require the clean advantage for each policy seed and verify control
hashes, delivery accounting, checkpoint provenance and split disjointness.

Verify the existing audit-only exposure semantics on small fixtures, including
residual pheromone and correct decision-time alignment. A failed or incomplete
gate leaves the detector dataset and fit pending. A mixed result can support
further exposure analysis with the existing logs. Larger grids, more training,
memory and longer episodes remain conditional follow-ups.

The November 6 checkpoints predate the independently integrated audit-only
source-attribution bookkeeping. For these checkpoints, accept the specific
historical environment digest
`9088f942728bba415acd4078c193726eef3a3e5edfda83298684203e1d0ef41e`
with the reviewed current audit environment digest
`062be6253e336b04892ae7b540d770719fd9694ab4d83be52e2f4ee3dfd7fdb9`.
The PPO adapter, observation transform and training source must match.
Freshly trained checkpoints must match the current environment source.

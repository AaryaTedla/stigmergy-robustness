# Decision 0053 — Separate initial search from repeat retrieval

**Accepted diagnostic protocol · 12 December 2026 · Capstone team**

## Question and evidence

[Decision 0052](0052-candidate-j-progress-confirmation.md) recorded a clean
failure for policy 497 and two large losses after successful deliveries
for policies 467 and 477. Use the same development keys and fixed weights.
A trained agent that never encounters stock needs a different intervention
from one that sees stock but cannot pick it up or return it.

## Scope and alternatives

- Evaluate all four saved checkpoints of 497 and working reference 477
  with undefended PPO on the same 24 clean cases each. The reference
  delivered all 100 clean units on every team run. Count all four agents
  here. Separate pre-action sighting, pickup, return, nest occupancy,
  coverage and reversals. Use phase entries as recorded, even though
  nominal phase boundaries and actual snapshot times can differ.
- Replay the 48 original cases for 467 and 477 with all three arms and
  all three scenarios, retaining wins, ties and losses. Reuse the final
  clean 477 PPO rows above, giving 600 distinct rollouts. For the
  perturbed comparisons follow the same three honest agents per family.
  Compare first changes, searches with remaining stock, sightings,
  reach, pickup and unfinished carries. Isolate agent-level activity
  from effects that emerge after joint paths diverge.
- Comparing only the worst cases would hide successful searches.
  Compare aggregate differences and inspect the two previously identified
  losses (467/33003/3019 and 477/33000/3019). These are descriptive
  replays. No move suppression, interventions, retraining, selection,
  benchmark changes, holdout use, detector labels or full dataset.

## Verification

Bind the prior protocols, checkpoints and scoring sources. Require all
archived final rows to match including the trajectory hash. Check key
completeness, clean/disabled parity, audit roles and movement accounting.
Repeat the first layout/action for both studies independently. Log
movement only for offline diagnostics. Update context and changelog after
checking the reproducible result. These findings cannot establish the
causal effect of a particular move or change the frozen recovery gate.

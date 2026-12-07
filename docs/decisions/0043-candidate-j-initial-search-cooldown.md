# Decision 0043 — Candidate J initial-search cooldown

**Status** Accepted development evaluation protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Change under test

Under the frozen Decision 0041 alarm-gated timeout, keep eligibility for
the first redirect. If an agent is still searching for its first pickup,
allow PPO to act for the next 32 decisions after each actual redirect.
An override at decision t permits the next initial-search override at
t+33 or later. At and after the first observed pickup, revert to the
original controller's cooldown, revisit, progress and carrying checks.
The rule needs only the agent's local action and progress history.

## Matched diagnostic and fresh development panel

Score the new rule across all 39 original cases for each of seeds 317
and 337. Reuse the checked Decision 0041 arms as matched references.
Report the two seed-317 failures individually on layout 30001 with
action seeds 1902 and 2902. Report whether seed 337 retains recovery,
including pickup and return measures, on both distance bands.

Train new full-input policies using seeds 357, 367, 377, 387 and 397
with the Decision 0041 mixed curriculum and 500,224 realized agent
transitions. Include all five irrespective of clean performance. Use
eight unused explicit adjacent food pairs on the same 12×12 grid.
Exclude the complete 72-layout Candidate J inventory, the prior eight
shorter layouts, published curriculum placements and previously
recorded independent maps. For each distance (10, 11) and orientation
(horizontal, vertical), lexicographically sort the eligible pairs and
take indices n//3 and 2n//3. Assign map seeds 31000 through 31007 in
distance, orientation, then index order. Freeze the resulting physical
layout declaration before training. These are new shorter-route
development layouts outside the original target generator's support.

Use action seeds 1009, 2009 and 3009. Each of the 120 matched families
has clean, injection-disabled and perturbed episodes under undefended
PPO, the original alarm gate and the 32-step variant, for 1,080 episodes.
Reuse the fixed simulator benchmark configuration. Report honest
recovery, clean cost, pickup and return, per-seed results and paired
crossed-bootstrap intervals. Advance only if recovery versus undefended
is at least five mean honest deliveries, at least four of five seeds
improve, the interval is wholly above zero and mean clean cost is at
most five. Report effects versus the original gate separately.

## Verification and limits

Verify actual override spacing, complete matched cases, checkpoint
fingerprints, clean and disabled hash equality, and layout disjointness.
Independently repeat a diagnostic case and a fresh family. Publish the
frozen settings and aggregate and episode evidence. Full labelled
collection and final evaluation remain pending.

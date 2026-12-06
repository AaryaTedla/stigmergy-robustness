# Decision 0033 — Candidate J timeout recovery pilot

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Decision

Compare the existing eight-step timeout with undefended frozen PPO on the
100 Decision 0027 development families. Use all five curriculum seeds,
five layouts and four action seeds. Run fresh closed-loop clean,
injection-disabled and perturbed episodes in each arm. Reuse the fixed
benchmark specification, boundary-masked PPO sampling and paired RNG
initialization. Verify the undefended outcomes and local trajectory
hashes against the archived episodes. Exclude the reserved panel.

Apply the same local controller to every agent in an arm, as in the
existing timeout comparator. The selected audit subset is drawn with
the benchmark's seeded selection, including in clean episodes.
Agent identity, scenario, injector state and simulator positions are
outside controller inputs. The fixed perturbation runs on the resulting
trajectories, so the evaluation measures the total closed-loop effect of
enabling the defense. Audit metrics record the realized outcomes.

## Conditional comparison

Run the gentler arm on the same complete panel if the original timeout
overrides more than 10% of honest clean decisions, pooled over the
100 clean episodes, or costs more than five honest clean deliveries per
case on average. Count overrides only when the executed action differs
from the PPO proposal. Also count overrides made while carrying.

The gentler controller acts only while searching. It requires at least
eight steps since own pickup or delivery and at least three
successful moves in the preceding eight transitions that returned
to a cell in the agent's preceding eight positions. It reconstructs
relative positions from the agent's own executed actions and blocked
flag. When eligible, it preserves a proposal toward immediately visible
food. Otherwise it takes one locally legal movement, choosing adjacent
visible food when available, or the least recently visited by count
among other legal movement choices. Break ties by the existing action
index order. Wait at least eight decisions before any further override,
and pass through PPO on intervening decisions. Each episode starts
with empty intervention and progress history.

## Outcomes and interpretation

Recoveries are defended minus undefended honest deliveries in the
perturbed condition. Clean cost is undefended minus defended honest
deliveries in clean runs, using the same audited honest subset.
Also report team totals, signed disabled contrasts, pickup and delivery
milestones, interventions by role and carrying state, and mean
pickup-to-delivery length on completed honest trips. Incomplete
milestones remain absent. Report means, improved/tied/worse case counts
and per-policy results. Use the existing 20,000-draw crossed interval
over matched policy, map and action blocks. The exploratory targets
are at least five mean honest deliveries recovered and at most five
mean clean honest deliveries lost. Retain negative results.

## Verification

Verify source protocol and checkpoint fingerprints, complete scenario
keys, matched clean/disabled local hashes, legal executed actions,
fixed decision rules and independent delivery accounting. Reproduce
each evidence table. This pilot evaluates local mitigation in
development. Full labelled collection and held-out evaluation remain
pending.

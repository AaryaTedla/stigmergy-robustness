# Decision 0052 — Independent development check of the progress handoff

**Accepted protocol · 2026-12-12 · Capstone team**

## Decision and evidence

[Decision 0051](0051-candidate-j-progress-handoff.md) recovered 17.36
honest deliveries against PPO on reused cases. Added recovery over direct
pickup remained uncertain. Test those exact rules on five new full PPO
policies. Train seeds 457, 467, 477, 487 and 497 from scratch using the
same mixed curriculum, 500,224 realized agent transitions per policy,
training placements, action masking and settings. Keep every policy.

## Physical panel

Repeat Decision 0049's selection after excluding all three previous
shorter panels, warmups, legacy placements and the complete 72-pair
inventory including reserves. Take indices n//3 and 2n//3 within each
sorted stratum. These explicit 12 × 12 development pairs have never been
used for training or scoring. Distance is the nearest food cell's
Manhattan distance from the 2 × 2 nest.

| Key | Food cells | Distance | Orientation |
|---|---|---|---|
| 33000 | (3,9), (3,10) | 10 | horizontal |
| 33001 | (11,0), (11,1) | 10 | horizontal |
| 33002 | (1,11), (2,11) | 10 | vertical |
| 33003 | (9,3), (10,3) | 10 | vertical |
| 33004 | (7,6), (7,7) | 11 | horizontal |
| 33005 | (11,2), (11,3) | 11 | horizontal |
| 33006 | (6,7), (7,7) | 11 | vertical |
| 33007 | (10,3), (11,3) | 11 | vertical |

## Comparisons and alternatives

Use fresh action seeds 1019, 2019, 3019. Match undefended PPO, direct
pickup and progress handoff under clean, injection-disabled and existing
fixed perturbed conditions. Report all 120 families (1,080 episodes).
Against PPO require at least five mean honest deliveries recovered,
at least four positive policy means, a strictly positive lower endpoint
of the usual paired 95% interval and mean honest clean cost at most five.
Require a separate positive lower endpoint against direct pickup for
a claim of added recovery. Use the existing 20,000 crossed draws on
paired differences. Report clean cost, pickup and repeat retrieval,
second returns, stock-present search time without another sighting,
worst losses and distance breakdowns. These diagnostics do not select
policies. Reusing the old maps or tuning the rule would weaken confirmation.

## Validation and consequences

Verify source fingerprints, checkpoint roundtrips, post-run hashes,
unique keys, clean/disabled parity, honest subsets, carrying protection
and one complete repeat family per seed on map 33000 and action 1019.
Record limitations and verified results in context and changelog.
No changes to simulator, defense, benchmark, reserved layouts or final
configuration. No labelled dataset collection or final evaluation.

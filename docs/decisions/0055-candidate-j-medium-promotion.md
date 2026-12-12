# Decision 0055 — Require sustained medium pickup before the mixed stage

**Development screen · 12 December 2026**

[0053](0053-candidate-j-search-audit.md) found that policy 497 lost clean
search after partial success. More training alone could reinforce waiting.
Test one schedule change with fresh full PPO jobs on 497 and working
reference 477. Compare with their saved Decision 0052 mixed controls.
Keep those controls, optimizer, architecture, legal actions, training
placements, team reward and 500,224 realized agent transitions fixed.

At each completed medium reset at or beyond 200,704 transitions, including
the just-completed episode, require at least eight of the last ten medium
episodes with a team pickup. Otherwise continue cycling medium training
layouts until the next reset. At the first reset at or beyond 301,056
transitions enter the mixed stage even on a miss, recording a failed
promotion in that case. Once promoted, preserve one medium reset then three
target resets per block. No mid-episode switch. Check snapshot weights at
medium and mixed entry, 250,368 (budget probe regardless of stage), and
the endpoint. Record episode pickups, phase exposure and entropy history.
A seed qualifying immediately should reproduce its original tensor hash.

Evaluate both final schedules on the 24 shorter 0052 development keys
and 20 distant 0036 development keys. Require at least 80% team pickup
and at least 80% return among pickup episodes per policy per band,
successful promotion and at most five mean deliveries lost for 477 on
each band against its own control. Record first sightings and waiting.
Verify checkpoint reloads, unchanged files and parameters, control
agreement, complete keys and independent repeat cases on both bands.
No retraining for failures, controller changes in this test, held-out
evaluation or dataset generation. This reused screen cannot confirm transfer.

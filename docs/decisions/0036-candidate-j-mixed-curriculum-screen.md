# Decision 0036 — Candidate J mixed late-stage curriculum

**Status** Accepted clean development protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Four-job screen

Use seeds 207 and 217 with the original and mixed late-stage schedules,
giving four full-input PPO jobs. Retain the 500,000 requested budget
and the 500,224 realized transitions from Decision 0026. Preserve the
reward, optimizer, network, boundary mask, target training maps and
the near and medium stages. In the mixed setting, start one medium
layout at the first reset of each four-episode block of the late
stage, followed by three target resets. Cycle through the existing
training-only medium panel, continuing its cursor. Keep actual
medium and target transition and reset counts.

Save PPO snapshots after the first optimizer update that includes
transitions from the medium stage and from the late stage, at 250,368
transitions, and at the 500,224 final endpoint. Audit the original
schedule's final policy tensors against the corresponding Decision
0034 checkpoint. Confirm the randomized action seed is set inside
each separate evaluation episode.

Use both established development panels, with training coordinates
physically disjoint. Use the first action seed per panel for snapshot
diagnostics and all declared action seeds for the completed policies.
Report first food sighting, pickup reach, return rate among pickup
episodes, deliveries, and pre-pickup nest occupancy. Episode outcomes
are team-level. Advance if the mixed policies for seeds 207 and 217
both reach pickup in at least 80% of cases and return food in at least
80% of pickup cases on each distance band, and seed 217's mean clean
delivery cost against its original control is at most five in each
band. Preserve the shorter panel, distant panel, and reserved final
maps as separate evidence.

## Conditional next milestones

If the screen advances, train mixed-schedule full and masked policies
on independent seeds 257, 267, 277, 287 and 297. Pair training
settings, maps and evaluation keys. Score both original development
distance bands using the same layouts and actions as the screen.
Require every full-input policy to pass both per-band clean
pickup and return criteria and beat the same-seed masked reference
on mean clean delivery averaged over the two bands with equal
weight. Retain and report any seed that falls short.

A passing clean confirmation is the prerequisite to the proposed
single timeout change and its matched recovery evaluation. That stage
requires a separate frozen local intervention rule and uses the
existing fixed simulator perturbation and recovery targets. The
exposure label and leakage pilot follows a passing mitigation check.
Keep the full labelled dataset and reserved final panel sealed.

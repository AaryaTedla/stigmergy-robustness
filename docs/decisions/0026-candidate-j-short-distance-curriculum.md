# Decision 0026 — Candidate J short-distance curriculum

**Status:** Accepted clean development protocol  
**Date:** 2026-12-06

## Design

Compare direct target training against a short-to-long route curriculum on
policy seeds 157, 167, 177, 187 and 197. Train full and masked pheromone
inputs under both schedules. Both schedules use local boundary-action
masking, zero entropy bonus, the original delivery-only reward, and the same
Candidate J PPO architecture and environment. The intervention changes the
training placement of the two adjacent food cells. The observation, action
space, grid, nest, food stock, field rules and delivery rules remain part of
the same task. No separate pickup reward or simulator-only policy input is
introduced.

Request 500,000 agent transitions per job (500,224 after rollout rounding).
Curriculum training cycles through frozen 16-layout panels at nearest food
distances 2–4 and 6–9 Manhattan steps from the nearest nest cell. Each panel
has eight horizontal and eight vertical pairs. Enter the medium stage at the
first episode boundary at or after 100,352 transitions and the original
Candidate J target stage at the first episode boundary at or after 200,704.
Keep one optimizer and one policy throughout, including the map switches.
Direct training uses only the same target training-map cycle. Report actual
transition counts in each stage, including any final partial episode.

## Development confirmation

Use the remaining five unused original Candidate J layouts (1132, 1187,
1188, 1296 and 1329), with the location frozen before training. All have
nearest food distance at least 14. They form a distant development panel;
the 12 reserved final layouts are withheld. Score sampled action seeds
801, 1801, 2801 and 3801, and one deterministic trial per checkpoint/layout.
Include a uniform boundary-legal random reference on the 20 sampled keys.
Record first sighting, first pickup, first delivery, number picked up and
the fraction delivered by episode end. An episode-level return success is
at least one delivery given at least one pickup.

Advance only if the full curriculum policies gain at least five mean
deliveries over the full direct controls, improve on at least four of five
training seeds, and the lower paired 95% crossed interval is above zero.
Use the existing bootstrap with 20,000 draws, seed 20261206, pairing by
training seed, layout and action seed. For each training seed the full
curriculum policy must also beat its curriculum masked counterpart and the
random mean, pick up food in at least 80% of sampled episodes, and deliver
food in at least 80% of episodes that contain a pickup. The decision uses
sampled actions. Deterministic runs are diagnostics.

## Dataset boundary

This run evaluates clean search and retrieval. Before dataset collection,
freeze a passing clean policy, check the already-declared matched
perturbation on that policy against the unchanged delivery-harm gate,
and verify audit exposure timing, benign controls and layout-group
disjointness. Reserve final maps and configurations before generating
temporal windows. Existing perturbation evidence can be audited independently
of the clean training change.

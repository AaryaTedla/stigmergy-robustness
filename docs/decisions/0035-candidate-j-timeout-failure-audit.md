# Decision 0035 — Candidate J search and timeout failure audit

**Status** Accepted exploratory diagnostic protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Scope

Keep the frozen Decision 0033 gentler timeout, the Decision 0027
simulator profile and the Decision 0034 checkpoints. Recount completed
training episodes by curriculum phase for all five new seeds. Keep
the reserved layouts and profile sealed.

Replay seed 207 in clean episodes with and without the timeout on
both development panels. Each policy/controller pair sees the
original 20 distant cases and the 24 shorter cases from Decision 0034.
Measure food visibility, movement directions and immediate reversals,
occupancy near the nest, cells visited, first pickup and deliveries.

Cross seeds 157 and 217 with both layout panels under the same fixed
clean and perturbed conditions and both controllers. Use the original
action and map keys for each panel. This bridge compares two chosen
policies across panels. It does not estimate a general layout effect,
and the panels differ in geometry and action seed keys.

## Diagnostics

Use a read-only rollout observer. Record when food first enters an
honest agent's local view, when an honest agent first picks up or
delivers, honest pickup counts, unfinished trips, the first override
and the number of actual overrides before each agent's first pickup.
Keep all episodes, including ties. Report perturbed delivery gains and
clean costs by layout and policy. For seed 217, reconcile the delivery
difference with pickup and unfinished-trip changes. Report shared-case
pickup and trip timing descriptively where both arms reach the event.
Trajectory comparisons can locate the retrieval stage that changed.
They do not identify an individual override as the cause.

## Verification and limits

Check checkpoint hashes before and after each shard, layout coordinates,
all episode keys, complete delivery accounting and exact local
trajectory parity wherever the same key is already published. Repeat
the diagnostic outputs. Publish only aggregate training, episode,
paired and panel summaries. Training changes, mitigation selection,
full labelled collection and held-out evaluation remain pending.

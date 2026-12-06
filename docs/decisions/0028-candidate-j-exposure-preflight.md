# Decision 0028 — Candidate J exposure and split preflight

**Status:** Accepted audit protocol  
**Date:** 2026-12-06

Recheck the saved Decision 0027 debug traces offline before dataset
collection. Replay their recorded actions with the published simulator
configuration and verify observation parity at the same transition.
The simulator-only source component is used as an audit measurement before
each action. Check that zero-injection twins have zero exposure, that the
attributed component does not exceed the visible total, and that clean
controls and terminal delivery totals reproduce. Report the number of
honest pre-action crops with an attributable component at illustrative
cutoffs 0.005, 0.01 and 0.02. These are sensitivity checks. Exposure tracks
visible injected pheromone. Episode-level delivery loss is a separate measure.

Draft a group assignment covering all 72 existing physical layouts. Preserve
the prior 12 final reservations. Within each distance/orientation stratum,
choose the first three available development layouts by representative seed
that were outside policy training. The resulting 12 validation layouts and
48 training layouts are a detector split proposal. Physical identities,
including seed aliases and all matched variants, stay in one partition.
Keep detector features limited to the 58 local observation values and 12
local-history values. Retain audit measurements outside model inputs.

Both development gates passed. Use this preflight to check readiness for a
label pilot. Approve the exposure definition and benign scenario families
before generating a detector corpus. This audit publishes aggregate counts
and the proposed map assignment. Final evaluation remains reserved.

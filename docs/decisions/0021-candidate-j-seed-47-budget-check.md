# Decision 0021 — Candidate J seed 47 training-budget check

**Status:** Accepted as a diagnostic follow-up

**Date:** 2026-12-06

Full-input seed 47 failed Decision 0020's clean gate. Its mean food delivery
across five chronological bins of training episodes was 0.46, 0, 0, 0.21
and 16.57. The late improvement triggers the approved 300k versus 600k check.
This follow-up is conditional on an observed failure and concerns only seed
47. The original confirmation result remains part of the evidence.

Reuse the verified seed-47 300,000-transition checkpoints. Train fresh
600,000-transition full-input and masked-input PPO at seed 47, changing only
the requested training budget. Evaluate all four policies on the first two
available layouts per distance/orientation stratum in the frozen inventory.
Use its three stochastic action seeds per layout. These eight layouts are
distinct from prior training, prior diagnostics, confirmation and reserved
final layouts. Freeze their identifiers before training. Compare matched mean
delivery, completion, and retrieval milestones. Report both policies at
both budgets and retain all outcomes. A result may justify a multi-seed
training study on another development panel. The protocol does not advance a
detector dataset or release the final-test layouts.

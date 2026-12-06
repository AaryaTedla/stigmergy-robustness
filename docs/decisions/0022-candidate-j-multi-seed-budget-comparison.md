# Decision 0022 — Candidate J multi-seed training budgets

**Status:** Accepted evaluation protocol  
**Date:** 2026-12-06

## Decision

Check whether the clean improvement seen for seed 47 in Decision 0021 extends
to five fresh training seeds. Train full and masked PPO from scratch at each
of 300,000 and 600,000 requested agent transitions for seeds 57, 67, 77, 87
and 97. Use the Candidate J environment, training maps, reward, shared PPO
architecture and optimizer settings from Decision 0012. The 18 food/home
pheromone inputs are zeroed in masked PPO at training and evaluation. Each job
must complete 300,032 or 600,064 actual transitions, with a checkpoint roundtrip.

## Evaluation

Score development layout seeds 1042, 1065, 1069, 1072, 1076, 1079, 1084,
1089, 1095, 1098, 1126 and 1142. Verify physical identities against Decision
0020's inventory and the eight layouts used in Decision 0021 before freezing
the manifest. Each distance and orientation stratum has three layouts. The
12 final-test layouts stay reserved. Use action seeds 811, 1811 and 2811 on
each layout for every checkpoint and one deterministic trial. This gives
720 sampled and 240 deterministic episodes. Decision metrics use sampled
episodes. Record deliveries, completion, first pickup and delivery, and time
to deliveries 50 and 100, with missing milestones left blank.

Compute the signed full-input 600k minus 300k difference within each training
seed, layout and action seed. Use the existing crossed policy/layout bootstrap
with 20,000 draws and RNG seed 20261206. Call the improvement repeatable only
if the mean gain is at least five deliveries, at least four training seeds
have a positive mean gain, and the lower endpoint of the paired 95% interval
is above zero. Report the masked policy's change and the change in the gap
between full and masked PPO. The separate clean gate requires full PPO at
600k to beat masked PPO at 600k in the mean for every training seed.

## Evidence and implications

Freeze the protocol, source hashes and complete settings before training.
Keep all policy seeds, layouts and outcomes, and retain failed attempts.
Verify all checkpoints and unique episode keys before reporting. Use up to
four CPU jobs concurrently. Report both gate outcomes and the scope of any
recommendation about 600k. This clean comparison leaves the earlier
delivery-harm requirement for detector data in effect.

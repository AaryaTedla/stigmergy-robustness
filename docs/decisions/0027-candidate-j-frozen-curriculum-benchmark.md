# Decision 0027 — Frozen curriculum policy benchmark

**Status:** Accepted development evaluation protocol  
**Date:** 2026-12-06

Decision 0026 passed all clean gates. Reuse the existing Decision 0020
persistent simulator perturbation as a fixed defensive benchmark for the
five full-input curriculum policies. Read its single profile from the
published protocol. Keep the same synthetic scenario rule and controls,
with productive PPO movement in every twin. The actor uses its existing
local boundary mask in all three conditions, including the diagnostic
probability comparison. Recheck that clean scoring reproduces the saved
clean delivery totals and that clean and disabled records match.

Use the same five development layouts and four action seeds from Decision
0026 for 100 matched families and 300 episodes. Preserve the 12 held-out
layouts and their reserved configuration. Check artifact and checkpoint
hashes. The inherited gate requires mean honest delivery loss of at least
five, positive mean loss in each policy seed, positive loss in strictly
more than half of pairs, and a positive lower endpoint of the exploratory
crossed 95% interval. The run is benchmark evidence. A passing benchmark
would still require exposure-label validation and grouped dataset approval.

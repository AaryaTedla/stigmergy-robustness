# Decision 0039 — Recovery and legitimate-trail alarm audit

**Status** Accepted exploratory development protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Recovery trace audit

Summarize all five Decision 0038 seeds. Replay each of the 39
perturbed cases for seeds 267, 277 and 297 under all three archived
controllers. These seeds give the largest gain over the gentler
rule, the negative recovery outlier, and the largest recovery from
undefended PPO in the stricter arm. Preserve all cases within the
selected seeds. Verify local hashes and final outcomes against the
archived run. Record food sighting, pickups, first and later trips,
and overrides before and after each agent's first pickup. Attribute
delivery changes arithmetically to pickup and unfinished-trip changes.
The replay compares complete trajectories. A count of overrides
does not identify the effect of a single override.

## Legitimate-trail alarms

Use the 60 clean and 60 perturbed archival validation episodes of
Decision 0032. Reuse its frozen every-step strength scores, threshold,
layout assignments and audit exposure labels. Compare the original
alarm with three descriptive eligibility rules. Require the agent to
be searching, then additionally require at least eight or twenty
completed steps without its own pickup or delivery. The agent's
local carrying bit and causal progress history are the only new
inputs. Score the three rules without changing any executed actions.
Report clean alarm decisions, bursts, benign saturation, crowding
and depleted revisits. Report exposed-decision recall, period
coverage and individual periods lost against the frozen baseline.

This audit tests the trade-off between visible exposure and a decision
to consider intervening. An exposed decision can belong to a productive
trip. Neither rule selection nor full dataset collection follows from
the descriptive results. Keep the reserve panel and profile sealed.

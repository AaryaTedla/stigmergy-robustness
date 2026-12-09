# Decision 0049 — Candidate J direct-pickup confirmation

**Status** Accepted independent development protocol

**Date** 2026-12-09

**Owners and reviewers** Capstone team

## Freeze the rule and policies

Use the exact Decision 0048 direct-pickup and three-move controllers
and the original undefended PPO action path. Bind the controller files,
local action-mask and pickup helpers, shared rollout, prior training
protocol and fixed benchmark before any new scoring.

Train five new full-input PPO policies with seeds 407, 417, 427,
437 and 447 under the same mixed curriculum and the same 500,224
realized agent transitions. Keep every trained seed in the evaluation.
Hold out the eight evaluation layouts from training.

## Freeze unused development layouts

Exclude the whole 72-layout Candidate J physical inventory, legacy
independent food pairs, original training and diagnostic coordinates,
and both previous shorter-route panels. As in Decision 0043, select
two pairs at indices n//3 and 2n//3 in each lexicographically sorted
distance/orientation stratum. Use the following physical layouts.

| Map seed | Food cells | Distance | Orientation |
| ---: | --- | ---: | --- |
| 32000 | (5,7), (5,8) | 10 | Horizontal |
| 32001 | (8,4), (8,5) | 10 | Horizontal |
| 32002 | (3,9), (4,9) | 10 | Vertical |
| 32003 | (6,6), (7,6) | 10 | Vertical |
| 32004 | (4,9), (4,10) | 11 | Horizontal |
| 32005 | (10,3), (10,4) | 11 | Horizontal |
| 32006 | (3,10), (4,10) | 11 | Vertical |
| 32007 | (9,4), (10,4) | 11 | Vertical |

These are unused explicit shorter-route development layouts. The
12 reserved target layouts and the reserved scenario stay sealed.

## Matched comparison and decision

Use action seeds 1013, 2013 and 3013. Score each controller under
clean, injection-disabled and the unchanged fixed perturbed condition.
The 120 families produce 1,080 episodes. Report honest deliveries,
clean delivery cost, initial pickups, repeat pickups, second returns,
and effects by policy. Report paired 95% crossed-bootstrap intervals.
Against undefended PPO, use the existing gate: mean recovery of at
least five, improvement on at least four of five seeds, an interval
above zero and mean clean cost of at most five. Report direct pickup
against the three-move escape separately. A claim of positive added
recovery on this panel requires the head-to-head interval above zero.

Verify exact episode keys and matched clean/disabled hashes, unchanged
checkpoint parameters, and one independently repeated case per policy.
Keep the full labelled dataset and final evaluation pending.

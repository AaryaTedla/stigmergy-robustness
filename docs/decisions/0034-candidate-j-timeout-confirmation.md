# Decision 0034 — Candidate J gentle timeout confirmation

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Fresh panel and training

The original Candidate J layout inventory has no unused development
layouts left after Decision 0026. Preserve its 12 final layouts and the
reserved profile. Test new adjacent food pairs at shortest nest
distances 10 and 11 on the same 12×12 grid. These distances lie between
the medium curriculum stage and the target generator's minimum of 12.
Only explicit evaluation food placement changes. This is development
transfer to shorter routes outside the target generator's support.
Verify the eight layouts against the 72 target coordinates, published
curriculum placements and older independent maps from recorded seeds.

| Map seed | Food cells | Distance | Orientation |
| ---: | --- | ---: | --- |
| 30000 | (4,8), (4,9) | 10 | Horizontal |
| 30001 | (10,2), (10,3) | 10 | Horizontal |
| 30002 | (2,10), (3,10) | 10 | Vertical |
| 30003 | (8,4), (9,4) | 10 | Vertical |
| 30004 | (5,8), (5,9) | 11 | Horizontal |
| 30005 | (9,4), (9,5) | 11 | Horizontal |
| 30006 | (4,9), (5,9) | 11 | Vertical |
| 30007 | (8,5), (9,5) | 11 | Vertical |

Train five independent full-input policies with seeds 207, 217, 227,
237 and 247. Repeat the original Decision 0026 curriculum, 500,000
requested agent transitions and its 500,224 rollout-rounded count.
Preserve the training maps, reward, architecture, optimizer and local
boundary mask. Retain the complete seed panel. The new explicit layouts
are for scoring only. Use action seeds 902, 1902 and 2902.

## Comparisons

Run undefended PPO and the unchanged gentler timeout for each of the
120 policy/layout/action families, each with clean, injection-disabled
and fixed Decision 0027 perturbation conditions. This gives 720 episodes.
Apply the local rule uniformly as in Decision 0033, leave the existing
scenario rule fixed and report realized audit outcomes. Require matching
clean and disabled hashes in each arm. Report honest recovery, honest
clean cost, underlying undefended delivery loss, distributions by policy
and layout, and the same crossed 95% interval method. The confirmation
targets a mean recovery of at least five deliveries, positive mean
recovery on at least four of five seeds, recovery interval lower endpoint
above zero, and mean clean cost of at most five deliveries. Report
individual clean costs even if the pooled targets pass.

## Seed 157 clean-loss investigation

Repeat seed 157's 20 original clean pairs and verify delivery totals and
trace hashes against Decision 0033. Account for the cost by layout,
honest pickups and unfinished trips. Trace the first action override,
including both proposed and executed moves and the local food view.
In a diagnostic third clean run for each key, suppress only the first
actual override and keep subsequent timeout behavior enabled. Check
that the actions and observations through the pre-action divergence
match the ordinary gentler rule. Measure the signed effect on retrieval
in these matched episodes. Suppression is a causal diagnostic for that
initial intervention and its downstream trajectory, with later
interventions still free to change. It is not an alternative deployment
rule. Separately check the original seed's clean cost on all 24 new
layout/action combinations. Keep that older policy out of the five-seed
confirmation estimate.

## Verification

Validate frozen checkpoints, map coordinates, complete episode keys,
local runtime inputs, matched control hashes and signed contrasts.
Reproduce the evaluation with the same newly saved checkpoints, retain
negative results and run the pinned test suite. Full labelled dataset
collection remains pending.

# Seed 317 visible-food and second-trip decisions

[Decision 0046](../../../docs/decisions/0046-candidate-j-seed-317-retrieval-decisions.md)
compares agent 2 under undefended PPO and the three-move escape in
the two recorded seed-317 failures on layout 30001. The food cells
are `(10,2)` and `(10,3)`. Decision `t` reads the state after `t`
completed transitions. A pickup caused by that action is logged at
transition `t+1`. The actor and controller are the same as in the
[three-move escape comparison](../candidate-j-local-escape/README.md).

## 1902 walks past reachable food

Both runs first saw stocked food from `(11,4)`, at decision 64 under
undefended PPO and 80 under the escape. At that point food at `(10,3)`
was diagonal, so neither run had a direct pickup move. Both moved
west twice, reaching `(11,2)` directly below stocked food.

| Controller | Decision at `(11,2)` | PPO probability of north | Proposed and executed move | Immediate pickup |
| --- | ---: | ---: | --- | --- |
| Undefended PPO | 66 | 78.84% | North | Yes, at transition 67 |
| Three-move escape | 82 | 55.10% | West | No |

West had 44.17% probability at decision 82. The escape handed the
decision to PPO, which executed its sampled west move. It moved west
again at 83, out of food view. It had two decisions with a legal
one-move pickup and took neither. Agent 2 never saw food again in
that run. Undefended agent 2 delivered 25 units. The escape agent
delivered zero.

Zeroing the food-pheromone inputs offline at the two first-sighting
rows left west as the most probable choice in both. It changed the
undefended west probability from 98.47% to 97.97%. The escape row
stayed at 97.94% to the reported precision. These rows precede the
legal pickup opportunities. The probe measures actor sensitivity on
the recorded rows and supplies no evidence about a new rollout.

## 2902 changes course after delivery

Both runs picked up at transition 32, delivered at 43 and followed
the same executed moves for the first eight decisions after delivery.
At decision 51 both were at `(0,3)` with identical local observations.
The frozen actor put **97.06%** probability on south and sampled it in
both runs. Undefended PPO executed south to `(1,3)`. The inherited
post-pickup timeout in the escape arm executed east to `(0,4)`.
The next local rows differed at decision 52, and the sampled PPO
proposals first differed at 53.

Both paths reached the lower-right 2×2 corner at state 69. Undefended
PPO subsequently moved west, saw food again at state 100 and picked
up at transition 105. The escape arm saw no stocked food for the
remaining 1,057 transitions and recorded 115 overrides of agent 2.
It ended with the single initial delivery. The replay identifies the
first executed difference. Whether skipping that decision restores
the second trip remains open.

## What to test next

1. **2902:** Replay once with PPO's south proposal preserved at
   decision 51 and the usual controller resumed immediately. Check
   whether the second food sighting and pickup return. If they do,
   test a short local grace period after delivery on the existing
   matched development panels.
2. **1902:** Replay once with the legal north move into stocked food
   at decision 82. Check both pickup and return. If that helps, test
   a local one-step pickup rule for empty agents with reachable food.
   Keep PPO in charge when the only visible food is diagonal.

Treat these as separate probes. Report clean cost and repeat pickup
effects before advancing a candidate beyond these two selected
development cases. Full labelled collection remains pending.

## Evidence and reproduction

All 12 archived episodes matched their saved data and trajectory
hashes, including the matched clean and injection-disabled controls.
The replays exported 240 focused decisions. An independent repeat
matched every evidence file byte for byte. The checkpoint file and
parameters were verified, and the pinned Python 3.12 suite passed
240 tests.

- [Decision windows](evidence/decisions.csv) record stocked food
  coordinates, legal one-move pickup actions, proposed and executed
  moves, immediate outcomes and masked PPO probabilities. Each row's
  coordinates and transition outcomes are audit data.
- [Phase summaries](evidence/phases.csv) cover first sighting through
  first pickup or episode end for 1902. For 2902 they cover first
  delivery through second pickup or episode end. The corner is the
  lower-right 2×2 block, and its count includes both endpoint states.
- [Offline sensitivity](evidence/sensitivity.csv) reports the first
  sighting probabilities with the recorded and food-pheromone-zeroed
  observations. [Route split](evidence/summary.json) records the
  separate first local observation, proposal and action differences.

Run from the repository root with the pinned CPU environment. Pick
another fresh destination to reproduce it independently.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_seed_317_retrieval_audit.py \
  artifacts/candidate-j-alarm-gate-transfer-20261207 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-seed-317-retrieval-audit-new
```

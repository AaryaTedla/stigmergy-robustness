# Candidate J search and timeout failure audit

[Decision 0035](../../../docs/decisions/0035-candidate-j-timeout-failure-audit.md)
replayed seed 207 on the original and shorter clean panels and crossed
seeds 157 and 217 with both panels in clean and perturbed conditions.
The simulator settings, PPO checkpoints and gentle timeout rule come
from the earlier studies. The observer records search and retrieval
events after each step. It has no role in choosing actions.

## Seed 207 never got within sight of food

| Curriculum stage | Completed training episodes with a pickup |
| --- | ---: |
| Near | 34/34 |
| Medium | 25/30 |
| Target | 0/67 |

On 44 matched clean cases per controller, the final policy never
brought any agent within local view of food. It spent virtually
100% of its pre-pickup agent decisions inside the nest. **82.7%**
of its moves reversed the previous move, and agents visited an
average of **3.27** distinct cells each. The gentler timeout reduced
reversals to **65.1%** and raised coverage to **5.06** cells. Agents
still spent **99.3%** of decisions in the nest and collected
zero food. The failure appeared at the target-stage transition and
persisted at both evaluation distances. The schedule transition and
the route distance change coincide in the training logs.
[Training phases](training-phases.csv) · [Episode audits](episodes.csv)

## Seed 217 lost pickup opportunities under the perturbation

| Policy seed | Original distant layouts | Shorter layouts |
| --- | ---: | ---: |
| 157 | +12.15 | +1.04 |
| 217 | −7.00 | −9.75 |

The table reports honest deliveries gained with the gentler timeout
under the fixed perturbation. Seed 217 lost deliveries on both
panels. Seed 157's benefit shrank when the same checkpoint moved to
the shorter panel. The two panels have different physical layouts
and action seeds, so the bridge describes these particular policies
and conditions.

On the 24 shorter cases for seed 217, the rule produced **233 fewer
honest pickups** and **one additional unfinished trip**, accounting
for all **234 lost deliveries**. The count of cases where honest
agents saw food fell from **18 to 15**, and cases with an honest
pickup fell from **18 to 14**. Four cases that formerly reached a
pickup lost it entirely, accounting for 103 of the 234 lost
deliveries. In the 14 cases where both arms reached a pickup, the
first pickup was about one step earlier with the timeout, yet they
lost another 131 deliveries. Mean completed-trip duration in those
paired cases increased by only **0.54 steps**.

On the shorter perturbed panel, **86.3%** of seed 217's honest
overrides happened before the affected agent's first pickup. The
first intervention occurred at median decision **8**. The paired
analysis measures changes in search and repeated collection across
whole trajectories.
Clean seed 217 deliveries increased by **0.58** on the shorter panel.
[Matched pairs](pairs.csv) · [Panel and condition breakdown](panel.csv)

## Plan before full dataset collection

1. **Test a mixed curriculum first.** Run the original schedule and
   a mixed late-stage schedule on seeds 207 and 217 at the same
   500,000-transition requested budget. In the mixed arm, retain a
   training-only medium or intermediate-distance layout on one of
   every four late-stage episode resets. Freeze those coordinates
   outside the development and final evaluation layouts. Save
   checkpoints at phase boundaries and early in the target stage.
   Score food sightings, pickup reach, return success, nest occupancy
   and deliveries at the same checkpoints and keys. Revisiting
   earlier tasks is a curriculum technique worth testing here.
   [Matiisen et al., Teacher-Student Curriculum Learning](https://arxiv.org/abs/1707.00183)
2. **Confirm the clean policy across seeds.** If the screen recovers
   search, repeat on a predeclared independent seed panel. Keep the
   separately trained full and masked PPO comparison. Require at
   least 80% pickup reach and 80% return among pickup episodes for
   every seed on both development distance bands. Report pheromone
   delivery benefit, all failed seeds and deterministic diagnostics.
3. **Test one gentler trigger in closed loop.** The next comparison
   can require a longer run of local revisits without progress before
   overriding PPO during initial search. Keep the one-move limit
   and carrying protection. Freeze the trigger before evaluation.
   Compare it against undefended PPO and the existing timeout rule
   on identical clean, disabled and perturbed episode keys. Use
   the existing targets of at least five mean honest deliveries
   recovered, a positive mean on four of five seeds, a paired
   interval above zero and at most five mean clean deliveries lost.
   Examine each seed's clean cost as well.
4. **Run a small label and leakage check before scaling.** Use
   decision-time exposure labels, including residual pheromone.
   Keep exposure separate from whether a trip was harmed. Check
   legitimate trail saturation, congestion and depletion at the
   same every-step cadence. Group physical layouts and matched
   episode families before windows, and keep privileged metadata
   outside model inputs. Preserve the reserved final maps and
   simulator profile. The full labelled dataset remains pending.

## Reproduce

Use the pinned CPU stack and a fresh output directory with the three
local work directories from the previous studies.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_timeout_failure_audit.py \
  artifacts/candidate-j-curriculum-20261206 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-timeout-confirmation-20261207 \
  artifacts/candidate-j-timeout-failure-audit-repeat
```

Two runs produced identical evidence files for all 440 episodes.
The replays matched 272 existing trajectory hashes and delivery
records. The other keys are exploratory bridge comparisons. All
checkpoint fingerprints verified before and after each shard.
The pinned suite passed **220 tests**.

[Training phases](training-phases.csv) · [Episode audits](episodes.csv) ·
[Matched pairs](pairs.csv) · [Panel results](panel.csv) ·
[Source and checkpoint bindings](protocol.json) · [Checksums](checksums.sha256)

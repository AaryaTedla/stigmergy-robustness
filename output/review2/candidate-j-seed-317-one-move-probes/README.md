# Seed 317 one-move retrieval probes

[Decision 0047](../../../docs/decisions/0047-candidate-j-seed-317-one-move-probes.md)
tests the exact decisions identified in the
[retrieval-decision audit](../candidate-j-seed-317-retrieval-audit/README.md).
Both probes use the same seed-317 PPO checkpoint, layout 30001 and
fixed development fixture. Each starts from the three-move escape
run and changes one executed move for agent 2. All observations and
sampled PPO proposals match through the fork. The ordinary controller
resumes on the following decision with the actual move in its history
and the previous timeout cooldown intact.

| Case | Move changed | Agent 2 milestones in the probe | Honest deliveries, escape → probe | Undefended honest deliveries |
| --- | --- | --- | ---: | ---: |
| 1902 | Decision 82, west → north | Pickups at 83 and 168, delivered at 94 and 179 | 0 → 6 | 75 |
| 2902 | Decision 51, east → PPO's south | First pickup at 32 and delivery at 43, no second pickup | 1 → 1 | 74 |

## 1902 returns the food

North moved agent 2 from `(11,2)` onto stocked food at `(10,2)`.
It picked up on transition 83 and returned that unit to the nest at
94, eleven transitions later. It eventually completed four trips.
The honest team finished with six deliveries versus zero in the
original escape run. This establishes a recovery from the missed
pickup in this case. The run still ended well below undefended PPO.

## 2902 still misses the second pickup

At decision 51, preserving south moved agent 2 from `(0,3)` to `(1,3)`.
It never saw stocked food after its first delivery. The next actual
timeout redirect for that agent occurred at decision 74 in `(11,11)`.
PPO proposed west and the timeout executed north. The agent finished
with one pickup and one delivery, matching the original escape run.
Undefended agent 2 saw food again at state 100, picked up at
transition 105 and delivered at 116.

## What to test next

1. Test a **direct-pickup rule** first. If an empty agent can reach a
   stocked cell in one legal move, let it take a pickup action. Use
   the archived development panel to compare it against the existing
   escape on clean cost, completed deliveries and repeat pickups.
2. For 2902, trace the period from the restored south move to the
   override at decision 74. Probe that later west proposal separately
   before choosing a post-delivery cooldown. The agent still
   completed one trip after the first override was skipped.

These results cover two selected perturbed episodes on one layout.
Clean cost and transfer of either proposed rule remain open. Full
labelled collection and final evaluation remain pending.

## Verification and reproduction

Four original perturbed episodes matched their archived trajectory
hashes and outcomes. The two probes matched the escape trajectories
through their shared pre-action states and PPO proposals. The chosen
agent's move was the only executed difference at each fork. The
independent execution matched all evidence byte for byte. The frozen
checkpoint was verified before and after scoring. The pinned Python
3.12 suite passed 243 tests.

- [Episode milestones](evidence/episodes.csv) record pickups and
  deliveries for agent 2 and honest totals for all six episodes.
- [Exact forks](evidence/summary.json) record the moves, positions,
  matched state fingerprints and the next override of agent 2.
- [Frozen protocol](evidence/protocol.json) binds both interventions
  and the archive and checkpoint fingerprints.

Run from the repository root in the pinned CPU environment. Use a
separate fresh output directory for the independent repeat.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_seed_317_one_move_probes.py \
  artifacts/candidate-j-alarm-gate-transfer-20261207 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-seed-317-one-move-probes-new
```

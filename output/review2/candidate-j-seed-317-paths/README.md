# Seed 317 search paths under the 32-step cooldown

[Decision 0044](../../../docs/decisions/0044-candidate-j-seed-317-search-path-audit.md)
compares the frozen PPO policy and the 32-step cooldown on layout
30001. The food sits at `(10,2)` and `(10,3)`. The strongest result
is that the affected agents keep moving under PPO during the pause
and repeatedly return to the lower-right corner. The extra time
rarely buys exploration.

## What the paths show

![Honest-agent visits under undefended PPO and the cooldown](evidence/search-paths.png)

The panels show the first 128 completed transitions. Darker cells
received more visits. Undefended PPO also visited the lower-right corner
on both failure seeds. It eventually moved left along the lower edge,
reached food and made repeated trips to the nest. The 32-step runs
spent much of the episode cycling around that corner.

| Action seed | Undefended honest deliveries | 32-step honest deliveries | 32-step deliveries after skipping the first override once |
| --- | ---: | ---: | ---: |
| 902 | 0 | 0 | — |
| 1902 | 75 | 0 | 52 |
| 2902 | 74 | 1 | 1 |

**1902.** The two original paths first diverged at decision 34,
when the cooldown redirected agents 1 and 3 north. Undefended PPO
reached its first honest pickup at transition 67. All three honest
agents under the cooldown stayed at least six grid moves from the
nearest original food cell across the whole episode. Each moved on
at least 1,080 of 1,100 transitions. They repeatedly visited cells
they already knew. Suppressing the initial joint redirect once
recovered 52 deliveries, with the first honest pickup at transition
683. The later cooldown was still active in that probe.

**2902.** Agent 2 picked up at transition 32 and delivered at 43 in
both controllers. Undefended agent 2 picked up again at transition
105 and finished with 25 deliveries. With the cooldown, it spent
1,057 subsequent transitions without seeing stocked food again,
covering 29 distinct cells. The other two honest agents never saw
food. Skipping the first joint redirect at decision 35 left the
team's honest total at one, so the first move alone could not
explain the repeat-search failure.

Across the two cooldown failures, the five honest agent runs with
zero pickups spent 93–94% of their search states on the outer grid
boundary. In **160 of 165** pauses after an honest initial-search
override, PPO reached no new cells for that agent. In **163 of 165**
pauses it returned to the override's departure cell, and none of
the 165 pauses contained a food sighting. The other action seed,
902, reached zero deliveries with either controller. Clean and
injection-disabled runs delivered 76, 75 and 75 honest units for
the three action seeds in both arms.

The evidence identifies where the paths stall and shows that the
first override can affect the outcome. It leaves open which observed
signals keep drawing PPO back to the corner. These cases share one
development layout, so the path pattern is a diagnostic finding.

## What to test next

Keep the existing trigger and test a short local escape of up to three
moves before handing control back to PPO. During the escape, prefer a
legal adjacent cell outside the agent's recent eight-cell history.
End the escape if no such move exists, stocked food becomes visible,
or the agent picks up. Keep the first experiment confined to initial
search. This tests whether a redirect can actually move an agent out
of the revisited area. Score the 2902 agent's repeat search separately,
since it completed its first trip and then lost the route.

On the diagnostic cases, track new cells in the following 32
decisions, first food sighting and repeat pickups. Confirm any gain
on independent development cases with the existing recovery and
clean-cost gates. Full labelled collection remains pending.

## Evidence and reproduction

The replay matched all **18** archived trajectory hashes and outcomes,
including clean/disabled parity within each controller. Both
suppression probes matched the original through the shared state and
PPO proposals at the fork. A second execution reproduced all tables,
hashes and the path plot byte for byte. The frozen checkpoint was
verified before and after execution. The pinned Python 3.12 suite
passed **234 tests**.

- [Episode records](evidence/episodes.csv) record the outcome and
  replay hash for each controller, scenario and action seed.
- [Agent search](evidence/agent-search.csv) covers the first leg up
  to first pickup or the episode end. `next_search` starts at the
  state after the first delivery and ends at the next pickup or
  episode end. Distances count Manhattan moves to the original
  food cells. Visibility counts stocked food in the local crop.
- [Pause windows](evidence/pauses.csv) summarize the decisions
  following each initial override, stopping at the first pickup,
  episode end or 32 decisions. `new_cells` compares the pause path
  with the full path through the state immediately after the override.
- [First overrides](evidence/first-overrides.csv) record the exact
  changed moves. [Probe results](evidence/summary.json) give the
  outcomes when those moves are suppressed once. Coordinates and
  honest roles are simulator audit data.

Run from the repository root in the pinned CPU environment. Change
the last argument to another fresh directory for the repeat.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_seed_317_paths.py \
  artifacts/candidate-j-alarm-gate-transfer-20261207 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-seed-317-paths-new
```

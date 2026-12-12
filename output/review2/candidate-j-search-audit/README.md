# Why Candidate J stopped finding food

**12 December 2026 · Development replay · Decisions [0053](../../../docs/decisions/0053-candidate-j-search-audit.md) and [0054](../../../docs/decisions/0054-candidate-j-local-stall-counts.md)**

**Seed 497 stopped exploring before its first pickup. Seeds 467 and 477
sometimes got stuck on their way back to the food after a successful
delivery.** Fix clean search first. Then test a narrowly limited way to
leave a repeat loop. Keep the existing controller and dataset decision
unchanged until those changes have independent evidence.

## 1. Seed 497 on the same 24 clean cases at each checkpoint

Each row uses the eight shorter development layouts and three action
seeds. A case counts once if any of the four agents reaches the milestone.
Cells visited is the mean number of distinct pre-action positions per
agent during its first search. Wait is the fraction of those decisions
that chose to stay. These measures end at the first pickup or episode end.
Mean deliveries cover the whole team and episode.

| Checkpoint | Training transitions | Saw stock | Picked up | Delivered | Mean deliveries | Cells visited | Wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| Medium entry | 101,376 | 0/24 | 0/24 | 0/24 | 0.00 | 36.75 | 12.3% |
| Late entry | 204,288 | 8/24 | 8/24 | 8/24 | 12.46 | 31.07 | 9.9% |
| Early target | 250,368 | 12/24 | 12/24 | 12/24 | 15.83 | 23.38 | 14.8% |
| Final | 500,224 | 0/24 | 0/24 | 0/24 | 0.00 | 7.16 | 95.9% |

At the final checkpoint **101,313 of 105,600 decisions were waits**.
Agents spent 98.9% of decisions on the boundary. Across 96 agent paths,
the most frequent position was (0,1) for 51 and (0,2) for 45. Even the
closest approach was seven grid moves from a food cell. No agent saw
food. So an instruction to pick up nearby food could never fire. The
record shows where the policy failed. It cannot identify which training
update caused the change.

As a working comparison, seed 477 delivered in 10, 20, 19 and 24 cases
at the corresponding stages. Its final policy waited on 3.3% of first
search decisions and delivered all 100 units in every clean case. Exact
snapshot times differ slightly between policies.

[Training logs](../candidate-j-progress-confirmation/training/seed-497.json)
count successful pickup episodes separately. Seed 497 reached food in
38/38 near, 14/26 medium, 3/17 late-medium and 0/51 target episodes.
The clean replay uses shorter layouts throughout. It does not imply that
the early checkpoint mastered the target layouts. Even its best clean
pickup rate here was 50%, below the 80% goal.

[Checkpoint table](evidence/checkpoints.csv) · [Agent paths summarized](evidence/initial-search.csv)

## 2. All 48 matched cases for seeds 467 and 477

Each policy has 24 cases. Each case has the same layout and action seed
for undefended PPO, direct pickup with escape, and progress handoff. The
table totals the three honest agents per case. A repeat pickup is a pickup
after that agent has delivered at least once. Cost is clean PPO deliveries
minus clean controller deliveries. Positive cost means less food returned.

| Seed | Controller | Perturbed repeat pickups | Perturbed deliveries | Clean deliveries | Total clean cost |
|---|---|---:|---:|---:|---:|
| 467 | PPO | 601 | 636 | 1,801 | 0 |
| 467 | Direct pickup | 578 | 616 | 1,806 | −5 |
| 467 | Progress handoff | 583 | 621 | 1,802 | −1 |
| 477 | PPO | 384 | 409 | 1,807 | 0 |
| 477 | Direct pickup | 315 | 340 | 1,802 | +5 |
| 477 | Progress handoff | 315 | 340 | 1,801 | +6 |

Across these two selected policies the handoff averaged **−1.75 honest
deliveries per perturbed case** and **0.10 clean deliveries lost** versus
PPO. It gained five deliveries in total over direct pickup, with 45 ties,
two gains and one loss. This diagnostic subset cannot replace the
[original five-policy confirmation](../candidate-j-progress-confirmation/README.md).

**The missing food mostly comes from repeat searches.** Compared with PPO,
the handoff produced four extra first pickups (60 to 64), 87 fewer repeat
pickups (985 to 898) and one extra unfinished carry (0 to 1). Together
that accounts for all 84 lost deliveries (1,045 to 961).

Of 938 handoff repeat searches that began with stock, 899 saw food, all
899 reached pickup distance and 898 picked up. The other 39 searches
used 27,608 of 38,868 repeat decisions while food remained, without ever
seeing stock. PPO used 19,146 of 35,134 decisions in such searches.
A long failed search also removes opportunities to start later trips.
These search counts depend on earlier success, so they are descriptive.

[Episode records](replay/episodes.csv) · [Repeat totals](evidence/repeat-totals.csv) ·
[Trip intervals](evidence/searches.csv) · [Matched differences](evidence/contrasts.csv)

## 3. Two cases explain the net decline

The handoff improved honest deliveries in 10 cases, tied in 35 and lost
in three. Two losses alone cost 143 deliveries and 141 repeat pickups.
The other 46 cases together gained 59 deliveries and 54 repeat pickups.
All cases stay in the totals.

| Training / map / action seed | PPO deliveries | Direct | Handoff | Handoff change in repeat pickups vs PPO |
|---|---:|---:|---:|---:|
| 467 / 33003 / 3019 | 75 | 4 | 2 | −72 |
| 477 / 33000 / 3019 | 74 | 4 | 4 | −69 |

- **467.** At decision 18 both defenses sent agent 3 east from (7,4)
  instead of west. That agent was outside the honest accounting subset.
  With the handoff, agents 0 and 1 returned once at transitions 31 and
  35 and then went 1,069 and 1,065 decisions without another sighting.
  Together they reversed direction 1,766 times. PPO's corresponding
  agents saw food again at decisions 44 and 48.
- **477.** At decision 14 both defenses sent agent 2 north onto food
  from (4,9). PPO proposed east. The handoff actually advanced pickup
  from transition 18 to 15 and return from 30 to 25. Agents 2 and 3
  completed two deliveries each, then spent 1,052 and 1,054 decisions
  without another sighting. Together they reversed 1,699 times.

All four stalled searches concentrated on (11,10) and (11,11). The handoff
overrode **zero** movements during these four intervals. The agents kept
following PPO after their returns. The first different joint action marks
when histories diverged. Other agents and shared trails subsequently
changed too. Assigning the losses to one early action would require a
separate intervention.

[First different moves](evidence/first-changes.csv) · [Per-case accounting](evidence/cases.csv)

## 4. Could agents recognize the loop locally?

We counted an exploratory pattern after inspecting the failures. An empty
agent currently seeing no food checks its previous 32 food-free decisions.
We count the first occurrence per search of at least 24 waits or 24
immediate returns to the previous cell. No decisions were changed.

- Waiting flagged all 96 final seed 497 first searches and none of the
  96 final seed 477 first searches.
- In perturbed handoff episodes the reversal pattern appeared in **27
  repeat searches across 20/48 cases**. All had stock and at least 32
  decisions remaining. None picked up again. In the two large losses,
  the first flags occurred at decisions 107 and 81 for agents 0 and 1
  of 467, and 101 and 98 for agents 2 and 3 of 477.
- PPO alone also showed repeat reversals in 17/48 perturbed cases.
  Both controllers flagged in 15 cases. Of five cases flagged only under
  handoff, two were the large losses and three gained deliveries.
  A stuck individual need not imply a net team loss.
- The handoff had zero repeat reversal flags across 48 matching clean
  cases. At seed 497's earlier clean target snapshot, **7 of 12** flagged
  repeat searches eventually picked up again. Intervening too eagerly
  could disrupt productive routes. These selected examples cannot
  estimate a general false-alarm rate or prove a rescue would work.

[Counts by checkpoint and arm](stalls/counts.csv) · [Flagged search counts by episode](stalls/episodes.csv)

## 5. Next experiment, in order

1. **Stabilize clean search.** Compare the frozen schedule with one
   change, delaying the move to target distances until pickup performance
   stabilizes on medium training layouts. Predeclare a promotion rule,
   maximum delay and identical total budget. Keep a working seed such as
   477 alongside 497 and log waiting, sightings, pickups, returns and
   policy entropy by phase. Treat failure to advance as a failed run.
   Require pickup in at least 80% of cases and return in at least 80%
   of pickup cases per seed on both distance bands. Confirm on independent
   policies with a separately trained no-pheromone comparison.
2. **Test one local escape after delivery.** Against the unchanged
   handoff, allow one legal move away from the two-cell loop after a
   persistent reversal flag. Protect carrying agents and visible food.
   Return control immediately, limit to one attempt per search and
   record renewed sightings and pickups. Score every paired case,
   including clean and productive flagged paths. Global stock and
   agent roles are strictly offline checks.
3. **Keep the original gates.** Require independent confirmation of
   at least five honest deliveries recovered on average over PPO,
   improvement on at least four of five policies, a paired interval above
   zero and at most five clean deliveries lost on average. Require the lower
   endpoint of the paired 95% interval against direct pickup to exceed
   zero before claiming an advantage over that rule. Recheck the
   separate harm and label requirements before scaling. Full labelled
   collection and reserved evaluation remain pending.

## Verification and reproduction

The 48 families produced 432 episodes across three controllers and clean,
injection-disabled and perturbed scenarios. The clean checkpoint panel
added 192 episodes with 24 shared final 477 runs. That gives 600 distinct
rollouts and 2,080,148 agent decisions. All 456 archived final records
matched including trajectory hashes. The remaining 144 are new checkpoint
diagnostics. An independent repeat of the first layout/action key matched
25/25 rows. Policy hashes stayed fixed and clean/disabled paths agreed.
A first pass wrote incorrect checksum line separators. After correcting
the writer, all 81 compressed blocks and both episode tables reproduced
byte for byte.

Each compressed file records a training seed, stage and layout. Rows
contain arm, scenario, action seed, agent, audit role, decision, row and
column, proposal, executed move, resulting position, stock, visibility,
reach, carrying, blocked, pickup and delivery. Decision t is zero-based
and leads to transition t+1. Action codes 0–4 are stay, north, east,
south and west. Coordinates are zero-based. Missing event times mean
unobserved by episode end. Each protocol identifies its source hashes.
The movement logs are audit evidence only.

From the repository root use Python 3.12, the [pinned CPU packages](../../../requirements-training.lock)
and sb3-contrib 2.7.1. The committed logs suffice for both analyses.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=output/review2/candidate-j-search-audit
D=$(mktemp -d)
for part in replay repeat evidence stalls; do (cd "$R/$part" && sha256sum -c checksums.sha256 --quiet) || exit 1; done
python scripts/analyze_candidate_j_search_audit.py "$R/replay" "$R/repeat" "$D/evidence"
python scripts/analyze_candidate_j_stalls.py "$R/replay" "$D/stalls"
diff -qr "$R/evidence" "$D/evidence"
diff -qr "$R/stalls" "$D/stalls"
python -m pytest -q
```

For a fresh simulator replay, supply the original local
[training and benchmark artifacts](../candidate-j-progress-confirmation/reproduce.md)
and use fresh output paths. The commands check the saved weights before
running. They do not train policies.

```bash
WORK=artifacts/candidate-j-progress-confirmation-20261212
BENCH=artifacts/candidate-j-curriculum-benchmark-20261206
python scripts/candidate_j_search_audit.py "$WORK" "$BENCH" "$D/replay" --workers 14
python scripts/candidate_j_search_audit.py "$WORK" "$BENCH" "$D/repeat" --repeat --workers 5
diff -qr "$R/replay" "$D/replay"
diff -qr "$R/repeat" "$D/repeat"
```

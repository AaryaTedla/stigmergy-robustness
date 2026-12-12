# Candidate J • What happens after the first delivery?

**12 December 2026 · Development evidence · Candidate J 12 × 12 simulator**

**Keep the progress handoff frozen for independent confirmation.** The rule
recovered **17.36 honest deliveries per perturbed case** versus undefended
PPO on the 120 existing cases. The paired 95% interval was **[1.82, 32.86]**.
Its advantage over direct pickup remains uncertain. Seed 427 still lost
six deliveries per case relative to PPO. The full labelled dataset and
final evaluation remain pending.

## Where seed 427 lost food

[Decision 0050](../../../docs/decisions/0050-candidate-j-repeat-trip-replay.md)
covered all 24 matched layout/action pairs, including ties and improvements.
The archived controllers each ran on clean, disabled and perturbed scenarios.
All 216 episode records matched the original counts and local trajectory
hashes. The logs contain 753,772 agent decisions. The table below uses the
three honest agents in each of the 24 perturbed episodes per arm. The last
column comes from a separate replay of the new rule.

| Metric | PPO | Escape | Direct pickup | Progress handoff |
|---|---:|---:|---:|---:|
| Episodes with an honest pickup | 19 | 19 | 19 | 19 |
| First pickups per agent-episode, summed | 56 | 55 | 55 | 55 |
| Repeat searches starting with stock | 1,352 | 801 | 791 | 1,211 |
| Saw stocked food on that search | 1,325 | 769 | 749 | 1,178 |
| Came within one legal pickup move | 1,322 | 766 | 749 | 1,176 |
| Repeat pickups | 1,317 | 762 | 749 | 1,176 |
| Stocked decisions on searches with no sighting | 10,474 | 26,623 | 31,639 | 16,902 |
| Unfinished carries at episode end | 1 | 5 | 2 | 3 |
| Honest deliveries | 1,372 | 812 | 802 | 1,228 |
| Agent-episodes with at least two deliveries | 51 | 50 | 50 | 47 |

A repeat search starts on the next decision after that agent returns
food. It ends at the next pickup or the episode limit. Counts exclude
searches that start after depletion. Each cell in the sighting and
reach rows counts searches, once per search. The movement logs cover
every agent, including the one excluded from honest accounting.

**The main loss happened before a new sighting.** With direct pickup,
42 of 791 repeat searches began with stock and never saw food again.
Those 42 searches consumed 31,639 of 44,695 stocked repeat decisions
(70.8%). Under PPO the corresponding fraction was 10,474 of 34,174
(30.6%). Some searches end because time or food runs out. Long searches
also prevent later trips from starting, so the smaller number of search
attempts matters even though the pickup rate per attempt is high.

Direct pickup collected food in every repeat search that saw it. Against
PPO the 570 missing deliveries break down into one fewer first pickup,
568 fewer repeat pickups and one additional unfinished carry. The old
rule redirected 4,090 moves away from PPO on repeat searches that began
with stock, excluding reachable pickup changes. A redirect can coincide
with a loop because the loop triggered the redirect. These counts alone
cannot assign blame to individual moves.

[Movement totals](analysis/summary.json) · [Every original episode](replay/episodes.csv)
· [Per-case counts](analysis/cases.csv) · [Search intervals](analysis/searches.csv)
· [First differences and subsequent trips](analysis/divergence.csv)

## What changed

[Decision 0051](../../../docs/decisions/0051-candidate-j-progress-handoff.md)
froze one change. After an agent observes **its own first successful
delivery**, it leaves route choice to PPO for the rest of the episode.
An empty agent can still collect reachable food in one legal move.
Initial search keeps the existing escape. Carrying agents follow PPO.
Each agent uses its own local observation and history. The movement
audit observes roles, positions and remaining food separately. No
retraining, new layouts, policy inputs or changes to the perturbation.

The handoff recovered 426 deliveries and 427 repeat pickups in seed 427
versus direct pickup. It improved 12 cases, tied 11 and lost one.
There were fewer agent-episodes completing a second delivery (47 versus
50). The larger total reflects more trips by successful agents. Against
PPO it won five cases, tied 11 and lost eight.

### Three illustrative matched cases

| Layout / action | PPO | Escape | Direct pickup | Handoff |
|---|---:|---:|---:|---:|
| 32000 / 1013 | 100 | 6 | 6 | 51 |
| 32000 / 3013 | 100 | 26 | 26 | 100 |
| 32005 / 1013 | 100 | 36 | 36 | 3 |

- **32000 / 1013.** The first joint change from PPO was agent 1 at
  decision 25. At decision 69, agent 2 at (3,11) proposed south.
  Direct pickup sent it west. It never saw food again. On the PPO
  path it saw food at decision 160, picked up on transition 161 and
  returned on 172. Under direct pickup all three honest agents stalled
  on their third search, for 1,014, 1,049 and 1,009 decisions.
- **32000 / 3013.** Agent 1 first diverged at decision 29. At decision
  32 agent 2 proposed east and direct pickup chose north. Its next
  sighting, pickup and return occurred at 154, 155 and 166 versus 80,
  81 and 92 on the PPO path. The handoff restored all 100 deliveries.
- **32005 / 1013.** The handoff changed **zero honest actions** and
  76 actions by agent 1, starting at decision 26. It first differed
  from direct pickup at decision 57 when agent 2 kept PPO's south
  move. All honest agents completed one trip, then spent 3,188 search
  decisions without another sighting. They spent 2,263 of those
  decisions in just (10,11) and (11,11), with food still available.
  The handoff left no later loop escape. Other agents can change shared
  trails and future choices. These joint runs cannot identify the
  specific cause of this failure. This single case accounts for 97 of
  the net 144 missing deliveries versus PPO for seed 427.

Decisions start at zero. Decision t produces transition t+1. After the
first joint divergence, follow-up times describe different paths.
[Handoff searches](handoff-trace/analysis/searches.csv) · [Handoff versus PPO](handoff-trace/analysis/vs-ppo.csv)
· [First difference from direct pickup](handoff-trace/analysis/vs-direct.csv)

## Five-policy development screen

The same five frozen full PPO policies, eight shorter layouts and three
action seeds give 120 matched families. Each new family includes clean,
injection-disabled and perturbed episodes. The original 1,080 control
rows are from [Decision 0049](../candidate-j-pickup-confirmation/evidence/episodes.csv).
Recovery is handoff minus reference honest deliveries under perturbation.
Clean cost is reference minus handoff honest deliveries on clean runs.
Negative cost means a clean gain. Each seed averages 24 cases.

| Seed | PPO mean | Direct mean | Handoff mean | Gain vs PPO | Clean cost vs PPO | Repeat pickups, direct → handoff |
|---|---:|---:|---:|---:|---:|---:|
| 407 | 35.25 | 56.00 | 62.08 | +26.83 | +0.04 | 1,285 → 1,429 |
| 417 | 36.83 | 69.96 | 66.96 | +30.13 | −0.08 | 1,621 → 1,550 |
| 427 | 57.17 | 33.42 | 51.17 | −6.00 | 0.00 | 749 → 1,176 |
| 437 | 35.38 | 65.79 | 63.96 | +28.58 | −0.21 | 1,525 → 1,480 |
| 447 | 22.88 | 27.17 | 30.13 | +7.25 | +0.13 | 616 → 686 |

| Reference | Mean recovery | Paired 95% interval | Won / tied / lost | Mean clean cost |
|---|---:|---:|---:|---:|
| Undefended PPO | +17.36 | [1.82, 32.86] | 59 / 42 / 19 | −0.025 |
| Three-move escape | +5.23 | [−2.36, 16.14] | 38 / 54 / 28 | −0.625 |
| Direct pickup | +4.39 | [−3.17, 15.39] | 27 / 69 / 24 | −0.475 |

The existing screen passed against PPO. Recovery exceeded five, four
seeds gained, the lower endpoint exceeded zero and clean cost was below
five. Median recovery was zero. The recovery range was −97 to +100.
The clean-cost interval was [−0.24, +0.13]. Honest clean actions changed
on 0.227% of decisions. This is intervention frequency, not a measured
detector false-alarm rate. The [original undefended loss](../candidate-j-pickup-confirmation/evidence/summary.json)
averaged 33.47 with 89 of 120 cases harmed on this panel.

The existing bootstrap resamples policies and layouts as crossed axes
and resamples action repeats within each sampled cell, keeping differences
paired for 20,000 draws. Only five policies and eight layouts support
the estimates. The panel was reused to design the change. The four
policies excluding 427 averaged +23.20 [9.57, 37.80] versus PPO and
+1.05 [−4.54, 7.51] versus direct pickup. **The extra benefit over direct
pickup remains unresolved.** This sensitivity analysis keeps the primary
five-policy result intact.

[New episodes](handoff/episodes.csv) · [By seed](handoff/per-seed.csv)
· [Matched changes](handoff/contrasts.csv) · [Intervals and gate](handoff/summary.json)

## What to do next

1. Freeze the candidate as-is. Predeclare an independent development
   panel of five new training seeds and eight physically distinct unused
   layouts with three action seeds. Check the inventory first. Keep all
   reserved layouts and the final scenario sealed. If there are too few
   fresh layouts in a distance band, document that limit before selecting
   a new panel. Report each band separately.
2. Repeat the three-way comparison with PPO and direct pickup. Retain
   the same absolute screen, paired head-to-head criterion and all failed
   episodes. Track second trips, zero-sighting time and severe losses.
   Do not select a winner on these development means alone.
3. If the corner failure repeats, isolate the first changed search burst
   in matched development replays. Then separately test one local fallback
   for prolonged no-progress loops. Keep role and location out of runtime
   decisions. Recheck the no-pheromone, timeout and documented cautionary
   baselines before broader claims.
4. Keep the dataset pending until clean retrieval and repeatable harm
   pass independently, residual exposure timing is validated on small
   benign controls, and physical-layout and episode-family splits are
   frozen before temporal windows. A rule-based improvement does not
   validate a detector.

### Research context

[Patterson et al. (2024)](https://www.jmlr.org/papers/v25/23-0183.html)
discuss experimenter bias and baseline selection. This motivates a
separate confirmation after inspecting a particular failed seed.
[Agarwal et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
explain why few-run reinforcement learning comparisons need uncertainty
estimates. Our interval follows this repository's paired design.
[Wagener et al. (2021)](https://proceedings.mlr.press/v139/wagener21a.html)
study when to intervene during training using estimated advantages.
Here the intervention is a local evaluation-time heuristic. Their safety
guarantees do not transfer to this experiment.

## Reproduction and file guide

Use Python 3.12, [the CPU lock](../../../requirements-training.lock) and
`sb3-contrib==2.7.1`. Run from the repository root with the original
local training and benchmark artifacts. The stored digests identify the
required checkpoints. Weights are excluded from Git. Choose a new OUT.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=artifacts/candidate-j-pickup-confirmation-20261209
BENCH=artifacts/candidate-j-curriculum-benchmark-20261206
OUT=artifacts/repeat-trip-check
python scripts/candidate_j_repeat_trip_audit.py "$WORK" "$BENCH" "$OUT/replay"
python scripts/analyze_candidate_j_repeat_trips.py "$OUT/replay" "$OUT/analysis"
python scripts/candidate_j_progress_handoff.py "$WORK" "$BENCH" "$OUT/handoff" --workers 12
python scripts/candidate_j_handoff_trace.py "$WORK" "$BENCH" "$OUT"
python scripts/candidate_j_repeat_trip_audit.py "$WORK" "$BENCH" "$OUT/replay-repeat" --repeat --workers 1
python scripts/candidate_j_progress_handoff.py "$WORK" "$BENCH" "$OUT/handoff-repeat" --repeat --workers 3
cmp "$OUT/replay/map-32000.csv.gz" "$OUT/replay-repeat/map-32000.csv.gz"
python -m pytest -q
```

- [Original movement logs](replay/) have 27 episodes per layout.
  [Handoff movements](handoff-trace/movements/) have three perturbed
  episodes per layout. Read with gzip or a CSV reader supporting gzip.
  Filter by file, arm, scenario, action seed and zero-based agent slot.
  Rows give honest membership, decision, start and end coordinates,
  proposed and executed move (0 stay, 1 north, 2 east, 3 south, 4 west),
  team stock before moving, pre-action visible, reachable and carrying
  flags, then blocked, pickup and delivery outcomes. Stock and reach
  are reconstructed from the original cells and pickups. Visibility
  is checked against each actual observation.
- Search rows count empty decisions through pickup or truncation.
  Distinct cells use starting positions. Reversals count immediate
  returns within a search. A blank milestone means it never occurred.
  The divergence tables retain simultaneous first changes. The first
  changed slot in simulator order represents a tie in `vs-direct.csv`.
- Protocol JSON binds scripts and inputs. Summary JSON stores aggregate
  counts or paired contrasts. Checksum lists cover each evidence directory.
  Handoff movement hashes are in its analysis protocol.
- The initial audit writer failed when creating an existing directory
  after scoring. The corrected command ran end to end. All eight compressed
  logs matched that earlier output byte for byte. Independent repeats matched
  27 original and 15 handoff episode rows. The 24 additional handoff traces
  matched the scored hashes. Checkpoints, audit subsets and clean/disabled
  parity were verified. No carrying overrides occurred.

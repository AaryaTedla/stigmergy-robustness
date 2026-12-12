# Candidate J • Medium practice and escaping repeat loops

**12 December 2026 · Two independent development experiments**

**Keep the current reference.** More medium practice helped policy 497
on short routes. It still never saw food on the distant panel. A single
escape move left honest deliveries unchanged from the previous handoff
in all 48 perturbed cases. Both screens fell short. No full labelled
collection or final evaluation took place.

## 1. Can additional practice prevent search collapse?

[Decision 0055](../../../docs/decisions/0055-candidate-j-medium-promotion.md)
kept PPO, the 12×12 environment and the 500,224-transition budget fixed.
We trained two full-input policies from scratch and compared each with
its saved mixed-schedule control. Starting with the first reset after
200,704 transitions, promotion required pickups in eight of the last ten
medium episodes. At the first reset at or beyond 301,056 we entered the
mixed stage regardless and recorded any missed promotion as a failure.

| Policy | Clean route | Pickup cases, original → new | Cases with a return after pickup, new | Mean team deliveries, original → new |
|---|---|---:|---:|---:|
| 497 | Shorter | 0/24 → 14/24 | 14/14 | 0 → 18.25 |
| 497 | Distant | 0/20 → 0/20 | No pickups | 0 → 0 |
| 477 | Shorter | 24/24 → 24/24 | 24/24 | 100 → 100 |
| 477 | Distant | 20/20 → 20/20 | 20/20 | 100 → 100 |

These are **team** outcomes across four agents. A return means at least
one delivery in the episode. Conditional return is undefined without a
pickup. The screen requires 80% pickup and 80% conditional return in
each band, successful promotion, and at most five deliveries lost per
band for the working control. All scores use the final checkpoints.

- **497** reached the cap with six successful medium episodes out of
  ten at 304,616 transitions. It picked up food in 26/50 medium episodes
  overall and 1/33 completed target episodes. By keeping the budget
  fixed we also shortened its target training. The comparison measures
  that whole schedule change. On shorter routes, waiting during first
  search fell from 95.9% to 4.4%. Two layouts, 33001 and 33005, supplied
  408 of 438 deliveries. All six runs on those layouts found food.
  On distant routes the mean distinct cells visited per agent before pickup
  or episode end rose from 7.84 to 44.09. Even the closest pre-action
  position was five grid moves away from food. Without a sighting,
  directing the last move into a food cell could never help.
- **477** qualified immediately with 10/10 at 203,056 transitions.
  Its final PPO parameters exactly matched the original. This verifies
  the unchanged training path. It gives no evidence about how delaying
  this working policy would affect it.

[Band results](clean/per-band.csv) · [Clean cases](clean/episodes.csv) ·
[Training logs for 497](training/seed-497.json) · [477](training/seed-477.json) ·
[Entropy by training update log](clean/entropy.csv)

## 2. Can one move recover a lost second trip?

[Decision 0056](../../../docs/decisions/0056-candidate-j-repeat-escape.md)
used the **original** frozen 467 and 477 policies. The new rule preserved
the original handoff, including direct pickup of nearby food. After an
agent's own delivery, 24 reversals in 32 food-free moves allowed one
step outside the last eight positions. A novel proposal was kept. Carrying
and visible food prevented a redirect. PPO resumed immediately.

Each policy used eight layouts × three action seeds. We ran clean,
injection-disabled and perturbed conditions with one selected agent out
of four. Only the three other agents count below, with the same subset
in all conditions. Positive recovery means the new controller delivered
more than undefended PPO under the existing perturbation. Positive
clean cost means it lost food relative to PPO on clean runs.

| Seed | Perturbed honest deliveries, PPO → escape | Mean recovery | Mean clean cost | Repeat pickups, PPO → escape |
|---|---:|---:|---:|---:|
| 467 | 636 → 621 | −0.63 | −0.04 | 601 → 583 |
| 477 | 409 → 340 | −2.88 | +0.25 | 384 → 315 |
| Both | 1,045 → 961 | **−1.75** | **+0.10** | 985 → 898 |

The paired 95% interval for recovery was **−9.10 to +4.23**. Versus
PPO, 10 cases gained food, 35 tied and three lost food. Against direct
pickup the mean gain was +0.10 (−0.17 to +0.65). Against the prior
progress handoff every case tied, including clean deliveries. The new
escape itself imposed zero extra clean cost. The five lost clean units
versus PPO were already present with the handoff.

**Why one step fell short.** On perturbed runs the rule reached 27
opportunities for honest agents and changed 22 decisions. On all 22 occasions the agents
returned to a cell in their previous eight-position history within two
PPO moves, 16 on the very next move. They spent 645 of the next 704
positions in that history and never saw food again before episode end.
A further redirect involved the selected agent and is excluded from
the honest count. There were no clean escape attempts.

- **467 / 33003 / 3019** stayed at 2 honest deliveries versus 75 under
  PPO. Both redirected honest agents spent all of their next 32 moves
  back in the recent area.
- **477 / 33000 / 3019** stayed at 4 versus 74. The redirected honest
  agent returned to its recent area on its next move.

The counts describe routes after the intervention. They cannot prove
that staying outside those cells longer would restore retrieval.
With only two selected seeds the 20,000-draw crossed intervals describe
this panel. They cannot establish generalization or satisfy the independent
five-policy gate.

[New episodes](escape/episodes.csv) · [Reference episodes](../candidate-j-progress-confirmation/evidence/episodes.csv) ·
[Paired differences](escape/contrasts.csv) · [Intervention follow-up](escape/attempts.csv) ·
[Results and intervals](escape/summary.json)

## Next decision

1. **Test a smaller distance increase first.** Medium training layouts
   are 6–9 moves from the nest. Add one training-only intermediate
   band at 10–12 moves before the distant target, using distinct
   coordinates and both orientations. Replace a fixed portion of the
   extended medium practice and preserve the transition budget. Compare
   against both schedules. Track first sighting and closest approach
   alongside pickup and delivery. Protect the working control and
   confirm on fresh policies with the matched no-pheromone comparison
   if the two-seed screen succeeds.
2. **Test whether an immediate reversal is the obstacle.** Keep the
   same escape trigger. For at most two decisions after a redirect, prefer
   a legal move outside the pre-escape cells, releasing immediately on
   visible food, carrying or no safe alternative. Compare with the
   one-step rule on all cases and record time away, sightings and
   deliveries. Test clean cases with productive reversals separately.
   More time outside the loop alone would not count as recovery.
3. **Keep collection pending.** Require clean transfer, repeatable harm
   on qualified policies, independent recovery and clean-cost checks,
   and validated local labels and grouping. The two new rules are
   experimental. No final layouts, new perturbations or detector data
   were used.

## Reproduction and evidence

The [training declaration](training/protocol.json) freezes the original
settings and map keys. [Decision 0055](../../../docs/decisions/0055-candidate-j-medium-promotion.md)
and [Decision 0056](../../../docs/decisions/0056-candidate-j-repeat-escape.md)
give the rules. The original saved 0052 weights and benchmark are local
inputs. The fresh weights stay in the ignored work folder. The committed
training records contain the hashes and episode and phase counts.
A retrain can change ZIP metadata. Compare learned parameter hashes and
episode rows rather than filenames or training time.

Use Python 3.12 with the [CPU lock](../../../requirements-training.lock)
and sb3-contrib 2.7.1 from the project root. Use new scoring directories.
The training command can resume completed verified jobs.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OLD=artifacts/candidate-j-progress-confirmation-20261212
BENCH=artifacts/candidate-j-curriculum-benchmark-20261206
WORK=artifacts/candidate-j-promotion-20261212
R=output/review2/candidate-j-promotion-and-escape
D=$(mktemp -d)
python scripts/candidate_j_medium_promotion.py "$OLD" "$BENCH" "$WORK"
python scripts/score_candidate_j_promotion.py "$OLD" "$BENCH" "$WORK" "$D/clean"
python scripts/candidate_j_repeat_escape.py "$OLD" "$BENCH" "$D/escape"
for part in clean escape; do
  cmp "$R/$part/episodes.csv" "$D/$part/episodes.csv"
  cmp "$R/$part/summary.json" "$D/$part/summary.json"
done
for part in training clean escape; do
  (cd "$R/$part" && sha256sum -c checksums.sha256 --quiet) || exit 1
done
python -m pytest -q
```

The clean table has 176 rows, two seeds × two schedules × 44 development
cases. Initial search ends per agent at its first pickup or episode end.
Sightings use the world state index and pickups and deliveries use the
completed transition number. Blank event times denote no event. The
entropy table negates the logged entropy loss and uses its logging step.
The escape table has 144 new episodes. Each reference contrast reports
candidate minus reference for perturbed deliveries, repeat pickups and
agents completing a second return. Positive clean cost means lost food.
In attempts.csv, return_to_recent counts decisions following the escape
until first revisiting the old area, up to 32. Sighting, pickup and
delivery record subsequent event times. Only the offline audit uses
absolute coordinates, team outcomes or simulator roles.

**Checks.** All eight new checkpoints reloaded. All 48 original
shorter-route clean trajectories matched the archive. Eight repeated
clean scores and six repeated escape episodes matched. Clean and disabled
paths agreed in all 48 families and no carrying move was overridden.
After adding movement diagnostics we reran both panels. Original episode
fields, including trajectory hashes, agreed and the decision summaries
were byte-identical.

The first suite run overlapped replacement of the clean evidence directory
and failed one checksum-file lookup. After regeneration all 267 pinned
tests passed and the training resume check accepted both completed jobs.

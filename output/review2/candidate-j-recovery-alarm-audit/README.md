# Candidate J recovery and legitimate-trail alarms

[Decision 0039](../../../docs/decisions/0039-candidate-j-recovery-and-alarm-audit.md)
uses the fixed development panel and frozen policies. The recovery
audit measures changes in honest pickups and unfinished trips. The
alarm replay applies observation-only eligibility rules to the
existing strength detector's outputs.

## Why recovery varies

| Seed | Stricter recovery per case | Distant | Shorter |
| ---: | ---: | ---: | ---: |
| 257 | +2.08 | +6.40 | −0.63 |
| 267 | +4.92 | +0.73 | +7.54 |
| 277 | −5.28 | +1.00 | −9.21 |
| 287 | +7.26 | +11.47 | +4.63 |
| 297 | +15.79 | +9.80 | +19.54 |

Seed 297 supplied **616 of 966** net recovered honest deliveries
across the five seeds. The four-seed descriptive mean without it was
**+2.24**. The primary result retains all five seeds.
[All matched recovery contrasts](../candidate-j-persistent-search-loop/contrasts.csv)

Replaying all 39 perturbed cases per selected seed reconciled these
delivery changes to pickups and unfinished trips.

| Seed | Cases gaining / losing any honest pickup | Honest pickup change | Extra unfinished trips | Net honest delivery change |
| ---: | ---: | ---: | ---: | ---: |
| 267 | 10 / 0 | +195 | +3 | +192 |
| 277 | 2 / 2 | −196 | +10 | −206 |
| 297 | 21 / 0 | +621 | +5 | +616 |

Seed 267 gained **137** honest deliveries relative to the gentler
rule. Seed 297 gained against undefended PPO and lost **96**
deliveries relative to the gentler rule. Seed 277's shorter-layout
loss was **221** deliveries in total. Of those, **179** came from
cases where both arms still reached an honest pickup. Among seed
277 cases with a pickup in both arms, the first pickup arrived
**24.75 steps later** on average across the two panels. The
stricter rule changed initial search eligibility, and the effects
carried forward into the rest of each trajectory. This audit identifies
which retrieval stages changed. Individual override effects require a
matched intervention experiment.
[Replay summary](recovery/stage-summary.csv) · [Case pairs](recovery/pairs.csv)

## Legitimate-trail alarms

| Rule applied to the frozen alarm | Clean alarm decisions | Saturation alarms | Exposure recall | Periods caught | Clean bursts per episode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen strength | 110,812 | 15,763 | 94.69% | 1,265 | 41.15 |
| Only while searching | 48,008 | 3,922 | 63.98% | 1,112 | 77.02 |
| Searching and eight steps without own progress | 24,198 | 357 | 49.56% | 948 | 63.50 |
| Searching and twenty steps without own progress | 2,273 | 13 | 34.47% | 717 | 10.85 |

These are retrospective measurements on 60 clean and 60 perturbed
episodes. The eight-step rule lost **317** individual exposure
periods caught by strength. The twenty-step rule lost **548**. The
search-only and eight-step rules also increased clean burst counts.
They split continuous alarms into shorter runs as agents alternate
between searching and making progress. The gentler eligibility
conditions are candidates for controlling action overrides. The
measured exposure coverage falls too far to replace the exposure
score. [Alarm gate scores](alarm/alarm-gates.csv) ·
[Benign strata](alarm/benign-strata.csv)

## Next experiment

1. **Test which retrieval phase benefits from an override.** Use
   unchanged undefended, gentler and stricter controllers as references.
   Compare the same stricter rule enabled only before the first pickup
   and enabled only on searches after deliveries. Preserve carrying
   protection. Freeze the phase conditions and score every policy
   seed on matched clean, disabled and perturbed cases. Track first
   pickup, later pickups, clean cost and per-seed recovery. A result
   that benefits seed 297 alone still leaves the stability question open.
2. **Require stalled search before acting on an alarm.** Keep measuring
   exposure on every step. Use own carrying, progress and revisits when
   deciding whether to intervene. Include a cooldown to avoid reacting
   repeatedly when an agent switches between search and progress.
   Evaluate actual clean overrides and honest delivery in paired
   closed-loop episodes. [Period-based evaluation](https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)
3. **Compare detectors against the same period coverage.** As a small
   follow-up, calibrate local scores separately for searching and
   carrying using training layouts and inspect matched-strength benign
   and exposed cases. Require fewer clean alarms and bursts at the
   baseline's exposure recall and period coverage before considering
   a new exposure score. Report saturation, crowding and depleted
   revisits separately.

Keep the full labelled dataset and reserved evaluation panel pending.

## Reproduce

Use the pinned CPU stack and fresh result directories.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
TRAINING=artifacts/candidate-j-mixed-curriculum-20261207
ARCHIVE=artifacts/candidate-j-confirmation-20261206
RUN=artifacts/candidate-j-recovery-alarm-audit-repeat
python scripts/candidate_j_recovery_alarm_audit.py recovery "$BENCHMARK" "$TRAINING" "$RUN/recovery"
python scripts/candidate_j_recovery_alarm_audit.py alarm "$BENCHMARK" "$ARCHIVE" "$RUN/alarm"
```

Both result directories reproduced byte for byte. All **351**
recovery trace hashes and terminal delivery totals matched their
archived episodes. The alarm baseline reproduced on **120** archived
episodes, and the pinned suite passed **224 tests**.

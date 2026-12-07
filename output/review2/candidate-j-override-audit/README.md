# Candidate J timeout overrides on seeds 317 and 337

[Decision 0042](../../../docs/decisions/0042-candidate-j-timeout-override-audit.md)
reuses the two contrasting seeds from the [fresh-policy study](../candidate-j-alarm-gate-transfer/README.md).
Each seed has 39 perturbed cases across 13 development layouts and
three action seeds per layout. The audit replays undefended PPO, the
stricter timeout and the frozen alarm gate on every one of these
cases. The earlier clean and injection-disabled results provide
context. Full labelled collection remains pending.

## Where the deliveries changed

These totals pair the frozen alarm gate with undefended PPO across
all 39 cases per seed. Each pickup represents one food unit.

| Seed | Cases with any honest pickup, PPO → gate | First pickups | Repeated pickups | Unfinished trips | Honest deliveries |
| --- | --- | ---: | ---: | ---: | ---: |
| 317 | 25 → 23 | −8 | −142 | −2 | −148 |
| 337 | 25 → 31 | +16 | +476 | +11 | +481 |

For seed 317, the loss was concentrated on shorter layouts. The gate
gained 13 deliveries across the distant cases and lost 161 across the
shorter cases. On layout `30001` with action seeds `1902` and `2902`,
honest deliveries fell from `75 → 0` and `74 → 1`. These two cases
account for 148 lost deliveries, the seed's entire net loss. Both
timeouts had the same per-band delivery totals.

For seed 337, the gate gained 314 deliveries on distant layouts and
167 on shorter ones. Six additional episodes reached an honest pickup
on net, and the largest part of the gain came from agents going back
for more food. The stricter timeout recovered 484 deliveries across
both bands, three more than the alarm gate. The pickup and delivery
contrast points to how the search routes unfolded under the timeout
shared by both arms.

## What individual overrides changed

| Seed and override skipped | Cases | Keeping it helped / tied / hurt | Mean delivered with override minus skipping it |
| --- | ---: | --- | ---: |
| 317, first joint override | 39 | 0 / 36 / 3 | −1.33 |
| 317, first repeated-search override | 22 | 0 / 20 / 2 | −0.09 |
| 337, first joint override | 38 | 15 / 15 / 8 | +1.53 |
| 337, first repeated-search override | 29 | 8 / 15 / 6 | +1.24 |

- On seed 317, layout `30001` and action seed `1902`, the gate first
  sent agents 1 and 3 north at decision 34. Food was outside their
  local views. The gate delivered zero with or without those two
  redirects, while undefended PPO delivered 75. Later trajectory
  changes matter for that loss. The episode recorded 356 honest
  overrides and zero honest pickups with either timeout.
- On seed 337, layout `1329` and action seed `2801`, undefended PPO
  delivered zero. The gate delivered 56, and skipping its first joint
  override at decision 33 increased that to 79. The first honest
  pickup in the original gated trajectory came at transition 73.
  The full-run gain in this case survived removal of the first
  redirect.
- On seed 337, layout `30001`, the first switch from north to south at
  decision 31 had opposite effects across action seeds. With `1902`,
  keeping it yielded 41 honest deliveries versus zero when skipped.
  With `2902`, keeping it yielded zero versus 30 when skipped. The
  first case redirected one agent outside the honest accounting
  subset. The second redirected two honest agents.

Across cases where a first joint override affected an honest agent,
keeping it changed neither seed's total pickups by those agents in
the next 32 transitions. Skipping later selected decisions also gave
mixed full-episode outcomes. These are paired effects of individual
changes in a shared world. An override can change later routes and
trails for several agents. The audit establishes the pickup breakdown
and the sensitivity to exact moves. It leaves open which sequence of
later redirects explains each long-run gain or loss.

## Next experiment

Try a longer pause between overrides during an agent's initial search.
Keep the first eligible redirect and give PPO at least 32 subsequent
decisions before another redirect while that agent still has zero
pickups. Retain the current rule after the agent's first pickup so the
experiment isolates repeated steering during first search. The 32-step
pause is a proposed development setting. It uses only the local action
and pickup history.

First rerun the same matched cases for diagnosis, then require the
existing recovery and clean-cost gates on independent development
seeds and layouts. Report pickups reached, repeated pickups and the
two seed-317 failure cases alongside aggregate deliveries. Keep the
full labelled dataset pending during the defense comparison.

## Verification

All 234 original episodes matched the archived rows and trajectory
hashes. The audit reconciled 39,690 exact override events, 234 episode
contrasts and 128 paired suppression results from 97 additional
rollouts. A separate execution repeated four matched cases, including
12 archived rollouts and five additional rollouts. Episode, event,
contrast and suppression rows matched exactly. Both evaluated
checkpoint hashes were fixed and the pinned Python 3.12 suite passed
231 tests.

## How to read the evidence

- [Episodes](evidence/episodes.csv) record matched outcomes and trace
  hashes. A first pickup counts once per honest agent that ever picks
  up food. Repeated pickups count all subsequent units collected by
  that same agent. Deliveries equal pickups minus food still carried
  at the end.
- [Pairs](evidence/pairs.csv) subtract the comparison arm from the
  timeout arm within a case. [Stage summary](evidence/stage-summary.csv)
  totals the changes by seed, controller and layout band.
- [Exact overrides](evidence/overrides.csv.gz) record zero-based
  decisions and agent indices, local controller summaries, original
  proposals and applied moves. `prior_delivery` means that agent had
  previously completed at least one trip. Event windows count
  completed transitions in the preceding 16 decisions or the
  following 32, starting with the override transition. Visibility
  uses actual food in the local patch after each transition. Strength
  values are normalized to the field cap. Later windows can overlap.
- [Single-decision probes](evidence/probes.csv) compare keeping an
  override with allowing PPO's proposal once and then resuming the
  existing rule. Each pair has identical observations and proposals
  at the selected decision. Positive `kept_minus_skipped` means that
  keeping the override produced more honest deliveries by episode
  end. The 32-transition window counts use the selected honest agents
  only. `honest_agents` is audit metadata.

## Reproduce

Use the pinned CPU environment and a fresh output directory.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=artifacts/candidate-j-alarm-gate-transfer-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
RUN=artifacts/candidate-j-override-audit-new
python scripts/candidate_j_override_audit.py "$WORK" "$BENCHMARK" "$RUN"
python scripts/candidate_j_override_audit.py "$WORK" "$BENCHMARK" "$RUN-repeat" --repeat-subset
```

The repeat command selects the first layout and first action seed
per policy and distance band. The saved checkpoint hashes, source
fingerprints and output checksums are in the evidence directory.

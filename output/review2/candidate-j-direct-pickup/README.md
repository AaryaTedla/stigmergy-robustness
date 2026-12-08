# Candidate J direct pickup and second-trip probe

[Decision 0048](../../../docs/decisions/0048-candidate-j-direct-pickup-and-second-trip.md)
tests the suggestions from the [one-move probes](../candidate-j-seed-317-one-move-probes/README.md).
The pickup variant keeps the three-move escape. If an empty agent can
reach stocked food in one legal action, it chooses a pickup action.
It keeps an eligible PPO proposal. Otherwise it picks the first legal
food action in simulator order, including staying on stocked food.

## Archived diagnostic cases

| Policy seed | Cases | Honest deliveries, escape → direct pickup | Repeat pickups, escape → direct pickup | Mean clean cost vs. escape |
| --- | ---: | ---: | ---: | ---: |
| 317 | 2 | 1 → 15 | 0 → 12 | 0.00 |
| 337 | 39 | 2,255 → 2,248 | 2,156 → 2,139 | +0.67 |

On seed 317, case 1902 improved from zero to 14 honest deliveries,
with two honest agents completing a second trip. Case 2902 stayed at
one delivery. On seed 337, mean honest deliveries fell from 57.82 to
57.64 versus the escape and remained above the undefended mean of
22.79. These are two selected failures and one archived policy panel.

## Five-policy development check

The 120 matched cases use the existing eight shorter-route layouts
and five policy seeds from Decision 0043. Each policy has 24 cases.
The three-move escape and the direct-pickup variant were both scored
here. Undefended PPO and the 32-step cooldown are archived controls.

| Comparison | Mean honest recovery | Paired 95% interval | Mean honest clean cost | Seeds with positive mean recovery |
| --- | ---: | --- | ---: | ---: |
| Three-move escape vs. undefended PPO | +7.53 | [−2.72, +21.89] | −0.03 | 3/5 |
| Direct pickup vs. undefended PPO | +10.12 | [+0.59, +21.94] | −1.38 | 4/5 |
| Direct pickup vs. 32-step cooldown | +6.74 | [−0.97, +15.86] | −1.33 | 5/5 |
| Direct pickup vs. three-move escape | +2.58 | [−4.03, +11.00] | −1.35 | 4/5 |

Negative clean cost means the candidate delivered more on clean runs.
Direct pickup cleared the existing development gate versus undefended
PPO. The head-to-head interval with the escape included zero. Seed
387 contributed only one net extra delivery across its 24 cases versus
undefended PPO. Its mean gain of 0.04 counts toward the four-seed gate.

| Seed | Mean honest deliveries under perturbation, escape → direct | Repeat pickups, escape → direct | Mean clean cost vs. escape |
| --- | --- | --- | ---: |
| 357 | 44.63 → 55.25 | 1,022 → 1,271 | −1.08 |
| 367 | 50.92 → 44.21 | 1,173 → 1,009 | −7.38 |
| 377 | 60.04 → 66.29 | 1,382 → 1,530 | +0.04 |
| 387 | 3.46 → 3.54 | 72 → 73 | −0.04 |
| 397 | 28.13 → 30.79 | 619 → 688 | +1.71 |

The five-policy total rose from 4,268 to 4,571 repeat pickups. The
number of honest agent-episode occurrences with at least two
deliveries rose from 202 to 212. The biggest loss under perturbation
against the escape came from seed 367, which also showed the largest
clean gain. All of these cases are from the existing development panel.

## 2902 south then west

The two-move replay preserved south at decision 51 and west at 74.
West moved agent 2 from `(11,11)` to `(11,10)`. The south-only control
matched its archived hash, and the two runs shared the same state and
PPO proposals through decision 74. The agent still saw no stocked food
after its first delivery at transition 43. The south-only and two-move
runs each made one honest delivery and missed the second pickup.
Undefended PPO recorded agent 2's second pickup at transition 105.

## Next decision

Freeze this version for a predeclared, independent development
comparison with the three-move escape and undefended PPO. Keep the
existing recovery and clean-cost measures and examine seed 367's
repeat-pickup loss as a diagnostic. The two-move probe leaves the
2902 repeat-search failure open. Full labelled collection and the
final reserved evaluation remain pending.

## Verification

The two panels reconciled 1,932 episode rows, including 843 new
scored episodes, and 644 signed contrasts. Clean and disabled
trace hashes matched within each scored arm. Fixed checkpoint hashes
and parameter fingerprints were checked. One family per panel was
independently reproduced and all matched rows agreed. The two-move
probe produced identical evidence files on repeat. The pinned
Python 3.12 suite passed 247 tests.

## Evidence and reproduction

Use the pinned CPU environment from the repository root. Run the
diagnostic and five-policy gate comparisons with the previous work
directories and a new output root. Append `--repeat` to either panel
command and change its output directory to recheck one family.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREVIOUS=artifacts/candidate-j-alarm-gate-transfer-20261207
WORK=artifacts/candidate-j-initial-cooldown-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
OUT=artifacts/candidate-j-direct-pickup-new
python scripts/candidate_j_direct_pickup.py diagnostic "$PREVIOUS" "$WORK" "$BENCHMARK" "$OUT/diagnostic"
python scripts/candidate_j_direct_pickup.py gate "$PREVIOUS" "$WORK" "$BENCHMARK" "$OUT/gate"
python scripts/candidate_j_seed_317_two_move_probe.py "$PREVIOUS" "$BENCHMARK" "$OUT/two-move"
```

The [diagnostic results](diagnostic/per-seed.csv) and [gate results](gate/per-seed.csv)
separate clean and perturbed outcomes by policy. The gates use the
[paired contrasts](gate/contrasts.csv) and
[fixed bootstrap summary](gate/summary.json). Archived episode rows
carry their original trace hashes. The gate's archived undefended and
cooldown rows omit individual second-delivery counts. New escape and
direct-pickup rows include them. The
[two-move episode milestones](two-move/episodes.csv) and
[verified fork](two-move/summary.json) are separate from the panel
comparison. Full labelled collection and reserved final evaluation
remain pending.

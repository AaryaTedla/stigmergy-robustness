# Candidate J persistent initial-search loop

The stricter rule fell short of the recovery gate. It recovered
**4.95 honest deliveries** on average and cost **0.10** on clean
runs. The exploratory paired 95% recovery interval was **[−3.16,
+13.43]**.

[Decision 0038](../../../docs/decisions/0038-candidate-j-persistent-search-loop.md)
compares undefended PPO, the existing gentler timeout and a stricter
initial-search trigger. Before an agent's first pickup, the stricter
rule requires at least three revisiting moves in each of two
consecutive eight-step windows. After pickup it uses the original
single-window rule. The local action choice, cooldown and carrying
protection follow the gentler timeout.

The comparison follows the five-seed [clean confirmation](../candidate-j-mixed-curriculum/README.md).
It uses the fixed simulator perturbation with clean and injection-disabled
twins. Five policy seeds, thirteen layouts and three action seeds per
layout give 195 matched families. Each arm runs all three conditions.

## Matched results

| Controller | Mean honest deliveries under perturbation | Mean recovery | Mean honest clean cost | Positive policy means |
| --- | ---: | ---: | ---: | ---: |
| Undefended PPO | 36.05 | Reference | Reference | Reference |
| Gentler timeout | 40.94 | +4.89 | 0.77 | 4/5 |
| Stricter initial-search timeout | 41.00 | +4.95 | 0.10 | 4/5 |

The fixed perturbation cost undefended PPO **35.44** honest deliveries
relative to injection-disabled control (paired 95% interval **[19.84,
52.50]**). The stricter rule improved 82 cases, tied 76 and worsened
37 against undefended PPO. It averaged **+5.88** recovery on the
distant layouts and **+4.38** on the shorter layouts. Seed 277 lost
**5.28** honest deliveries under that rule.

The stricter rule cost fewer clean deliveries than the gentler rule
by **0.68** per episode on average. Its mean recovery relative to the
gentler rule was **+0.06**, with a paired interval of **[−4.55,
+4.74]**. Both rules cleared the clean cost target and fell short
of the recovery criteria. This comparison uses only the two existing
development bands and the fixed simulator profile.

All 195 undefended clean episode totals and lengths reproduced the
clean confirmation. The 1,755 episode results reconciled with matched
control hashes, policy fingerprints and signed delivery contrasts.
An independent replay matched all **135** rows for seed 257 on the
distant panel. The pinned suite passed **224 tests**.

## Reproduce

Use the pinned CPU environment with the frozen mixed-curriculum work
directory and the earlier fixed benchmark archive.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=artifacts/candidate-j-mixed-curriculum-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
python scripts/candidate_j_persistent_search_loop.py "$WORK" "$WORK/confirmation" "$BENCHMARK" "$WORK/persistent-loop"
```

Add `--repeat-seed 257 --repeat-band distant` to reproduce an existing
shard against the aggregate table. Full labelled collection remains
pending.

[Episode scores](episodes.csv) · [Paired contrasts](contrasts.csv) ·
[Intervals and gate](summary.json) · [Frozen protocol](protocol.json)

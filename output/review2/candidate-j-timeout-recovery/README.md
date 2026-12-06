# Candidate J timeout recovery pilot

The gentler timeout met the development targets. Honest agents
recovered **8.32** deliveries per perturbed episode and lost **1.13**
deliveries per clean episode on average. The original timeout brought
deliveries to zero in every case.

[Decision 0033](../../../docs/decisions/0033-candidate-j-timeout-recovery.md)
compares the existing eight-step local timeout with frozen PPO on the
100 previously used Candidate J development cases. The same five policy
seeds, five layouts, four action seeds and three simulator conditions
give 300 episodes per arm. Each arm executes fresh closed-loop
trajectories. The PPO checkpoints supply the proposed moves.

The timeout runs uniformly across all agents. Clean and perturbed
results use the same seeded honest subset for accounting. These IDs
stay in the audit. An override means the executed move differed from
the PPO proposal. The existing timeout may intervene while carrying.
The gentler rule intervenes only during search after repeated revisits
without progress, with eight PPO decisions between overrides.

## Deliveries and overrides

| Controller | Honest clean deliveries | Honest perturbed deliveries | Honest recovery | Honest clean cost | Honest clean decisions overridden |
| --- | ---: | ---: | ---: | ---: | ---: |
| Undefended PPO | 72.26 | 50.23 | Reference | Reference | 0.00% |
| Original eight-step timeout | 0.00 | 0.00 | −50.23 | 72.26 | 76.75% |
| Gentler timeout | 71.13 | 58.55 | +8.32 | 1.13 | 2.11% |

Recovery is defended minus undefended honest delivery in the perturbed
condition. Clean cost is undefended minus defended honest delivery in
the clean condition. The gentler rule improved **42** perturbed cases,
tied **44**, and worsened **14**. Its exploratory paired 95% interval was
**[2.40, 15.80]** for recovery and **[−1.15, 4.59]** for clean cost.
Team delivery increased from **66.53 to 76.94** under the perturbation
and dropped from **96.74 to 95.08** on clean runs. The original timeout
exceeded the prespecified 10% clean override trigger and the five-unit
clean cost limit. No honest agent reached a pickup in its 300 episodes.

| Training seed | Gentler honest recovery | Gentler honest clean cost |
| ---: | ---: | ---: |
| 157 | +12.15 | 7.40 |
| 167 | +6.00 | −0.45 |
| 177 | +8.10 | −0.85 |
| 187 | +7.30 | 0.25 |
| 197 | +8.05 | −0.70 |

Seed 157 exceeded the pooled five-unit clean cost target on its own.
The gentler rule increased the number of perturbed cases with an honest
pickup from **89 to 94**. The number reaching 50 team deliveries rose
from **68 to 81**. The rule made no carrying overrides. These are
development results on previously examined layouts. The gentler rule
qualifies for fresh development confirmation. Full labelled collection,
learned mitigation and held-out evaluation remain pending.

## Reproduce

Use the pinned CPU training stack with the local Decision 0027
benchmark archive and its referenced frozen checkpoints.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_timeout_recovery.py \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-timeout-recovery-repeat
```

Choose a fresh work directory for an independent rerun. A repeat
invocation in the same directory verifies and reuses completed seed
shards. The results in `evidence/` include compact episode audit rows,
paired differences, confidence intervals and checkpoint fingerprints.

All 300 undefended episodes reproduced their archived delivery totals
and local trajectory hashes. The independent 900-episode repeat
matched the result files and seed shards byte for byte. The pinned
suite passed **220 tests**.

[Episode results](episodes.csv) · [Matched contrasts](contrasts.csv) ·
[Summary and intervals](summary.json) · [Frozen protocol](protocol.json) ·
[Checksums](checksums.sha256)

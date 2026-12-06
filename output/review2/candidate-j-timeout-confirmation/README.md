# Candidate J gentle timeout confirmation

The gentler timeout fell short on the fresh development panel. Its
mean effect under the fixed perturbation was **−1.87 honest
deliveries**, with an exploratory paired 95% interval of **[−7.15,
+2.42]**. Mean clean honest deliveries increased by **2.26**.

[Decision 0034](../../../docs/decisions/0034-candidate-j-timeout-confirmation.md)
froze five new independent full-input curriculum policies and eight
new evaluation layouts. The 72 original Candidate J target layouts
already have historical or reserved assignments. The new food clusters
are 10 or 11 steps from the nest, between the medium curriculum and
the original target range. The grid and the fixed simulator profile
come from the published benchmark. The original final reservations
stay sealed.

Every fresh family contains clean, injection-disabled and perturbed
episodes with and without the gentler rule. Policy seeds 207, 217,
227, 237 and 247 each trained for 500,224 agent transitions. The
controllers use local observations and their own execution history.
Honest delivery totals use the matching audit subset across arms.

## Fresh development results

| Controller | Mean clean honest deliveries | Mean perturbed honest deliveries | Perturbed cases with an honest pickup |
| --- | ---: | ---: | ---: |
| Undefended PPO | 45.18 | 21.78 | 57/120 |
| Gentler timeout | 47.43 | 19.91 | 51/120 |

The benchmark perturbation cost undefended PPO **23.40** honest
deliveries on average compared with its injection-disabled episodes
(exploratory paired 95% interval **[4.94, 43.23]**). The gentler rule
improved **16** perturbed cases, tied **77**, and worsened **27**.
It cleared the pooled clean-cost target. Recovery fell short of the
five-delivery target, with positive mean recovery on only two seeds
and an interval spanning zero.

| New training seed | Mean honest recovery | Mean honest clean cost |
| ---: | ---: | ---: |
| 207 | 0.00 | 0.00 |
| 217 | −9.75 | −0.58 |
| 227 | +0.04 | −3.04 |
| 237 | −1.96 | −4.71 |
| 247 | +2.33 | −2.96 |

Seed 207 reached no honest pickup on any of its 24 fresh clean
cases in either arm. It remains in every pooled calculation. The
fresh panel combines a new set of training seeds with a shorter
layout distribution, so the result does not isolate either shift.
[Fresh episode scores](confirmation/episodes.csv) ·
[Matched differences](confirmation/contrasts.csv) ·
[Intervals and per-layout results](confirmation/summary.json)

## Why seed 157 lost clean deliveries

The 20 original clean pairs reproduced their archived trajectory hashes
and delivery totals. The gentler rule lost 148 honest deliveries across
the panel, or 7.40 per case. The delivery difference reconciles to 139
fewer honest pickups and nine more unfinished honest trips. Mean
completed honest trip duration was 16.94 steps with PPO and 17.02 with
the gentler rule, averaging episode-level means. The loss accumulated
primarily during search across repeated trips.

| Original map seed | Mean clean cost |
| ---: | ---: |
| 1132 | 1.50 |
| 1187 | 5.00 |
| 1188 | 10.50 |
| 1296 | 9.50 |
| 1329 | 10.50 |

The first override occurred at zero-based decision eight in every
original case. Food was out of view at that point. Suppressing just
that override recovered 0.95 honest deliveries per case on average.
Seven episodes improved, eleven tied and two worsened. The
pre-action observations and preceding trajectories matched at the
intervention point. Subsequent actions could diverge, so this
comparison measures the net effect of skipping that first decision.

On 24 clean pairs on the shorter fresh layouts, seed 157's mean
clean cost was 0.25. Its honest pickups fell by four in total and
its unfinished trips increased by two. The earlier clean cost was
concentrated on the original panel.
[Seed 157 per-case audit](audit/clean-pairs.csv) · [Audit summary](audit/summary.json)

## Reproduce

Use the pinned CPU stack and the referenced Decision 0026 and Decision
0027 work directories. The training runner records the frozen panel
before training. The audit and scoring commands write separate
aggregate evidence directories.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CURRICULUM=artifacts/candidate-j-curriculum-20261206
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
RUN=artifacts/candidate-j-timeout-confirmation-20261207
python scripts/candidate_j_timeout_confirmation_training.py "$CURRICULUM" "$RUN"
python scripts/candidate_j_timeout_confirmation.py audit "$CURRICULUM" "$BENCHMARK" "$RUN" "$RUN/audit"
python scripts/candidate_j_timeout_confirmation.py score "$CURRICULUM" "$BENCHMARK" "$RUN" "$RUN/confirmation"
```

Use fresh stage output paths to repeat the evaluation with the same
five checkpoints. The archive includes the training specification,
score-only layout coordinates, checkpoint fingerprints, episode
summaries and paired contrasts. Full labelled collection remains
pending.

Both 720-episode runs produced identical evidence files byte for byte.
The seed 157 per-case table also reproduced byte for byte. The five
checkpoint hashes and parameter fingerprints matched before and after
evaluation. The pinned suite passed **220 tests**.

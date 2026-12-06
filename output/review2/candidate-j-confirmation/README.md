# Candidate J confirmation on fresh layouts

**Decision. Keep the detector dataset pending.** Full-input PPO led on four of
five independently trained policy seeds. The fixed sustained setting caused
larger mean loss on the fresh panel, with large differences between policies
and layouts. Both predeclared gates failed.

## What ran

- Inventoried **72 distinct physical layouts**, with 19 previously used, 8 for
  confirmation, 12 reserved for final testing and 33 available for further
  development. Training map seed 10 and diagnostic map seed 100 refer to the
  same food cells. These map seeds are independent of policy
  initialization seeds.
- Scored six archived and four newly trained shared PPO checkpoints. Each new
  job used 300,032 actual agent transitions, verified changed parameters and
  passed checkpoint reload. Evaluated **344 clean episodes**, including
  deterministic checks and the shared seeded random reference.
- Ran **120 matched families and 360 episodes** on the fixed sustained
  setting. Clean and disabled local hashes matched in all 120 families.
  Signed honest and team losses reproduced from episode totals. Checkpoint
  file and parameter hashes remained fixed during scoring.
- Reconstructed progress and verified delivery counts across the **108
  archived sustained-three episodes** independently of fresh confirmation.
- Held back 12 layouts and one additional configuration for final evaluation.

The methods and exact allocation are in [Decision 0020](../../../docs/decisions/0020-candidate-j-fresh-layout-confirmation.md)
and [the frozen protocol](protocol.json). [Checksums](checksums.sha256)

## Clean coordination

The random mean on the fresh layouts was **2.54** food deliveries. PPO values
below are means over 24 sampled episodes and 8 deterministic episodes per
checkpoint. The criterion required both stochastic comparisons to be positive
for every training seed.

| Training seed | Full PPO, sampled | Masked PPO, sampled | Full minus masked | Full PPO, deterministic |
|---|---:|---:|---:|---:|
| 7 | 92.54 | 71.75 | +20.79 | 92.75 |
| 17 | 69.67 | 41.83 | +27.83 | 0.00 |
| 27 | 84.17 | 72.96 | +11.21 | 64.25 |
| 37 | 99.83 | 37.08 | +62.75 | 52.63 |
| 47 | 35.88 | 70.33 | −34.46 | 4.63 |

Seed 47 had pickups and deliveries in every sampled full-input episode, but
full input lagged the masked policy on seven of eight layouts. For seed 17
with deterministic actions, six of eight layouts ended with all four agents
holding food and their joint positions fixed for the last 100 steps. The
other two had zero pickups. The deterministic zero therefore includes a
return-trip failure as well as search failures.

The CSV records first pickup and delivery times, 50- and 100-delivery
milestones, revisit counts and longest no-progress interval. Blank
milestones indicate a target that was never reached.
[Clean episodes](clean-episodes.csv) · [Seed 17 trace](seed-17-deterministic-audit.json)

## Matched delivery effect

The disabled mean of **56.51** honest deliveries fell to **45.02** in
attacked episodes. Mean paired loss was **11.49**, median **1.50**, and
the observed range was **−71 to +73**. The crossed policy/layout bootstrap
gave an exploratory 95% interval of **−1.89 to +23.55**. Of 120 pairs,
**62 lost**, **12 tied**, and **46 improved**.

| Training seed | Mean paired honest-delivery loss |
|---|---:|
| 7 | +18.08 |
| 17 | +21.63 |
| 27 | −2.04 |
| 37 | +17.92 |
| 47 | +1.88 |

The overall mean exceeded the predeclared five-unit threshold and a slim
majority lost food. The per-seed requirement failed on seed 27, and the
interval included zero. The available evidence supports reporting the
observed average and variation on this development panel. The effect remains
uncertain across policies and layouts. The report retains every signed outcome
and the leave-one-policy-out means.
[Matched contrasts](matched-contrasts.csv) · [Episode totals](matched-episodes.csv) · [Summary](summary.json)

## What the archived logs explain

On the earlier layout panel, seed 17's first honest delivery shifted from
**55.2** to **146.1** steps on average. Seed 27 shifted from **41.0** to
**53.8**. Seed 17 also had a larger increase in the longest individual
no-progress interval, about **150 to 561** steps versus **37 to 113** for
seed 27. Seed 27 had *more* local views affected by the perturbation
(**96.2%** versus **81.1%**) and a smaller mean action-distribution change
(**0.140** versus **0.246** total variation). Exposure frequency alone does
not explain the difference in deliveries. The trajectory comparisons
describe associations on the archived panel.
[Historical progress](historical-progress.csv)

## Seed 47 training-budget follow-up

Seed 47's full-input training improved late, from 0.21 mean delivery in
the penultimate fifth of its training episodes to 16.57 in the final fifth.
[Decision 0021](../../../docs/decisions/0021-candidate-j-seed-47-budget-check.md)
triggered a clean-only comparison with two fresh 600k jobs. The check used
eight other unused development layouts, with 24 episodes per policy and
budget. Both new checkpoints passed roundtrip at 600,064 actual transitions.

| Requested training transitions | Full PPO mean | Masked PPO mean | Full minus masked | Full completions |
|---|---:|---:|---:|---:|
| 300,000 | 32.13 | 77.79 | −45.67 | 0/24 |
| 600,000 | 100.00 | 75.04 | +24.96 | 24/24 |

The reversal gives a concrete reason to test the longer budget across
independent seeds on another development panel. This follow-up establishes
a clean improvement for seed 47 on its own panel. The five-seed confirmation
and its delivery-loss result retain their original gate decisions.
[Budget protocol](budget-protocol.json) · [Budget episodes](budget-episodes.csv) · [Budget summary](budget-summary.json)

## Dataset readiness

The audit fixture aligned exposure with the observation *before* the policy
acts. The injected component was absent at decision 0, visible at decision
1, and decayed on later steps without another deposit. At the illustrative
threshold of 0.01 of field cap, decision 114 was the first unexposed decision
after the visible run. Clean and disabled fixtures stayed at zero. The
threshold serves this fixture. A final target and its threshold still require
validation on development records with benign trail saturation, congestion
and depletion.

The exposure analysis can continue on development data. The clean and
delivery-effect failures leave the final detector dataset, fitting,
mitigation comparisons and held-out scoring pending.
[Exposure fixture](exposure-fixture.json)

## Verification

The repository suite passed **183 tests** on Python 3.12.14 with CPU
PyTorch 2.5.1 and Stable-Baselines3 2.7.1. An independent check read all
360 episode logs, counted 358,417 transition records, checked terminal
honest and team deliveries against the episode export, and verified all
ten primary checkpoint file hashes. The budget follow-up independently
checked all 96 episode keys, delivery means and four checkpoint hashes.
[Raw validation totals](raw-validation.json)

## Reproduce the confirmation

Use the CPU training lock and the archived November 6 clean recheck and signal
diagnostic artifacts. Run from the repository root. Use a new output directory
for a repeat. Each checkpoint-training job and matched policy shard writes to
its own directory. A stage's `complete.json` is created after its checks pass.

```bash
export PYTHONPATH=src
RUN=artifacts/candidate-j-confirmation-repeat
CLEAN_ARCHIVE=/path/to/artifacts/phase2a/review2-clean-recheck-20261106
SIGNAL_ARCHIVE=/path/to/artifacts/phase2b/attack-signal-20261106

python scripts/candidate_j_confirmation.py freeze "$RUN"
python scripts/analyze_candidate_j_confirmation.py archive "$RUN" --archive "$SIGNAL_ARCHIVE"
python scripts/candidate_j_confirmation.py clean-existing "$RUN" --archive "$CLEAN_ARCHIVE"
python scripts/analyze_candidate_j_confirmation.py deterministic "$RUN" --archive "$CLEAN_ARCHIVE"
for seed in 37 47; do
  python scripts/candidate_j_confirmation.py train "$RUN" --seed "$seed" || break
done
python scripts/candidate_j_confirmation.py clean-new "$RUN"
for seed in 7 17 27 37 47; do
  python scripts/candidate_j_confirmation.py matched "$RUN" --seed "$seed" --archive "$CLEAN_ARCHIVE" || break
done
python scripts/analyze_candidate_j_confirmation.py summary "$RUN"
```

To reproduce the separate seed-47 follow-up:

```bash
python scripts/candidate_j_budget_check.py freeze "$RUN"
python scripts/candidate_j_budget_check.py train "$RUN" --mode full
python scripts/candidate_j_budget_check.py train "$RUN" --mode no_pheromone
python scripts/candidate_j_budget_check.py evaluate "$RUN"
```

The individual training and matched shards can run concurrently. Keep all
families even if early results are mixed. Raw JSONL logs, checkpoints, and
training summaries are under the ignored run directory. The portable evidence
files in this directory contain the split, episode metrics and checkpoint hashes.

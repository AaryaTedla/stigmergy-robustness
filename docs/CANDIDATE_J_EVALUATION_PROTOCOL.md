# Candidate J paper evaluation protocol

Decision 0030 fixes the exploratory audit. The collection and final
evaluation sections describe the protocol to follow once those stages
are authorized. The primary environment is the 12×12 Candidate J
simulator. The 16×16 clean test is supplemental evidence about transfer.

## Research questions

1. Can an agent recognize its current local exposure using its
   3×3 observations and own history? Does history help on ordinary
   clean trails, nest crowding and depleted food patches?
2. Can a local intervention recover honest deliveries under the fixed
   benchmark while preserving clean retrieval? Which policy seeds,
   layouts and retrieval stages account for the variation?

The paper can test these questions alongside a documented comparison
with established pheromone mitigation. The simulator estimates injected
source mass, and the outcome measures food delivered. Report both.
[Closest prior work, AAMAS 2022](https://www.ifaamas.org/Proceedings/aamas2022/pdfs/p27.pdf)

## Development and final panels

- Use the [frozen physical layout manifest](../output/review2/candidate-j-labelled-pilot/layout-groups.json).
  Train on 48 layouts, choose the detector threshold and intervention
  settings on 12 validation layouts, and seal 12 final layouts until
  every model, threshold, metric and baseline is frozen. Group all
  aliases, policy runs and episode variants by physical coordinates.
- Index episode families by physical layout, policy seed, action seed
  and the fixed scenario profile. Pair the enabled and disabled controls
  on those keys. Keep the clean twin for checking the simulator.
  Identical control trajectories receive one representative weight in
  detector training and precision–recall summaries.
- Cover search before first pickup, carrying and later search, including
  natural field saturation, nest crowding and revisiting depleted
  patches. Keep complete episode records before building any windows.
  Count layouts, policies and matched families alongside agent decisions
  and windows.
- The same five frozen policy seeds are a repeated factor across the
  main panels. Generalization to unseen **layouts** and the withheld
  **simulator profile** are the primary tests. A future claim about
  transfer to unseen **policies** requires a separate policy holdout.
- On the final layout panel, report the existing development profile
  and the reserved profile as separate rows. This lets readers see
  performance on unfamiliar geometry under a familiar profile and
  performance when both change. Also report the clean and disabled
  controls. Score the withheld profile only in the final evaluation.
  [Existing reservation](../output/review2/candidate-j-confirmation/protocol.json)

## Detector scoring

Use the frozen 1% pre-action source label from Decision 0029. Fit feature
normalization and model parameters on train layouts only. Tune a
validation threshold against recall, delay and clean false alarms. Count
false alarms per clean episode and per 1,000 eligible decisions with the
scoring cadence declared. Report average precision, precision, recall,
confusion counts and label prevalence. Report ordinary clean strata
with anchor and episode denominators. Keep the aggregate breakdown
over the original, unbalanced validation and final decision distributions.

Score an exposure period from its first positive pre-action decision.
Report detected periods, missed periods and the delay in world steps
among detected periods. Count brief periods missed between scoring
anchors. Report period length and terminal censoring. Fix the scoring
cadence and whether consecutive alarms trigger one intervention before
final collection. The pilot scores here use one anchor per eight steps.
[Precision–recall evaluation](https://doi.org/10.1371/journal.pone.0118432)

## Defense scoring

The primary outcomes are **honest deliveries recovered** on the fixed
matched perturbed runs and **honest deliveries lost on clean runs**,
both relative to the undefended full PPO policy. A positive recovery is
defended minus undefended honest delivery under the same perturbed
condition. A positive clean cost is undefended minus defended honest
delivery on the same clean condition. Also report total team delivery,
time to first honest pickup and delivery, team time to 50 and 100,
unfinished trips, the intervention count and runtime. Report misses at
the horizon and the percentage that reached each milestone. For elapsed
milestones, show the number of pairs that reached the milestone in
both conditions alongside their paired timing difference.

| Comparison | Evaluation contract |
| --- | --- |
| Undefended full PPO | Frozen checkpoint and original local observation |
| Separately trained no-pheromone PPO | Match policy seeds and declared training workflow with pheromone inputs masked throughout |
| Local timeout | Existing local heuristic, with its threshold frozen before final scoring |
| Cautionary-pheromone adaptation | Document the prior method, inputs and field or memory semantics. Specify and verify the adaptation on development cases under a decision record before final scoring |
| Learned mitigation | Frozen local detector, action intervention and threshold chosen on validation |

Report each method against the same episode-family keys. Prespecify
a minimum worthwhile recovery and maximum acceptable clean cost before
opening the final results. A starting protocol choice for team review
is at least five recovered honest units and at most five lost clean
units on average. Report both estimates and intervals even when
either criterion fails.

## Uncertainty and release evidence

Use paired differences with a crossed bootstrap over policy and
physical layout blocks, retaining paired action-seed records within
each sampled cell. Fix the estimator and random seed before final
scoring. Report per-policy and per-layout estimates, percentile
intervals and the number of measured blocks. For detector metrics with
enough independent layouts and policies, resample whole families in
their blocks. Avoid treating adjacent windows as independent draws.
Present harmed, tied and improved subgroup stage audits as descriptive.
Retain negative and incomplete outcomes and distinguish historical
profiles from the fixed benchmark used for the primary claim.
[Few-run RL evaluation](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)

Record the simulator revision, source and artifact hashes, checkpoints,
schema and timing, physical layout identities, label prevalence by
condition and stage, and known duplicates. Ship a verified input loader,
baseline reproduction command and machine-readable results with the
dataset card. Track frozen configuration and versioned release artifacts
as a separate milestone before publication.
[Procedural RL generalization](https://proceedings.mlr.press/v119/cobbe20a.html) ·
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010)

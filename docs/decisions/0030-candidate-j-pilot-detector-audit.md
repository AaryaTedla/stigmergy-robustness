# Decision 0030 — Candidate J pilot detector and evaluation audit

**Status** Accepted for the exploratory audit  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Decision

Use the published Decision 0029 pilot and archived simulator traces for a
development study of local exposure, retrieval and benign false alarms.
Use training layouts 1132 and 1187 for fitting and threshold selection.
Use 1000 and 1001 as pilot validation layouts. The release split stays at
48 training, 12 validation and 12 final physical layouts. Keep the final
panel and its reserved profile sealed during this work.

## Detector comparison

The target is the existing 1% pre-action source label at each window
anchor. Compare max visible food signal alone, the current 58-value
observation, and that observation with 12 causal history features. Use
the same L2-regularized logistic model and train-only standardization in
all three arms. Fix L2 at 0.1 on the mean logistic loss. Select each
threshold by pooled out-of-fold F1 from leaving one training layout
out at a time. Prefer higher precision, then the higher threshold on a
tie. Refit the model on both training layouts and carry the chosen
threshold into validation. Also report the prior fixed 1% total-field
rule. Fit and headline-score one representative of the identical
clean/disabled twin plus the perturbed episode. Retain all-record scores
for comparison to the previous pilot finding. Count alarms per clean
episode at the eight-step anchor cadence and report average precision
and class prevalence. Treat all scores as exploratory given the
two-layout validation set and one frozen policy.

## Archived full-episode audit

Use the 300 accepted Decision 0027 episodes and the six archived
Decision 0029 validation episodes. Verify raw hashes, pre-action
observations, source-label counts and delivery totals. Use the prior
three-agent honest subset consistently in each family. Report first
honest pickup, first honest delivery, honest pickup-to-delivery
duration, and team delivery milestones at 50 and 100 units. Expose
unfinished milestones and trips. An exposure period is a consecutive
run of positive pre-action labels for one honest agent. Include peak,
mean length, count, and stage coverage before first pickup, carrying, and
search after a previous pickup. Roll up eligible pairs by map and by
honest-delivery outcome. These groups are descriptive post-outcome
strata. Report paired timing differences on jointly reached milestones
with their denominators.

Measure benign false alarms on complete ordinary clean PPO traces at
the same anchor cadence. Primary benign audit uses two pilot validation
episodes. The 100 archived clean episodes are a broader descriptive
survey on development layouts, some seen during fitting. Define strong
legitimate trails as a visible food field maximum of at least 0.90,
nest crowding as local occupancy at least 0.50 on a visible nest cell,
and a post-depletion revisit as reentry into an originally food-bearing
cell previously visited by the same agent after the cell was already
empty. These audit strata can overlap and remain outside detector
inputs. Report empty strata explicitly. Export aggregate evidence and
pilot predictions only.

## Supplemental clean size transfer

Keep the 12×12 grid as the primary environment. Evaluate the same five
frozen curriculum policies on a clean 16×16 grid with local sensing,
mechanics and horizon as in Candidate J. Use four unique physical
layouts selected in advance as the first seed from 16000 onward in
each orientation and near/far stratum, split at 20 Manhattan steps
from the nest. Score sampled action seeds 801 and 1801. Report all
40 episodes, near-food distance, agent density and completion,
pickup, return and deadline outcomes. This supplemental test changes
grid extent and the distance distribution. Compare descriptively
against the archived Candidate J clean panel.

## Consequences and validation

Use the two paper outcomes specified in the companion evaluation
protocol. The study produces a reproducible pilot baseline, dataset card,
and quantitative check of whether history earns further investigation.
Require checksum reproducibility, verified checkpoint hashes and the
pinned test suite before recording results. Bulk collection, a learned
intervention and final scoring are subsequent milestones.

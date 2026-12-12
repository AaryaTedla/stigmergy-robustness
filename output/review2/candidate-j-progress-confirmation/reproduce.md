# Reproduce the progress handoff confirmation

Use the repository root, Python 3.12 and the
[pinned CPU dependencies](../../../requirements-training.lock) with
`sb3-contrib==2.7.1`. Install those in a separate virtual environment.
The original training protocol directories and fixed local benchmark are
inputs. The previous PPO checkpoints are never used to initialize training.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OLD=artifacts/candidate-j-alarm-gate-transfer-20261207
COOL=artifacts/candidate-j-initial-cooldown-20261207
PICK=artifacts/candidate-j-pickup-confirmation-20261209
BENCH=artifacts/candidate-j-curriculum-benchmark-20261206
WORK=artifacts/candidate-j-progress-confirmation-reproduction
python scripts/candidate_j_progress_training.py "$OLD" "$COOL" "$PICK" "$WORK"
python scripts/candidate_j_progress_confirmation.py "$OLD" "$COOL" "$PICK" "$WORK" "$BENCH" "$WORK/evidence" --workers 14
python scripts/candidate_j_progress_confirmation.py "$OLD" "$COOL" "$PICK" "$WORK" "$BENCH" "$WORK/repeat" --repeat --workers 5
cmp "$WORK/evidence/episodes.csv" output/review2/candidate-j-progress-confirmation/evidence/episodes.csv
python -m pytest -q
```

Training revalidates completed jobs and retains incomplete attempts.
Use a fresh scoring destination each time. The original run used
`artifacts/candidate-j-progress-confirmation-20261212`. The weights stay
in local training storage. Checkpoint archive bytes may differ on retraining.
Compare parameter hashes and episode records to assess reproducibility.

## Evidence guide

- [Training protocol](training-protocol.json) binds the physical food
  coordinates, training schedule, policy and action seeds, reviewed
  source hashes, local cutoff, grid and fixed scenario identifier.
- [Evaluation protocol](evidence/protocol.json) binds the scoring code,
  scenarios via benchmark hash, training protocol and checkpoint hashes.
  The [repeat](repeat/protocol.json) uses one complete matched family per seed.
- [Episode rows](evidence/episodes.csv) identify the policy, layout,
  action seed, arm and condition. Each family has nine rows.
  `local_sha256` hashes the pre-action observations, actions and resulting
  rewards, termination flags and simulator events. The role used for
  honest scoring is fixed within a family. It never enters policy inputs.
- [Contrasts](evidence/contrasts.csv) compare each pair of arms per
  family. Positive recovery means the candidate delivered more food
  during perturbation. Positive clean cost means the candidate delivered
  less during clean operation. Changes in repeat pickups, second returns
  and missed sightings use candidate minus reference during perturbation.
- [Policy table](evidence/per-seed.csv) uses 24 cases per seed and arm.
  Clean columns cover clean runs. Pickup, second return, override and
  search totals after the perturbed mean refer to perturbed episodes.
  A second return counts once per agent-episode. Each repeat search begins
  after that agent returns food. No-sighting steps count stocked decisions
  in repeat searches with no further local food sighting before the end.
  Stock and coordinates are reconstructed only for the offline audit.
- [Results](evidence/summary.json) preserve signed means, tails, counts,
  per-policy changes, distance summaries and paired intervals. The
  repository's crossed bootstrap resamples training seeds and layouts,
  then action repeats inside the selected cells, using 20,000 paired
  draws with RNG seed 20261206. Each controller sees the same evaluation
  conditions. Report the family as the comparison unit.
- Verify the per-directory SHA-256 lists with
  `(cd output/review2/candidate-j-progress-confirmation/evidence && sha256sum -c checksums.sha256)`.
  Repeat with `repeat` instead of `evidence`. The regression tests
  also check the matched counts, totals and repeat rows.
- [Training records](training/) are exact copies of each verified
  `training/seed-<seed>_mixed_full/attempt-01/training.json` from WORK.
  They include policy settings, checkpoint hashes and completed training
  episodes with pickups, deliveries, phase and agent-transition totals.
  Count only `episode_records` for phase comparisons. A partial final
  episode is reported separately. To reproduce their checksums from the
  original run, use `sha256sum -c checksums.sha256` inside this directory.

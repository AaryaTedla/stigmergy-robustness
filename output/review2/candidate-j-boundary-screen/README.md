# Candidate J boundary-action mask screen

**The boundary mask passed the clean screen.**

Each policy was scored on the same 36 sampled clean episodes. Masked inputs refer to retraining with both pheromone channels zeroed. Boundary masking is a separate treatment.

| Seed | Pheromone inputs | Action mask | Mean deliveries | Food sighting | Food pickup | Blocked actions | Mean distinct cells |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 67 | Full | Original | 0.00 | 0/36 | 0/36 | 96.4% | 11.6 |
| 67 | Full | Local boundary | 69.42 | 36/36 | 36/36 | 0.0% | 116.1 |
| 67 | Masked | Original | 22.17 | 33/36 | 33/36 | 0.1% | 99.3 |
| 67 | Masked | Local boundary | 37.75 | 30/36 | 29/36 | 0.0% | 69.3 |
| 77 | Full | Original | 0.00 | 7/36 | 1/36 | 92.5% | 37.8 |
| 77 | Full | Local boundary | 77.56 | 36/36 | 36/36 | 0.0% | 93.5 |
| 77 | Masked | Original | 62.14 | 36/36 | 36/36 | 10.4% | 123.8 |
| 77 | Masked | Local boundary | 46.64 | 36/36 | 36/36 | 0.0% | 127.4 |
| 97 | Full | Original | 78.03 | 36/36 | 36/36 | 2.2% | 114.2 |
| 97 | Full | Local boundary | 100.00 | 36/36 | 36/36 | 0.0% | 92.2 |
| 97 | Masked | Original | 58.69 | 36/36 | 36/36 | 4.2% | 133.1 |
| 97 | Masked | Local boundary | 23.00 | 27/36 | 24/36 | 0.0% | 100.1 |

Seed 97 changed by **+21.97** mean deliveries. The screen requires at least 80% pickup reach and 20 mean deliveries on both seeds 67 and 77, plus a loss of at most five deliveries on seed 97.


## Validation and reproducibility

Verified six new checkpoint roundtrips and 432 unique episode keys. All 216 archived control episodes reproduced, and the boundary-masked policies executed zero out-of-grid moves. The clean confirmation and separate delivery-harm decision govern dataset readiness.

[Protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and hashes](summary.json)

Use the pinned CPU training stack and install the opt-in package `sb3-contrib==2.7.1`. Start with a new run directory. A retry reuses only hash-verified completions and writes new attempt directories when needed.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=artifacts/candidate-j-boundary-screen-repeat
ARCHIVE=artifacts/candidate-j-multiseed-budget-20261206
python scripts/candidate_j_boundary_screen.py freeze "$RUN" --archive "$ARCHIVE"
python scripts/candidate_j_boundary_screen.py train "$RUN"
python scripts/candidate_j_boundary_screen.py score "$RUN"
python scripts/analyze_candidate_j_boundary_screen.py "$RUN" output/review2/candidate-j-boundary-screen-repeat
```

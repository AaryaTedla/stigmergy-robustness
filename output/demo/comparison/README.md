# Candidate J review comparison

Open [index.html](index.html) in a browser, or start the local viewer from the repository root.

```bash
python3 output/demo/comparison/serve.py
```

Open [the viewer](http://127.0.0.1:8766/). If the port is busy, add
`--port 8767` and use that port instead. Ctrl+C stops the server.
The HTML contains the entire interactive replay. Keep the MP4s in their
repository locations for the two video links. For live PPO inference
using the original checkpoint, follow the [original guide](../DEMO_GUIDE.md).

**Start with Short routes.** Drag the slider or press Restart, then Play.
Space toggles playback away from the form inputs. Use the arrow buttons
for a single step, or choose a speed in world steps per second. The two
grids move together. A team that finishes first stays on its final frame.
The side card summarizes multiple runs, while the grid counters show
just the two runs on screen.

## Chapters in the [2 min 18 s video](candidate_j_comparison.mp4)

| Start | Scene | What to watch |
|---|---|---|
| 0:00 | Last review | Seed 17, map 102, action seed 7. The three counted agents delivered 37 units with injection off and 24 with it on. [Original video](../capstone_demo.mp4) |
| 0:26 | Short routes | Seed 497, map 33001, action seed 3019. More medium practice left less time for distant training within the same budget. This example went from 0 to 50. Across 24 shorter runs, the mean went from 0 to 18.25. |
| 0:58 | Distant routes | Same two checkpoints, map 1132, action seed 801. Neither returned food on any of the 20 distant runs. |
| 1:22 | Trail test | Original seed 467, map 33003, action seed 3019. Both teams reached 75 honest deliveries here. The selected 467 and 477 panel lost food in 38 of 48 pairs. Different policies and layouts prevent direct comparison to November's mean loss. |
| 1:46 | Loop escape | Same 467 case. Jump to steps 82 and 96 in the viewer, then advance two steps. Both defenses ended at two honest deliveries. The added escape changed no delivery totals across the 48 pairs. |

The grid is a simulator view. The blue square marks the nest. Gold
squares contain food, dark circles are agents and a gold center marks
a carrier. Teal shading shows the food field and purple lines show the
home field. The dashed box outlines agent 0's local view, clipped to the
grid. In trail comparisons, red marks the selected agent on both sides.
The honest counter excludes that agent, including when injection is off.
Clean training comparisons count all four agents. Coverage charts count
distinct cells visited by the team. The full map and identities are
for the audience only.

## Evidence and rebuild

These are verified replays of existing development examples from
revision `7d8ae59`. See [the original replay metadata](../provenance.json),
[the training and escape report](../../review2/candidate-j-promotion-and-escape/README.md)
and [the PPO controls](../../review2/candidate-j-progress-confirmation/evidence/episodes.csv).
No training or labelled dataset is required to view the demo.

To rebuild, use the original local checkpoint directories below, the
project PPO environment with sb3-contrib 2.7.1, Node 24, Lato,
`@napi-rs/canvas` and FFmpeg with libx264. Run from the repository root.
The adapter verifies all eight current local trajectory hashes and
reconstructs their movements and events. It also checks the previous
review archive. The HTML embeds checkpoint and trajectory hashes.
Only display field intensities are quantized. The MP4 samples steps
at 10 frames per second and slows down for the two redirects.

```bash
PYTHONPATH=src:scripts:output/demo python output/demo/comparison/prepare.py \
  artifacts/candidate-j-progress-confirmation-20261212 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-promotion-20261212 /tmp/j-compare.json
node output/demo/comparison/build.cjs html /tmp/j-compare.json output/demo/comparison/index.html
node output/demo/comparison/build.cjs video /tmp/j-compare.json output/demo/comparison/candidate_j_comparison.mp4
python -m pytest -q tests/test_demo_comparison.py
```

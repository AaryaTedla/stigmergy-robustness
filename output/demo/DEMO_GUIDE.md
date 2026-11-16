# Short video and live demo

## Easiest option

Play **capstone_demo.mp4** full-screen. It is a 2 minute 30 second, silent,
1920 × 1080 video with simple captions. You do not need to train or install
anything to play it. It uses verified saved PPO runs.

## Launch the interactive demo on this machine

From the repository root:

```bash
bash output/demo/launch_demo.sh
```

Open **http://127.0.0.1:8765** in a browser. Keep the terminal running.
Use a full-width browser window or a projector for readable labels.

1. Select **Clean run**, then **Load live PPO**, then **Play**.
2. Show the nest, food, four agents and blue local-view box.
3. Select **Matched comparison** and press **Restart**, then **Play**.
4. Choose 15 or 30 world steps per frame to speed up the comparison.
5. Press **Pause** to explain a frame. **Restart** resets all three worlds.
6. If PPO cannot load, choose **Saved replay (offline)**, then **Play**.

The live button loads an existing trained checkpoint and samples new actions
from the 58-value local observations. No training takes place. The saved-replay
button plays frames reconstructed and verified from recorded actions. Both
modes are explicitly labelled. Clean and comparison views share the same run
position; Restart returns them to the beginning.

The server is local to this computer and serves one shared presentation session.
Use one browser tab at a time. Ctrl+C in the terminal stops the server.

## Runtime and portability

The launcher first uses `DEMO_PYTHON`, if set, then this machine's verified
Python 3.12 environment at `/tmp/capstone-push-check-venv/bin/python`, then the
repository `.venv`, then `python3`. The temporary environment may disappear
following a cleanup or reboot. For a persistent environment, install the
repository's pinned training stack using its README, and install Pillow.

```bash
DEMO_PYTHON=/path/to/python3.12 bash output/demo/launch_demo.sh
```

To change the port or checkpoint location:

```bash
bash output/demo/launch_demo.sh --port 8766 --checkpoint /path/to/policy.zip
```

Replay needs Python and Pillow, but does not import NumPy, Torch, SB3 or the
simulator. Keep `demo.py`, `replay.json.gz` and `provenance.json` together.
The renderer uses DejaVu Sans fonts at `/usr/share/fonts/truetype/dejavu/`.
The Linux launcher and font paths are tested on this machine. Other operating
systems require equivalent font paths and a Python invocation instead of Bash.
The MP4 itself is portable.

Live PPO additionally requires the repository source, its pinned Python 3.12
training dependencies and the selected checkpoint with its sibling training
manifest. It verifies the checkpoint, parameters and relevant source hashes.
The default checkpoint is in the main project's ignored artifacts folder.
It is not bundled with the video. Relocating the same checkpoint is supported;
substituting another checkpoint is intentionally rejected.

## What the colours mean

- Blue cell outlines mark the nest.
- Gold squares mark food cells with food remaining.
- Dark dots are agents. Their small offsets help show agents sharing a cell.
- A gold centre means the agent carries food.
- Teal fill shows food pheromone strength, using the simulator's field cap of 10.
- Purple marks show home pheromone strength.
- The blue box shows agent_0's local 3 × 3 crop, clipped at grid boundaries.
- A red dot identifies the selected agent for the audit display. In the clean
  run it is only a comparison marker; no attack is applied.

The global grid, other agents and attacker identity are **simulator audit
views**. They are never extra inputs to PPO or a detector. The teal layer is
the total food field, not a claimed separation of malicious and honest mass.

**Team** counts all four agents' deliveries. **Honest** excludes the same
selected agent in all three scenarios, including the clean audit comparison.

## Suggested 2–3 minute live walkthrough

**First 30 seconds:** Show clean retrieval. Explain that agents collect food,
return it to the nest and coordinate through shared trails. Each agent sees
only nearby cells and its own state.

**Next 60 seconds:** Restart in comparison view. The left panel has injection
disabled; the right has bounded false-food injection. Both use the same frozen
PPO, map and action seed. Different observations can still lead to different
sampled actions and paths. Display speed is controlled by world steps/frame.

**Next 30 seconds:** Explain the final counts. This case has 37 disabled honest
deliveries and 24 attacked honest deliveries. Loss is 37 − 24 = 13. Team totals
are 54 and 28. Keep honest and team differences separate.

**Final 30 seconds:** Explain the broader finding and the data boundary.
Across the recorded sustained-three study, mean honest loss was 10.53 and only
18/36 cases were harmful. Local observations/history can support later detector
work; audit information stays separate. A learned detector and defense remain
pending.

## Video sequence

| Time | Content |
|---|---|
| 0:00–0:20 | Grid, symbols, local view and 58-value PPO input |
| 0:20–0:55 | Accelerated clean retrieval |
| 0:55–1:45 | Synchronised disabled/attacked comparison |
| 1:45–2:03 | Example loss and the full recorded aggregate |
| 2:03–2:21 | Real local record, separate audit information and CSV sample |
| 2:21–2:30 | Implemented components and pending work |

The MP4 is 10 frames/second. Playback is accelerated, not real-time.
A finished episode's final frame is held when needed. Counts remain actual
world-step counts rather than video-frame numbers.

## Why this particular example?

The deterministic selection rule considers only the sustained-three profile.
It selects the harmful case nearest the median positive loss and breaks ties
by numeric training seed, map seed and action seed. The selected case is
`sustained_3_policy-17_map-102_action-7`, with loss 13. This is explicitly an
**illustrative harmful case**, not a random or representative sample.

The complete study has 36 pairs: 18 harmful, six tied and 12 improved. Its mean
loss is 10.5277778. The original consistency requirement was **more than half**
the pairs harmed, so the setting failed that gate. No significance, held-out
robustness or successful defense is claimed. These research results date to
6 November 2026; the demo verification does not turn them into a new matrix.

## Included data and provenance

- `provenance.json`: chosen seeds, selection rule, environment/attack settings,
  source revision/hashes, archived log hashes, checkpoint/parameter hashes,
  aggregate results and verified step counts.
- `replay.json.gz`: all 1,101 audit snapshots per scenario, including reset.
  Each stores step, positions, carrying, remaining food, nest, both fields,
  delivery counts and completion state. Fields are rounded to five decimal
  places for display only. Physics and observation verification use full precision.
- `record_example.json`: an honest agent's actual pre-action local observation,
  reconstructed local history and outcome at transition 200. The attack event
  is a separately identified simulator-only audit example.
- `local_inputs_sample.csv`: four real agent rows at attacked transition 200,
  reconstructed from archived local observations using `LocalHistoryFeatures`.
  It contains 58 observation columns and 12 history columns only.
- `sample_schema.json`: row identities, time/scenario provenance and timing.
  Row order is agent_0 through agent_3. Identity/provenance is outside the CSV.
- `verification.json`: executed verification summary.

The small CSV is an inspection extract, **not** a new completed corpus export,
labelled detector dataset or replacement for historical exports. History uses
only information available before the current action. The existing corpus
exporter uses its documented 89-column schema; this teaching extract keeps
only the 70 local input columns. No privileged labels enter the input sample.

## Rebuild commands

Use the pinned training environment, Pillow and `imageio-ffmpeg==0.8.1`.
Preparation reads the existing artifacts without changing them. These commands
replace generated presentation files in this folder, not research artifacts.

```bash
python output/demo/demo.py prepare --source-root /path/to/main-checkout
python output/demo/demo.py video
PYTHONPATH=src python -m pytest tests/test_demo_presentation.py -q
```

## Troubleshooting

- **No checkpoint or Torch/SB3:** choose Saved replay. The MP4 also needs no ML stack.
- **Port occupied:** use `--port 8766` and open the matching address.
- **Font missing:** install DejaVu Sans or adjust the two font paths in the renderer.
- **Source/checkpoint mismatch:** do not bypass checks. Use the verified replay;
  deliberately regenerate and verify the demo against the intended source later.
- **Slow playback:** lower world steps/frame or use the MP4.
- **Changing modes pauses playback:** press Play again after loading or restarting.
- **No sound:** intentional; this version uses captions only.

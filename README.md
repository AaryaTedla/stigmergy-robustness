## Starting a coding task

For any task that creates, changes, tests, evaluates, or documents this capstone repository, start with:

Read and follow AGENTS.md, docs/CONTEXT.md, and .agents/skills/capstone-implementation/SKILL.md before working.

To continue your first-review implementation, add your name (for example, “I am Rohan. Continue my first-review milestone.”). Agents must follow the [team milestone and handoff plan](docs/FIRST_REVIEW_PLAN.md) and verify current progress before acting.

# Robust Stigmergic Coordination under Minority Pheromone Injection Attacks

This repository is the documentation-first foundation for a capstone on cooperative learned policies that coordinate through a shared pheromone field. It records the agreed research scope before implementation begins.

The project asks whether a lightweight defense based only on an agent's local pheromone history and its own task progress can improve cooperative learned-policy performance under minority pheromone-injection attacks, including attack and map conditions withheld during development, without materially reducing clean-task performance.

## Current status

[Compare the previous review with December’s development runs](output/demo/comparison/README.md)
in a synchronized viewer or [watch the 2 min 18 s video](output/demo/comparison/candidate_j_comparison.mp4).
Run `python3 output/demo/comparison/serve.py` and open [the local comparison](http://127.0.0.1:8766/).

The [medium practice and loop escape experiments](output/review2/candidate-j-promotion-and-escape/README.md)
improved seed 497 from zero to 14/24 shorter-route returns but left it
at 0/20 on distant routes. Seed 477 preserved full retrieval. A separate
one-step escape yielded zero extra deliveries over the handoff on 48
cases. Both changes remain experimental. Full labelled collection is pending.

The [checkpoint and repeat-search audit](output/review2/candidate-j-search-audit/README.md)
found that final seed 497 waited on 95.9% of clean decisions and never
saw food. On the 48 selected cases for 467 and 477, two prolonged loops
accounted for most lost repeat pickups. The audit leaves the five-policy
decision unchanged. Full labelled collection remains pending.

The [progress handoff confirmation](output/review2/candidate-j-progress-confirmation/README.md)
found +1.83 honest deliveries versus PPO on 120 new development cases
(95% interval −3.94 to +8.57). Only two of five policies improved.
Mean clean cost was 0.08. Seed 497 returned no food in clean evaluation.
The recovery gain did not replicate. Full labelled collection remains pending.

The [seed 427 replay and progress handoff](output/review2/candidate-j-repeat-trips/README.md)
traced the repeat-trip loss to long searches without another food sighting.
Letting PPO choose the route after an agent's first return recovered
17.36 mean honest deliveries versus undefended PPO on 120 reused cases.
The development screen passed, but the comparison with direct pickup
remains uncertain. Independent confirmation and full labelled collection
remain pending.

On five fresh PPO seeds and eight unused shorter-route development
layouts, direct pickup recovered 12.97 mean honest deliveries with a
clean cost of 0.45. The paired interval crossed zero. It gained 0.83
deliveries over the three-move escape and also had an interval spanning
zero. Seed 427 lost repeat pickups under both rules. Full labelled
collection remains pending.
[Independent direct-pickup confirmation](output/review2/candidate-j-pickup-confirmation/README.md)

Direct pickup cleared the five-policy development gate against
undefended PPO at 10.12 mean honest deliveries recovered. It gained
2.58 versus the three-move escape with an interval spanning zero.
The 2902 south-then-west probe still ended at one delivery. Full
labelled collection remains pending.
[Direct pickup and second-trip results](output/review2/candidate-j-direct-pickup/README.md)

The seed-317 one-move probes recovered a pickup and return in case
1902, raising honest deliveries from zero to six. In 2902, preserving
PPO's south move at decision 51 left the agent at one delivery.
Full labelled collection remains pending.
[One-move probe results](output/review2/candidate-j-seed-317-one-move-probes/README.md)

The seed-317 decision audit found that PPO sampled a move past
reachable food in case 1902. In case 2902, the timeout changed the
first differing post-delivery move despite identical local inputs
and PPO proposals. Full labelled collection remains pending.
[Visible-food and second-trip audit](output/review2/candidate-j-seed-317-retrieval-audit/README.md)

The three-move local search escape left both seed-317 failures in
place and recovered 19.13 more honest deliveries per case than the
cooldown on seed 337's archived panel. This is a development check.
Full labelled collection remains pending.
[Local escape results](output/review2/candidate-j-local-escape/README.md)

In seed 317's two cooldown failures, agents returned to the cell
they had just left in 163 of 165 initial-search pauses. Suppressing the
first redirect once recovered 52 honest deliveries on one case.
The other case stayed at one. Full labelled collection remains pending.
[Seed 317 path audit](output/review2/candidate-j-seed-317-paths/README.md)

The 32-step initial-search cooldown left seed 317's two failures
in place and increased seed 337's recorded recovery. On five fresh
policies and eight new shorter layouts it recovered 3.38 mean honest
deliveries with near-zero clean cost and fell short of the recovery
gate. Full labelled collection remains pending.
[Cooldown comparison](output/review2/candidate-j-initial-cooldown/README.md)

The exact-override audit found that seed 317 lost 142 repeated
pickups under the frozen alarm gate, while seed 337 gained 476.
Single-decision replays showed opposite effects across cases.
Full labelled collection remains pending.
[Override audit and next experiment](output/review2/candidate-j-override-audit/README.md)

On five fresh PPO seeds, the frozen alarm-gated timeout recovered
2.65 mean honest deliveries versus undefended PPO. The paired interval
spanned zero. Multi-step local trail features increased clean alarm
decisions at matched exposure coverage and left saturation alarms at
100%. Full labelled collection remains pending.
[Fresh-seed timeout and trail study](output/review2/candidate-j-alarm-gate-transfer/README.md)

On the same 195 matched families, before-pickup and after-delivery
timeout variants recovered 3.71 and 2.19 mean honest deliveries.
The alarm-gated rule recovered 5.49 with an interval spanning zero.
Search/carry thresholds preserved exposure coverage and left
legitimate saturation alarms unchanged. Full labelled collection
remains pending.
[Phase and alarm comparison](output/review2/candidate-j-timeout-phases/README.md)

The recovery audit traced seed 277's shorter-layout loss primarily
to fewer repeated pickups. Seed 297 supplied 616 of 966 net recovered
deliveries. A local progress requirement greatly reduced legitimate
trail alarms and missed many exposure periods. Full labelled
collection remains pending.
[Recovery and alarm audit](output/review2/candidate-j-recovery-alarm-audit/README.md)

The stricter initial-search timeout recovered 4.95 mean honest
deliveries across 195 matched families. Its paired interval spanned
zero and it fell short of the five-unit target. Full labelled
collection remains pending.
[Matched timeout comparison](output/review2/candidate-j-persistent-search-loop/README.md)

Five new mixed-curriculum policies passed the clean pickup and return
gates and beat their separately trained masked counterparts. The
existing label and leakage checks reproduced. The every-step strength
baseline still alarmed on all legitimate saturation decisions.
Full labelled collection remains pending.
[Independent clean comparison](output/review2/candidate-j-mixed-curriculum/README.md)

The mixed curriculum restored seed 207's pickup and return on all 44
development cases. Seed 217 cleared those rate checks and fell short of
the additional delivery safeguard.
[Mixed curriculum screen](output/review2/candidate-j-mixed-curriculum/README.md)

The timeout failure audit found that seed 207 reached no food view on
either development panel after its target-stage training stalled. Seed
217 lost pickups with the gentler timeout under the fixed perturbation
on both panels. Full labelled collection remains pending.
[Failure audit and next experiments](output/review2/candidate-j-timeout-failure-audit/README.md)

The gentler timeout fell short on eight fresh shorter layouts with five
new curriculum policies. It averaged 1.87 fewer honest deliveries under
the fixed perturbation. Seed 157's earlier clean penalty came mostly
from fewer pickups and fell from 7.40 to 0.25 on the shorter layouts.
Full labelled collection remains pending.
[Gentler timeout confirmation](output/review2/candidate-j-timeout-confirmation/README.md)

The gentler Candidate J timeout met the development targets across 100
matched cases. It recovered 8.32 honest deliveries under the fixed
perturbation and cost 1.13 clean deliveries on average. The original
eight-step timeout produced zero deliveries across all three conditions.
The subsequent fresh-panel result is reported above.
[Timeout recovery results](output/review2/candidate-j-timeout-recovery/README.md)

The motion-aligned detector pilot replayed 220 archived episodes at every
decision. Checking each step recovered coverage of 509 exposure periods
that the eight-step schedule skipped. Neither new detector reduced clean
alarm burden while preserving the fitted strength baseline's period
coverage. Full labelled collection remains pending.
[Motion-aligned detector results](output/review2/candidate-j-aligned-detector/README.md)

The multi-seed detector pilot checked 220 archived episodes across ten PPO
seeds, including 60 complete clean validation episodes. Weighted history
reduced false alarms relative to plain history at its frozen threshold.
At 98% matched recall, the visible-pheromone baseline raised fewer
alarms. No model cleared the pilot gate. Full labelled collection remains
pending.
[Multi-seed detector pilot](output/review2/candidate-j-multiseed-detector/README.md)

The local detector and retrieval audit replayed 306 complete archived
episodes and found that 50 team deliveries were reached in 68 of 100
perturbed runs versus all 100 disabled controls. History improved the
pilot detector modestly, but it still alarmed on 48.2% of clean validation
anchors across two complete episodes. The 16×16 clean transfer remains
supplemental. [Evaluation audit](output/review2/candidate-j-evaluation-audit/README.md)

Decision 0029 froze the 1% pre-action exposure rule and the 48/12/12
physical layout split. The labelled pilot verified 12 episodes and
576 windows, with zero positive labels in 1,136 benign crops and no
train/validation layout or exact-window overlap. Full development
collection can begin. Detector training and final evaluation are pending.
[Labelled pilot and reproduction](output/review2/candidate-j-labelled-pilot/README.md)

Candidate J’s exposure preflight verified decision-time observation parity
on 300 saved episodes and proposed the physical split later frozen in
Decision 0029. [Exposure and split preflight](output/review2/candidate-j-exposure-preflight/README.md)

The fixed simulator benchmark passed the delivery-harm gate for the frozen
curriculum policies. Mean honest delivery loss was 22.03 across 100 matched
families. Detector dataset preparation still requires validated labels and
grouped partitions. [Frozen benchmark results](output/review2/candidate-j-curriculum-benchmark/README.md)

Candidate J’s short-distance curriculum passed the clean development gates.
Full PPO rose from 84.58 to 96.74 deliveries on average. All five curriculum
policies picked up and delivered food in every sampled episode. Detector
dataset readiness requires the separate delivery-harm and label checks.
[Curriculum and dataset-readiness report](output/review2/candidate-j-curriculum/README.md)

Boundary-action masking fell short on the fresh Candidate J confirmation.
The mean gain was 13.76 deliveries, with improvement on two of five seeds
and an exploratory interval from −21.12 to +48.99. Detector data remains
pending. [Confirmation results](output/review2/candidate-j-boundary-confirmation/README.md)

The Candidate J boundary-action mask passed the clean development screen.
Full PPO averaged 69.42, 77.56, and 100.00 deliveries on seeds 67, 77,
and 97. The next decision uses fresh training seeds and unused layouts.
[Boundary screen and episode scores](output/review2/candidate-j-boundary-screen/README.md)

The Candidate J entropy screen recovered food search on seeds 67 and 77.
Both tested settings reduced seed 97's mean delivery by more than the
five-unit guard, so neither advanced. The next clean comparison is
boundary-action masking. See the [entropy screen and replay evidence](output/review2/candidate-j-entropy-screen/README.md).

The five-seed Candidate J budget comparison found a mean full PPO gain of
4.58 deliveries at 600k, with improvement on two of five seeds. Both the
budget-improvement and all-seed clean gates failed. The detector dataset
remains pending. See the [five-seed budget report](output/review2/candidate-j-multiseed-budget/README.md).

The 6 December Candidate J confirmation tested eight new physical layouts.
Full PPO beat masked PPO in four of five training seeds. The fixed sustained
setting averaged 11.49 fewer honest deliveries across 120 pairs, with a
median loss of 1.50 and an exploratory 95% interval from −1.89 to +23.55.
Both advancement gates failed, so the detector dataset remains pending.
See the [confirmation report and reproducible commands](output/review2/candidate-j-confirmation/README.md).

The tested grid simulator, parameter-shared PPO, bounded false-food injector,
local timeout baseline and Phase 2A/2B development logging pipeline are implemented.
Candidate J's three-seed clean benefit was independently reproduced on 6 November
2026 using six fresh training jobs. New, explicitly larger sustained injection
caused **10.53 mean honest deliveries of loss** over 36 matched groups, but only
18 groups lost food, so it **does not pass the declared consistency gate**.
The three original attack settings still have non-degrading mean losses; a new
local decoy route also failed to produce mean injection damage. All outcomes
are retained in the [attack follow-up report](output/review2/attack-followup/RESULTS.md)
and [diagnostic guide](docs/ATTACK_SIGNAL_DIAGNOSTICS.md). The 108 historical
calibration trajectories remain a development corpus, not a prepared detector
dataset. Exposure labels, final grouped partitions/windows, detector/learned
defense, intermittent attacks, required full baseline comparisons and held-out
robustness remain pending. Final Word records in [`docs/reference`](docs/reference/)
remain authoritative; [`docs/CONTEXT.md`](docs/CONTEXT.md) distinguishes fresh
checks from historical results.

### Integrated diagnostic status — 15 November 2026

The combined implementation passed **174 tests** on the pinned Python 3.12.14
stack in a fresh temporary environment. This is a fresh integration check, not a
rerun of the research matrices. The separately recorded 12 November delayed-200
replication used 60 matched groups / 180 episodes and found +0.17 mean honest
loss with 14/60 harmful groups. Do not pool it with the 6 November sustained
profiles or interpret visible exposure as reliable damage.

Two audit-only methods coexist: the simulator source-component attribution
from `0018-phase2b-mechanism-diagnostics-protocol.md`, and fixed-action shadow /
policy-response diagnostics from `0018-phase2b-persistent-signal-diagnostics.md`.
Those historical records independently used number 0018; cite their full
filenames and dates. Their measurements are distinct and neither supplies a
validated detector target or runtime input. Existing raw evidence, decision
filenames and source hashes are preserved. Labels, final splits/windows,
learned detection/mitigation and held-out evaluation remain pending.

## Watch the video or open the demo website

- **[Watch or download the 2½-minute demo video](output/demo/capstone_demo.mp4)** — silent, captioned, 1080p.
- **[Demo instructions and troubleshooting](output/demo/DEMO_GUIDE.md)** — colours, controls, setup and presentation walkthrough.

### Open the interactive website

From the repository root, run:

```bash
bash output/demo/launch_demo.sh
```

Keep that terminal open, then open **http://127.0.0.1:8765** in your browser.
The website runs locally on your computer. Start with **Saved replay (offline)**
and press **Play**. Use **Clean run** or **Matched comparison**, and adjust the
speed, pause or restart. **Load live PPO** runs the saved trained checkpoint
when the pinned training environment and checkpoint are available.

If the port is occupied:

```bash
bash output/demo/launch_demo.sh --port 8766
```

Then open **http://127.0.0.1:8766**. Stop the website with Ctrl+C in the terminal.
For another Python environment, set `DEMO_PYTHON=/path/to/python3.12` before
the launch command. See the guide for dependencies and checkpoint locations.

The video and replay files are included in `output/demo/`. Live execution uses
an existing checkpoint in the main project's artifacts folder. The selected
illustrative case loses 13 honest deliveries. The video also reports the full
recorded study's 10.53 mean loss and 18/36 harmful cases. Preparation verified
3,300 archived transitions and matching live PPO frames with unchanged
checkpoint hashes.

## Updated eight-agent review demo

Decision [0005](docs/decisions/0005-nest-anchored-home-review.md) corrects home
pheromone: empty agents deposit weakening trails when moving outside the nest;
stationary/blocked outside agents add none. Food deposition remains unchanged.
Use `configs/env/review-eight.json` (8×8, eight agents) and the unchanged
one-attacker config (12.5%). Previous two-agent results remain historical.

See [review slides, speaking notes and commands](docs/REVIEW_DEMO.md). The latest
verified Linux Python 3.12 run passed 83 tests, fresh 4,096-transition smoke and
300,032-transition training, checkpoint reload, 96 matched comparison episodes
and 16 frozen-policy sensitivity episodes within 162 seconds. Stochastic
clean/attacked mean team delivery was equal at 7.67; timeout variants delivered
zero and deterministic delivery remained zero. Input ablation improved sampled
retrieval slightly; useful pheromone coordination/robustness remain unproven.

```bash
python scripts/run_review_budget.py --output artifacts/review-eight-new
python scripts/review_evidence.py figures --root artifacts/review-eight-new
```

The runner applies a common 30-minute experiment budget. Output directories must
be new. Generated figures are in `artifacts/review-eight/figures/`; updated team
handbook is `output/pdf/capstone_implementation_handbook.pdf` (12 pages).
Artifacts are ignored by Git; share images separately. Running existing two-
agent configs now uses the corrected mechanics, and their old checkpoints are
incompatible. Older walkthrough results below describe historical runs.

## Shared PPO review pipeline

See [Shashannk's walkthrough](docs/SHASHANNK_FIRST_REVIEW.md) for the code reading order, Windows setup, config fields and measured results. Install `requirements-training.lock` for the optional CPU training stack and install the package editable. Then run:

```powershell
.\.venv\Scripts\python.exe -m stigmergy.cli debug-policy --output artifacts/local-debug-new
.\.venv\Scripts\python.exe -m stigmergy.cli train --policy-config configs/policy/review-smoke.json --output artifacts/ppo-smoke-new
```

Each output directory must be new. All agents use the same PPO actor/local value network on the existing local observation. The smoke budget is 4096 agent transitions; `configs/policy/development.json` provides the planned 300000-transition budget. The pinned training stack was verified on Windows Python 3.12.10; the declared Python 3.11 target still requires a recheck. Full-stack checks passed 61 tests. Two smoke runs matched exactly; deterministic diagnostic deliveries remained zero. A short run is pipeline evidence and does not establish useful coordination or robustness.

## Review 2 validation audit

The 2026-11-05 pinned Python 3.12.14 audit passed **162 tests**, versus the
unmodified Phase 2B baseline of 124. It includes the Phase 2A paired-config and
resume correction (Phase 2A independently passed 116 versus baseline 107),
strict local numeric/action/outcome validation, complete unique scenario
families and consistent manifest/split/index provenance. Small real frozen-PPO
rollouts passed through repeated corpus and CSV exports with unchanged
checkpoint bytes. Failure/interruption and fresh-output checks passed.

See [the audit record](docs/REVIEW2_AUDIT.md), [decision 0017](docs/decisions/0017-review2-provenance-validation.md)
and [the 12-page learning PDF](output/pdf/review2_implementation_learning_guide.pdf)
and [its source](docs/REVIEW2_IMPLEMENTATION_GUIDE.md).
The older handbook remains historical. New root manifests bind configuration/
source bytes and immutable child artifacts; unverifiable legacy resumes require
fresh output without modifying history. Original Candidate J checkpoints and
the complete generated corpus are absent here: their metrics remain previously
recorded, not independently rerun. The [slide update record and speaking notes](docs/REVIEW2_SLIDE_UPDATES.md)
now document the same 22-slide Canva deck updated and checked after reload on
5 November 2026, including Phase 2B progress and the reading guide's PPO paper.

## Phase 2A calibration (completed; Candidate J passed the clean gate)

The current eight-agent review checkpoint does not show beneficial pheromone use: clean and attacked delivery were equal, and a frozen-policy input ablation slightly improved sampled delivery. Before collecting attack or detector data, Phase 2A compares three larger/repeated-retrieval development environments and three PPO seeds against separately trained no-pheromone PPO baselines plus random actions. The baseline masks only food/home pheromone entries in copied policy batches during both training and evaluation; it does not alter simulator observations or mechanics.

The declared matrix, random baseline, reporting fields, and advancement gate are documented in [the Phase 2A guide](docs/PHASE2A_CALIBRATION.md) and [decision 0006](docs/decisions/0006-phase2a-calibration-contract.md). Earlier candidates had mixed paired results, but the capacity-only Candidate J follow-up passed the strict stochastic gate on seeds 7, 17 and 27: its full-minus-no-pheromone delivery was +31.25, +16.50 and +19.50, while it also beat random action in every pair. Candidate J is the clean-policy basis for Phase 2B planning; attack calibration, data splits, detector fitting and robustness claims still require their own documented Phase 2B protocol. See [decision 0012](docs/decisions/0012-phase2a-scout-follow-capacity.md).

```bash
python -m stigmergy.cli phase2a-calibrate --output artifacts/phase2a/calibration-run-001
```

If a process is interrupted after writing its manifest, resume only that exact
plan/output pair; completed PPO artifacts are reused and a partial job is
preserved in place:

```bash
python -m stigmergy.cli phase2a-calibrate --output artifacts/phase2a/calibration-run-001 --resume
```

The command is covered by the pinned audit suite; it does not select an environment automatically or generate the final dataset. The full historical training matrices were not rerun during this audit.

## Phase 2B attack calibration (completed; negative result)

Phase 2B's development-only calibrations freeze Candidate J's three
full PPO checkpoints and run matched clean, injection-disabled and bounded
persistent-attack episodes. They keep attacker identity and injected mass out
of policy-visible inputs and assign each complete policy/map/action family to
one group before any future detector windows. The 20-unit matrix produced a
mean honest-delivery injection loss of -2.17 units; a capacity-only 200-unit
immediate follow-up produced -0.42 units; and a 200-unit attack delayed until
transition 201 produced -2.25 units. None established consistent degradation,
so detector fitting, defense tuning and robustness claims remain unauthorized.

```bash
python -m stigmergy.cli phase2b-calibrate \
  --plan configs/phase2b/attack-calibration.json \
  --output artifacts/phase2b/attack-calibration-run-001

python -m stigmergy.cli phase2b-calibrate \
  --plan configs/phase2b/attack-calibration-persistent-200.json \
  --output artifacts/phase2b/attack-calibration-persistent-200-run-001

python -m stigmergy.cli phase2b-calibrate \
  --plan configs/phase2b/attack-calibration-persistent-delayed-200.json \
  --output artifacts/phase2b/attack-calibration-persistent-delayed-200-run-001
```

All three matrices are verified development-only calibrations. The command does
not select an environment automatically or generate a final dataset.

## Phase 2B development calibration corpus (completed; not detector data)

The corpus builder packages all three completed calibration matrices into 36
whole development groups and 108 episodes. Each episode has a
`model_observable` step file containing only local records and a separate
`audit` step file containing attack events, attacker identity and global
accounting. It has no temporal windows, train/validation/test partition,
detector labels, fitted detector or robustness claim.

```bash
python -m stigmergy.cli phase2b-build-corpus \
  --plan configs/phase2b/development-calibration-corpus.json \
  --output data/generated/phase2b-development-calibration-corpus-002
```

Use a new output directory each time. Generated corpus data is intentionally
local and ignored by Git; the plan, builder, tests and [decision 0016](docs/decisions/0016-phase2b-development-calibration-corpus.md)
are versioned.

### Inspectable agent-step CSV view

For spreadsheet or dataframe inspection, export only the corpus's local records
into one agent-step CSV. Each row represents one agent at one completed
environment transition. The generated schema separates safe local input columns
(58 observations plus 12 local-history features) from provenance and local
outcome columns. The export never reads the corpus audit tree, so attacker
identity, attack events, injected mass and global delivery cannot become CSV
features. This is still development-only data preparation: it does not create
detector labels, temporal windows, a train/validation/test split or a trained
model.

```bash
python -m stigmergy.cli phase2b-export-agent-steps \
  --corpus data/generated/phase2b-development-calibration-corpus-003 \
  --output data/generated/phase2b-agent-steps-001
```

See [the Phase 2B dataset roadmap](docs/PHASE2B_DATASET_ROADMAP.md) for the
literature delta, architecture diagram, data boundary and next milestones.

## Local-defense foundation

`LocalHistoryFeatures` converts one agent's observation and its own preceding action into 12 named, bounded history features. Construct one instance per agent, call `reset()` at each episode, and call `update(observation, previous_action)` for each new observation; use `None` for the initial observation. `LocalTimeoutDefense` wraps an already selected action and, after a configurable number of steps without pickup or delivery, uses only visible food/nest landmarks and the local boundary mask to redirect movement. Both are simulator-only rule-based components; they are not a detector, learned policy, or evidence of attack robustness.

After installing the pinned development dependencies below, run their focused unit checks with `python -m pytest -q tests/test_defense.py`. First-review integration passed 73 tests and two reproducible 48-episode comparisons on Windows Python 3.12.10. Full research baselines and held-out evaluation remain pending. See [Tusti's walkthrough](docs/TUSTI_FIRST_REVIEW.md) for the `compare-development` command.

## Attack and trajectory foundation

`AttackConfig` and `PersistentFalseFoodInjector` in `src/stigmergy/attacks.py` implement the review's persistent, nonnegative false-food deposits. The environment selects a fixed seeded compromised subset at reset; after legal movement and the ordinary pickup/delivery transition, it permits deposits only at those agents' actual occupied cells. Per-step/episode budgets and the same food-field cap constrain mass; requested, authorized, and applied mass are logged separately. Attacker IDs and logs remain simulator-only provenance and never enter observations or infos.

`python -m stigmergy.cli record-fixture` records a clearly labelled privileged scripted fixture to a fresh directory as `manifest.json` plus `steps.jsonl`. It supports `clean`, `injection_disabled`, and `attacked` scenarios sharing a seed and attack configuration. The output is for mechanics/provenance checks, not policy training, a baseline, or a robustness result. See [Rohan's walkthrough](docs/ROHAN_FIRST_REVIEW.md) and decision 0002 for usage and limitations.

## Run the first-review simulator

Validated on Python 3.11.16. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.lock
python -m pip install -e . --no-deps
python -m pytest -q
python -m stigmergy.cli demo --config configs/env/development.json --seed 7 --output artifacts/review-demo
```

Use a fresh output directory for each run. Open `artifacts/review-demo/snapshot.svg` in a browser to inspect the final grid and both pheromone fields; `summary.json` records configuration, seed, source revision, dirty-tree status, and food accounting. Use `configs/env/pilot.json` for the 16×16/eight-agent fixture. The demo follows scripted routes on explicit food cells; it is mechanics evidence, not a learned-policy result. See [Aarya's walkthrough](docs/AARYA_FIRST_REVIEW.md).

## Research scope

The planned application is simulated cooperative resource retrieval in a two-dimensional grid. Honest agents use food and home pheromone channels with local sensing. A small parameter-shared PPO policy is a required milestone; a rule-based policy is only a debugging tool and separately labelled baseline.

Compromised agents may inject bounded, nonnegative food pheromone only at reachable occupied cells. Persistent false deposition, decoy trails, and intermittent deposition are in scope. Trail erasure, negative deposits, privileged global writes, reward tampering, and policy modification are out of scope.

The candidate defense uses observable local field changes, revisitation, and the agent's own progress history. It must not use attacker identities, global resource locations, privileged labels, or a new direct communication channel. Required comparisons are undefended pheromone coordination, a separately trained no-pheromone policy, a local timeout heuristic, and a documented adaptation of cautionary pheromone.

Misleading pheromone, minority disruption, and cautionary-pheromone mitigation are already established in prior work. The proposed contribution is a reproducible learned-policy evaluation and local-defense study under controlled distribution shifts. Publication potential is conditional on the completed evidence.

## Planned setup contract

The initial implementation target is Python 3.11. The expected dependency categories are NumPy, PettingZoo, SuperSuit, Stable-Baselines3, PyTorch, scikit-learn, pandas, PyArrow, PyYAML, matplotlib, and pytest. Exact versions must be selected, tested, and pinned when implementation starts.

The JSON-configured `demo`, `record-fixture`, `debug-policy`, `train`, `phase2a-calibrate` and `compare-development` commands are implemented. The YAML-configured interfaces below describe future plans; use the JSON PPO commands above for the current pipeline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m stigmergy.cli demo --config configs/env/pilot.yaml
python -m stigmergy.cli train --config configs/env/pilot.yaml
python -m stigmergy.cli generate --manifest data/manifests/dev.json
python -m stigmergy.cli fit-detector --split train --validate val
python -m stigmergy.cli evaluate --manifest data/manifests/test.json
python -m stigmergy.cli report --run-dir artifacts/core_v1
python -m stigmergy.cli replay --episode data/sample/episode_000123
```

## Planned repository layout

```text
src/stigmergy/       environment, policies, attacks, defenses, data, evaluation
configs/             versioned environment, policy, attack, defense, and sweep settings
tests/               deterministic environment, interface, leakage, and comparison tests
data/sample/         small versioned example trajectories and manifests
artifacts/           ignored run outputs, checkpoints, plots, and reports
docs/                agent context, decision records, and canonical references
```

## Team ownership and roadmap

Initial ownership is Aarya: environment and pheromone mechanics; Shashannk: policies and training; Rohan: attacks and trajectory generation; Tusti: local defense and evaluation. Ownership and review rotate across the project so everyone implements, reviews, experiments, reads anchor papers, and writes.

| Phase | Timing | Required outcome |
| --- | --- | --- |
| Executable pilot | Weeks 1-8 | Simulator, trained shared policy, attacks, logging, local-defense pilot, and reproducible release; target completion in week 7, buffer in week 8 |
| Research refinement | Weeks 9-12 | Audited mechanics, stronger baselines, and a frozen evaluation protocol |
| Main experiments | Weeks 13-17 | Held-out evaluation, ablations, uncertainty estimates, and failure analysis |
| Publication and final release | Weeks 18-22 | Manuscript, reproducibility audit, and demonstration; primary submission target in weeks 20-22 |

## Working rules

Read [`AGENTS.md`](AGENTS.md), [`docs/CONTEXT.md`](docs/CONTEXT.md), and the relevant decision records before changing implementation or research claims. The repository-local implementation skill gives the same rules in an actionable workflow.

## Change history

See [`CHANGELOG.md`](CHANGELOG.md). Record verified implementation milestones and corrections there; do not describe planned work as completed.

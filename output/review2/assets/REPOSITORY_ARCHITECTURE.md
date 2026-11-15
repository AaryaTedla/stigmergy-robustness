# Review 2 repository architecture — 5 November 2026

Source checked against main `32996c8`. This is a conceptual workflow/data-flow
diagram, not a Python import graph. It replaces the earlier generated image for
presentation use without changing implementation, settings or research claims.

## Deliverables

- `review2-repository-architecture-v2.png`: 2400 × 1030 RGBA PNG, transparent
  outside component boxes; intended for the slide's white content area.
- `review2-repository-architecture-v2.svg`: editable vector source with exact
  labels and orthogonal arrows.
- `review2-repository-architecture-v2-preview.png`: separate white-background
  visual preview; the downloadable transparent PNG is the slide asset.
- `build_repository_architecture.cjs`: explained renderer using bundled Sharp.

## Source mapping and interpretation

| Component | Verified implementation |
|---|---|
| Configuration/orchestration | `src/stigmergy/cli.py`, versioned JSON plans/configs |
| Clean learning | `training.py:run_training`; `ppo_adapter.py:SharedGridVecEnv` batches coupled agent slots in one grid; shared actor/local critic, shared delivery reward |
| Input comparison | `observations.py:apply_observation_mode`; two separately trained policies, exactly 18 pheromone entries zeroed during both training and evaluation |
| Calibration | `calibration.py:run_phase2a_calibration` orchestrates training, random references and paired development reports; the drawing's vertical sequence describes the workflow, not a claim that masking occurs after training |
| Frozen rollout matrix | `phase2b.py:run_phase2b_attack_calibration` loads full-input checkpoints and runs matched clean/disabled/attacked stochastic triplets without parameter updates |
| Runtime controller | `evaluation.py:LocalPPOEpisodeController` sends only 58 local values to PPO; `defense.py` computes 12 separate history features and implements optional local timeout overrides |
| Timeout limitation | Only separate `compare-development` timeout variants use the heuristic; current Phase 2B triplets have no defense. The 12 features are not appended to PPO inputs |
| Environment/attack | `environment.py:ResourceRetrievalEnv.step` moves, resolves pickup/delivery, deposits, invokes `attacks.py:PersistentFalseFoodInjector`, clips and evaporates; no direct attack changes to observations, reward or model weights |
| Logs and metrics | `evaluation.py:rollout_comparison_episode` writes local and simulator metadata in separate fields; `phase2b.py` aggregates team/honest delivery and paired injection effects |
| Corpus | `phase2b_corpus.py:build_phase2b_calibration_corpus` validates whole scenario families and splits local/audit files physically; grouping is development-only, not final train/test partitioning |
| CSV | `phase2b_dataset.py:export_phase2b_agent_steps` reads only local step files; its 89 columns comprise 70 candidate local inputs, 10 provenance columns and 9 outcomes |
| Planned data and defense | `docs/PHASE2B_DATASET_ROADMAP.md`, decisions 0013–0017: revised declared attack calibration, validated residual-exposure labels, grouped final partitions before windows, detector/mitigation, required baselines and held-out tests |

The dashed audit branch is a future offline label-target dependency; it does
not enter the CSV feature export, runtime PPO or runtime detector. The CSV's
future preparation branch supplies local feature records. A final label
definition and loader do not exist yet. No effective attack or learned defense
is claimed by this diagram.

## Verification

Read source module headers and relevant implementations, CLI wiring and
decisions 0004/0013/0016/0017. Rendered and visually inspected the complete
diagram on white for text fit, arrow direction, filenames and separation of
implemented versus planned work. Checked alpha transparency and dimensions,
source filename existence and text bounds. No runtime tests or experiments
were rerun because simulator/policy/data code was not changed.

Place the asset at full content width below the slide's turquoise title rule,
preserving aspect ratio. At 1700 px width its height is about 730 px.

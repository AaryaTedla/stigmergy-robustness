# Changelog

This file records verified project changes. Planned work belongs in `docs/CONTEXT.md` and must not be recorded here as completed.

## Unreleased

### Candidate J review comparison — 2026-12-13

- Added a portable five-chapter viewer and a silent 1080p comparison
  video under `output/demo/comparison/`. Preserved the original demo.
- Verified the eight current trajectories against archived hashes and
  totals, checked the two original replays and tested navigation and
  playback. The shorter-route gain and the distant-route failure are
  both visible. The one-step escape tied the prior handoff in all 48 pairs.

### Candidate J medium practice and repeat escape — 2026-12-12

- Trained two bounded medium-promotion policies, verified eight checkpoint
  reloads and compared both schedules on 176 clean episodes. Seed 497
  improved on the shorter panel only. The working control stayed unchanged.
- Tested a separate local one-move escape in 48 matched development
  triplets. It tied progress handoff on deliveries. Confirmed 14 independent
  repeats across the two screens, verified the regenerated tables and
  passed all 267 pinned tests. No detector dataset was collected.
  [Results and reproduction](output/review2/candidate-j-promotion-and-escape/README.md)

### Candidate J clean search and repeat trips — 2026-12-12

- Replayed four clean checkpoints each for seeds 497 and 477 and all
  48 matched development families for 467 and 477. Recorded 600 distinct
  rollouts, 456 exact archived matches and 25 matching independent repeats.
- Documented seed 497's clean waiting behavior and the 87 lost repeat
  pickups across the selected perturbed pairs. Checked local stalls on
  clean and perturbed paths without changing policies or collecting labels.
  [Audit and reproduction](output/review2/candidate-j-search-audit/README.md).
  The pinned CPU suite passed all 260 tests.

### Candidate J independent progress handoff confirmation — 2026-12-12

- Trained five fresh mixed-curriculum policies under Decision 0052.
  Verified 20 checkpoint roundtrips, 1,080 matched episode records
  and 45 repeated records across the frozen controllers. All 255 tests passed.
- The handoff gained 1.83 deliveries versus PPO with 0.08 clean cost.
  Recovery remained uncertain against both references. Recorded the
  seed 497 clean failure and the largest repeat-trip losses.
  [Results and limitations](output/review2/candidate-j-progress-confirmation/README.md)

### Candidate J repeat searches and progress handoff — 2026-12-12

- Verified 216 archived seed-427 episodes and recorded movement logs,
  repeat searches and first changed decisions under Decision 0050.
- Scored 360 handoff episodes under Decision 0051 and verified all 24
  perturbed seed-427 handoff traces. Mean honest recovery was +17.36
  versus PPO with −0.025 clean cost on the reused development panel.
  Added recovery versus direct pickup remains uncertain.
- Verified 42 independently repeated episode rows and 252 tests.
  [Evidence and limitations](output/review2/candidate-j-repeat-trips/README.md)

### Candidate J independent direct-pickup confirmation — 2026-12-09

- Froze direct pickup and compared it with the three-move escape and
  undefended PPO on five new training seeds and eight unused physical
  layouts. Direct pickup recovered 12.97 mean honest deliveries at a
  clean cost of 0.45. Escape recovered 12.13 at a clean cost of 0.60.
  Both paired recovery intervals crossed zero.
- Direct pickup gained 0.83 deliveries and 91 repeat pickups over the
  escape. The head-to-head recovery interval crossed zero. Seed 427
  lost about 24 deliveries per case under either rule.
- Verified five checkpoint roundtrips, 1,080 episode keys, 360 paired
  contrasts, a 45-episode exact repeat and 247 passing tests. Full
  labelled collection and final evaluation remain pending.

### Candidate J direct pickup and second-trip probe — 2026-12-08

- Compared direct pickup and the three-move escape on the archived
  diagnostic and five-policy development panels. Direct pickup cleared
  the development gate versus undefended PPO at +10.12 deliveries.
  The head-to-head mean was +2.58 with a paired interval spanning zero.
- Preserved south and west at decisions 51 and 74 in the seed-317
  2902 probe. The second pickup remained absent.
- Verified 1,932 episode rows, 644 paired contrasts, both panel
  reruns and the repeated probe. All 247 tests passed. Full labelled
  collection remains pending.

### Candidate J seed 317 one-move probes — 2026-12-07

- Moved north on decision 82 in case 1902. Agent 2 picked up at 83,
  delivered at 94 and the honest episode total rose from zero to six.
- Preserved PPO's south move at decision 51 in case 2902. The
  second pickup remained absent and honest deliveries stayed at one.
- Verified four archived episodes, both exact forks and a byte-for-byte
  repeat. All 243 tests passed. Full labelled collection remains pending.

### Candidate J seed 317 retrieval-decision audit — 2026-12-07

- Verified the sampled west move past reachable food in case 1902
  and the south-to-east override at decision 51 in case 2902.
- Matched 12 archived episodes, exported 240 focused decisions and
  reproduced every evidence file independently. All 240 tests passed.
  Full labelled collection remains pending.

### Candidate J three-move local search escape — 2026-12-07

- Tested an opt-in local escape capped at three moves. Both seed-317
  failures stayed at zero and one honest deliveries. Seed 337 gained
  19.13 mean honest deliveries versus the cooldown at zero clean cost.
- Verified 246 archived references, 123 new escape episodes, an exact
  18-episode repeat and 238 passing tests. The panel is diagnostic.
  Full labelled collection remains pending.

### Candidate J seed 317 search-path audit — 2026-12-07

- Replayed 18 archived episodes on layout 30001. In the two failures,
  160 of 165 initial-search pauses reached no new cells and 163
  returned to the override departure cell.
- Skipping the first joint override once recovered 52 honest
  deliveries on action seed 1902. Action seed 2902 still delivered
  one unit. Added matched path plots and a proposed local escape.
- An independent replay reproduced every evidence file. The pinned
  suite passed 234 tests. Full labelled collection remains pending.

### Candidate J 32-step initial-search cooldown — 2026-12-07

- The two seed-317 failure cases remained at zero and one honest
  deliveries. Seed 337 gained 139 deliveries over the original gate.
- On five new policies and eight unused shorter-route layouts, the
  cooldown recovered 3.38 mean honest deliveries versus undefended
  PPO, with a paired 95% interval of [−1.14, +9.45] and a mean clean
  cost of −0.06. It fell short of the recovery gate.
- Verified 1,314 new episode keys, 594 contrasts, actual cooldown
  spacing, checkpoint fingerprints and two independently repeated
  families. All 233 tests passed. Full labelled collection pending.

### Candidate J exact timeout override audit — 2026-12-07

- Verified 234 archived perturbed episodes for seeds 317 and 337 and
  reconciled 39,690 exact overrides. The alarm gate changed repeated
  pickups by −142 and +476 and honest deliveries by −148 and +481.
- Replayed 97 single-decision suppression branches with matched
  prefixes. Effects varied by case. Four independent matched cases
  reproduced exactly. The pinned suite passed 231 tests.
- Recorded a longer initial-search cooldown as the next experiment.
  Full labelled collection remains pending.

### Candidate J alarm-gate transfer and multi-step trail calibration — 2026-12-07

- Evaluated the frozen gate and stricter timeout against undefended PPO
  on five fresh policy seeds and 195 matched development families. The
  gate recovered 2.65 honest deliveries with a paired 95% interval of
  [−4.02, +9.69] and fell short of the recovery gate.
- Tested one-, two-, four- and eight-step same-cell trail changes with
  local progress. Both feature candidates fell short of the alarm gate.
  At matched coverage the multi-step model flagged 160,513 clean
  decisions and all 15,763 legitimate saturation decisions.
- Verified 1,755 episode keys, 585 paired delivery contrasts, checkpoint
  roundtrips, an independently repeated 135-episode shard and a byte-for-byte
  detector repeat. The pinned suite passed 229 tests. Full labelled
  collection remains pending.

### Candidate J phase timeout and alarm calibration — 2026-12-07

- Compared phase-specific and alarm-gated timeouts on the same 195
  matched cases. The alarm-gated rule met the mean target and fell
  short of the recovery uncertainty gate.
- Calibrated search/carry thresholds at matched exposure coverage.
  Legitimate saturation alarms stayed at 15,763 in validation.
- Verified 1,755 new episodes, reproduced a 135-episode shard and
  the alarm results, and passed 226 tests.

### Candidate J recovery and legitimate-trail alarm audit — 2026-12-07

- Verified 351 perturbed trajectories and reconciled timeout recovery
  with honest pickups and unfinished trips for three policy seeds.
- Replayed 120 archived episodes at decision cadence to compare clean
  alarm burden and lost exposure coverage under local progress gates.
- Reproduced both result directories and passed 224 pinned tests.
  Full labelled collection remains pending.

### Candidate J persistent initial-search loop — 2026-12-07

- Compared three frozen controllers across 1,755 episodes and 195
  matched cases. The stricter rule recovered 4.95 honest deliveries
  with 0.10 mean clean cost and fell short of the recovery gate.
- Reproduced the 135-episode verification shard and passed all 224
  pinned tests. Full labelled collection remains pending.

### Candidate J independent mixed-curriculum clean comparison — 2026-12-07

- Verified five matched full and masked PPO pairs and reproduced 440
  clean episode evaluations. Each full policy passed the clean gate
  and scored above its masked counterpart on equal-band delivery.
- Repeated residual and benign label checks and verified the existing
  split windows. Reproduced the prior every-decision saturation alarms
  using the frozen strength detector.

### Candidate J mixed curriculum screen — 2026-12-07

- Reproduced two original PPO checkpoints and verified two mixed
  curriculum jobs. Mixed seed 207 restored pickup and return on all
  44 clean cases.
- Mixed seed 217 reached the pickup and return targets and fell
  short of the screen's delivery safeguard. Reproduced 332 clean
  episode scores and passed all 222 tests.

### Candidate J search and timeout failure audit — 2026-12-07

- Verified 440 development replays and matched 272 archived
  trajectories. Seed 207 showed no target-stage training pickups
  and remained almost entirely in the nest during clean replay.
- Seed 217's timeout loss persisted across both layout panels. Its
  shorter-panel loss came almost entirely from fewer pickups.
- Reproduced all aggregate evidence and passed 220 pinned tests.
  Recorded the proposed pre-dataset experiments and gates.

### Candidate J gentle timeout confirmation — 2026-12-07

- Trained five independent curriculum policies, verified their
  checkpoint roundtrips and scored 120 matched cases on eight
  unused shorter layouts.
- The gentler rule missed the recovery gate at −1.87 mean honest
  deliveries under perturbation. Seed 157's clean-loss replay
  attributed 139 of 148 fewer deliveries to fewer pickups.
- Reproduced fresh evidence and the per-case audit byte for byte.
  All 220 pinned tests passed. Full labelled collection stays pending.

### Candidate J timeout recovery pilot — 2026-12-07

- Verified 900 closed-loop episodes on 100 matched development families,
  including exact reproduction of the undefended benchmark trajectories.
- The original timeout produced zero deliveries. The conditional gentler
  timeout recovered 8.32 honest deliveries with an average 1.13 clean
  delivery cost and met the pooled development targets.
- Reproduced the full evidence and seed shards byte for byte and passed
  all 220 pinned tests. Full labelled collection remains pending.

### Candidate J motion-aligned detector pilot — 2026-12-07

- Replayed 220 archived episodes at every decision and compared local
  same-cell pheromone change, progress and scoring cadence.
- Neither candidate cleared the frozen false-alarm and coverage gate.
  All-step scoring exposed 509 additional periods to a query relative
  to eight-step scoring. Published matching-strength and benign controls.
- Reproduced all new aggregates and model parameters byte for byte.
  The original pilot's numerical outputs also reproduced. All 214
  pinned tests passed.

### Candidate J multi-seed detector pilot — 2026-12-07

- Verified 220 full archived episodes across ten frozen PPO seeds and
  compared detector variants at frozen thresholds and matched recall.
- None cleared the false-alarm reduction gate. At 98% matched anchor
  recall, weighted history produced 2,205 more clean alarms than the
  strength baseline. Reproduced all outputs and passed 207 tests.

### Candidate J detector and retrieval audit — 2026-12-07

- Compared local exposure baselines on the existing pilot and verified
  full retrieval, exposure and benign alarm summaries from 306 archived
  episodes across 102 matched families.
- Completed 40 clean 16×16 transfer episodes using five frozen policies.
  Documented paper evaluation, pilot dataset scope and reproduction.
- Reproduced the generated evidence byte for byte and passed 205 tests.

### Candidate J labelled exposure pilot — 2026-12-06

- Froze decision-time source exposure at 1% and the physical layout
  assignment at 48 train, 12 validation and 12 reserved final.
- Verified 12 episode replays and 576 causal windows. Measured zero
  positives in 1,136 benign crops and zero train/validation layout
  or exact input overlap. All 205 pinned tests passed.
- Reproduced all generated files byte for byte and cleared the gate
  for full development dataset collection.

### Candidate J dataset exposure preflight — 2026-12-06

- Replayed all 300 accepted benchmark traces and verified pre-action
  observation parity and terminal deliveries. Source attribution was
  present in all 100 perturbed episodes and zero of 200 control episodes.
- Drafted a physical-layout grouping for 48 training, 12 validation and
  12 reserved final layouts. Exposure cutoffs remain illustrative,
  pending the labelled pilot with benign controls.

### Frozen curriculum policy benchmark — 2026-12-06

- Reused the published fixed simulator benchmark with the five verified
  curriculum policies. Verified 300 episodes, 100 matched families,
  clean/disabled equality and saved policy hashes.
- The delivery-harm gate passed. Mean honest loss was 22.03 deliveries,
  with 62 harmed, 32 tied and 6 improved families.

### Candidate J short-distance curriculum — 2026-12-06

- Added near, medium and target training phases with transitions at episode
  boundaries. Verified 20 fresh checkpoints and 520 clean episodes across
  five previously unused distant layouts.
- The curriculum passed the clean gates. Rechecked the archived matched
  delivery-harm failure and reproduced decision-time and benign-control
  exposure fixtures. The pinned CPU suite passed 200 curriculum and existing tests.

### Candidate J boundary-action confirmation — 2026-12-06

- Trained 20 original and boundary-masked PPO policies on five fresh
  training seeds. Verified all 664 clean episode keys across eight
  unused development layouts. The pinned suite passed 195 tests.
- The confirmation fell short despite a positive mean delivery gain.
  Seed 127 registered pickups in eight sampled treated episodes and
  delivered zero food. The report preserves all per-seed comparisons.

### Candidate J boundary-action screen — 2026-12-06

- Added the opt-in local boundary-action mask for shared PPO and evaluated
  six freshly trained policies against six archived controls. Verified 432
  clean episodes and zero out-of-grid actions for the treated policies.
- The screen passed. Full-input policies recovered pickups in all sampled
  trials on seeds 67 and 77. Seed 97's mean increased by 21.97 deliveries.
  The pinned suite passed 192 tests.

### Candidate J clean entropy screen — 2026-12-06

- Added an opt-in entropy training and replay runner. Verified 12 fresh
  checkpoints, 648 screen episodes, and 40 replay episodes. The pinned CPU
  suite passed 189 tests.
- Both coefficients recovered pickups for seeds 67 and 77. Both fell
  short of the working-seed delivery guard. The report records the complete
  comparison and reproduction commands.

### Candidate J five-seed budget comparison — 2026-12-06

- Added the frozen 20-job training and scoring matrix with checkpoint
  provenance, paired analysis and a reproducible report.
- Verified 960 clean episodes across 12 fresh layouts. The full policy's
  +4.58 mean delivery gain and two positive seeds fell short of the budget
  gate. Seed 67 and seed 77 also failed the 600k comparison with masked PPO.
  The pinned suite passed 186 tests.

### Candidate J fresh-layout confirmation — 2026-12-06

- Added a physical-layout inventory and frozen panel allocation, clean
  comparison runner, matched confirmation runner, and archive analysis.
  Reserved layouts stayed outside confirmation.
- Verified 344 clean episodes, four new checkpoint roundtrips, 120 matched
  families and the historical sustained-three progress records. Both
  advancement gates failed. The report retains the complete results and
  reproduction commands.
- Verified the separate 96-episode seed-47 budget comparison. Full PPO
  completed 24 of 24 episodes at 600k versus 0 of 24 at 300k on that panel.
  The pinned full test suite passed 183 tests.

### Demo discovery instructions — 2026-11-16

- Added direct video links, local website launch commands and controls to the
  main README, with a short README inside output/demo. Checked linked files
  and launcher syntax.

### Verified short video and live demo — 2026-11-16

- Added a 150-second caption-only 1080p MP4 and localhost frozen-PPO viewer
  with clean/comparison modes, pause, restart, speed controls and saved replay.
- Verified 3,300 archived transitions and exact live-PPO parity; checkpoint
  and parameter hashes stayed unchanged. Included provenance and a four-row
  local-input inspection CSV with separate audit/schema information.
- Four focused tests passed; full pytest output reported 178 passed (wrapper
  returned 143 after completion). Decoded all 1,500 video frames without errors,
  inspected every section and exercised browser controls.
- Preserved the historical aggregate and negative findings; no new training,
  threat change, learned defense or final dataset claim.

### ESA materials checked against final main — 2026-11-15

- Audited the live 17-slide Canva deck, formal report and two-page study note
  against implementation revision f984363. Updated the latest 174-test check,
  separate 180-episode mechanism replication and audit-versus-label boundary.
- Corrected the report architecture footer while preserving the historical
  diagram. Rendered/inspected the 30-page report and two-page note; verified
  editable slide evidence and unchanged numerical chart caches/workbooks.
- No simulator code, settings, research runs or result values changed.
  See output/esa/FINAL_MAIN_AUDIT.md for evidence and remaining limitations.


### Combined diagnostic and Review 2 handoff — 2026-11-15

- Integrated the local signal/decoy runner, its tests and compact experiment
  evidence with the mechanism instrumentation already merged into main.
  Preserved both dated result sets and resolved only documentation conflicts.
- Fresh pinned Python 3.12.14 full suite: **174 passed in 57.87 seconds**;
  source/config parsing and archived episode/contrast row counts also passed.
  Tests include tiny PPO/checkpoint and repeatability checks; no research
  training or calibration matrix was rerun for this integration.
- Published the previously local Review 2 script, architecture assets and
  condensed-slide images. Historical 0018 records retain their distinct full
  filenames; README explains the numbering collision and audit boundaries.


### Replicated Phase 2B mechanism diagnostic - 2026-11-12

- Ran fresh delayed-200 bounded persistent calibration with 3 frozen Candidate
  J policies, 4 development maps and 5 predeclared action seeds: 60 groups and
  180 matched episodes. Mean paired injection loss was +0.17 honest food units
  (median 0; 14/60 harmful groups), so the effect remains small and mixed.
- Audit-only source attribution found honest exposure in all attacked episodes
  (mean 2,130.17 exposed agent-steps). No detector, defense, held-out split or
  robustness claim was added. Full suite: 164 passed in 32.86 seconds.

### Phase 2B false-food mechanism diagnostics - 2026-11-12

- Added decision 0018 and audit-only false-food source attribution. Applied
  attack mass now has a separate component array that follows the existing
  food-field clipping/evaporation convention without changing simulator fields
  or the 58-value PPO observation.
- Matched PPO rollout audit records now contain normalized local
  source-attribution views and honest exposure aggregates. The corpus rejects
  these fields if they appear in model-observable local records. No Candidate J
  experiment was rerun and no attack, detector, defense, split, or robustness
  claim was added.
- Focused environment/attack/Phase 2B/corpus checks passed 76 tests; the full
  pinned suite passed 164 tests in 32.76 seconds.

### Measured attack follow-up — 2026-11-06

- Added separate persistent-signal diagnostics and a preregistered local decoy
  movement experiment (decisions 0018/0019), preserving historical CLI/data
  contracts and simulator/PPO settings. Live inputs remain original local
  observations; shadow/provenance stay audit-only.
- Recreated all six Candidate J training jobs and reproduced prior clean means.
  Completed 432 matched evaluation episodes within the experiment budget.
  Sustained 3/step injection (cap 3,300) caused +10.53 mean honest loss, but only
  18/36 positive pairs; all consistency gates still fail. Retained all original
  negative means and failed decoy injection (−1.47), separating +15.03 worker cost.
- Baseline 162 tests; final 172 passed. Verified checkpoint hashes, matched
  controls, local action/RNG preservation, repeatability and partial-run status.
  Added inspected PNG/SVG plots, complete CSV summaries and a detailed report
  at `output/review2/attack-followup/RESULTS.md`. No learned-defense or held-out
  result is claimed; no slides, old scripts, commits or pushes were changed.


### Review 2 team rehearsal and study notes - 2026-11-05

- Inspected the current 21-slide Canva deck read-only and created a team script
  plus detailed slide-specific learning notes in Markdown and a separate
  32-page searchable PDF. Updated the speaker boundary to Tusti 1-6 / Rohan
  7-10 to match the live conceptual slide and scope placement; retained the
  agreed mixed Shashannk/Aarya implementation handoffs.
- Verified all 21 script sections, 2,192 spoken words, result/count arithmetic,
  23 PDF bookmarks and linked contents. Rendered and inspected every final
  page, with no out-of-bounds text. Preserved historical/verified/pending
  distinctions and the older handbook; no Canva or runtime changes.

### Repository-grounded Review 2 architecture asset - 2026-11-05

- Rebuilt the slide diagram from verified training, adapter, calibration,
  evaluation, simulator/injector and corpus/CSV source flows. Separated PPO's
  58 inputs from 12 logged history features and qualified the optional timeout.
- Added a minimal transparent PNG, editable SVG, explained renderer and source
  map under `output/review2/assets/`. Inspected labels/connections and checked
  image transparency, bounds and filenames; no runtime behavior or experiment
  result changed. Planned labels/splits/learned defense remain clearly pending.

### Review 2 live Canva presentation follow-through - 2026-11-05

- Applied the prepared Phase 2B updates to the same 22-slide Canva design:
  calibration losses, separated corpus/CSV counts and pending labels/detector
  work; preserved recorded Candidate J results and original visual style.
- Added the reading guide's original PPO paper, avoided seven duplicate
  references and verified publication metadata. Kept the broader survey open.
- Inspected all slides and verified nonempty speaking notes and edited content
  after reload; fixed typography, diagram overlap and reference fit. Saved
  verification screenshots locally. No runtime changes or new experiments.

### Review 2 learning guide and slide handoff - 2026-11-05

- Added a separately named 12-page searchable implementation learning PDF,
  its Markdown source and documented renderer. Verified 12 bookmarks and
  11 internal contents links; all twelve pages were rendered and inspected.
  Preserved the older handbook and recorded the audited code revisions.
- Prepared exact replacement content/speaker notes for the existing 22-slide
  Canva design, including Phase 2B's recorded negative results and development
  data work. No live Canva edit or current-deck verification was possible:
  browser and connected document access remain unavailable.


### Review 2 Phase 2B data-validation correction - 2026-11-05

- Inherited Phase 2A paired-setting/resume validation. Enforced complete unique
  clean/disabled/attacked families and matching manifest/split/index provenance.
  Local records now reject unknown/audit fields, non-finite values, malformed
  shapes, invalid actions and non-Boolean outcomes before completed data status.
- Pinned Python 3.12.14 baseline 124 / final 162 tests passed, with package
  consistency. A tiny real frozen-PPO calibration passed repeated corpus/CSV
  integration without modifying checkpoint bytes; failure/interruption status,
  output immutability and repeatability passed. No J training matrix was rerun.
- Historical negative attack findings and generated-data counts remain reported
  evidence because their raw artifacts are absent from this checkout. No threat,
  simulator/PPO settings, final splits, labels, detector or defense were added.


### Review 2 Phase 2A validation correction - 2026-11-05

- Enforced equal full/no-pheromone settings and maps; current versioned pairs
  remain unchanged. New roots bind referenced config/source bytes and completed
  checkpoint/manifest/summary hashes. Resume rejects changed, malformed or
  unverifiable cached evidence before modifying its root manifest. Historical
  artifacts remain untouched; legacy roots without hashes require fresh output.
- Pinned Python 3.12.14 baseline: 107 passed; final: 116 passed. Fresh
  4,096-transition integration smoke passed finite/update/reload checks.
  Two-agent diagnostics: deterministic 0 before/after, stochastic 1.75 to 4.00.
  Original Candidate J results remain previously recorded, not rerun.
- Added decision 0017 and the branch audit record; no simulator, PPO settings,
  attack, split, detector or evaluation behavior changed.

### Phase 2B inspectable agent-step dataset view - 2026-11-02

- Added `phase2b-export-agent-steps`, a fail-closed exporter that flattens an
  existing completed development corpus into one row per agent per environment
  transition. Its schema separates 58 local-observation and 12 local-history
  input columns from group/scenario provenance and local outcomes; it never
  reads the simulator-only audit tree and rejects leaked attack metadata.
- Exported the fresh corpus into 412,016 agent-step rows from 103,004
  environment steps, 108 episodes and 36 intact development groups. Focused
  exporter/corpus/Phase 2B/attack tests passed 28 cases. The view has no
  temporal windows, train/validation/test split, detector labels, fitted model
  or robustness claim.

### Phase 2B development calibration corpus - 2026-11-01

- Decision 0016 added `phase2b-build-corpus` and a versioned plan that packages
  all three completed Phase 2B calibrations without selecting a favourable
  attack result. It writes local policy-visible records and simulator-only audit
  records to separate trees and fails closed on incomplete groups or leaked
  attack fields.
- Built the fresh local corpus with 36 intact development groups and 108
  episodes, three scenarios per group. It has 108 model-observable and 108
  audit step files; boundary inspection found zero simulator-only attack fields
  in model-observable records. No temporal windows, train/validation/test split,
  detector, defense, final dataset claim or robustness result was created.
  Focused corpus tests passed 3 cases, focused corpus/Phase 2B/attack checks
  passed 26 cases, and the complete suite passed 122.

### Phase 2B delayed persistent-attack follow-up - 2026-11-01

- Decision 0015 added a separately configured `start_step` to the bounded
  persistent injector. The delayed plan retains the 200-unit cap, one-of-four
  episode-fixed attacker, local occupied-cell placement, frozen Candidate J
  policies, maps and matched controls, while leaving the first 200 transitions
  untouched and permitting the first deposit on transition 201.
- The new 36-episode matrix applied all 200 units in every attacked episode
  but still did not establish consistent degradation: mean paired honest
  injection loss was -2.25 units, with one positive, six zero and five
  negative groups. Focused attack/Phase 2B checks passed 23 cases and the
  complete suite passed 119. This is a third negative development calibration;
  no detector, defense, final dataset, held-out evaluation or robustness claim
  was created.

### Phase 2B bounded-duration follow-up - 2026-11-01

- Decision 0014 changed only the bounded persistent attack's episode budget
  from 20 to 200 units, extending its possible active duration from roughly
  20 to 200 steps of Candidate J's 1,100-step horizon. The same three frozen
  policies, four maps, action seed, one-of-four attacker, local placement and
  matched controls were retained.
- The fresh 36-episode matrix applied all 200 units in every attacked episode
  but still did not establish consistent degradation: mean paired honest
  injection loss was -0.42 units, with two positive, five zero and five
  negative groups. Preserve both negative calibrations; no detector, defense,
  dataset, held-out evaluation or robustness claim was created. Focused tests
  passed 7 cases and the complete suite passed 114 tests.

### Phase 2B initial persistent-attack calibration - 2026-11-01

- Added the `phase2b-calibrate` command and a versioned Candidate J plan. It
  validates three frozen full-input checkpoints before running only matched
  stochastic clean, injection-disabled and bounded persistent-attack rollouts.
  It records local trajectories separately from simulator-only attack metadata
  and creates whole-group split manifests before any future temporal windows.
- Completed the 36-episode development calibration: three Candidate J policies
  × four diagnostic maps × one action seed × three scenarios. Every attacked
  episode applied the declared 20.0-unit budget, clean and disabled local
  records matched, and disabled/attacked controls selected the same agent.
  Mean paired honest-delivery injection loss was -2.17 units (eight zero,
  one positive and three negative groups), so this persistent setting did not
  establish attack degradation. No detector, defense, trajectory dataset,
  held-out evaluation or robustness claim was created. The complete suite
  passed 113 tests.

### Phase 2A clean-gate advancement - 2026-11-01

- Added the local-only frozen-policy action-sensitivity diagnostic and ran it
  on Candidate G's three full checkpoints. Masking only locally observed food
  and home pheromone changed the stochastic action distribution by mean total
  variation 0.272/0.187/0.230 and changed the most likely action on
  25.1%/19.9%/18.7% of visible observations (seeds 7/17/27). This is input
  sensitivity evidence, not proof of coordination or a detector feature.
- Completed decision 0012's predeclared Candidate J capacity-only validation:
  it retained Candidate G's long scout-and-follow task and changed only food
  capacity from 30 to 50 units per adjacent patch. Six fresh 300,000-transition
  PPO jobs and three random references completed under pinned Linux Python
  3.12.14. Full-minus-no-pheromone stochastic delivery was
  +31.25/+16.50/+19.50, while full-minus-random was +97.00/+78.25/+97.75.
  Candidate J passed the strict three-seed mechanical development gate.
- A timeout-interrupted invocation was preserved and the plan-identical resume
  generated fresh `-resume-1` outputs without overwriting partial artifacts.
  Root manifests, six PPO rows, three random rows and three paired rows were
  inspected. The complete suite passed 107 tests. Candidate J now supports
  Phase 2B planning; attack, detector, dataset and held-out robustness claims
  remain unimplemented until their Phase 2B protocol is declared.

### Phase 2A calibration completion and safe resume - 2026-10-31

- Completed the fixed development-only calibration matrix on Linux Python
  3.12.14: 18 clean shared-PPO runs across three eight-agent candidates, three
  seeds and full/no-pheromone observation modes, plus nine seeded random-action
  references. The no-pheromone model is separately trained with the same
  58-value shape and zeros only copied food/home input entries; simulator
  mechanics and diagnostics remain unchanged.
- All candidates failed the strict all-three-seed advancement gate. Stochastic
  full-minus-no-pheromone delivery was A: +2.50/-12.00/+1.75, B:
  +8.50/-1.75/+2.75 and C: +6.75/0.00/-0.25 (seeds 7/17/27). These mixed,
  development-only outcomes do not establish useful pheromone coordination;
  they block attack calibration, detector/dataset generation and robustness
  claims pending a follow-up decision record.
- Added a plan-validated `phase2a-calibrate --resume` path. It reuses only
  manifest-recorded jobs, preserves an interrupted training directory and
  writes a fresh `-resume-N` sibling, while replacing only derived aggregate
  CSV reports on recovery. Focused calibration/observation/training tests (24)
  and the complete Python 3.12 suite (95) passed.
- Tried two simpler Phase 2A maps after decision 0007: a 10×10 grid with eight
  food units per food cell and a 12×12 grid with ten. The complete follow-up
  has 12 PPO runs and six random references. Both maps beat random actions but
  failed the same three-seed full-versus-no-pheromone rule: D was -0.25/+2.00/
  0.00 and E was +2.75/+5.00/-0.50 across seeds 7/17/27. Phase 2B is still
  blocked; no attack, detector, or dataset work was started. Configuration
  checks and the complete Python 3.12 suite passed 96 tests before the run.
- Added `output/pdf/PHASE2A_WHY_NOT_WORKING.pdf`, a plain-language explanation
  of why the clean pheromone benefit is not yet reliable. It separates verified
  results from likely causes, explains why the current evidence blocks Phase 2B,
  and does not claim that the simulator or PPO pipeline is broken.
- Completed decision 0008's one-variable slow-evaporation follow-up: Candidate
  F kept Candidate E's map and training setup but changed evaporation from 0.10
  to 0.02. Local-only exposure reports showed that stochastic food pheromone
  was visible more often (55.54/39.14/49.32% for seeds 7/17/27, versus
  34.24/28.95/37.00% in Candidate E). The complete matrix of six PPO runs and
  three random references still failed the gate: full-minus-no-pheromone
  delivery was +2.75/+4.00/-1.25. Candidate F beat random actions but lost the
  fair no-pheromone comparison on seed 27. Phase 2B remains blocked. Exposure
  and plan tests plus the complete Python 3.12 suite passed 99 tests before
  the completed run; manifests and negative results are preserved.
- Added the `distant_cluster` food-layout option, which preserves two local
  food cells but places them adjacent and far from the nest using only reset
  RNG. Explicit fixture positions still override it. Candidate G used that
  layout with four agents, 30 food units per cell, 2% evaporation and a
  1,100-step horizon. Its six PPO runs and three random references made it the
  closest clean result: full-minus-no-pheromone delivery was 0.00/+8.75/+5.75,
  with full PPO faster on every seed. The seed-7 maximum-delivery tie fails the
  predeclared strict gate, so Phase 2B remains blocked.
- Completed a fresh Candidate H validation with only the scout-and-follow
  horizon reduced from 1,100 to 700. It failed rather than converting the speed
  signal into stable delivery: full-minus-no-pheromone delivery was
  -51.50/-42.75/+5.50, and full PPO scored zero on seeds 7 and 17. The shorter
  deadline is not a usable environment at the existing 300,000-transition
  budget. Focused layout/plan checks and the complete pinned Python 3.12 suite
  passed 103 tests before this completed matrix; Phase 2B did not start.
- Completed Candidate I, which repeated Candidate H exactly while doubling both
  PPO modes' training budget to 600,000 agent transitions. It did not repair
  full-input learning: full-minus-no-pheromone delivery was -50.75/-39.25/
  -5.25, so full PPO lost on every seed. The short-horizon scout-and-follow
  configuration is rejected at both tested budgets. The complete Python 3.12
  suite passed 104 tests before the completed matrix; Phase 2B remains blocked.

### Nest-anchored eight-agent review verification - 2026-10-09

- Decision 0005 supersedes ordinary empty-agent home deposition. Per-agent
  successful outside movement counters reset on nest visits; empty moving
  outside deposits are `deposit * home_decay**counter` with default .95.
  Empty agents inside deposit normally; stationary/blocked outside agents do
  not deposit home. Carrying food deposition, step ordering, clipping,
  evaporation, observation shape, reward and attack capability remain unchanged.
- New explicit 8×8/eight-agent config and three-action-seed comparison config
  retain old two-agent configurations. Disabled/attacked runs select one
  productive attacker (12.5%). Saved historical artifacts remain untouched;
  running an old config now uses the NEW mechanics, and old checkpoints are
  rejected by source-hash validation.
- Pinned Linux Python 3.12.14 passed 83 tests and package compatibility checks.
  Tests cover outbound amounts, counter/nest/episode reset, stationary/blocked
  deposits, unchanged food, shared reward, conservation, local observations,
  attack accounting, ablation channel boundaries and incomplete training on
  interruption. Repeated scripted fixtures and matched controls passed.
- Fresh seed-7 smoke: 4,096 agent transitions, stochastic mean 6.25 to 6.00,
  deterministic zero. Fresh main training: requested 300,000, actual 300,032
  transitions (37,504 world steps); checkpoint finite/update/reload checks
  passed. Four-map/action-seed-7 stochastic mean 6.25 to 7.00; deterministic
  zero. Do not confuse that four-episode diagnostic with the 12-episode mean.
- Six matched scenarios: 96 episodes on development maps 100–103, stochastic
  action seeds 7/8/9 and deduplicated deterministic seeds. Stochastic team
  clean/disabled/attacked means all 7.6667; every timeout variant zero. Honest
  disabled 6.4167 versus attacked 6.5833, mean injection loss -.1667 and timeout
  gain -6.5833. Deterministic delivery remained zero in all six scenarios.
  Recovery undefined in 15/16 groups; one positive-loss group has recovery -6.
  Clean/disabled local hashes match, selected subsets match and checkpoint
  parameters remain unchanged. No harmful mean team disruption is established.
- Separate frozen-policy clean input ablation: 16 episodes, stochastic full
  mean 7.6667 versus zeroed 8.0000; same-observation action differences 21.11%
  stochastic / 49.75% deterministic. Stochastic paired-trajectory action changes
  51.26% over overlapping steps. Both deterministic delivery means zero. This
  measures input sensitivity, not beneficial trail use or the required trained
  no-pheromone baseline. One training seed/development maps remain limitations.
- All experiment stages completed in 161.5 seconds under a common 1,800-second
  deadline; source hashes/configs/seeds/provenance and budget are in ignored
  `artifacts/review-eight/`. Actual scripted states at 0/10/20/final=23 for
  clean/disabled/attacked delivered eight units; repeats match exactly.
  Two-agent new-mechanics waiting diagnostic decays .66158 at step 56 to
  .02044 at step 89 (×.9 per wait), replacing the former 8.7 hotspot.
- New readable state PNGs, training/delivery histories, team/honest episode
  plots, injection-mass/observation-change curves and sensitivity plots have
  been inspected. Observation changes are not detector scores or confirmed
  harmful exposure. [Review guide](docs/REVIEW_DEMO.md) supplies two-slide text,
  speaking notes and Linux/Windows commands. The updated searchable handbook
  retains exactly 12 pages with linked contents/bookmarks; all pages rendered
  and inspected, with no page-bound violations. Source revision is `76970cc`
  plus verified working-tree changes; commits/pushes are left to the user.
- Longer/multiple-seed reliable policies, learned detector/score mitigation,
  decoy/intermittent attacks, grouped datasets, trained no-pheromone/cautionary
  baselines and final held-out robustness evaluation remain future work.


### Concise handbook correction - 2026-10-08

- Replaced the initial 65-page handbook with the requested 12-page team edition, retaining the project idea, environment/PPO/attack/timeout flow, source-file roles, actual screenshots, measured outcomes, commands and two-slide review notes.
- Verified all 12 rendered pages, searchable text, linked contents, bookmarks and page bounds. Reused measured evidence; no experiment or implementation behavior changed.

### Implementation handbook PDF - 2026-10-08

- Added `output/pdf/capstone_implementation_handbook.pdf`: a 65-page team handbook covering the project idea, current source/configuration/test inventory, execution/PPO/attack/timeout flows, actual screenshots, measured development results, operating commands and review preparation.
- Checked current source hashes against the saved training manifest and reused the recorded 73-test, 4096-transition and 48-episode evidence. Preserved zero/negative outcomes and separated planned detector/baseline/held-out work from implemented behavior; resolved the external DQN/source-trust note's disagreement with the repository.
- Verified searchable text, clickable contents, 39 chapter bookmarks and page bounds; rendered and visually inspected all pages. No simulator/policy/attack/defense/evaluation behavior changed, and no expensive experiment was rerun for document authoring.

### Linux review verification — 2026-10-08

- Verified the unchanged pinned training stack on Linux Python 3.12.14: dependency consistency and 73 tests passed. Python 3.11 core checks passed 50 tests with two optional-stack skips; full training-lock installation failed because the contourpy pin requires Python >=3.12.
- Fresh smoke training and 48-episode comparisons reproduced the documented zero/negative results, parameter/reload checks, and unchanged checkpoint. Scripted fixture controls and 20-unit injection accounting passed. Generated actual-state PNGs, measured charts, run instructions and two-slide explanations in ignored `artifacts/review-current/`; no capture source tool or mechanics change was added.

### Tusti development defense integration - 2026-10-08

- Added frozen shared-PPO evaluation with local history/timeout, six matched development scenarios, separated local/simulator logs, honest accounting, paired metrics and PNG/SVG plots; documented in decision 0004 and Tusti's walkthrough.
- Windows Python 3.12.10 passed 73 tests. Two 48-episode runs matched 104 reproducible files excluding timings. Checkpoint integrity, local control equality, bounded injection and failure preservation passed.
- Preserved negative results: stochastic team deliveries fell from 3.75 to zero with timeout; honest timeout gain was -2, injection loss was zero and all recovery ratios were undefined. Deterministic deliveries remained zero. Attacked episodes applied 20 units and changed local trajectories.
- N=2/k=1 is 50%, with one short training seed and development maps only. Python 3.11, pheromone reliance, minority pilot, full required baselines, detector and held-out evaluation remain pending. No robustness claim follows.

### Shashannk shared PPO review pipeline — 2026-10-08

- Added a local-observation debugging controller, fixed-lifecycle PettingZoo-to-SB3 adapter, shared CPU PPO training, JSON smoke/development configs, lazy CLI commands, pinned training dependencies and teammate walkthrough (decision 0003).
- Preserved the existing 58-value local observation, five actions and unmodified team delivery reward. Adapter checks cover simultaneous reset, terminal copies and horizon bootstrapping; no global critic, identity inputs or reward shaping was added.
- Windows CPython 3.12.10 with SB3 2.7.1/torch 2.5.1+cpu passed 61 tests, editable install and dependency consistency checks. Two seed-7 smoke runs executed 4096 agent transitions (2048 world steps), changed finite parameters, passed reload and matched summaries/parameter hashes exactly. Development stochastic mean deliveries changed from 1.75 to 3.75; deterministic mean remained zero and no diagnostic episode completed.
- Python 3.11 revalidation, the 300000-transition budget, curriculum progression, multiple training seeds, trail-reliance checks and research comparisons remain pending. The observed small development change does not establish useful learned coordination or robustness. SB3 2.4.1 was rejected by dependency resolution because it requires NumPy below 2; simulator pins were preserved.

### Rohan attack and trajectory foundation — 2026-10-08

- Added one persistent false-food attack mode with seeded episode-fixed compromised agents, occupied-cell-only nonnegative deposits, global per-step and per-episode applied-mass budgets, common food-field cap/evaporation, and separate requested/authorized/applied mass accounting. The injector never changes actions, rewards, observations, or infos.
- Added paired clean, injection-disabled, and attacked scenario configuration, JSONL trajectory recording, and a scripted review fixture command. Attack IDs/events stay under simulator-only metadata; only local observations and normal environment transition data appear in the policy-visible record.
- Added decision 0002, a review walkthrough, a review attack config, and focused checks. With locked dependencies on CPython 3.14.4, all 46 tests passed. Seed-7 clean, disabled, and attacked scripted fixtures each delivered eight units in 89 steps; clean and disabled policy-visible records matched, while the attack applied its configured 20-unit episode budget.
- This is mechanics/provenance evidence only. The repository target is CPython 3.11 and still needs a fresh run there. There is no PPO-generated trajectory, learned-policy attack result, detector comparison, data split, or decoy/intermittent implementation.

### Tusti local-defense foundation — 2026-10-08

- Added `src/stigmergy/defense.py` with 12 agent-local temporal features derived from the documented observation and own action/progress history, plus a deterministic patience/timeout baseline using local food/nest/boundary cues.
- Added focused tests for feature bounds and order, pheromone deltas, inferred revisitation, episode reset, timeout behavior, progress reset, local goal selection, and invalid inputs. Eight tests passed on Python 3.12 using an isolated import of the defense module. The full environment suite did not run because the interpreter lacks the pinned Gymnasium/PettingZoo dependencies; the repository targets Python 3.11.
- Corrected both progress timers so the initial observation is not counted as an elapsed no-progress step. The eight focused checks passed again, including initial-state timing; syntax compilation and whitespace checks passed. Full-suite execution remains blocked by missing dependencies and unavailable package network access.
- This verifies only the local component interface. PPO policy integration, attack/trajectory comparisons, plots, and the complete Tusti review milestone remain pending.

### Coding guidance

- Added `docs/FIRST_REVIEW_PLAN.md` and links from agent instructions, context, and README so a startup instruction plus teammate name selects the corresponding milestone, checks dependencies, and stops at the user's commit/merge checkpoint. Documentation-only change; links and whitespace checked.

- Added repository-wide requirements in `AGENTS.md` for explanatory code-file headers, important function/class documentation, non-obvious reasoning comments, and synchronized explanations. Documentation-only change; verified with `git diff --check`.

### Added

- Documentation-only repository bootstrap with agent instructions, canonical context, a decision-record template, and the finalized capstone documents.

### Verified state

- The repository intentionally contains no simulator, policy-training code, attack generator, dataset generator, or defense implementation.

## 2026-10-07 — Aarya clean simulator milestone

- Added the PettingZoo parallel grid simulator, bounded food/home pheromone deposits and evaporation, local observations, seeded maps/contention, pickup/delivery and episode lifecycle.
- Recorded mechanics in decision 0001; added development/pilot JSON configurations, pinned runtime/test dependencies, explanatory module docstrings, a scripted demo with SVG and provenance summary, and a review walkthrough.
- Verified on Python 3.11.16: editable installation and 27 pytest cases passed, including the PettingZoo parallel API check and repeated seeded demo outputs. Seed 7 fixtures delivered eight units in 89 development steps and 55 pilot steps. Validation was on uncommitted changes based on `3c7cc20`.
- Corrected current-state documentation to reflect the simulator. PPO, attacks, datasets, defenses, diffusion, and research comparisons remain incomplete; team review pending. The original bootstrap entry above describes the historical documentation-only state.

# Project Context

## Short demo verified on 16 November 2026

Created `output/demo/capstone_demo.mp4` (150 seconds, 1080p, silent captions),
a shared-renderer localhost PPO viewer and an offline replay fallback. The
fixed median-positive selection chose sustained-three policy 17/map 102/action
7: 37 disabled versus 24 attacked honest deliveries. All 3,300 archived steps
were checked against the simulator, and live frozen PPO matched all 3,300
frames exactly. Checkpoint and parameter hashes were unchanged. The video
retains the full 10.53 mean loss and 18/36 harmful-case limitation. Four focused
tests passed with exit 0; the full suite printed 178 passed in 90.47 seconds
but its process wrapper returned 143 after the summary. Full MP4 decode and
visual samples passed. The small CSV is a reconstructed local inspection
extract, not a finalized corpus or detector dataset. No mechanics, training,
attack settings, Canva content or research conclusions changed. See the demo
guide and verification.json for evidence and runtime requirements.

## Purpose and authority

This is the agent-readable source of truth for the capstone. It consolidates the finalized documents while preserving the difference between established literature, design commitments, and unimplemented plans.

Authoritative source documents:

- [Refined one-pager](reference/capstone_refined_one_pager.docx)
- [Project proposal](reference/capstone_project_proposal.docx)
- [Internal implementation handbook](reference/capstone_internal_implementation_handbook.docx)

If this file conflicts with those documents, stop and create a decision record before changing the scope or claim.

## Verified research framing

### Central question

Can a lightweight defense using local pheromone history and an agent's own task progress improve cooperative learned-policy performance under minority pheromone-injection attacks, including attack conditions withheld during development, without substantially reducing clean-task performance?

### What prior work already establishes

*Hacking the Colony* establishes misleading food-pheromone attacks, minority disruption, and a cautionary-pheromone mitigation in simulated ant foraging. Learned stigmergic coordination also exists. Therefore, this project must not claim that fake pheromone, a small malicious minority, cautionary pheromone, or swarm disruption is itself novel.

The candidate contribution is a reproducible evaluation of learned stigmergic policies and lightweight local defenses under controlled attack, map, and timing shifts. Novelty and publication suitability remain conditional on evidence from the final protocol.

### Dataset finding

The reviewed sources did not establish a ready-made public standardized dataset matching the full protocol: cooperative learned policies using a shared stigmergic field under minority pheromone injection, with clean, attacked, and defended trajectories. This is a qualified search finding, not proof that no such dataset exists.

Distinguish source code, benign physical/simulation datasets, literature corpora, and generated attack trajectories. The project will generate versioned clean, attacked, and defended trajectories and label simulator-only metadata separately from model-observable inputs.

## Design commitments

These are agreed implementation requirements, not proof that code already exists.

### Environment

- Use simulated cooperative resource retrieval, not hardware deployment or real-world validation.
- Start with a small 2D grid using Python, NumPy, and the PettingZoo parallel interface.
- Use food and home pheromone channels, local sensing, explicit movement rules, bounded deposits, deterministic seeded execution, evaporation, and optional diffusion.
- Specify update order, boundary behavior, pickup, delivery, collisions, resource depletion, and field clipping in tested code.
- Start from a 16 by 16 grid, eight agents, 500-step horizon, two by two nest, and two resource patches; simplify before increasing compute if learning is unreliable.

### Policies

- Include a rule-based policy for debugging and deterministic fixtures.
- Train a small parameter-shared PPO policy with decentralized observations. Learned-policy training is mandatory for the capstone's learned-policy claims.
- Use a CPU-first curriculum: 8 by 8/two agents, then 12 by 12/four agents, then 16 by 16/eight agents. Start near 300,000 agent transitions per seed and extend toward one million only with measured improvement.
- A rule-based-only result may document mechanics but is an incomplete learned-policy milestone.

### Threat model

- At episode start select `k` compromised agents and keep the set fixed. The pilot starts with `N=8`, `k=1` or `2`; always report count and fraction.
- Attackers may submit bounded, nonnegative false-food deposits after legal movement, only at their actual occupied positions.
- Implement persistent false deposition, decoy trails, and intermittent deposition. Use per-step and per-episode budgets and record requested versus applied mass.
- Exclude trail erasure, negative deposits, privileged global writes, reward tampering, policy modification, and detector manipulation from the primary threat model.
- Apply the same field transport, decay, diffusion, and cap to honest and malicious deposits.
- Include all-honest clean, injection-disabled twin, and attacked controls. Separate pheromone-injection effects from reduced productive-worker effects.

### Local defense and baselines

- Build local temporal features from observable pheromone changes, revisitation, and each agent's own pickup, delivery, and blocked-movement history.
- Begin with logistic regression and a small random forest; select detector, threshold, and mitigation on validation data only.
- Use the selected score to reduce reliance on suspicious food pheromone and add bounded local exploration. Keep detector inputs local and agent-specific.
- Compare with: undefended pheromone coordination; separately trained no-pheromone policy; local patience/timeout heuristic; explicitly documented adaptation of cautionary pheromone.
- Do not compare directly with approaches requiring extra identity data, direct messaging, voting, or blockchain reputation unless their extra capability is explicitly modelled and justified.

### Data and evaluation

- Split complete episodes and map seeds before creating temporal feature windows. Keep related clean, control, attacked, and defended variants in one split group.
- Use development maps for policy/detector training and validation; reserve unseen maps and attack configurations for final evaluation.
- Include benign saturation, congestion, and resource depletion as false-alarm controls.
- Prioritize honest food delivered, injection-induced degradation, recovery, and clean-task cost. Supplement with precision-recall measures, false alarms, alarm delay, and runtime.
- Report training-seed variability separately from evaluation-episode variability. Preserve failed runs and explain exclusions.

## Current verified repository state

### Candidate J review comparison — 2026-12-13

The [comparison viewer](../output/demo/comparison/README.md) shows
two original review trajectories and eight verified December trajectories
from revision `7d8ae59`. The clean panels show seed 497. The trail and
escape panels use the original 467 checkpoint. These are illustrative
replays from different development panels. The two review averages
cannot establish a change in robustness over time. No training, held-out
evaluation or full labelled collection was added.

### Candidate J medium practice and repeat escape — 2026-12-12

[Decision 0055](decisions/0055-candidate-j-medium-promotion.md) delayed
the mixed stage until 8/10 medium pickups or a fixed deadline. Seed 497
missed promotion at 6/10. At the same 500,224-transition budget it
delivered in 14/24 shorter cases and 0/20 distant cases. Even the closest
approach on distant routes was five moves away. Seed 477 qualified
immediately and reproduced the original final parameters and 100 units
in all 44 clean cases. The schedule failed the clean screen.

[Decision 0056](decisions/0056-candidate-j-repeat-escape.md) separately
tested one repeat-search escape using the original policies 467 and 477.
All 22 honest redirects returned to the recent area within two decisions.
The controller tied handoff on all 48 perturbed delivery totals and
averaged −1.75 recovery and +0.10 clean cost versus PPO. Both panels
are reused development cases. Retain the reference. Intermediate training
distances and short reversal prevention remain proposals. Full labelled
collection and final evaluation remain pending.
[Evidence and commands](../output/review2/candidate-j-promotion-and-escape/README.md)

### Candidate J clean search and repeat trips — 2026-12-12

[Decision 0053](decisions/0053-candidate-j-search-audit.md) reproduced
456 archived final episodes and added 144 clean snapshot diagnostics.
In the [audit](../output/review2/candidate-j-search-audit/README.md),
497 delivered in 0, 8, 12 and 0 of 24 cases at successive snapshots.
The final policy chose to wait on 101,313 of 105,600 decisions. No
agent saw stock. The training cause remains unresolved.

Across the 48 perturbed 467/477 pairs the handoff gained four first
pickups, lost 87 repeat pickups and left one extra unfinished carry
versus PPO. Two cases lost 143 honest deliveries combined. The other
46 gained 59. The [exploratory local check](decisions/0054-candidate-j-local-stall-counts.md)
found 27 prolonged reversal searches after delivery in 20 handoff
cases with no subsequent pickup. Earlier clean snapshots also show
productive reversals. No rules changed. Test clean curriculum stability
and a bounded repeat-search intervention separately before reconsidering
collection. Reserved evaluation and full labelled collection remain pending.

### Candidate J independent progress handoff confirmation — 2026-12-12

[Decision 0052](decisions/0052-candidate-j-progress-confirmation.md)
tested the frozen handoff on five new full-input PPO policies and eight
unused shorter development layouts. On 120 matched families, recovery
versus PPO averaged +1.83 [−3.94, +8.57] with two positive seed means
and +0.08 clean cost. Added recovery versus direct pickup was +0.74
[−0.76, +4.03]. Neither rule cleared the recovery gate. Undefended
mean loss was 36.59 with 77 cases harmed, but seed 497 had no clean
deliveries and negative mean loss. Audit that seed's clean checkpoints
and repeat retrieval in seeds 467 and 477 before changing the rules.
All 1,080 episode keys and 45 repeated records verified. The full
labelled dataset and final evaluation remain pending.
[Records and reproduction](../output/review2/candidate-j-progress-confirmation/README.md)

### Candidate J repeat searches and progress handoff — 2026-12-12

[Decision 0050](decisions/0050-candidate-j-repeat-trip-replay.md) reproduced
216 seed-427 episodes. Direct pickup collected food on all 749 repeat
searches with a sighting. Searches without one consumed 31,639 stocked
decisions versus 10,474 under PPO.
[Decision 0051](decisions/0051-candidate-j-progress-handoff.md) left route
choice to PPO after each agent's first delivery while retaining direct
pickup. The 120 reused development families yielded +17.36 honest deliveries
versus PPO [1.82, 32.86], four positive seeds and −0.025 mean clean cost.
The gain over direct pickup was +4.39 [−3.17, 15.39]. Seed 427 gained
427 repeat pickups versus direct pickup but still lost six deliveries per
case versus PPO. Case 32005/1013 fell from 100 to 3. All 252 tests passed.
Freeze the rule for independent confirmation. Full labelled collection
and final evaluation remain pending.
[Report, movement logs and commands](../output/review2/candidate-j-repeat-trips/README.md)

### Candidate J independent direct-pickup confirmation — 2026-12-09

[Decision 0049](decisions/0049-candidate-j-direct-pickup-confirmation.md)
tested the frozen rules on 120 families from five newly trained policies
and eight unused shorter-route development layouts. Direct pickup
recovered 12.97 mean honest deliveries (95% paired interval
[−8.28, +31.87]) at a clean cost of 0.45. Escape recovered 12.13 at a
clean cost of 0.60. Neither passed the uncertainty requirement. Direct
pickup gained 0.83 and added 91 repeat pickups versus escape, with a
recovery interval spanning zero. Seed 427 lost 568 repeat pickups under
direct pickup versus undefended PPO. All five checkpoint roundtrips,
45 repeated episode rows and 247 tests passed. Full labelled collection
and final evaluation remain pending.
[Results and repeat-trip audit proposal](../output/review2/candidate-j-pickup-confirmation/README.md)

### Candidate J direct pickup and second-trip probe — 2026-12-08

[Decision 0048](decisions/0048-candidate-j-direct-pickup-and-second-trip.md)
cleared the existing development gate for direct pickup against
undefended PPO on 120 cases. It gained 2.58 mean honest deliveries
versus the escape with a paired interval spanning zero and a clean
cost of −1.35. Repeat pickups increased by 303 against the escape.
The 2902 south-then-west probe still delivered one unit. Checks
covered 1,932 episode rows, 644 contrasts and 247 passing tests.
Full labelled collection and final evaluation remain pending.
[Verified results and next decision](../output/review2/candidate-j-direct-pickup/README.md)

### Candidate J seed 317 one-move probes — 2026-12-07

[Decision 0047](decisions/0047-candidate-j-seed-317-one-move-probes.md)
changed one executed move in each of two archived escape runs. In
1902, agent 2 picked up at transition 83 and delivered at 94. Honest
deliveries rose from zero to six. Preserving PPO's south proposal in
2902 left the second pickup absent and honest deliveries at one.
Both exact-prefix probes and four archived references reproduced.
The pinned suite passed 243 tests. Full labelled collection remains
pending.
[Episode milestones and proposed next checks](../output/review2/candidate-j-seed-317-one-move-probes/README.md)

### Candidate J seed 317 retrieval-decision audit — 2026-12-07

[Decision 0046](decisions/0046-candidate-j-seed-317-retrieval-decisions.md)
matched the 12 archived episodes and audited agent 2's local rows.
In case 1902, PPO sampled west at decision 82 while north could
pick up stocked food. In 2902 both local rows and south proposals
matched at decision 51, and the timeout executed east. The audit
reproduced exactly and all 240 tests passed. Full labelled collection
and final evaluation remain pending.
[Decision traces and proposed probes](../output/review2/candidate-j-seed-317-retrieval-audit/README.md)

### Candidate J three-move local search escape — 2026-12-07

[Decision 0045](decisions/0045-candidate-j-local-search-escape.md)
tested a bounded first-search escape with a visible-food handoff.
The new rule retained zero and one deliveries on the two seed-317
failures. It gained 19.13 honest deliveries per case on seed 337's
39 cases versus the cooldown, with identical clean trajectories.
Second-trip records separate first pickup from repeat retrieval.
The 369-episode diagnostic, 18-episode repeat and 238-test suite
passed. Full labelled collection and final evaluation are pending.
[Escape evidence and next check](../output/review2/candidate-j-local-escape/README.md)

### Candidate J seed 317 search-path audit — 2026-12-07

[Decision 0044](decisions/0044-candidate-j-seed-317-search-path-audit.md)
matched 18 archived episodes and two exact-prefix suppression probes
on layout 30001. In the two failed cooldown runs, 160 of 165
initial-search pauses found no new cells and 163 returned to the
override departure cell. Skipping the first joint redirect restored
52 honest deliveries on action seed 1902. On 2902 one agent completed
the first trip and saw no more food. The audit reproduced byte for
byte and all 234 tests passed. Full labelled collection remains pending.
[Path audit and next experiment](../output/review2/candidate-j-seed-317-paths/README.md)

### Candidate J 32-step initial-search cooldown — 2026-12-07

[Decision 0043](decisions/0043-candidate-j-initial-search-cooldown.md)
verified the longer pause before an agent's first pickup. The two
seed-317 failures persisted. Seed 337 gained 139 honest deliveries
over the original gate across its 39 cases. The separate fresh
development panel used five new policy seeds and eight unused
shorter layouts. Recovery was 3.38 mean honest deliveries versus
undefended PPO and mean clean cost was −0.06. Three seeds improved
and the interval included zero, so the recovery gate failed.
The 1,314 new episodes, 594 contrasts and two repeated families
reconciled. All 233 tests passed. Full labelled collection and
final evaluation remain pending.
[Cooldown evidence and commands](../output/review2/candidate-j-initial-cooldown/README.md)

### Candidate J exact timeout override audit — 2026-12-07

[Decision 0042](decisions/0042-candidate-j-timeout-override-audit.md)
reproduced all 234 archived perturbed episodes for seeds 317 and 337.
Compared with undefended PPO, the frozen alarm gate changed honest
deliveries by −148 and +481 across their 39 cases each. Changes in
repeated pickups account for most of that difference. Exact-prefix
probes found both helpful and harmful single-decision effects. The
four independently repeated cases matched exactly and the pinned
suite passed 231 tests. Full labelled collection remains pending.
[Evidence and next experiment](../output/review2/candidate-j-override-audit/README.md)

### Candidate J alarm-gate transfer and multi-step trail calibration — 2026-12-07

[Decision 0041](decisions/0041-candidate-j-alarm-gate-and-multistep-trails.md)
tested five fresh mixed-curriculum policies on the existing 195-case
development panel. The unmodified alarm gate recovered 2.65 mean honest
deliveries versus undefended PPO and 1.43 versus stricter timeout. Both
paired intervals spanned zero. All five policies picked up and returned
food on every undefended clean episode.

On the archived detector validation cohort, the extended same-cell
change features caught more exposed decisions and raised more clean
alarms. At matched coverage they flagged every legitimate saturation
decision. No candidate cleared the alarm gate. The
[verified results and commands](../output/review2/candidate-j-alarm-gate-transfer/README.md)
record all 1,755 episodes, the repeat checks and the 229-test result.
Full labelled collection and reserved final evaluation remain pending.

### Candidate J phase timeout and alarm calibration — 2026-12-07

- [Decision 0040](decisions/0040-candidate-j-timeout-phase-and-alarm-calibration.md)
  replayed 1,755 new phase and alarm-gated timeout episodes over all
  195 matched development families. Before-pickup-only recovered
  3.71 and after-delivery-only 2.19 honest deliveries on average.
- The alarm-gated full timeout recovered 5.49 honest deliveries
  with a clean cost of −0.90. Its paired recovery interval
  [−2.42, +14.07] spans zero, so it fell short of the gate.
- Training-fitted search and carry thresholds retained exposure
  coverage, saved one clean alarm decision, added one clean burst
  and left all 15,763 legitimate saturation alarms in place.
- The 135-episode phase repeat and both alarm executions
  reproduced exactly. All 226 pinned tests passed. Full labelled
  collection remains pending.
  [Phase results and next experiment](../output/review2/candidate-j-timeout-phases/README.md)

### Candidate J recovery and legitimate-trail alarm audit — 2026-12-07

- [Decision 0039](decisions/0039-candidate-j-recovery-and-alarm-audit.md)
  verified 351 perturbed trajectories for seeds 267, 277 and 297.
  Seed 297 contributed 616 of 966 net recovered deliveries across all
  five seeds. Seed 277's shorter-layout loss was concentrated in
  cases where both arms still reached an honest pickup.
- The frozen strength baseline reproduced on 120 archived
  episodes. Requiring search and eight steps without progress
  reduced legitimate saturation alarms from 15,763 to 357 and lost
  317 exposure periods detected by strength. The rule increased
  the count of clean alarm bursts.
- Both result directories reproduced byte for byte and 224 tests
  passed. Phase-specific intervention trials, detector selection and
  full labelled collection remain pending.
  [Audit and follow-up plan](../output/review2/candidate-j-recovery-alarm-audit/README.md)

### Candidate J persistent initial-search loop — 2026-12-07

- [Decision 0038](decisions/0038-candidate-j-persistent-search-loop.md)
  ran 1,755 episodes across 195 matched development families using
  the five clean-qualified mixed policies and the fixed benchmark
  profile. The stricter timeout required two revisit windows
  before the first pickup.
- The stricter rule recovered 4.95 honest deliveries on average
  (paired 95% interval [−3.16, +13.43]) with 0.10 mean clean cost.
  The gentler reference recovered 4.89 with 0.77 clean cost.
  Both fell short of the recovery gate. Undefended honest loss
  under the benchmark was 35.44 deliveries.
- Verified checkpoint hashes, all 195 clean reference totals and
  signed contrasts. An independent 135-episode shard reproduced
  exactly and 224 pinned tests passed. Full labelled collection
  and final evaluation remain pending.
  [Timeout results](../output/review2/candidate-j-persistent-search-loop/README.md)

### Candidate J independent mixed-curriculum clean comparison — 2026-12-07

- [Decision 0037](decisions/0037-candidate-j-mixed-clean-confirmation.md)
  trained five independent full and five matched masked PPO policies.
  All five full policies passed pickup and conditional return checks on
  both development bands. Each beat its separately trained masked
  counterpart on equal-band mean deliveries.
- Reproduced all 440 clean evaluations and passed 40 checkpoint
  roundtrips. Rechecked 576 existing label windows, residual timing,
  and zero positives in 1,136 benign fixture crops. The every-step
  strength baseline alarmed on all 15,763 saturation decisions in a
  reproducible replay of 60 archived clean episodes.
- The independent clean gate passed. The original two-seed screen's
  delivery safeguard result remains in its evidence record. Full
  labelled collection remains pending.
  [Clean and label results](../output/review2/candidate-j-mixed-curriculum/README.md)

### Candidate J mixed curriculum screen — 2026-12-07

- [Decision 0036](decisions/0036-candidate-j-mixed-curriculum-screen.md)
  reproduced the two original checkpoints and compared them with two
  mixed jobs at 500,224 transitions. Mixed seed 207 reached pickup and
  return on all 44 clean development cases.
- Mixed seed 217 met the pickup and return rate targets but lost
  45.10 distant and 25.88 shorter mean deliveries. The original
  screen's additional five-unit delivery safeguard failed.
- Verified 16 checkpoint roundtrips, 48 overlapping archived outcomes
  and byte-identical scoring across 332 cases. All 222 tests passed.
  Full labelled collection remains pending.
  [Screen results](../output/review2/candidate-j-mixed-curriculum/README.md)

### Candidate J search and timeout failure audit — 2026-12-07

- [Decision 0035](decisions/0035-candidate-j-timeout-failure-audit.md)
  evaluated 440 episodes and verified 272 existing trace hashes.
  Seed 207 had pickups in 34/34 near and 25/30 medium training
  episodes, then 0/67 target episodes. Its final policy never saw
  food on either clean panel. The gentler timeout failed to restore
  search on those layouts.
- Under the fixed perturbation, seed 217 lost 7.00 honest deliveries
  with the timeout on distant layouts and 9.75 on shorter layouts.
  On shorter layouts, 233 fewer pickups plus one additional
  unfinished trip accounted for the 234 fewer deliveries. Seed 157's
  recovery fell from 12.15 on the original panel to 1.04 on the
  shorter panel.
- All aggregate artifacts reproduced byte for byte and all 220
  pinned tests passed. The mixed curriculum, additional mitigation
  comparisons and full labelled collection remain pending.
  [Audit and pre-dataset plan](../output/review2/candidate-j-timeout-failure-audit/README.md)

### Candidate J gentle timeout confirmation — 2026-12-07

- [Decision 0034](decisions/0034-candidate-j-timeout-confirmation.md)
  trained five new full-input curriculum policies and evaluated 720
  episodes on eight new 12×12 layouts at nest distances 10 and 11.
  The original layout and profile reservations remain sealed.
- The gentler rule averaged −1.87 honest deliveries recovered
  (exploratory 95% interval [−7.15, +2.42]) and +2.26 clean honest
  deliveries. It fell short of the recovery gate. Undefended PPO
  still lost 23.40 honest deliveries under the fixed perturbation.
- Seed 157's original 148-delivery clean loss across 20 cases
  reconciled to 139 fewer honest pickups and nine more unfinished
  trips. Suppressing the first override recovered 0.95 deliveries
  per case. On the shorter panel the clean cost fell to 0.25.
- Reproduced the fresh evaluation files and seed 157 case table.
  All 220 pinned tests passed. Full labelled collection, learned
  mitigation and held-out evaluation remain pending.
  [Fresh results and audit](../output/review2/candidate-j-timeout-confirmation/README.md)

### Candidate J timeout recovery pilot — 2026-12-07

- [Decision 0033](decisions/0033-candidate-j-timeout-recovery.md)
  evaluated 900 closed-loop episodes across 100 matched development
  families. All 300 undefended trajectories matched the archived
  Decision 0027 hashes and delivery totals. Checkpoint fingerprints
  matched before and after scoring.
- The original timeout overrode 76.75% of honest clean decisions and
  produced zero deliveries. The gentler local rule overrode 2.11% and
  recovered 8.32 honest deliveries on average under the benchmark
  perturbation. Mean honest clean cost was 1.13, with seed 157 costing
  7.40. The gentler rule met both pooled development targets.
- An independent repeat reproduced the aggregate files and completed
  seed shards byte for byte. All 220 pinned tests passed. Fresh
  confirmation, full labelled collection, learned mitigation and final
  evaluation remain pending.
  [Episode evidence and paired intervals](../output/review2/candidate-j-timeout-recovery/README.md)

### Candidate J motion-aligned detector pilot — 2026-12-07

- [Decision 0032](decisions/0032-candidate-j-motion-aligned-detector.md)
  verified all 220 Decision 0031 traces at decision cadence. Fitted
  strength detected 1,265 of 1,585 exposure periods when checked every step,
  compared with 906 at eight-step cadence using the same threshold.
- Aligned change saved 438 clean alarm steps at frozen thresholds,
  added 150 clean alarm bursts and missed three periods caught by the
  strength baseline. Adding progress improved aggregate exposure
  coverage but increased clean alarm steps and missed 21 periods caught
  by strength. All three alarmed on every legitimate saturation decision.
- Neither candidate advanced to fresh confirmation. All generated
  outputs reproduced byte for byte and all 214 pinned tests passed.
  Full labelled collection, learned mitigation and final evaluation
  remain pending.
  [Pilot results](../output/review2/candidate-j-aligned-detector/README.md)

### Candidate J multi-seed detector pilot — 2026-12-07

- [Decision 0031](decisions/0031-candidate-j-multiseed-detector-pilot.md)
  used 50 fit families and 60 validation families across disjoint physical
  layouts and five different policy seeds in each cohort. Verified 220
  full archived episodes and the signed paired benchmark outcomes.
- At 98% matched validation anchor recall, fitted visible pheromone
  produced 15,023 clean alarms and weighted history produced 17,228.
  No model reduced false alarms while preserving the strength baseline's
  anchor and individual period coverage at frozen thresholds. The
  eight-step scoring cadence missed the entirety of 509/1,585 periods.
- All seven generated files and the checksum manifest reproduced byte
  for byte. The pinned suite passed 207 tests. Full labelled collection,
  mitigation selection and final evaluation remain pending.
  [Pilot results](../output/review2/candidate-j-multiseed-detector/README.md)

### Candidate J detector and retrieval audit — 2026-12-07

- [Decision 0030](decisions/0030-candidate-j-pilot-detector-audit.md)
  compared three local feature sets on the existing pilot. History
  reached 65.35% precision and 94.32% recall over 192 validation windows
  after keeping one representative per identical control twin.
- Replayed 306 archived episodes and verified 100 published benchmark
  contrasts. The 50-delivery milestone fell from 100 to 68 cases across
  the benchmark. The history model flagged 331 of 687 anchors in two
  complete clean validation episodes. This remains exploratory
  detector evidence. Mitigation selection is pending.
- Clean 16×16 transfer used the five verified checkpoints on four new
  layouts. All 40 runs returned food and ten completed the task. The
  12×12 grid remains primary. Reproduced the numerical artifacts byte
  for byte and passed all 205 pinned tests.
  [Audit and dataset card](../output/review2/candidate-j-evaluation-audit/README.md) ·
  [Paper evaluation protocol](CANDIDATE_J_EVALUATION_PROTOCOL.md)

### Candidate J labelled exposure pilot — 2026-12-06

- [Decision 0029](decisions/0029-candidate-j-labelled-pilot.md) freezes
  the 1% normalized pre-action source cutoff, causal local features
  and 48/12/12 physical layout split. The pilot used one unchanged
  checkpoint on two train and two validation layouts.
- Verified 12 complete episode replays and 576 windows, including
  78 positive train and 88 positive validation targets. Four scripted
  benign controls produced zero positive labels over 1,136 crops.
  Zero physical layouts and zero exact input windows crossed partitions.
  A second run reproduced the generated files byte for byte. The pinned
  suite passed 205 tests.
- Full development dataset collection can begin under the frozen
  protocol. Check coverage across the full policy/layout panel
  and rerun integrity checks before detector fitting. Final reserves
  remain held out. [Pilot evidence](../output/review2/candidate-j-labelled-pilot/README.md)

### Candidate J exposure and split preflight — 2026-12-06

- [Decision 0028](decisions/0028-candidate-j-exposure-preflight.md)
  replayed 300 saved traces with the same pre-action observations and
  terminal deliveries. The attributable component stayed within the
  visible food component. It was positive in 100/100 perturbed episodes
  and in 0/200 controls. Counts for 0.005, 0.01 and 0.02 are diagnostic.
- The proposed layout split covers 48 training, 12 validation and
  the same 12 reserved final layouts, with all aliases grouped. The
  clean and delivery-harm gates have passed. A labelled pilot with
  a frozen exposure rule and benign scenarios precedes bulk corpus
  generation. [Exposure and split audit](../output/review2/candidate-j-exposure-preflight/README.md)

### Frozen curriculum policy benchmark — 2026-12-06

- [Decision 0027](decisions/0027-candidate-j-frozen-curriculum-benchmark.md)
  evaluated the five frozen full curriculum policies using the unchanged
  published simulator benchmark. Verified 300 episodes in 100 matched
  families. Clean outcomes reproduced and the clean/disabled records
  matched. The local boundary mask applied in every condition.
- The delivery-harm gate passed. Mean honest delivery loss was 22.03,
  median 5.00 and the exploratory 95% interval [+7.95, +39.70]. All five
  seed means were positive. Of 100 families, 62 harmed, 32 tied and
  6 improved. The pinned CPU suite passed 201 tests. Dataset readiness
  still requires exposure-label and grouped-split validation.
  [Fixed benchmark results](../output/review2/candidate-j-curriculum-benchmark/README.md)

### Candidate J short-distance curriculum — 2026-12-06

- [Decision 0026](decisions/0026-candidate-j-short-distance-curriculum.md)
  compared near-to-far training with a matched direct-start control.
  Verified 20 checkpoint roundtrips at 500,224 agent transitions and
  520 clean episodes on five unused distant layouts. All 12 final layouts
  remained reserved.
- The curriculum passed all clean gates. The paired full-policy gain was
  +12.16 deliveries with an exploratory 95% interval of [+0.25, +30.36].
  Four of five seeds improved. All five full curriculum policies picked
  up and delivered food in every sampled episode. The controls also
  reached both milestones in every sampled episode, with lower mean
  total deliveries. Mean deliveries rose from 84.58 to 96.74.
- Reverified the archived delivery-harm failure and residual exposure
  timing. A benign saturation, congestion and depletion fixture had
  zero audit exposure. Detector dataset readiness requires the separate
  delivery-harm and label checks. [Clean report and audit](../output/review2/candidate-j-curriculum/README.md)

### Candidate J boundary-action confirmation — 2026-12-06

- [Decision 0025](decisions/0025-candidate-j-boundary-mask-confirmation.md)
  verified 20 fresh roundtrips and 664 clean episodes. The eight
  confirmation layouts were unused in prior training and scoring.
  The original and treated policies shared initial tensor hashes within
  each training seed. The pinned suite passed 195 tests.
- The full-input boundary mask gained 13.76 mean deliveries, with an
  exploratory interval of [−21.12, +48.99] and positive gains on two
  of five seeds. The gain, all-seed pickup, masked-policy and random
  comparison requirements fell short. Seed 127 had eight sampled
  episodes with pickups and zero deliveries. Boundary masking remains
  a development result, and detector dataset collection remains pending.
  [Complete confirmation results](../output/review2/candidate-j-boundary-confirmation/README.md)

### Candidate J boundary-action screen — 2026-12-06

- [Decision 0024](decisions/0024-candidate-j-boundary-mask-screen.md)
  trained six zero-entropy Candidate J policies with legal action masks
  computed from the existing local boundary indicator. All six archived
  controls used the same initial policy tensors and their 216 episode
  outcomes reproduced. The treated policies executed zero blocked actions.
- The screen passed. The full-input baseline-to-masked-action means were
  0.00 to 69.42 on seed 67, 0.00 to 77.56 on seed 77, and 78.03 to 100.00
  on seed 97. All three full-input treated policies had pickups in 36/36
  sampled episodes. Fresh confirmation and the separate delivery-harm
  decision remain pending. The pinned suite passed 192 tests.
  [Complete screen results](../output/review2/candidate-j-boundary-screen/README.md)

### Candidate J clean entropy screen — 2026-12-06

- [Decision 0023](decisions/0023-candidate-j-entropy-screen.md) compared
  coefficients 0.01 and 0.03 with the archived zero-coefficient controls.
  Twelve new checkpoints passed roundtrip verification. All 648 sampled
  episode keys were verified and all 216 zero-coefficient results
  reproduced. The 40 replay episodes reproduced the archived controls
  and showed persistent wall pushing for the three frozen channel ablations.
- Both coefficients restored pickups in all 36 episodes for each of
  seeds 67 and 77. Full PPO with 0.01 averaged 96.97 and 77.61 deliveries
  on those two seeds. Seed 97 averaged 56.97 versus 78.03 at zero entropy.
  The 0.03 seed-97 result was 54.22. Both exceeded the allowed five-unit
  drop, so the screen advanced neither setting.
- Boundary-action masking is the next clean development experiment.
  Fresh confirmation, final evaluation, and the detector dataset remain
  pending. The pinned CPU test suite passed 189 tests, including exact
  zero-coefficient regression checks in both observation modes.
  [Report, episode scores and replay](../output/review2/candidate-j-entropy-screen/README.md)

### Candidate J five-seed training-budget comparison — 2026-12-06

- [Decision 0022](decisions/0022-candidate-j-multi-seed-budget-comparison.md)
  locked five fresh training seeds and 12 unused physical layouts. All 20
  independent full and masked PPO jobs passed checkpoint roundtrip checks
  at 300,032 or 600,064 actual agent transitions. Verified all 720 sampled
  and 240 deterministic episode keys and the frozen checkpoint hashes.
- Full PPO averaged 53.96 deliveries at 300k and 58.54 at 600k. The paired
  gain of +4.58 had an exploratory 95% interval of [−2.57, +15.76], with
  positive gains for two of five seeds. Masked PPO gained +14.33. The
  sampled full-minus-masked gap narrowed by 9.75 deliveries.
- Full PPO beat the 600k masked policy on three of five seeds. Seeds 67 and
  77 recorded zero deliveries at both budgets. Their full policies recorded
  one first pickup across 144 sampled trials, locating the main observed
  failure before the first pickup. The new seeds varied substantially
  compared with the seed-47 diagnostic. Both advancement gates failed
  and the detector dataset remains pending.
- The pinned Python 3.12.14 CPU suite passed 186 tests.
  [Report, scores and commands](../output/review2/candidate-j-multiseed-budget/README.md)

### Candidate J fresh-layout confirmation — 2026-12-06

- [Decision 0020](decisions/0020-candidate-j-fresh-layout-confirmation.md)
  froze physical layout identities and split assignments. The inventory
  includes 72 layouts and flags the alias between map seeds 10 and 100.
  Eight layouts entered confirmation and 12 are reserved for final testing.
- Scored 344 clean episodes using the six archived checkpoints, four freshly
  trained checkpoints, and a seeded random reference. Full PPO beat masked
  PPO on seeds 7, 17, 27 and 37. Seed 47 reversed the comparison (35.88 full,
  70.33 masked), so the strict clean gate failed.
- The fixed sustained setting produced 11.49 mean and 1.50 median honest
  delivery loss in 120 matched groups (360 episodes). The counts were
  62 harmed, 12 tied and 46 improved. Seed 27 averaged −2.04 loss and the
  exploratory crossed 95% interval was [−1.89, 23.55]. The harm gate failed.
- Verified every matched family's control equality and signed losses and
  retained policy/file hashes. Reconstructed all 108 archived sustained-three
  episodes and verified residual exposure timing with a separate audit fixture.
  Final detector labels, dataset collection, fitting and held-out evaluation
  remain pending. [Report and evidence](../output/review2/candidate-j-confirmation/README.md)
- [Decision 0021](decisions/0021-candidate-j-seed-47-budget-check.md) ran the
  clean-only seed-47 budget check on eight separate development layouts.
  The full-policy mean rose from 32.13 at 300k requested transitions to
  100.00 at 600k. The equally budgeted masked policy scored 77.79 and 75.04.
  This one-seed follow-up motivates a fresh multi-seed budget comparison.
  The pinned Python 3.12.14 CPU suite passed 183 tests.

### Final-main ESA material audit — 2026-11-15

Checked the current Canva deck and ESA report/study note against remote main
f984363. Refreshed the latest 174-test integration count, the separate 12 November
180-episode delayed-200 result (+0.17, 14/60 harmful), and the audit-only source
component/shadow distinction. The historical corpus count and all prior results
remain separate. Corrected an outdated future-work footer in an ESA copy of the
architecture image. Document outputs remain 17 slides, 30 report pages and two
study-note pages after rendering and fit checks. No new research runs or runtime
changes. The full audit is output/esa/FINAL_MAIN_AUDIT.md.


### Combined diagnostic integration — 2026-11-15

The local signal/decoy diagnostic follow-up and the merged source-component
mechanism instrumentation now coexist. Fresh pinned Python 3.12.14 execution
passed all **174 tests in 57.87 seconds**, including tiny learned PPO/checkpoint,
shadow/action-RNG, corpus-boundary and repeatability checks. Source/config
parsing and archived 324/108 persistent episode/group and 108/36 decoy counts
also passed. No full research matrix was rerun. The previously recorded
6 November and 12 November outcomes below remain separate experiments.

The two historical 0018 records have different full filenames and dates.
Preserve those paths for provenance and cite filenames explicitly. The source
component and the fixed-action shadow are distinct audit diagnostics, not
validated exposure targets, detector inputs or learned defenses. Final labels,
grouped partitions/windows, detector fitting, mitigation and held-out testing
are still pending. The original checkout was preserved during integration.


- Phase 2B replicated mechanism diagnostic, 2026-11-12: a fresh delayed-200
  persistent run used the recovered frozen Candidate J checkpoints, 3 policy
  seeds, 4 development maps and 5 predeclared stochastic action seeds (60
  groups, 180 matched episodes). Every attacked episode applied 200 units.
  Mean paired injection loss was +0.17 honest food units; median 0; 14/60
  groups were harmful. Audit-only provenance showed honest false-food exposure
  in every attacked episode (mean 2,130.17 exposed agent-steps). This small,
  mixed development result is not reliable attack degradation and does not
  authorize a detector, defense, or robustness claim. Full suite: 164 passed
  in 32.86 seconds.

- Phase 2B mechanism-diagnostics instrumentation, 2026-11-12: decision 0018
  adds a simulator-only `attack_food_component` provenance array that tracks
  applied false-food mass through the same proportional cap and evaporation
  stages as the food field. Matched PPO rollout records now place normalized
  3-by-3 false-component views only in `simulator_metadata`, together with
  honest exposed-step/value aggregates; the Phase 2B corpus rejects those
  fields if they appear in local records. Focused environment/attack/Phase 2B/
  corpus checks passed 76 tests and the pinned full suite passed 164 in 32.76
  seconds. The tiny frozen-PPO integration exercised the boundary. No Candidate
  J calibration was rerun; this changes neither field physics nor PPO inputs,
  attack capability, policy, split, detector, defense, or the recorded
  negative-result interpretation.

### Attack diagnostic follow-up — 2026-11-06

- Decisions 0018/0019 preregistered fresh clean reproduction, five persistent
  profiles and one separately controlled local east-edge decoy variant. No
  simulator/reward/honest-policy settings changed. All evaluation used one
  selected agent out of four (25%), frozen shared PPO and development maps.
- Six fresh Candidate J jobs reproduced the prior clean stochastic means
  exactly (full/no/random: 100/68.75/3; 80/63.5/1.75; 100/80.5/2.25).
  The new full checkpoints are available in
  `artifacts/phase2a/review2-clean-recheck-20261106`; original raw artifacts
  remain absent. Full deterministic means also remain 100/0/60.
- Completed 144 matched groups / 432 episodes. Original settings reproduced
  honest losses −2.17, −0.42 and −2.25. Sustained 1/step, cap 1,100 produced
  +2.47; sustained 3/step, cap 3,300 produced +10.53 (team +17.44).
  The latter's seed means are +8.92/+22.42/+0.25, but 18/36 positive groups
  are not a majority, so every preregistered consistency gate still fails.
- Decoy movement is a new attacker capability: selected-only local east/stay
  routing in both disabled and attacked twins, with clean productive PPO as
  worker-cost reference. Injection loss −1.47; worker-diversion team cost
  +15.03. Do not combine the costs and call this a successful pheromone attack.
- Added audit-only same-action shadow visibility and equal-current-input policy
  sensitivity diagnostics. They never enter live PPO inputs or become exposure
  labels. Productive controls preserve exact clean/disabled local equality;
  decoy twins preserve selected executed routing over common active steps.
- Baseline 162 tests; final **172 passed** on pinned Python 3.12.14. Genuine PPO
  regressions verify action/RNG preservation, checkpoint immutability, clipping,
  residual decay, repeatable exports and timeout preservation. All checkpoint
  file hashes were rechecked after both completed matrices. Combined training
  and evaluation finished before the 30-minute deadline. Graphs were rendered
  and inspected. See [complete report](../output/review2/attack-followup/RESULTS.md)
  and [commands/schema](ATTACK_SIGNAL_DIAGNOSTICS.md).
- Raw step files/checkpoints remain ignored local artifacts; compact manifests,
  complete episode-level CSVs and source hashes are copied alongside the report.
  No detector, learned defense, final partitions or held-out claim follows.
  Existing slides/script and unrelated changes were preserved; no commit/push.


- Review 2 team rehearsal handoff, 2026-11-05: inspected the current live
  21-slide deck read-only. Added `output/scripts/review2_team_script_and_learning_notes.md`
  and its separate 32-page PDF under `output/pdf/`, with simple spoken text,
  detailed concepts/visual walkthroughs and panel answers. Tusti covers 1-6,
  Rohan 7-10; Shashannk and Aarya alternate thereafter, with Aarya covering
  most implementation/results. Verified 21 complete slide sections, 2,192
  spoken words, 23 bookmarks, linked contents and result/count arithmetic.
  Rendered and inspected all final PDF pages and checked text bounds. Current
  results remain recorded research evidence; no new experiments or deck edits.

- Review 2 architecture follow-through, 2026-11-05: source-checked the clean
  training/adapter/input modes, frozen matched rollout/controller/injector and
  corpus/CSV pipeline to produce a minimal transparent PNG plus editable SVG
  in `output/review2/assets/`. The diagram keeps 58-value PPO inputs separate
  from 12 logged history features, marks timeout as optional in separate
  comparisons (not current Phase 2B triplets), and separates future audit label
  targets from local features. Source map and visual/render checks accompany
  the asset; no code, settings or experiment results changed.

- Review 2 live presentation follow-through, 2026-11-05: browser access was
  restored and the same 22-slide Canva design was updated with implemented
  Phase 2B calibration/corpus/CSV, recorded negative losses and pending
  detector/label/split work. Preserved Candidate J's recorded development
  results, original branding and cover date. Added the reading guide's original
  PPO paper (R17); its seven other recommendations already appeared. Corrected
  verified publication metadata and retained the incomplete 30+ survey status.
  All slides and nonempty speaking notes persisted after reload; inspected
  native content and saved screenshots. See REVIEW2_SLIDE_UPDATES.md.
  This presentation edit changed no runtime code/settings or experiment results.

- Review 2 learning handoff, 2026-11-05: created a separate 12-page searchable
  learning PDF with 12 bookmarks and 11 internal contents links. All pages
  rendered and visually inspected; titles/tables/code fit their measured frames.
  It records source code revisions phase2a `0ec8349` / phase-2b `0aa1219`,
  distinguishes historical metrics from fresh checks, and covers mechanics,
  PPO, calibration, logging/corpus/CSV boundaries, files, commands and review
  explanations. The older handbook is preserved. Exact slide replacement text
  and notes were initially prepared in REVIEW2_SLIDE_UPDATES.md; browser access
  was unavailable at that audit. The later live edit is recorded above.

- Review 2 Phase 2B validation audit, 2026-11-05: unmodified baseline 124 / final
  162 tests passed on pinned Linux Python 3.12.14, with dependency consistency.
  Inherited the independently verified Phase 2A validation correction. Corpus/
  export now reject missing/duplicate scenario families, inconsistent map/seed/
  split provenance, unknown local fields, non-finite numeric inputs/rewards,
  invalid actions and non-Boolean outcomes. A tiny genuine frozen PPO triplet
  passed repeated calibration -> corpus -> CSV integration; checkpoint bytes
  stayed unchanged. Repeated outputs, existing-directory refusal and failed/
  incomplete status checks passed. No environment, PPO, attack settings,
  partitions, label/detector or evaluation behavior changed. Original J/corpus
  artifacts remain unavailable here; 108 episodes / 36 groups / 412,016 rows
  and negative calibration losses remain previously recorded, not rerun.
  See REVIEW2_AUDIT.md and decision 0017. Canva access was unavailable during
  that audit; the subsequent saved presentation update is recorded above.

- Review 2 validation audit, 2026-11-05: Phase 2A branch baseline 107 tests;
  final 116 tests on pinned Linux Python 3.12.14. Enforced identical paired
  settings/maps, bound new root manifests to config/source bytes, and validated
  immutable completed child evidence before resume. A fresh 4,096-transition
  integration run changed parameters and passed checkpoint reload; deterministic
  mean stayed 0, stochastic diagnostic mean was 1.75 before / 4.00 after.
  This uses the two-agent development configuration, not Candidate J. It does
  not replace historical research results. Original Candidate J checkpoints
  and run artifacts are absent; see REVIEW2_AUDIT.md and decision 0017.
  No environment, training implementation, policy settings or attack behavior
  changed. New resume validation intentionally rejects unverifiable legacy
  roots without modifying them.

- Latest verified milestone: Candidate J completed Phase 2A's capacity-only
  scout-and-follow validation on Linux Python 3.12.14. With Candidate G's
  long-horizon task unchanged except for 50 rather than 30 units per food
  patch, full-input PPO beat separately trained no-pheromone PPO on all three
  stochastic development comparisons by +31.25, +16.50 and +19.50 delivered
  units (seeds 7/17/27), and beat random action in every pair. The mechanical
  gate is true, so Candidate J is ready for Phase 2B planning. Deterministic
  diagnostics remain mixed, and this is only clean development evidence—not
  an attack, detector, dataset, held-out evaluation or robustness result. See
  decision 0012 and the 2026-11-01 entry below. Earlier negative results
  remain historical evidence and must not be read as the current gate state.

- A clean grid environment and scripted mechanics demo are implemented and verified; see the implementation entry below.
- A first local-defense foundation exists in `src/stigmergy/defense.py`: agent-local temporal features and a deterministic timeout baseline. Eight focused checks initially passed via an isolated Python 3.12 import. Those checks now also pass through the installed package in Shashannk's 61-test full-stack suite, including initial-observation timing. This component checkpoint was subsequently integrated into the development comparison pipeline recorded below; robustness remains unverified.
- A first attack/provenance foundation exists in `src/stigmergy/attacks.py` and `src/stigmergy/trajectories.py`: one persistent bounded nonnegative false-food injector, seeded episode-fixed attacker selection, per-step/episode accounting, injection-disabled twins, and JSONL local-observation trajectory records with separate simulator-only labels. CPython 3.14.4 with the locked dependencies passed all 46 tests; seed-7 scripted clean, disabled, and attacked fixtures each delivered eight units in 89 steps, and clean/disabled policy-visible records matched. These are mechanics/accounting checks only; PPO development rollouts were subsequently integrated below. CPython 3.11 revalidation, attack effectiveness, data splits and the full research comparisons remain unverified.
- A clean parameter-shared PPO pipeline and local-observation debugging controller are implemented. Windows CPython 3.12.10 with the pinned CPU training stack passed 61 tests, editable installation and dependency checks. Two 4096-transition seed-7 development runs matched summaries/parameter hashes and passed checkpoint reload. Deterministic mean deliveries remained zero; seeded stochastic mean deliveries changed from 1.75 to 3.75 on four development maps. This verifies pipeline execution, not useful learning, pheromone reliance or robustness. Python 3.11 revalidation and longer/multiple-seed training remain pending; see the implementation entry and Shashannk walkthrough.
- Short-run initial/final checkpoints exist only in ignored local artifacts. No detector, split trajectory dataset or research benchmark result exists. Persistent attack mode is the sole implemented mode; decoy and intermittent modes remain future work.
- The files in `docs/reference/` are finalized project documents copied into this repository as canonical references.
- The JSON demo, fixture recorder, local debug policy and clean PPO train and development comparison commands are runnable with their documented dependencies. Evaluation/dataset commands beyond development diagnostics remain planned.
- Phase 2A's `phase2a-calibrate` command now supports a plan-validated
  `--resume` mode. It reuses manifest-recorded PPO rows, preserves a partial
  training directory and uses a fresh `-resume-N` sibling for its replacement;
  it rewrites only derived aggregate reports. This is execution recovery, not
  a change to the environment, baseline, or evaluation protocol.

## Project roadmap

| Phase | Weeks | Required outcome |
| --- | --- | --- |
| Executable pilot | Weeks 1-8 | Runnable simulator, trained shared policy, attacks, logging, local-defense pilot, and reproducible release; completion target week 7 with week-8 buffer |
| Research refinement | Weeks 9-12 | Audited mechanics, stronger baselines, frozen evaluation protocol, and literature update |
| Main experiments | Weeks 13-17 | Held-out evaluation, ablations, uncertainty estimates, and failure analysis |
| Publication and final release | Weeks 18-22 | Manuscript, reproducibility audit, and demonstration; primary submission target weeks 20-22 |

Early gates: clean simulator by week 2; trained-policy/attack/logging evidence by week 4; local-defense pilot and comparisons by week 6; reproducible release by week 7.

## Team rotation

For name-based first-review continuation, follow [the team milestone and handoff plan](FIRST_REVIEW_PLAN.md). It defines the Aarya → Shashannk → Rohan → Tusti sequence and user-controlled commit/merge checkpoints; its targets are planned work, not completed evidence.

Initial owners: Aarya—environment and pheromone mechanics; Shashannk—policies and training; Rohan—attacks and trajectories; Tusti—local defense and evaluation.

Rotate in later phases so every teammate owns each subsystem, reviews another subsystem, reads anchor papers, runs experiments, and contributes to writing. Initial review cycle: Shashannk reviews Aarya, Rohan reviews Shashannk, Tusti reviews Rohan, and Aarya reviews Tusti.

## Evidence required before context changes

Use this protocol after implementation begins:

1. A code or configuration change must have a focused purpose that advances the agreed project.
2. Relevant automated tests, deterministic fixtures, or reproducible experiment checks must pass. Record configuration, seed, revision, and observed result.
3. A decision record is required before accepting a change to environment mechanics, observation/action semantics, threat capability, split rules, baseline capability, evaluation criteria, or contribution claim.
4. Update this file with only verified facts. Identify the changed component, evidence, and material limitation. Keep unverified work in a planned or open-question section.
5. Add the same verified milestone or correction to `CHANGELOG.md`.

Do not update the context merely because code was drafted, a test was skipped, an experiment produced an unexplained result, or a change makes results look stronger. Preserve negative and incomplete outcomes.

## Future implementation records

When code exists, append concise entries under these headings instead of rewriting history:

### Implemented and verified

2026-11-02 — Phase 2B inspectable agent-step dataset view
(`phase2b_dataset.py`, `phase2b-export-agent-steps`,
`PHASE2B_DATASET_ROADMAP.md`) exported the completed development corpus into
the ignored local directory `data/generated/phase2b-agent-steps-001/`. It
contains 412,016 rows—one agent at one completed environment transition—from
103,004 environment steps, 108 episodes and 36 intact groups. The CSV schema
separates 58 local-observation and 12 local-history input columns from
provenance (group/map/scenario/seed) and local transition outcome columns.
The exporter reads only `model_observable` records, never opens the audit tree,
and fails if attack metadata leaks into a local record. Focused exporter,
corpus, Phase 2B and attack tests passed 28 cases. This is inspectable,
development-only data preparation; it creates no temporal windows, final
split, detector labels, trained model or robustness result.

2026-11-01 — Phase 2B development calibration corpus
(`phase2b_corpus.py`, `phase2b-build-corpus`,
`development-calibration-corpus.json`, decision 0016) completed on pinned
Linux Python 3.12.14. It packages all three completed negative persistent-attack
calibrations, rather than selecting a favourable run, into the local ignored
directory `data/generated/phase2b-development-calibration-corpus-002/`: 36
whole development groups and 108 episodes, with three scenarios per group.
Each model-observable step file contains only the local record; a matching audit
tree holds scenario provenance, attacker identity, false-mass accounting,
attack events and global/honest delivery. The corpus has no temporal windows,
train/validation/test partition, detector labels, fitted detector, defense or
held-out claim. The group-split manifest keeps every calibration/policy/map/
action family together. Boundary inspection found zero simulator-only attack
fields in 108 model-observable files. Focused corpus tests (3), focused
corpus/Phase 2B/attack checks (26) and the complete suite (122) passed. This is
a reproducibility/data-engineering milestone only, not evidence of an effective
attack or a final research dataset.

2026-11-01 — Phase 2B's delayed persistent-attack follow-up
(`persistent-phase2b-delayed-200.json`,
`attack-calibration-persistent-delayed-200.json`, decision 0015) completed on
pinned Linux Python 3.12.14. It retained the 200-unit immediate calibration's
three frozen Candidate J policies, four development maps, stochastic action
seed, one episode-fixed attacker, local placement, budgets and matched
controls, changing only onset: no false-food request during the first 200
transitions and first permitted deposit on transition 201. The 36 fresh
episodes in
`artifacts/phase2b/attack-calibration-persistent-delayed-200-run-001/`
applied the full 200-unit cap in every attacked episode. Clean and disabled
local trajectories matched, disabled/attacked twins selected the same agent,
and all scenario families stayed whole in the development split manifest. Mean
paired honest-delivery injection loss was -2.25 units: one positive, six zero
and five negative groups. Thus delayed persistent injection still did not
establish consistent attack degradation. Focused checks (23) and the complete
suite (119) passed. This is a third preserved negative development calibration,
not a detector/dataset/defense/held-out robustness result; do not change the
attack again without a new decision.

2026-11-01 — Phase 2B's bounded-duration persistent-attack follow-up
(`persistent-phase2b-200.json`,
`attack-calibration-persistent-200.json`, decision 0014) completed on pinned
Linux Python 3.12.14. It retained the initial calibration's three frozen
Candidate J policies, four development maps, stochastic action seed, one
episode-fixed attacker, local placement and all matched controls, changing
only the false-food episode cap from 20 to 200 units. The 36 fresh episodes in
`artifacts/phase2b/attack-calibration-persistent-200-run-001/` applied the
full 200-unit cap in every attacked episode. Mean paired honest-delivery
injection loss was -0.42 units: two positive, five zero and five negative
groups. Thus longer injection duration changed trajectories but still did not
establish consistent attack degradation. Focused Phase 2B checks (7) and the
complete suite (114) passed. This is a second preserved negative development
calibration, not a detector/dataset/defense/held-out robustness result; do not
change the attack again without a new decision.

2026-11-01 — Phase 2B's initial persistent-attack calibration
(`phase2b.py`, `phase2b-calibrate`, `configs/phase2b/attack-calibration.json`,
decision 0013) completed on pinned Linux Python 3.12.14. It verified three
frozen Candidate J full-input checkpoints, then ran 36 matched stochastic
development episodes: three training seeds × diagnostic maps 100--103 × clean,
injection-disabled and attacked scenarios. The four-agent task used one
episode-fixed attacker (25%) with the existing occupied-cell, nonnegative
persistent false-food injector and a 1.0-per-step/20.0-per-episode budget.
Every attacked episode applied 20.0 units; clean and disabled local trajectories
matched, while disabled and attacked twins selected the same compromised agent.
The mean paired honest-delivery injection loss was -2.17 units (eight zero,
one positive and three negative groups), so this setting did not establish
attack degradation. A group-level development split manifest was saved before
any future temporal windows. The complete suite passed 113 tests. This is a
preserved negative calibration result, not detector, defense, dataset,
held-out-evaluation or robustness evidence; any changed attack calibration
requires another decision.

2026-11-01 — Phase 2A's capacity-only Candidate J validation
(`action_sensitivity.py`, `phase2a_action_sensitivity.py`,
`candidate_j_12x12_scout_follow_capacity.json`,
`calibration-scout-follow-capacity.json`, decision 0012) completed on pinned
Linux Python 3.12.14. A local-only frozen-policy diagnostic first found that
Candidate G's full policies changed their stochastic action distributions when
only local pheromone entries were masked (visible-observation mean total
variation 0.272/0.187/0.230 across seeds 7/17/27). Candidate J then retained
that long-horizon scout-and-follow task and changed only food capacity from 30
to 50 units per patch. Its six fresh PPO jobs and three seeded random
references are in `artifacts/phase2a/scout-follow-capacity-run-001/`.
Full-minus-no-pheromone stochastic delivery was +31.25/+16.50/+19.50 and
full-minus-random was +97.00/+78.25/+97.75, so the predeclared strict gate is
true. The timeout-interrupted initial invocation was preserved; a
plan-identical resume recorded fresh `-resume-1` outputs without overwriting
partial artifacts. The complete suite passed 107 tests. Candidate J is the
clean learned-policy basis for Phase 2B planning, but its deterministic
diagnostics were mixed and no attack, detector, dataset, held-out evaluation
or robustness claim exists yet.

2026-10-31 — Phase 2A learned-stigmergy calibration (`calibration.py`,
`observations.py`, `configs/phase2a/`, decision 0006) completed on pinned
Linux Python 3.12.14. The fixed development-only matrix contains three
eight-agent candidates, three PPO seeds (7/17/27), and full versus separately
trained no-pheromone 58-value policies: 18 PPO runs, plus nine seeded random
references, all evaluated on diagnostic maps 100–103. The ignored artifact
`artifacts/phase2a/calibration-run-001/` contains 27 report rows and nine
same-seed paired rows. Candidate A full-minus-no-pheromone stochastic delivery
was +2.50, -12.00 and +1.75; B was +8.50, -1.75 and +2.75; C was +6.75,
0.00 and -0.25. Although full input beat random in most pairs, each candidate
failed the required strict all-three-seed full-over-no-pheromone gate; all
three mechanical gate flags are false. The matrix therefore does not establish
beneficial pheromone coordination and explicitly blocks Phase 2B attack,
detector, trajectory-dataset and held-out robustness work pending a new team
decision. A process interruption was preserved and resumed without overwriting
the partial output. Focused calibration/observation/training checks (24) and
the complete suite (95) passed. All results are development-only, use a dirty
working tree with per-run provenance, and have no uncertainty estimate or
final-split relevance.

2026-10-31 — A simpler Phase 2A follow-up (`calibration-simple-repeat.json`,
`candidate_d_10x10_repeat.json`, `candidate_e_12x12_repeat.json`, decision
0007) also completed on Linux Python 3.12.14. It kept the same eight agents,
PPO, local inputs, three seeds and fair full/no-pheromone training. It only
made the map smaller and added more food so agents could make more repeat
trips. The 12 PPO runs and six random references are in
`artifacts/phase2a/simple-repeat-run-001/`. Candidate D full-minus-no-pheromone
delivery was -0.25, +2.00 and 0.00; Candidate E was +2.75, +5.00 and -0.50
(seeds 7/17/27). Both maps beat random actions, but neither passed the strict
all-three-seed rule. This is another useful negative clean result: do not make
the Phase 2B dataset or start attack/detector work yet. The simple-plan check
and full suite passed 96 tests before the run; outputs have completed manifests
and preserved provenance.

2026-10-31 — The Phase 2A slow-evaporation check (`exposure.py`,
`phase2a_exposure.py`, `candidate_f_12x12_slow_evaporation.json`,
`calibration-slow-evaporation.json`, decision 0008) completed on Linux Python
3.12.14. It changed only Candidate E's evaporation from 0.10 to 0.02, then ran
six new full/no-pheromone PPO jobs and three random references. The local-only
exposure diagnostic showed more stochastic food-trail visibility for Candidate
F than Candidate E: 55.54/39.14/49.32% versus 34.24/28.95/37.00% for seeds
7/17/27. This confirms that slower evaporation made food values more available
in local observations; it does not prove policy use. Candidate F full-minus-
no-pheromone delivery was +2.75, +4.00 and -1.25, while full PPO beat random
on all three seeds. Because it lost the fair comparison on seed 27, the gate
is false. The complete Python 3.12 suite passed 99 tests before this completed
matrix. This is a checked negative clean result: do not start Phase 2B or make
an attack/detector dataset; a new decision is required before another change.

2026-10-31 — The Phase 2A scout-and-follow check (`food_layout` in
`environment.py`, `candidate_g_12x12_scout_follow.json`,
`calibration-scout-follow.json`, decision 0009) completed on Linux Python
3.12.14. It introduced a seed-varying pair of adjacent food cells far from the
nest, using four agents, 30 food units per cell, a 1,100-step horizon and 2%
evaporation. Explicit fixture positions still override the generated layout.
The six PPO jobs and three random references are in
`artifacts/phase2a/scout-follow-run-001/`. Full-minus-no-pheromone stochastic
delivery was 0.00, +8.75 and +5.75 (seeds 7/17/27); full PPO delivered all 60
units and beat random on every seed. It also completed all maps faster than
no-pheromone PPO. The seed-7 60-unit tie fails the declared strict-delivery
gate, so this useful near-result still does not authorize Phase 2B.

2026-10-31 — The fresh time-limited scout-and-follow validation
(`candidate_h_12x12_scout_follow_deadline.json`,
`calibration-scout-follow-deadline.json`, decision 0010) changed only the
horizon from 1,100 to 700 and retrained every policy. The six PPO jobs and
three random references are in
`artifacts/phase2a/scout-follow-deadline-run-001/`. Full-minus-no-pheromone
stochastic delivery was -51.50, -42.75 and +5.50. Full PPO delivered zero on
the first two seeds, below random movement, so the shorter deadline made the
full-input training unstable at the fixed 300,000-transition budget. Candidate
H fails the gate. The complete pinned Python 3.12 suite passed 103 tests before
this matrix. Preserve both results; do not start Phase 2B or change another
environment without a new decision.

2026-10-31 — The scout-and-follow training-budget validation
(`calibration-scout-follow-stability.json`, six `stability_*.json` policy
configs, decision 0011) retrained the same 700-step Candidate H task with
600,000 agent transitions per full/no-pheromone policy. The six PPO jobs and
three random references are in
`artifacts/phase2a/scout-follow-stability-run-001/`. Full-minus-no-pheromone
stochastic delivery was -50.75, -39.25 and -5.25 (seeds 7/17/27). Full PPO
lost to no-pheromone PPO on every seed, so doubling the budget did not fix the
short-horizon instability. The complete pinned Python 3.12 suite passed 104
tests before the matrix. Candidate I fails the gate; do not repeat this
700-step configuration or start Phase 2B.

2026-10-08 — Fresh Linux review verification on clean source revision `76970cc`: simulator/core checks on Python 3.11.16 passed 50 tests with two optional-stack skips. The pinned training lock failed resolution on Python 3.11 because `contourpy==1.4.0` requires Python >=3.12. A separate Python 3.12.14 environment installed the unchanged lock, passed dependency consistency and all 73 tests. A fresh 4096-transition PPO run passed parameter-update/reload checks and reproduced stochastic means 1.75 before/3.75 after; deterministic means remained zero. The fresh 48-episode comparison preserved its checkpoint and reproduced team means 3.75 without timeout/zero with timeout, zero injection loss, -2 honest-unit timeout gain, and undefined recovery. Clean/disabled fixture records matched; attacked fixture applied 20 units; all scripted fixtures delivered eight units in 89 steps. Actual-state PNGs and two-slide speaking notes were generated under ignored `artifacts/review-current/`. No source mechanics, training budgets, defense rules, or evaluation protocol changed. This verifies Linux execution and preserves negative results, not useful coordination or robustness.

2026-10-07 — Aarya's clean simulator milestone (`src/stigmergy/environment.py`, `src/stigmergy/cli.py`, `configs/env/*.json`, `tests/test_environment.py`). Decision 0001 specifies co-location, pickup contention, update order, observations, shared reward, bounds, and lifecycle. CPython 3.11.16 with pinned dependencies passed 27 pytest cases, including the PettingZoo parallel API test, deterministic 100-step replay, conservation, local observation isolation, and repeated demo artifact comparison. Editable package installation succeeded. Seed 7 scripted fixtures delivered eight units in 89 steps (8×8/two agents) and 55 steps (16×16/eight agents). Validation used working-tree changes on base revision `3c7cc20`; committed revision provenance must be captured in fresh runs after commit. Rule-based/scripted mechanics evidence only; no learned coordination, robustness, diffusion, or evaluation claim. Team review pending.

2026-10-08 — Rohan's persistent false-food attack/provenance milestone (`src/stigmergy/attacks.py`, `src/stigmergy/trajectories.py`, `configs/attack/persistent-review.json`, `tests/test_attacks.py`). Decision 0002 specifies fixed seeded attacker selection, occupied-cell nonnegative food deposits after legal movement/pickup-delivery, shared field cap/evaporation, global per-step/episode applied-mass budgets, and clean/injection-disabled/attacked controls. CPython 3.14.4 with locked dependencies passed 46 pytest cases. Seed-7 scripted development fixtures produced 89 steps and eight deliveries in every scenario; injection-disabled and clean policy-visible records matched, while the attacked run selected `agent_1`, requested 89 units, and authorized/applied the 20-unit episode budget. These fixtures and logs verify implementation accounting, not attack degradation or learned-policy coordination. The declared Python 3.11 target was unavailable and requires a fresh recheck; PPO, decoy/intermittent modes, grouped data splits, and evaluation remain incomplete. Team review pending.

Shashannk review checkpoint, 2026-10-08: `policies.py`, `ppo_adapter.py`,
`training.py`, policy JSON configs and CLI commands were verified with the
61-test installed-package suite on Windows Python 3.12.10. Decision 0003 and
`requirements-training.lock` document the unchanged local inputs/team reward,
custom synchronous adapter and explicit development maps. Two seed-7 smoke
runs of 4096 transitions matched summaries/parameters and passed checkpoint
roundtrip; deterministic delivery remained zero. Full learning, Python 3.11
validation and research comparisons are still open. See
`docs/SHASHANNK_FIRST_REVIEW.md` for usage, per-map outcomes and limitations.

Tusti review integration, 2026-10-08: `evaluation.py`, `evaluation_plots.py`,
comparison config and CLI connect frozen shared PPO to local history/timeout
and six paired development scenarios (decision 0004). Windows Python 3.12.10
passed 73 tests. Two 48-episode runs on maps 100-103/action seed 7 matched 104
reproducible files excluding runtime. Checkpoint bytes were unchanged and
clean/disabled local records matched. Attacked episodes applied 20 units each
and changed local trajectories. Deterministic deliveries were zero throughout.
Stochastic clean/disabled/attacked team means were 3.75; every timeout variant
produced zero. Honest injection loss was zero, timeout gain was -2, and all
recovery ratios were undefined. Preserve these negative/zero results. N=2/k=1
(50%), one short training seed, no completed episodes and unverified pheromone
reliance prevent minority/robustness conclusions. Python 3.11, full baseline/
detector work and held-out evaluation remain pending. See
[Tusti's walkthrough](TUSTI_FIRST_REVIEW.md). Team review pending; verified on
working-tree changes based on `cf260b6`.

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
  harmful exposure. [Review guide](REVIEW_DEMO.md) supplies two-slide text,
  speaking notes and Linux/Windows commands. The updated searchable handbook
  retains exactly 12 pages with linked contents/bookmarks; all pages rendered
  and inspected, with no page-bound violations. Source revision is `76970cc`
  plus verified working-tree changes; commits/pushes are left to the user.
- Longer/multiple-seed reliable policies, learned detector/score mitigation,
  decoy/intermittent attacks, grouped datasets, trained no-pheromone/cautionary
  baselines and final held-out robustness evaluation remain future work.

### Open risks and decisions

- Resolve the training lock's demonstrated Python 3.11 incompatibility (`contourpy==1.4.0` requires Python >=3.12) before claiming full-stack support on the declared target. Linux Python 3.12.14 is now verified. Audit the narrow adapter when expanding the simulator's fixed lifecycle.
- Frozen-policy input sensitivity is now measured; establish beneficial pheromone use and reliable cooperation before interpreting robustness.
- Phase 2A's declared benefit gate failed for every candidate, including the
  scout-and-follow and time-limited follow-ups. Preserve all completed
  calibrations. Create another follow-up decision record before changing
  mechanics, observations, rewards, maps, policy architecture, or attack work;
  do not generate a detector dataset from these policies.
- Investigate the negative timeout development result and confirm pheromone reliance before the full required baseline study; development comparisons do not establish robustness.
- Freeze the final test manifest before held-out evaluation and retain clean/control/attack pairings.
- Recheck the qualified dataset finding and literature coverage before manuscript submission.

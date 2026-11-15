# Review 2: Team script and learning notes

For Tusti, Rohan, Shashannk and Aarya. Prepared 5 November 2026 for the 6 November review.

## How to use this document

Read only the paragraphs under **Say this** aloud. Everything below them is preparation material. Rehearse with the slides open, rather than memorising the entire learning guide. Speak slowly when pointing to a diagram or reading a result. Explain the idea before using its technical name.

This script follows the live 21-slide Canva deck inspected on 5 November 2026. The live deck includes a conceptual illustration at slide 3, moving Scope to slide 6. Tusti therefore covers 1-6 and Rohan covers 7-10. The implementation handoffs remain as agreed. Slide ownership is presentation responsibility, not a claim about who wrote each module.

Target: approximately 18-19 minutes including pointing, short pauses and handoffs, excluding questions. The spoken sections total 2,192 words: about 17 minutes at 130 words per minute, plus brief pauses and handoffs. Rehearse once with a timer. Detailed notes do not count toward presentation time. Do not read every paper, table cell or software name aloud.

| Speaker | Slides | Approximate time | Main responsibility |
| --- | --- | --- | --- |
| Tusti | 1-6 | 4 min 10 sec | Problem, illustration, feedback and scope |
| Rohan | 7-10 | 3 min 40 sec | Literature, requirements and stack |
| Shashannk | 11 | 1 min 40 sec | Architecture |
| Aarya | 12-15 | 4 min 50 sec | Implementation, comparisons and clean results |
| Shashannk | 16 | 1 min 30 sec | Attack calibration |
| Aarya | 17 | 1 min 35 sec | Corpus, CSV and pending data work |
| Shashannk | 18-21 | 1 min 15 sec | Timeline, references and closing |

**Evidence rule:** Candidate J, attack losses and the full corpus counts are previously recorded research results. The original large run artifacts are absent from this checkout. The November audit independently checked code, tests and small integrations, not the full research matrices. Do not say the team reran the full study during this audit.

**Source revision:** main `32996c86c7f60847d70b0767b8aab612a4e48fe0`, with previously audited implementation at `72c1ddf`. Phase 2A original `b20319f`, Phase 2B original `67b3c7a`; audit fixes `0ec8349` and `0aa1219`. The current Canva presentation is the source for slide order and visual explanations. This task does not change the presentation or run experiments.

## Contents

- Slides 1-6: Tusti's opening and project framing.
- Slides 7-10: Rohan's literature and requirements.
- Slide 11: Shashannk's architecture walkthrough.
- Slides 12-15: Aarya's implementation and Phase 2A results.
- Slide 16: Shashannk's Phase 2B attack calibration.
- Slide 17: Aarya's corpus and CSV explanation.
- Slides 18-21: Shashannk's timeline and closing.
- Shared preparation: mechanics, PPO, features, data boundaries and panel answers.
- Sources and rehearsal checklist.

## Slide 1 - Cover | Tusti | 25 seconds

### Say this

> Good morning. We are Tusti, Rohan, Shashannk and Aarya, presenting our second review of Securing Stigmergic Communication in Cooperative Multi-Agent Reinforcement Learning Swarms, under Professor Bhaskarjyoti Das. We will explain what we added after Review 1, what our experiments showed, and what still needs to be completed.

### Point to / do this

Look at the panel while introducing the team. Do not read the project ID or date aloud. Advance after explaining what the presentation will establish.

### Understand this

The project studies simulated agents retrieving food. It does not demonstrate physical robots. The title describes the intended security study, not a completed security guarantee. Review 2 contains a positive clean-policy result, negative attack-calibration results and implemented data tooling. There is no trained learned defense yet.

Academic Phase-I/Phase-II are course stages. Internal Phase 2A/2B are work packages: 2A checks useful clean pheromone coordination; 2B investigates attacks and data preparation. The similar names do not mean academic Phase-II is already finished.

### Likely questions

- **What is your main objective?** Evaluate whether a defense using only local history and own progress can protect learned pheromone coordination without harming normal retrieval.
- **Is the defense complete?** No. We have a timeout baseline and data infrastructure. A learned detector and mitigation remain pending.

## Slide 2 - Introduction | Tusti | 55 seconds

### Say this

> Our agents work together to find food and bring it back to a nest. Each agent sees only nearby cells. All agents use the same learned PPO policy, but they make decisions from their own local views.
>
> They can coordinate through food and home pheromone left in the environment. The security problem is that a compromised agent can add misleading food pheromone. The field does not tell us who left a trail, so we cannot simply give each trail author a trust score.
>
> In Review 1, we established the simulator, training pipeline, injection and timeout baseline. For Review 2, we first checked whether pheromone actually helps. We then tested attacks and built the logging and corpus pipeline. Consistent attack damage and successful learned defense remain unproven.

### Point to / do this

Follow the task, communication, security problem and research question in order. At the lower comparison, contrast the two reviews in one sentence each. Do not repeat the complete implementation list.

### Understand this

Parameter sharing means one set of policy weights is reused by every agent. It does not mean they receive one common global observation or always take identical actions. Their positions, carrying state, nearby fields and sampled actions differ.

Pheromone is a shared numerical concentration at each cell. Contributions combine in that field. The policy receives the total local concentration, not a list of author-labelled deposits. An offline simulator can record attacker events for analysis, but giving that knowledge to a runtime defense would break the local-information constraint.

The research gap is a question to evaluate: whether a lightweight local temporal defense can work for learned coordination across unseen conditions, with measured false alarms and clean cost. Fake trails and minority disruption are established prior ideas.

### Likely questions

- **Are PPO and the local agent different robots?** No. The simulated agent uses the shared PPO policy to choose its action. A future detector would be an additional decision aid, not another physical agent.
- **What changed most since Review 1?** Fair trained comparisons, clean-policy calibration, frozen-policy attack evaluation and validated corpus/CSV tooling.

## Slide 3 - Understanding Stigmergy and the Threat | Tusti | 70 seconds

### Say this

> This picture explains stigmergy, which means communicating indirectly through changes in the environment.
>
> On the left, the home is at the bottom and food is near the top. The dotted trail represents a shared environmental signal. One agent leaves a trace, and another agent can later respond to it without receiving a direct message.
>
> On the right, the orange agent represents a compromised agent. The red branch leads toward a location with no food, while the genuine food location is still present. Such a false signal could waste search time or reduce deliveries.
>
> Red is only a colour used to explain the attack to us. Our agents do not see a red label saying malicious. They see the combined local field. Also, this is a conceptual illustration of a possible failure. Our current attack experiments have not shown consistent delivery damage.

### Point to / do this

Point to left home, dotted turquoise trail and food. Then point to right orange agent, red branch and dashed empty circle marked No food. Finish by pointing to the genuine food on the right. Pause before explaining the colour limitation.

### Understand this

The picture is not a simulator screenshot or a measured trajectory. It illustrates the threat mechanism. Its caption about false signals reducing deliveries describes a possible consequence, not the result of Candidate J's current attacks.

Food pheromone is deposited by carrying agents after pickup/delivery processing. Empty agents deposit home pheromone according to the nest-anchored movement rule. The names describe intended coordination signals, not guaranteed distance maps. An agent may learn to respond to these fields together with other observations. It does not have a hard-coded obligation to follow the largest number.

The attacker does not draw an arbitrary remote branch in the code. It adds nonnegative false-food concentration at its own post-movement occupied cell, subject to budgets and the shared cap. The illustration abstracts many successive local deposits.

### Likely questions

- **Can agents identify the orange attacker?** Not from a privileged attacker label. Colour and identity are explanatory or audit information.
- **Have you demonstrated this exact diversion?** This image explains the hypothesis. The recorded persistent attacks did not establish consistent degradation against the selected policy.

## Slide 4 - Outline | Tusti | 15 seconds

### Say this

> We will cover the feedback from Review 1, our scope and literature, then the requirements and architecture. After that, we will explain the new implementation, clean comparison results, attack calibration, dataset progress and remaining timeline.

### Point to / do this

Advance promptly. This slide is a route map, not a second introduction.

### Understand this

The order separates the research motivation from implementation evidence. Phase 2A asks whether pheromone helps in the clean task. Phase 2B asks what injection changes under a frozen policy. Data engineering follows those comparisons; it must not be mistaken for completed detector training.

### Likely questions

- **Where are the actual results?** Clean results are slide 15, attack calibration is slide 16, and the recorded corpus/export counts are slide 17.

## Slide 5 - Suggestions from Review 1 | Tusti | 45 seconds

### Say this

> Two important questions from the earlier review were how we would build a suitable dataset and how we would manage a complicated implementation.
>
> Our response is to work in stages and test each stage before continuing. We first validate the simulator and PPO, then check clean pheromone usefulness, measure attack effects and prepare the data pipeline. Detector and defense work comes after that foundation.
>
> For the dataset, we generate matched clean, injection-disabled and attacked episodes. We separate what an agent can observe from what only the simulator knows. We have implemented the development corpus and CSV export, while final exposure labels and dataset splits are still pending.

### Point to / do this

Read each feedback category from the left and explain its response from the right. Do not imply that every action mentioned in a response is already finished.

### Understand this

The slide combines implementation planning with a status report. Its first response includes label validation and grouping before splits as commitments. The corpus exists as development evidence, but validated exposure targets and final train/validation/test partitions do not exist yet.

Managing complexity means isolating changes, keeping versioned configurations, checking clear input/output boundaries and preserving failures. A script that runs without crashing is not enough: the clean policy must have a useful baseline, the attack must be measured against a matched control, and detector data must respect timing and information boundaries.

The broader faculty guidance also asks for deeper literature coverage, a clear gap, new code and a concrete dataset plan. The 30+ relevant-paper expectation remains incomplete; do not present this slide as proof it has been satisfied.

### Likely questions

- **Why not train the detector immediately?** The current attacks do not reliably harm retrieval, and exposure labels and grouped final partitions still need validation.
- **Does that mean dataset work was wasted?** No. The corpus/export pipeline preserves evidence and tests data quality without pretending that it is a final detector dataset.

## Slide 6 - Scope and Objectives | Tusti | 40 seconds

### Say this

> Our scope is simulation-based cooperative food retrieval. Agents use local sensing and a shared PPO policy. The primary attacker can add bounded false-food pheromone only where it is located. It cannot erase trails, change rewards or modify the policy.
>
> The defense we intend to study must also remain local. It can use recent observations, revisits and the agent's own progress, but not attacker identities or a global map.
>
> We have established a clean development benefit and the data tooling. Next we need better-supported attack calibration, validated labels and local defense evaluation on unseen conditions. Rohan will now explain the literature and requirements behind these choices.

### Point to / do this

Distinguish Scope from Objectives. Finish at the current-status line so the panel hears the completed/pending boundary before the handoff.

### Understand this

Bounded means a per-step request limit, an episode budget and a shared concentration cap. Nonnegative means adding signal only. A local defense cannot know which agent wrote a field value. No direct messaging, voting, reputation network or global resource map is available to it.

The required eventual comparisons include undefended PPO, separately trained no-pheromone PPO, timeout and a documented cautionary-pheromone adaptation. The cautionary baseline, learned detector and held-out comparison are future work. Decoy and intermittent modes are also not implemented by the current persistent injector.

### Likely questions

- **Why restrict the attacker?** To define an auditable environmental-signal attack rather than allowing unrelated reward, policy or global-state manipulation.
- **What is outside the scope?** Hardware validation and runtime defenses that depend on privileged global information or extra direct communication.

## Slide 7 - Closest Prior Work | Rohan | 60 seconds

### Say this

> Our closest prior work is Hacking the Colony. It already studies misleading food pheromone, disruption by a minority and a cautionary-pheromone defense in simulated foraging.
>
> This matters because we should not claim that fake trails or minority disruption are new. The paper gives us a relevant attack mechanism and a defense reference.
>
> However, results under its controller and task assumptions do not automatically establish what will happen with our shared PPO policy. Our candidate research direction is to evaluate a local-history defense for learned coordination, including unseen conditions, false alarms and the cost during normal operation. That remains a research question, rather than a completed novelty claim.

### Point to / do this

Follow closest work, strength, boundary and candidate gap. Emphasise the difference between learning from prior work and claiming its established ideas as our contribution.

### Understand this

Cautionary pheromone is an additional warning/avoidance mechanism in prior work. Adapting it requires documenting what extra state or signal is allowed, how it updates and how it changes actions. Our current two-channel simulator does not silently contain a completed cautionary adaptation.

A fair novelty discussion needs both a precise problem and a broad enough survey. Showing one related paper is insufficient to prove nobody has addressed local temporal defenses. We can explain our proposed evaluation focus while keeping publication claims conditional.

### Likely questions

- **How are you different from this paper?** We are investigating a parameter-shared learned policy and strictly local temporal mitigation with explicit clean-cost and unseen-condition evaluation. Those proposed differences still need final evidence.
- **Is cautionary pheromone implemented?** Not as the required documented adaptation in our current work.

Source: [Hacking the Colony, AAMAS 2022](https://ifaamas.org/Proceedings/aamas2022/pdfs/p27.pdf).

## Slide 8 - Learned Coordination and Pheromone Literature | Rohan | 65 seconds

### Say this

> This table groups the work that supports our design. Learned-stigmergy papers show that environmental traces can support learned coordination, but they use different tasks and learners. That is why we directly test whether pheromone helps our PPO setup.
>
> Work on pheromone sensing and density also shows that normal swarm conditions can create coordination limits. For our future detector, congestion, saturation and resource depletion must be considered before labelling unusual behaviour as an attack.
>
> The foundations and automatic-design papers help us make field assumptions and experiments explicit. The PPO paper supplies the learning algorithm. Using PPO alone does not establish swarm coordination or robustness; our comparisons must show those outcomes separately.

### Point to / do this

Read across one row at a time: related work, what it contributes, then why it matters here. Do not read every linked author name or DOI. End with the PPO row.

### Understand this

Xu and colleagues' stigmergic learning and Aina/Ha's coordination work motivate learned environmental communication, but they are not our exact implementation. Phormica is a physical artificial-pheromone release/detection platform, not evidence that our project ran physical robots. Hunt and colleagues study limits at high density. De Nicola and colleagues discuss virtual stigmergy; Salman and colleagues study automatic design of swarm behaviours.

The false-alarm implication is ours: if benign crowding or depleted food causes poor progress, a future detector must not automatically call it malicious. These papers are not being cited as proof that they trained our proposed detector.

PPO is on-policy: it collects experience using its current policy, then updates that policy. Its clipped objective limits the incentive for excessively large probability changes during one update. It is not a hard safety guarantee or a rule that the action probabilities can never change substantially across training.

### Likely questions

- **Does learned stigmergy already exist?** Yes. We do not claim to invent it.
- **Why is a no-pheromone comparison necessary?** A learner might solve a small task through other local cues or exploration. We must measure the extra value of pheromone access.

Sources: [Xu et al.](https://doi.org/10.1109/TNNLS.2021.3056418), [Aina and Ha](https://doi.org/10.1007/s10015-025-01089-z), [Phormica](https://doi.org/10.3389/frobt.2020.591402), [Hunt et al.](https://doi.org/10.1098/rsos.190225), [Virtual Stigmergy](https://doi.org/10.1016/j.scico.2019.102345), [Automatic Design](https://doi.org/10.1038/s44172-024-00175-7), [PPO](https://arxiv.org/abs/1707.06347).

## Slide 9 - Security Literature and Gap Synthesis | Rohan | 55 seconds

### Say this

> The security literature helps us define the evaluation carefully. Adversarial MARL work studies attack types and how a minority can influence a cooperative team. But changing actions or policies is different from our attacker adding bounded pheromone at occupied cells.
>
> Security benchmarks help with organising comparisons and testing unfamiliar adversaries. They do not directly supply our pheromone trajectories. Broader trust approaches can depend on identities or communication that our local defense does not have.
>
> The systematic review helps organise the literature, but its paper records are not agent trajectories. Together, these sources support matched controls, benign false-alarm checks, clean-performance cost and testing on unseen conditions. Our broader literature coverage is still ongoing.

### Point to / do this

Move down the table. On the bottom row, explain the proposed direction and the evidence still required. Do not imply all listed resources have the same status as peer-reviewed research papers.

### Understand this

The adversarial survey provides categories; Li and colleagues study adversarial minority influence through a different intervention mechanism. PoolFlip is a cyber-defense environment. The adversarial MARL benchmark is a software resource. Swarm Oracle and TRiSM discuss broader agreement/trust/security questions with assumptions beyond our local field sensing. None is a drop-in dataset for our complete protocol.

There are several meanings of data: research bibliography, benign robot measurements, simulator source code, attack trajectories and a labelled detector dataset. They are not interchangeable. A public resource can guide engineering without providing the particular examples and targets needed for our model.

### Likely questions

- **Have you completed the 30-paper survey?** No. We have critically organised current references, and deeper coverage remains ongoing.
- **Why generate data instead of downloading it?** The reviewed resources did not establish a standard dataset matching the full local-policy, field-injection and matched-control protocol. This is a qualified search finding, not proof of universal absence.

Sources: [Adversarial MARL survey](https://doi.org/10.1145/3708320), [Minority Influence](https://arxiv.org/abs/2302.03322), [PoolFlip](https://arxiv.org/abs/2508.19488), [Benchmark](https://github.com/BUAA-TrustworthyMARL/adv_marl_benchmark), [Swarm Oracle](https://arxiv.org/abs/2509.15956), [TRiSM](https://doi.org/10.1016/j.aiopen.2026.02.006), [Systematic review](https://doi.org/10.3390/s26134227).

## Slide 10 - Requirement Specification and Stack | Rohan | 40 seconds

### Say this

> Our requirements cover both the simulator and trustworthy comparisons. We need a seeded grid, local observations, a shared policy and a separately trained no-pheromone baseline under equal settings. Attack runs must use matched controls and keep local records separate from privileged metadata.
>
> We preserve seeds, configurations and checkpoints, validate records, and prevent accidental output overwriting. The implementation uses Python 3.12, NumPy and PettingZoo for the environment, with PyTorch and Stable-Baselines3 for PPO. JSON, JSONL and CSV store the records, while pytest checks the contracts.
>
> Shashannk will now walk through how these parts connect.

### Point to / do this

Explain the requirement table first. Use the stack beneath it as supporting detail; do not turn it into a long library list.

### Understand this

PettingZoo's parallel interface accepts the team's actions and returns observations/rewards/outcomes for all live agents. NumPy stores numerical grids. The custom SB3 VecEnv adapter exposes agent slots while preserving one interacting world. PyTorch performs neural-network computation and SB3 supplies PPO. GPU acceleration is optional for this development setup.

JSON describes nested configuration/metadata. JSONL stores one JSON object per line for sequential trajectories. CSV is a derived table for inspection. A manifest records where data came from and its status. A schema states the column meanings and allowed input families.

The training lock was verified with Python 3.12. Do not advertise Python 3.11 compatibility merely because an older target said 3.11. Document tooling is separate from simulation/training dependencies.

### Likely questions

- **Do you need a GPU?** Not for the small verified development checks. Larger experiments may benefit from one.
- **Is scikit-learn detector training complete?** No. Logistic regression and a small random forest are planned candidates, not completed results.

Sources: README, requirements-training.lock, [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/), [SB3 PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

## Slide 11 - Architecture | Shashannk | 100 seconds

### Say this

> Read this diagram from left to right. The first column is clean policy development. The simulator gives each agent a local observation, PPO chooses actions, and the simulator supplies rewards. We train full-input and no-pheromone policies separately, then compare them with random actions.
>
> The selected full-input checkpoints move to the middle column. Here we freeze their weights and run matched clean, injection-disabled and attacked episodes. The local controller sends actions to the simulator, and the simulator returns the next local view. Injection changes the shared field, not the policy weights.
>
> The right column records the evidence. Local records go into the model-observable part of the corpus, while privileged attack information stays in the audit part. The CSV exporter reads local records and produces observation and history columns with an explicit schema.
>
> The dashed bottom row is future work: validated labels, grouped splits and windows, a local detector with mitigation, and held-out evaluation. Audit information may help build offline label targets, but it must not become a detector input. The current Phase 2B triplets use no defense. Aarya will now explain the implementation and clean comparisons.

### Point to / do this

Start at the top-left training box and move down that column. Trace the full-checkpoints arrow into the top-middle box. Point down to controller and simulator, then trace the feedback arrow back upward. Move right to logs, corpus and CSV. Finish at the dashed orange row. Do not jump between every filename.

### Understand this

The diagram shows a workflow, not a literal Python import graph. The top caption means CLI commands, versioned configurations and seeds control each stage. Training does not read the later exported CSV. PPO gathers its own online rollout experience.

In training, each agent is an SB3 environment slot, but the slots interact inside the same grid. They are not four independent worlds. The actor and local critic share the agent-local input convention. There is no global centralized critic hidden in the diagram.

At action time, O_t is the 58-value observation and H_t is the separately logged 12-feature history. PPO receives O_t. The history extractor uses O_t and past executed actions. After action A_t, the world produces O_(t+1), reward and outcomes. These later outcomes cannot be used as if known before A_t.

The optional timeout marked by an asterisk belongs to separately configured baseline comparisons. It is implemented, but it is not active in the current Phase 2B triplets. The learned detector and score-based action mitigation in the bottom row do not exist yet.

The audit-to-label arrow is offline only. Future targets must account for injected concentration that remains after the injector stops, including evaporation and clipping. Knowing a deposit happened is not already a validated exposure label.

### Likely questions

- **Where is learning happening?** In the left column during PPO training. Middle-column evaluations freeze the trained weights.
- **Does the detector receive all 70 inputs already?** No detector is fitted. The CSV exposes 70 candidate local input columns, while PPO currently consumes 58 values.
- **Are attack identities available to the policy?** No. They remain in audit metadata and accounting.

Sources: training.py, ppo_adapter.py, observations.py, evaluation.py, defense.py, attacks.py, phase2b.py, phase2b_corpus.py, phase2b_dataset.py; output/review2/assets/REPOSITORY_ARCHITECTURE.md.

## Slide 12 - New Code | Aarya | 60 seconds

### Say this

> This table shows the concrete code added since Review 1. Phase 2A adds observation masking and fair calibration, so the full and no-pheromone models train under matching settings. Resume checks prevent changed inputs or invalid completed records from being silently reused.
>
> Local diagnostics measure whether pheromone is visible and whether changing those inputs changes action probabilities. These are diagnostics, not detector scores.
>
> Phase 2B adds frozen-policy comparisons, delayed injection, a corpus builder and a CSV exporter. We also strengthened checks for complete scenario groups, consistent provenance and valid local data.
>
> The pinned Python 3.12 suite passed 162 tests. A separate 4,096-transition smoke check verified a policy update and checkpoint reload. These checks establish implementation behaviour, not a successful attack or defense.

### Point to / do this

Move down the first column and explain one purpose/output per row. Point to the verification row last. If asked for code, use the key-file map in shared preparation rather than reciting the entire repository.

### Understand this

The fairness fix rejects pairs with unequal training budgets, maps or optimizer settings. The existing checked-in pairs matched already; the loader previously accepted malformed alternatives. This audit correction does not independently invalidate or reproduce the historical Candidate J numbers.

Resume integrity means binding configuration/source inputs and recorded child artifacts with hashes, then checking them before reusing a completed result. Old unverifiable runs are preserved but require a fresh output rather than pretending their evidence meets the new contract.

Phase 2A independently went from 107 baseline tests to 116 after fixes. Phase 2B went from 124 to 162; merged main also passed 162. Do not add 116 and 162 because the later suite includes inherited functionality. The fresh smoke was a tiny two-agent integration, not the six-job Candidate J matrix. Repeatable tiny four-agent rollouts checked the corpus/CSV path without recreating the full historical corpus.

### Likely questions

- **What does an action-sensitivity result prove?** That action probabilities respond to input changes in that diagnostic. It does not alone prove useful coordination or malicious-signal detection.
- **What invalid data do you reject?** Non-finite values, invalid actions, malformed Booleans, missing scenario variants, duplicate groups and conflicting map/seed provenance, among other checks.

Sources: docs/REVIEW2_AUDIT.md; decision 0017; audit fixes 0ec8349 and 0aa1219.

## Slide 13 - Fair Comparisons | Aarya | 70 seconds

### Say this

> Before attacking the policy, we needed to show that pheromone is useful in the clean task. Otherwise, protecting the pheromone channel would have a weak experimental basis.
>
> Full PPO receives all 58 local values. The no-pheromone model is trained from scratch with the same 18 food and home pheromone entries replaced by zeros, during both training and evaluation. Other local information remains available. Random actions provide another reference.
>
> The two PPO modes use the same maps, seeds, architecture, rewards, settings and requested training budget of 300,000 agent transitions. The only intended difference is access to pheromone inputs.
>
> Our development gate requires full PPO to beat both references in stochastic mean deliveries for each training seed: 7, 17 and 27. This is stronger than choosing one favourable seed, but it is still a small development comparison.

### Point to / do this

Point to the two policy definitions before the fairness line. Emphasise separately trained and both training and evaluation. End at the all-three-seed gate.

### Understand this

The 18 masked values are two pheromone channels across nine local cells: 3 × 3 × 2. The vector still has 58 positions, so the network shape is unchanged. Forty other entries remain. Masking happens on copied policy inputs; fields still exist and evolve in the simulator. This isolates information access rather than changing field mechanics.

Review 1's frozen-policy ablation took a policy trained with pheromone and hid pheromone only during evaluation. That probes sensitivity under a changed input distribution. It is not the same baseline as learning from scratch without pheromone throughout.

An agent transition is one agent's observation/action/reward/next-observation experience. With four agents, one world step yields four agent transitions. Requested training totals may round up to finish a rollout. The slide correctly says requested 300,000 rather than promising an exact stopping count.

A training seed controls learning randomness; a map seed creates a layout; an action seed controls sampled evaluation actions. These are different axes of variation. Same action seed does not force identical later actions when policies produce different probabilities.

### Likely questions

- **Does no-pheromone mean removing the field from the environment?** No, it means masking those input entries for a separately trained model.
- **Is random a trained model?** No. It is a seeded action reference and does not consume a PPO training budget.
- **Is passing the gate statistical significance?** No. It is the declared development selection rule.

Sources: observations.py, calibration.py, docs/PHASE2A_CALIBRATION.md; decisions 0006 and 0012.

## Slide 14 - Selected Environment | Aarya | 65 seconds

### Say this

> Candidate J is the clean environment selected after the earlier investigations. It uses a 12 by 12 grid, four agents, a two by two nest and a three by three local view for each agent.
>
> Two neighbouring food cells form a distant cluster. Each contains 50 units, so there are 100 units in total. Episodes allow up to 1,100 steps, and pheromone loses two percent of its current concentration each step.
>
> Earlier candidates gave mixed comparisons. One reached a food-capacity ceiling, while shorter horizons made learning unstable. For J, we kept the stable long horizon and increased food capacity to test that ceiling explanation. PPO settings stayed unchanged. We trained two input modes for three seeds, giving six fresh PPO jobs.

### Point to / do this

Explain setup first, earlier problems second and the reason for J third. This slide has no grid screenshot: describe a far-away adjacent pair rather than implying a particular fixed food coordinate.

### Understand this

The nest occupies the top-left 2 × 2 region. The distant cluster's location varies with the map seed. Agents are not given absolute coordinates or a global target. There are no implemented obstacles or diffusion in this setup.

Candidate G had 30 units per food cell, so 60 was the maximum. A tie at 60 cannot reveal a strict delivery advantage if both finish; faster completion can still differ. J changes capacity to 50 per cell while retaining the long-horizon structure. Do not claim this proves the ceiling was the only causal reason for earlier results.

A-E produced mixed results. F reduced evaporation to 2%, improving visibility but still lost on seed 27. G came closest but tied at capacity for one seed. H's 700-step horizon destabilized learning; I's 600,000-transition budget did not resolve it. J preserved the useful long horizon and tested capacity alone relative to G.

For J, deposit d = 1, field cap C = 10 and home decay q = 0.95. Evaporation multiplies by 0.98; it does not subtract a fixed 0.02. Overlapping deposits and recency affect values, so the field need not be a perfect distance gradient.

### Likely questions

- **Why distant clustered food?** It creates a repeated retrieval setting in which shared traces may help, but the benefit must be measured.
- **Did you change rewards until the result looked good?** J retained the learner, reward and optimizer settings. Its documented follow-up changed capacity relative to G.

Sources: decision 0012; configs/phase2a/env/candidate_j_12x12_scout_follow_capacity.json; PHASE2A_EXPLAINED.pdf.

## Slide 15 - Clean Results | Aarya | 95 seconds

### Say this

> This graph shows recorded clean development results. Each group is a training seed, and each bar is mean food delivered across four diagnostic maps. Turquoise is full PPO, grey is separately trained no-pheromone PPO, and orange is random actions.
>
> For seed 7, full PPO delivered 100 units compared with 68.75 without pheromone. For seed 17, the comparison is 80 versus 63.5. For seed 27, it is 100 versus 80.5. The gains are 31.25, 16.5 and 19.5 food units. Random delivery stayed low in all three groups.
>
> Full PPO therefore passed the clean stochastic development gate in all three seeds. However, deterministic full-policy means were 100, zero and 60, so behaviour is still mixed. Stochastic actions sample from the policy's probabilities; deterministic actions always choose the highest-probability action.
>
> These results support a clean development benefit under the tested conditions. They do not prove general robustness or successful defense. The original runs were not independently rerun during the audit. Shashannk will now explain what happened when we tested injection.

### Point to / do this

Name the colours once. Point at each turquoise/grey pair from left to right. Briefly point to orange rather than reading every tiny bar. Point to the caption for deterministic limitations and the recorded-evidence disclosure.

### Understand this

Horizontal categories 7/17/27 are training seeds, not agent IDs, map sizes or episodes. The vertical scale measures mean team food units delivered per episode. Candidate J contains 100 units, so 100 means the mean reaches the task's food ceiling. Fractions such as 68.75 are averages; agents do not deliver fractional pieces of food.

| Training seed | Full PPO | No-pheromone PPO | Random | Full minus no-pheromone |
| --- | --- | --- | --- | --- |
| 7 | 100.00 | 68.75 | 3.00 | +31.25 |
| 17 | 80.00 | 63.50 | 1.75 | +16.50 |
| 27 | 100.00 | 80.50 | 2.25 | +19.50 |

For example, four hypothetical episode deliveries totalling 275 would average 275 / 4 = 68.75. This is an illustrative explanation of averaging, not a reconstruction of the missing per-map records. The gains are absolute food units, not percentage improvements.

Suppose a local observation yields action probabilities up 0.40, right 0.35, down 0.10, left 0.10 and stay 0.05. Deterministic evaluation chooses up; stochastic evaluation can choose any action according to those probabilities. This example is illustrative. Mixed deterministic behaviour may involve repeated choices or loops, but the current aggregate chart does not establish their exact cause.

Three training seeds and four development maps per seed are limited evidence. These maps already informed development, so they are not a held-out generalisation test. There are no confidence intervals or significance tests in this chart.

### Likely questions

- **Does better stochastic delivery just mean random wandering?** Random actions performed much worse, and full PPO beat the trained no-pheromone model. This supports a measured benefit in this setup, while stronger causal/generalisation claims still need more tests.
- **Why is deterministic seed 17 zero?** That is a preserved negative diagnostic. The chart alone cannot establish the behavioural cause.
- **Does clean success mean attack resistance?** No. Clean utility and attack robustness require separate comparisons.

Sources: decision 0012; live slide 15. Original research artifacts absent from this checkout.

## Slide 16 - Attack Calibration | Shashannk | 90 seconds

### Say this

> For Phase 2B, we froze the three full-input policies. For each policy and four maps, we ran clean, injection-disabled and attacked conditions. This gives 36 episodes per attack setting. One of the four agents is selected as the attacker, which is 25 percent, and its productive PPO movement stays unchanged.
>
> The table compares three persistent-injection settings: a 20-unit budget starting immediately, a 200-unit budget starting immediately, and a 200-unit budget starting at transition 201. These budgets measure pheromone, not food.
>
> We calculate loss as honest delivery with injection disabled minus honest delivery under attack. A positive value means damage. A negative value means the attacked runs delivered more on average. The recorded means were minus 2.17, minus 0.42 and minus 2.25.
>
> These settings therefore did not establish consistent attack degradation. This does not prove all attacks are harmless or that injection is generally helpful. No defense was applied in these comparisons. Aarya will explain how we preserved these runs as development data.

### Point to / do this

First point to the sample-count line. Then read the table from left to right: setting, episode budget, first deposit, loss. Trace the loss formula before interpreting the negative signs. Do not call a negative number a successful defense.

### Understand this

Clean has no injector. Injection-disabled keeps the attacked condition's selected-agent designation but adds zero false mass. Attacked adds bounded false-food concentration. The selected agent keeps normal PPO movement. Clean/disabled local records match in verified pairing checks.

Team delivery counts everybody. Honest delivery excludes the selected compromised agent. Loss compares the same honest subset in disabled/attacked twins. Comparing clean all-agent delivery with attacked honest-only delivery would confound the accounting.

Illustrative example, not measured data: disabled honest delivery 70 and attacked 65 give loss +5, meaning five fewer units under attack. Disabled 70 and attacked 72 give loss -2, meaning two more under attack. A mean near or below zero can still contain individual harmful episodes. It does not mean every episode improved.

The per-step request/cap is 1 field unit. Injection stops when its episode budget is spent. Increasing 20 to 200 tests duration; delayed onset starts at transition 201. Occupied-cell deposits follow shared clipping/evaporation. Requested, budget-authorized and applied mass differ when the field saturates.

Each mean averages 12 paired policy/map groups with stochastic action seed 7. The 36 episodes include all three scenarios, not 36 attacked runs. Three settings give 108 episodes. Aggregate losses do not establish why individual trajectories changed.

### Likely questions

- **Why did attacks not reduce the mean?** Under these particular policies, maps, timing and bounded placement, we did not measure consistent damage. The precise behavioural explanation needs investigation.
- **Can you fit a defense now?** The current research protocol requires a new attack-calibration decision plus validated labels and data partitions before proceeding with detector claims.
- **Is delayed injection a new attack family?** It is a timing variant of the persistent injector, not an implemented decoy or intermittent mode.

Sources: decisions 0013-0015; phase2b.py, attacks.py; live slide 16.

## Slide 17 - Development Corpus | Aarya | 95 seconds

### Say this

> We preserved all three calibrations instead of keeping only a favourable result. Each setting has 12 matched groups, and each group contains clean, injection-disabled and attacked episodes. Across three settings, that is 36 groups and 108 episodes.
>
> The recorded export contains 412,016 agent-step rows from 103,004 world transitions. There are four agents, so each world transition contributes four agent rows.
>
> We store local records separately from privileged audit information. The CSV contains 58 observation values and 12 local-history features as candidate local inputs. Ten provenance columns and nine outcome columns remain separate from default inputs. PPO itself still uses 58 values; this CSV is not what trained PPO.
>
> This is a development corpus, not a final labelled detector dataset. Revised attack calibration, exposure labels, grouped final partitions, temporal windows and learned-defense trajectories are still pending. Shashannk will close with the timeline and remaining work.

### Point to / do this

Explain the counts at the top, separation in the middle and pending work at the bottom. Use a brief four-finger gesture for four agent rows per world transition. Do not suggest that the simulator's global knowledge is already a finished label definition.

### Understand this

Count derivation: 3 policies × 4 maps × 1 evaluation action seed = 12 matched groups per setting. Multiplying by 3 scenarios gives 36 episodes per setting. Across 3 settings, there are 36 corpus groups and 108 episodes. The same maps may appear in related development settings, so 36 groups does not mean 36 unique maps or independent final-test samples.

Row derivation: 103,004 world transitions × 4 agents = 412,016 agent-step rows. This sum spans episodes of different lengths; it is not 108 × 1,100 because episodes can finish early. Recorded counts are historical and were not regenerated in this audit.

At time t, the controller sees O_t and calculates history H_t using information available up to t. It selects A_t; the world then returns O_(t+1), reward and outcomes. The JSONL writer records this transition as step t+1. CSV inputs use observation_before and contemporaneous history. Using the resulting reward or pickup after A_t to predict the current decision would leak future information.

The 12 features are food-field mean/max, home-field mean/max, change in each field mean, carrying, pickup, delivery, blocked, normalised time without progress and revisit fraction. They come from local observations and own movement history. A sudden field change is a signal to examine, not proof of an attack.

The CSV has 89 columns: 70 candidate local inputs, 10 provenance columns and 9 outcomes. Provenance includes calibration/group/scenario/split/training seed/map seed/action seed/action mode/agent ID/step. Outcomes include proposed action, executed action, reward, terminated, truncated, blocked, picked up, delivered and timeout_active. Some names repeat information already visible in the current observation, but their timing differs: outcome fields describe the transition just executed.

The corpus builder creates model_observable/ and audit/. The exporter never opens audit step files. Simulator-only attacker identities, injection events/mass and global/honest accounting belong in audit evidence. Scenario or group identifiers are not valid detector predictors. Group manifests currently label all groups development-only; that is not a completed train/validation/test partition.

### Likely questions

- **How can you log without a detector?** The simulator and controller can record observations, actions and outcomes during ordinary or attacked runs. A detector is only needed later to produce learned-defense behaviour.
- **Do you already have defended trajectories?** The current Phase 2B corpus contains no learned-defense runs. Older timeout baseline comparisons are a different kind of defense condition.
- **Why not split individual CSV rows randomly?** Closely related episodes and overlapping windows would leak map/trajectory information. Group complete maps/episode families before windows.

Sources: decision 0016; phase2b_corpus.py, phase2b_dataset.py, defense.py; CHANGELOG dated 2 November 2026; live slide 17.

## Slide 18 - Timeline | Shashannk | 40 seconds

### Say this

> The timeline separates what we have recorded from what we still need to do. Simulator and PPO work started in Review 1. Clean calibration and the attack/corpus tooling are the main Review 2 additions.
>
> Our next step is revised attack calibration and validated data preparation. Detector and defense implementation then need comparison against the required baselines, followed by held-out evaluation and reporting. Literature work continues throughout. These are academic phases; our internal names Phase 2A and 2B describe work packages within this progress.

### Point to / do this

Read columns from Phase I: R1 to Phase II: assess. Point to turquoise completed cells, the recorded attack/corpus row, then grey future work. Do not read every empty cell.

### Understand this

This is a stage-based schedule, not a dated calendar Gantt chart. DONE/REUSED/RECORDED describe different statuses. Recorded attack runs exist as historical evidence even though consistent damage was not established. RECALIBRATE is a dependency, not a promise that the next attack will succeed.

The grey cells are future work, including detector comparisons, frozen evaluation choices and held-out study. They do not all mean the same completion state. A final test should use maps and attack conditions withheld from design decisions. Policy selection, detector thresholds and mitigation settings must be fixed before final scoring.

### Likely questions

- **What is the immediate blocker?** A justified new attack-calibration decision and validated exposure/data protocol, not simply running a classifier on all CSV columns.
- **When does literature stop?** It remains ongoing; the current bibliography is not the completed 30+ paper survey.

## Slide 19 - References | Shashannk | 10 seconds

### Say this

> These references support our threat model, learned coordination and field design. We have highlighted the closest work and the limits of transferring its results to our setup.

### Point to / do this

Pause briefly. Do not read seven full citations. Be ready to return to R1 if asked about novelty.

### Understand this

R1 is the closest attack/defense precedent. R2 supports learned stigmergy, R3 artificial pheromone hardware, R4 density limits and R5 virtual stigmergy foundations. R6/R7 are broader trust/security perspectives, not evidence of our local-defense implementation. Bibliography entries support particular concepts; none verifies our reported experiment counts.

### Likely questions

- **Which paper should we read first?** Hacking the Colony for the threat and cautionary defense, followed by the learned-stigmergy work and PPO.

## Slide 20 - References and Resources | Shashannk | 10 seconds

### Say this

> This page continues the research references and separates software, documentation and data resources. Those resources guide implementation, but they do not replace our generated trajectory evidence.

### Point to / do this

Indicate research on the left and software/data resources on the right. Advance without reading URLs aloud.

### Understand this

The PPO paper explains the algorithm; SB3 documentation explains a software implementation. PettingZoo describes an interface. The adversarial benchmark is code, and a systematic-review corpus contains paper records. AntSimulator source and Phormica supplements are reference resources. Benign swarm datasets do not automatically contain labelled bounded-injection trajectories under our frozen policies.

### Likely questions

- **Are all these references research papers?** No. The slide intentionally distinguishes papers from software, documentation and data resources.
- **Did you copy a ready-made detector dataset?** No. We generated a development calibration corpus; final labelled detector data remains pending.

## Slide 21 - Thank You | Shashannk | 15 seconds

### Say this

> To conclude, we added fair clean-policy comparisons, preserved negative attack results and implemented a validated data pipeline. Our next work is revised attack calibration and a carefully separated local-defense study. Thank you. We are happy to take questions.

### Point to / do this

Face the panel. Let the teammate responsible for a topic answer first. If the cause of a result is unknown, say what was measured and what still needs checking.

### Understand this

The central status is consistent across every slide: useful clean stochastic development performance, no consistent measured attack degradation in current settings, and no successful learned-defense claim. Do not change that boundary during questions because a panel member expects a positive result.

### Likely questions

- **What is your strongest completed result?** Candidate J's recorded clean stochastic comparison and the verified reproducible evaluation/data tooling.
- **What remains scientifically unproven?** Generalisation, reliable attack degradation and successful local learned defense.

## Shared preparation - Everyone should understand these

### 1. One complete environment step

The world receives one action for every live agent and validates all actions before changing state. Actions are 0 stay, 1 up, 2 right, 3 down and 4 left. Coordinates are row/column from the top-left, with row increasing downwards. Movement beyond the grid is blocked; co-location is allowed. There is no occupied-cell exclusion or obstacle map in Candidate J.

After movement, counters track successful outside-nest movement and reset on nest visits. A seeded processing order handles pickup/delivery contention. A carrying agent in the nest delivers one unit and becomes empty. Otherwise an empty agent on food picks up one unit. Post-event carrying state determines the honest deposit. Then the injector adds false-food mass, both fields clip, both evaporate, and the environment returns the next observation, reward and termination/truncation status.

The order explains why an agent that has just picked up food can deposit food pheromone on that transition, and why an agent that has just delivered is now empty and deposits home pheromone. Food conservation is remaining + carried + delivered = initial total. One food unit moves between those accounts; pheromone injection never creates real food.

### 2. Pheromone formulas and a worked example

At one cell: **P_next = (1 - evaporation) × clip(P_current + sum of honest deposits + applied injection, 0, field cap)**. P_current is the concentration left from preceding steps. Sum of deposits adds all agents' contributions at that cell in this step. Food and home use separate fields; injection only affects food.

For J: deposit d = 1, evaporation = 0.02, cap = 10 and home decay q = 0.95. A carrying agent deposits d food pheromone, including when stationary. An empty agent inside the nest deposits d home pheromone. An empty agent that successfully moves outside deposits d × q^c, where c counts successful movements outside since the last nest visit. An empty stationary or blocked agent outside adds no home pheromone.

First outward movement gives c = 1: deposit 0.95. At an initially empty cell, evaporation leaves 0.95 × 0.98 = 0.931. Waiting there without another deposit gives 0.931 × 0.98 = 0.91238. This is 2% of the current value each step, not subtraction of a constant 0.02. A different agent can add concentration at the same cell, so the visible value sums histories rather than identifying one author or distance.

Shared clipping occurs before evaporation. With cap 10 and evaporation 2%, a field clipped to 10 is 9.8 after that update. The maximum displayed post-update concentration need not be exactly the configured cap. Old Review 1 images used 10% evaporation, so do not explain J's values with the historical 0.9 multiplier.

### 3. The 58-value local observation

Nine cells in a 3 × 3 crop each contain six channels. Flattening them gives 54 entries. Four own-state flags give 58 total. Channel order per cell is food-present, nest-present, normalised food pheromone, normalised home pheromone, normalised occupancy and out-of-grid boundary. Final flags are carrying, picked_up, delivered and blocked.

Food-present is a local 0/1 indicator, not a global food-capacity map. Pheromone entries divide concentrations by the field cap. Occupancy is normalised by population. Boundary marks off-grid cells, allowing local legality checks. The observation contains no absolute coordinates, attacker identity, global field or direct messages.

An agent chooses actions from fresh simulator observations. It does not need a saved CSV or pre-collected labelled dataset to act. Logging observes the interaction; it is not the mechanism that supplies the next local view.

### 4. How PPO learns and where rewards come from

The simulator supplies a shared delivery reward: each agent receives the number of team deliveries in that world step. It is not a human label saying the pheromone is malicious. PPO collects observation/action/reward/next-observation rollouts, uses a local value estimate to compute learning signals and adjusts shared network weights through optimisation.

Each agent uses the same actor weights on its own local 58-vector. The actor gives a probability distribution over five actions. The critic estimates expected future return from the local input. The current small actor and critic each have two 32-unit hidden layers. Shared reward encourages team retrieval but does not guarantee that the learned policy uses pheromone well.

The custom VecEnv adapter presents agents as coupled slots. After the shared episode ends, it resets the world and all slots. It preserves terminal observations and time-limit truncation information so training can treat episode boundaries appropriately. A checkpoint saves the learned weights for reload; a manifest records configuration and provenance.

No supervised attack labels train PPO. The future detector is a separate supervised-learning component that would learn from local inputs and validated offline targets. The exported CSV currently trains neither a completed detector nor the PPO policy.

### 5. The 12 history features, exactly

| Feature | Meaning |
| --- | --- |
| food_field_mean | Average normalised food pheromone across nine local cells |
| food_field_max | Maximum normalised food pheromone in the local crop |
| home_field_mean | Average normalised home pheromone across the crop |
| home_field_max | Maximum normalised home pheromone in the crop |
| food_field_mean_delta | Current local food mean minus the preceding observed local food mean |
| home_field_mean_delta | Current local home mean minus the preceding observed local home mean |
| carrying | Whether this agent currently carries food |
| picked_up | Pickup event visible in the current observation |
| delivered | Delivery event visible in the current observation |
| blocked | Whether the preceding movement was blocked |
| steps_without_progress | Unproductive completed steps, divided by horizon 20 and clipped to 1 by default |
| revisit_fraction | (Observations seen minus distinct inferred cells visited) / observations seen |

The initial observation has zero field deltas and does not count as a completed unproductive transition. Each agent has its own history instance. Relative displacement comes from its own executed actions and blocked flags, not a privileged absolute coordinate. Revisit fraction uses the episode history, not a separate global map.

A local mean can change because an agent moved into a different crop, other agents deposited, pheromone evaporated, or injection occurred. Delta is not an attack-specific signal. Event flags in O_t describe the previous transition and are available at t; the exported outcome fields for A_t are only available after it.

### 6. What timeout does, and what the future defense might do

Timeout is an implemented local rule baseline. After eight completed steps without pickup or delivery, it may override the proposed PPO action. A carrying agent prefers an adjacent nest cell; an empty agent prefers adjacent visible food. If neither exists, it cycles through locally legal actions, including stay in the legal-action list. It is not simply an eight-step random walk and not a learned classifier.

Pickup or delivery resets the stale counter. The rule continues checking every observation; it does not kill, remove or retrain the agent after eight steps. Current Phase 2B triplets do not turn timeout on. Earlier comparisons found harmful timeout effects, which remain historical negative evidence.

A future learned detector would estimate suspicious local exposure from permitted local history and progress. Planned mitigation could reduce reliance on suspicious food pheromone and add bounded exploration. The exact validated label, detector, threshold and mitigation are not yet implemented. Do not describe these proposals as current behaviour.

### 7. What we log and what the files do

Training saves initial/final policy checkpoints, progress metrics, before/after diagnostics, configurations, versions and manifests. Evaluation logs local before/after observations, history features, proposed/executed actions, reward, event flags and termination/truncation. Separate simulator metadata records attacker selection, injection events/mass and global/honest outcomes.

The rollout writer appends JSONL records after each executed transition. Episode summaries and CSV comparison reports collect delivery, length, completion and paired differences. The corpus builder validates completed scenario families and writes physically separated local/audit trees. The exporter expands each world-step record into one row per agent and writes agent_steps.csv plus schema.json and manifest metadata.

| Important file | What to understand before answering questions |
| --- | --- |
| environment.py | Grid state, local crops, movement/events/deposit/evaporation order, reward and food conservation |
| observations.py | Copies and masks the 18 pheromone entries for the no-pheromone model |
| ppo_adapter.py / training.py | Coupled agent slots, online PPO learning, episode reset and checkpoints |
| calibration.py | Fair Phase 2A jobs, random references, comparisons and strict resume |
| exposure.py / action_sensitivity.py | Local visibility and input-response diagnostics, not a detector |
| attacks.py / phase2b.py | Bounded occupied-cell persistent injection and frozen matched calibration |
| evaluation.py / defense.py | Local controller, feature timing, timeout and rollout logs |
| phase2b_corpus.py / phase2b_dataset.py | Complete-group validation, local/audit separation and CSV/schema export |
| cli.py | User-facing commands that connect these workflows |

All these modules live under src/stigmergy/. Start reading README and docs/CONTEXT.md, then the relevant decision and the module's explanatory header. Fresh output directories protect old evidence. Check manifest status: started, incomplete or failed is not completed. A hash records byte identity, not proof of scientific correctness.

### 8. Exposure labels, grouping and leakage

The simulator knows which deposits came from the injector, but that does not mean a validated exposure dataset already exists. A useful future exposure target needs an explicit definition, for example whether injected contribution remains in an agent's sensed region. Attribution must respect cap/evaporation and residual signal after injection stops. Exposure is also different from downstream harm: seeing injected pheromone does not guarantee reduced delivery.

Privileged truth can construct or audit offline targets, never runtime predictor inputs. Metadata such as scenario=attacked, attacker ID or onset time could trivially reveal an experiment condition while producing a scientifically invalid local detector. Future-step rewards and flags also leak time if used to predict earlier decisions.

Assign complete map/episode families to partitions before forming overlapping temporal windows. Keep related conditions and maps from crossing training and final-test boundaries, including related settings that share development maps. Fit scalers/classifiers on training groups and choose thresholds/mitigation on validation only. Reserve unseen maps and attack configurations for final evaluation. No split percentages or final sample counts are declared yet.

### 9. Fast panel answers for every teammate

- **What have you actually implemented?** Simulator, shared PPO, separately trained input baselines, clean calibration, persistent injection with timing variants, matched rollouts, local history/timeout, corpus/CSV tooling and validation.
- **What is not implemented?** Final exposure labels/partitions/windows, learned detector/mitigation, documented cautionary baseline, decoy/intermittent modes and held-out robustness study.
- **Why attack data before a detector?** The environment generates trajectories and offline audit evidence. A detector is trained later, once targets and partitions are valid.
- **Does the simulator reward agents?** Yes, for team delivery. Rewards teach task behaviour; they are not attack labels.
- **What is clean versus injection-disabled?** Clean has no injector. Disabled retains the attacked condition's selection/provenance but zero injected mass, enabling fair honest-accounting comparisons.
- **Why are results sometimes equal?** The tested setting may not change the measured delivery metric even if fields or actions change. Equality is not proof of robust defense or complete pheromone insensitivity.
- **Why three seeds?** To avoid relying on one training outcome. It remains a small development study, not comprehensive statistical evidence.
- **Why not hide the failed candidates?** They explain the investigation and constrain claims. Selection decisions should preserve negative and interrupted evidence.
- **What did the audit rerun?** Pinned suites and small training/rollout/corpus integrations. It did not independently rerun the full Candidate J or 108-episode research matrices.
- **What is the next concrete decision?** Declare and justify a revised attack-calibration hypothesis before changing capabilities or fitting a detector for the intended study.

## Sources and rehearsal checklist

### Source map

- [Live Review 2 deck](https://www.canva.com/design/DAHZvTzceTU/oi6hDFDe_6nLpilrtBlSjw/edit), inspected read-only on 5 November 2026, 21 slides.
- Repository README, docs/CONTEXT.md and docs/REVIEW2_AUDIT.md distinguish verified checks, previously recorded measurements and future work.
- [Candidate J decision 0012](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0012-phase2a-scout-follow-capacity.md) records the clean settings/results and deterministic limits.
- [Initial attack decision 0013](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0013-phase2b-attack-calibration-contract.md), [duration decision 0014](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0014-phase2b-persistent-attack-duration.md) and [delayed decision 0015](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0015-phase2b-delayed-persistent-attack.md) record matched protocols and negative outcomes.
- [Corpus decision 0016](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0016-phase2b-development-calibration-corpus.md), CHANGELOG entry 2 November 2026 and phase2b_dataset.py establish the corpus status/counts and column families.
- [Audit decision 0017](https://github.com/AaryaTedla/stigmergy-robustness/blob/32996c8/docs/decisions/0017-review2-provenance-validation.md) and the audit record describe fairness/provenance fixes and actual test results.
- docs/REVIEW2_IMPLEMENTATION_GUIDE.md and output/pdf/review2_implementation_learning_guide.pdf provide an additional implementation reading route.
- The earlier starstone_review_1_team_script_latest.md was used for speaking format only. Its old slide numbers, experimental counts and planned attack statements do not supersede this Review 2 script.

### Final rehearsal

1. Each speaker rehearses only Say this plus the pointing cues. Learn the preparation notes separately.
2. Practice the handoffs: Tusti to Rohan, Rohan to Shashannk, Shashannk to Aarya, Aarya to Shashannk, Shashannk to Aarya, then Aarya to Shashannk.
3. Aarya practices the chart colours, absolute gains, stochastic/deterministic distinction and corpus arithmetic. Shashannk practices the architecture and the sign of injection loss.
4. Everyone can explain clean versus disabled versus attacked, the absence of trail-author trust, and why current logs are not a final labelled detector dataset.
5. If short of time, shorten paper narration and secondary settings. Keep the research question, matched comparison definitions, key results and limitations.
6. If asked about an unknown cause, answer: We measured this outcome under the declared settings; we still need a controlled follow-up to establish the reason. Do not invent a successful defense.

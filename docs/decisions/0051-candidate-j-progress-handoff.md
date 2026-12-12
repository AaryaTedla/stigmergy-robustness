# Decision 0051 — Return repeat search to PPO after a successful delivery

**Accepted development protocol · 2026-12-12 · Capstone team**

## Decision and evidence

In [0050](0050-candidate-j-repeat-trip-replay.md) the direct-pickup
controller made 4,090 non-pickup redirects during honest repeat searches
starting with stock in the 24 perturbed cases. All 749 repeat searches
that saw food achieved pickup. Searches without another sighting used
31,639 stocked decisions versus 10,474 under PPO. These observations
motivate a single ablation of post-delivery timeout redirects.

When an agent observes its first own delivery, disable loop redirection
for that agent for the rest of this episode. Keep direct legal pickup
throughout, the initial escape and all carrying protections unchanged.
Use only the existing local flags and history. No seed, map, role or
simulator outcomes beyond the ordinary local observation enter this rule.

## Alternatives and consequences

A second cooldown length or a learned intervention adds tuning choices.
First measure the consequence of completely removing this branch. The
agent could still get stuck after a successful delivery. A joint rollout
can establish the effect of the rule on these fixtures, but cannot isolate
the causal effect of an individual move. No training, change to the fixed
benchmark, reserved case use or detector data.

## Validation

Score exactly the five Decision 0049 policies × eight layouts × three
action seeds under all three original conditions. Repeat one family per
policy independently. Require frozen checkpoints, complete keys, identical
clean/disabled hashes, unchanged audit subsets and zero carrying overrides.
Compare against the archived undefended, escape and direct-pickup arms.
Report honest recovery, clean cost, repeat pickups and second returns per
seed, retaining all outcomes. Use the same paired 20,000-draw crossed
bootstrap. The descriptive screen against undefended PPO requires mean
recovery ≥5, at least four positive seeds, interval lower bound >0 and
mean honest clean cost ≤5. Added recovery over direct pickup requires its
own positive lower bound. Report the other four seeds separately as a
sensitivity check. This reused panel is exploratory even on a pass.
Record verified evidence and limitations in the context and changelog.

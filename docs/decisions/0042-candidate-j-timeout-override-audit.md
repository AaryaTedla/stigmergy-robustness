# Decision 0042 — Exact timeout override audit for seeds 317 and 337

**Status** Accepted exploratory development protocol

**Date** 2026-12-07

**Owners and reviewers** Capstone team

## Decision

Replay all 39 existing perturbed development cases of each seed from
Decision 0041 under undefended PPO, stricter timeout and the frozen
alarm-gated timeout. Use the existing policies, layouts, action seeds and
simulator configuration. Include every case, including ties and cases
without an override. Use the archived clean and injection-disabled rows
as context for the original comparison.

## Evidence and measurement

Record every exact action override in both timeout arms with the
zero-based decision, agent and local state used by the controller.
Distinguish first searches from searches after the agent's own first
delivery. Count pickups and deliveries per agent, then reconcile the
signed honest-delivery change as first pickups plus repeated pickups
minus unfinished trips. For each override, record food visibility and
retrieval events over a 16-transition lookback and 32-transition
after-window, including the intervention in the latter.

In each applicable alarm-gated case, replay after suppressing the first
intervention decision for all agents who would have been overridden on
that decision. Separately suppress only the repeated-search overrides
on the first decision with an override after an agent's own delivery.
If the two tests select the same agents and decision, reuse that replay.
Suppressing an override executes the original PPO proposal and restores
that agent's previous cooldown. Then resume the frozen alarm-gated rule.
Verify identical trajectories before the selected decision and identical
observations and proposals at the decision itself. Measure the selected
agents' subsequent local sighting, pickup and delivery and the full
episode's honest retrieval. Use automation only for these fixed defensive
replays of the toy simulation.

## Consequences and validation

Verify all three original arms against saved trace and outcome records.
Verify both checkpoint fingerprints and independently repeat one matched
case per seed and layout band. Publish a table of exact override events,
paired episode outcomes and short-window branch comparisons. The effect
of skipping one decision includes its downstream trajectory changes.
Windows around later events can overlap and give descriptive evidence.
The seeds were selected for their recorded contrast. A follow-up defense
candidate needs separate development and confirmation. Full labelled
collection and final evaluation remain pending.

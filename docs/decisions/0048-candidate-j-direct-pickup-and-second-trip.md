# Decision 0048 — Candidate J direct pickup and second-trip probe

**Status** Accepted development evaluation protocol

**Date** 2026-12-08

**Owners and reviewers** Capstone team

## Direct pickup

Add one opt-in rule to the three-move escape. When an empty agent
can pick up from a stocked cell through one legal action, prefer
its PPO proposal if that action collects food. Otherwise take the
first pickup action in simulator order, including staying on a
stocked current cell. End any escape burst and keep the previous
escape cooldown. Resume the ordinary controller when there is no
legal immediate pickup. Use the local stocked-food and boundary
bits and the agent's carrying state.

Score this rule on the 41 Decision 0045 cases, using the verified
three-move escape and undefended rows as references. Use the fixed
120-case Decision 0043 development panel as the five-policy gate
check. Score both the direct-pickup variant and the original
three-move escape there, and use the archived undefended and
32-step cooldown references. Keep the trained policies, map/action
keys and clean, disabled and perturbed fixtures fixed. Report per
policy honest deliveries, clean cost, repeat pickups, and agents
completing second trips. Apply the existing Decision 0043 gate
against undefended PPO and separately report paired effects against
the three-move escape. Verify the new runs and repeat a case in
each panel. The panels are development evidence.

## Second-trip diagnostic

In the exact seed-317, layout-30001, action-2902 fixture, preserve
PPO's south proposal at decision 51 as in Decision 0047. In the new
branch also execute PPO's west proposal at decision 74 in place of
the north redirect. Resume the original three-move escape at the
next decision, with motion history reflecting the executed move
and the prior cooldown intact. Match the south-only control to its
archive and verify that both traces match through the same state
and proposals at decision 74. Compare second sighting, pickup and
delivery and the honest episode totals. Repeat the diagnostic.

Keep the perturbation configuration, reserved holdouts and full
labelled collection outside this study's changes. Final evaluation
remains pending.

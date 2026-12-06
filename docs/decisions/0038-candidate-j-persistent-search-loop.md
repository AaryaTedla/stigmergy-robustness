# Decision 0038 — Require a persistent loop during initial search

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

## Intervention

Compare frozen full-input mixed PPO, the existing gentler timeout, and
one stricter version. Before an agent's first pickup, the stricter version
requires two consecutive eight-transition blocks with at least three
successful revisiting moves in each. After the first pickup use the
existing single eight-transition requirement. The agent uses only its
own local observations and executed moves. Carrying protection, progress
timer, cooldown, action choice, and scenario profile follow Decision
0033. Freeze the threshold before replay.

## Matched development panel

Use the five verified Decision 0037 full-input checkpoints and both
existing layout bands. Use the first three action seeds already declared
for each band, for 195 matched families. Compare clean,
injection-disabled and perturbed conditions for all three arms,
giving 1,755 episodes. Use the fixed Decision 0027 simulator profile.
Apply the controller uniformly, with scenario selection and honest
membership used for audit. Match local clean and disabled trajectory
hashes and verify unchanged checkpoint hashes. Reconcile the undefended
clean episode totals with Decision 0037. Keep final layouts and the
reserved profile sealed.

## Advancement

Compare each timeout against undefended PPO and report the paired
stricter-minus-gentler performance. Require mean recovery of at least
five honest deliveries, positive mean recovery on at least four of
five seeds, a paired 95% interval with lower endpoint above zero, and
mean clean cost of at most five honest deliveries. Report per-band
and per-seed results, overrides and number of cases helped, tied and
worsened. Use the existing crossed bootstrap on policy, physical
layout and action slots. Analyze the fixed perturbation's undefended
honest loss separately. Verify the remaining label checks with the
existing small pilot and keep full labelled collection pending.

# Decision 0054 — Exploratory counts of stalled search

**Descriptive follow-up · 12 December 2026 · Capstone team**

The first [0053](0053-candidate-j-search-audit.md) traces show prolonged
waiting for policy 497 and rapid reversals in the two highlighted
repeat-trip losses. Before recommending a local fallback, count how
often these patterns also occur during clean searches.

Inspect recorded paths only. At a pre-action decision with no food in
view, count a stall if the last 32 completed actions in the same empty
search had no food sighting and included at least 24 waits or at least
24 immediate reversals. A reversal returns to the previous distinct
position in two consecutive moves. Count the first flag of each search.
The existing initial cooldown supplies the 32-step scale. Three quarters
is an exploratory choice made after seeing the failures. Do not sweep
thresholds. Separate first searches from later ones, clean from perturbed,
and track pickups on the next 32 transitions and by episode end.

Use own movements and local observations for the pattern. Only offline
accounting may use role, future outcomes or map identity. Reconstruct
all four agents in the clean checkpoint panel and the honest subset in
the two matched policy panels. Do not change any move, rerun a policy for
this check, score a detector, export labels, or touch reserved cases.
Validate decision timing with synthetic paths and preserve all outcomes.
These counts cannot establish efficacy or a general false-alarm rate.

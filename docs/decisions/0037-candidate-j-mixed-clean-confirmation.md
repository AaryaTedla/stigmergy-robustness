# Decision 0037 — Independent clean comparison after the mixed screen

**Status** Accepted development evaluation protocol  
**Date** 2026-12-07  
**Owners and reviewers** Capstone team

Decision 0036's additional screen safeguard failed because seed 217
lost more than five mean deliveries in each distance band. Preserve
that result. Both mixed policies cleared the requested pickup and
return thresholds in both bands. Run the requested independent
full versus masked comparison to check whether the search result
transfers. Keep it a separate clean evidence stage.

Use the five seeds, matched settings, episode budgets and physical
layouts already frozen in Decision 0036. Require every full-input
seed to meet both 80% clean pickup and conditional return thresholds
on both bands. Require full PPO to outperform its separately trained
masked PPO counterpart on the equal-band mean for every seed. Retain
the screen's delivery regressions and independent negative findings.

Continue to the timeout experiment only if the clean confirmation
passes. Keep the reserved final panel and the full labelled dataset
pending.

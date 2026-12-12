# Decision 0056 — One local move during stalled repeat searches

**Exploratory development test · 12 December 2026**

In 0054, 27 prolonged repeat reversals under the progress handoff had
no further pickup. Retain the frozen handoff, including initial search and
direct pickup. Once per search after an own delivery, if empty with no
stock visible now or through the previous 32 decisions, check for at least
24 reversals among those 32 completed moves. At the first such decision
use the first legal cardinal neighbor outside the last eight positions
in north, east, south, west order. Retain a novel PPO proposal or PPO
when none is available. Consume the opportunity either way. Hand back
immediately. Carrying and visible stock interrupt the history. Use only
local inputs, own progress and relative motion. No alarm retuning.

Use only original 0052 final weights 467 and 477. Use all eight 0052
layouts and three action keys, 48 clean/disabled/perturbed triplets.
Use the unchanged benchmark and matched archived PPO, direct pickup and
handoff records verified in 0053. Keep 0055 training entirely separate.
Check roles, hashes, paired controls, agent progress and legal actions.
Recheck one triplet per seed including the two biggest prior losses.
Record honest recovery and clean cost in food units, repeat pickups,
second returns, new sightings and intervention outcomes. Preserve all
cases. Use the original 20,000 crossed draws as descriptive intervals.

Consider further validation only if mean recovery over PPO reaches five,
both seeds improve, the paired lower bound exceeds zero, mean clean
cost is at most five and added recovery over handoff is positive on
both seeds. Two deliberately selected seeds cannot pass the independent
five-seed gate or establish generalization. No perturbation changes,
reserve use, final evaluation or detector dataset collection.

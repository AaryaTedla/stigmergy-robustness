"""Plot completed decision-0018/0019 attack diagnostics without choosing a winner.

Read one completed diagnostic root (manifest, episode/contrast CSV and audit
JSONL). Produce PNG/SVG plots of every profile's honest/team delivery, paired
loss and the measured signal-to-action chain. Curves average completed episode
trajectories with their final values carried forward to the fixed horizon.
This is visualisation of development evidence, not a significance test, new
experiment, detector label or defense result. All profiles and individual paired
points remain visible, with n=12 for historical settings and n=36 for sustained
settings. No scientific/source file or original artifact is changed.

Run ``python scripts/plot_attack_signal_diagnostics.py --root
artifacts/phase2b/attack-signal-20261106 --output output/review2/attack-followup``
in a Python environment with NumPy/matplotlib. Output must be new. The caller
must verify completeness and preserve the recorded negative findings.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"decoy_east_3": "Local east-edge decoy\n3/step, cap 3,300","historical_immediate_20": "Immediate\n1/step, cap 20",
         "historical_immediate_200": "Immediate\n1/step, cap 200",
         "historical_delayed_200": "Delayed 201\n1/step, cap 200",
         "sustained_1": "Sustained\n1/step, cap 1,100",
         "sustained_3": "Sustained\n3/step, cap 3,300"}


def _save(fig, output, name):
    """Save a consistent sharp raster and editable vector version of a figure."""
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot(root, output):
    """Validate completion, then show all profiles, paired points and audit curves."""
    root, output = Path(root), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if manifest["status"] != "completed" or not summary["checkpoint_bytes_unchanged"]:
        raise ValueError("plots require a completed immutable-checkpoint diagnostic matrix")
    with (root / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    with (root / "contrasts.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    if len(episodes) != summary["episode_count"] or len(pairs) != summary["group_count"]:
        raise ValueError("CSV counts disagree with the completed summary")
    output.mkdir(parents=True, exist_ok=False)
    profiles = [p["id"] for p in manifest["plan"]["profiles"]]
    rng = np.random.default_rng(7)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, column, title in zip(axes, ("honest_delivered", "total_delivered"), ("Honest agents", "All four agents")):
        for shift, scenario, color, label in [(-.16, "injection_disabled", "#7f8d9d", "Injection disabled"),
                                               (.16, "attacked", "#d47738", "Attacked")]:
            for i, name in enumerate(profiles):
                values = [float(r[column]) for r in episodes if r["profile"] == name and r["scenario"] == scenario]
                ax.bar(i + shift, np.mean(values), width=.3, color=color, alpha=.75,
                       label=label if i == 0 else None)
                ax.scatter(i + shift + rng.uniform(-.1, .1, len(values)), values, s=12,
                           color="#243744", alpha=.45, zorder=3)
        ax.set(xticks=range(len(profiles)), xticklabels=[NAMES[n] for n in profiles],
               ylabel="Food units delivered per episode", title=title, ylim=(0, 105))
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("Frozen PPO: matched injection-disabled / attacked development delivery")
    fig.text(.5, -.03, "Dots: episodes. Three policy seeds, four maps. Historical: action seed 7; new profiles: 7/8/9. Decoy twins share altered worker routing. No defense.", ha="center", fontsize=9)
    fig.tight_layout()
    _save(fig, output, "delivery")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, name in enumerate(profiles):
        values = np.array([float(r["injection_loss_units"]) for r in pairs if r["profile"] == name])
        mean = values.mean()
        ax.bar(i, mean, width=.48, color="#b94d41" if mean > 0 else "#168e94", alpha=.75)
        ax.scatter(i + rng.uniform(-.18, .18, len(values)), values, s=22, color="#243744", alpha=.65)
        ax.text(i, max(values.max(), mean) + 2, f"mean {mean:+.2f}\nn={len(values)} pairs", ha="center", fontsize=9)
    ax.axhline(0, color="#222222", lw=1)
    ax.set(xticks=range(len(profiles)), xticklabels=[NAMES[n] for n in profiles],
           ylabel="Honest delivery(disabled) − honest delivery(attacked)",
           title="Paired development injection losses: positive means damage")
    ax.margins(y=.2)
    fig.tight_layout()
    _save(fig, output, "paired_losses")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, field, label in zip(axes, ("mean_applied_mass", "mean_affected_fraction", "mean_policy_tv"),
                                ("Applied pheromone mass", "Affected honest local-view fraction", "Mean action-distribution TV")):
        values = [summary["profiles"][n][field] for n in profiles]
        ax.bar(range(len(profiles)), values, color="#168e94")
        ax.set(xticks=range(len(profiles)), xticklabels=[NAMES[n] for n in profiles], ylabel=label)
        ax.tick_params(axis="x", labelsize=7, labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle("Audit-only signal diagnostics; visibility and input response do not prove harm")
    fig.tight_layout()
    _save(fig, output, "signal_chain")

    horizon = manifest["grid"]["horizon"]
    trajectories = {}
    for row in episodes:
        if row["scenario"] == "clean":
            continue
        file = root / "episodes" / row["group_id"] / row["scenario"] / "steps.jsonl"
        delivery, requested, applied = [0.0], [0.0], [0.0]
        for line in file.open():
            record = json.loads(line)
            delivery.append(record["audit"]["honest_delivered"])
            events = record["audit"]["attack_events"]
            requested.append(requested[-1] + sum(e["requested_mass"] for e in events))
            applied.append(applied[-1] + sum(e["applied_mass"] for e in events))
        arrays = [np.pad(np.asarray(v), (0, horizon + 1 - len(v)), mode="edge") for v in (delivery, requested, applied)]
        trajectories.setdefault((row["profile"], row["scenario"]), []).append(arrays)
    fig, axes = plt.subplots(1, len(profiles), figsize=(16, 4), sharey=True)
    massfig, massaxes = plt.subplots(1, len(profiles), figsize=(16, 4), sharey=False)
    axes, massaxes = np.atleast_1d(axes), np.atleast_1d(massaxes)
    for i, name in enumerate(profiles):
        for scenario, color, linestyle in [("injection_disabled", "#71829a", "--"), ("attacked", "#d47738", "-")]:
            means = np.mean(trajectories[(name, scenario)], axis=0)
            axes[i].plot(means[0], color=color, ls=linestyle, label=scenario.replace('_', ' '))
            if scenario == "attacked":
                massaxes[i].plot(means[1], color="#71829a", ls="--", label="Requested")
                massaxes[i].plot(means[2], color="#168e94", label="Applied")
        axes[i].set(title=NAMES[name].replace('\n', ' '), xlabel="World step")
        massaxes[i].set(title=NAMES[name].replace('\n', ' '), xlabel="World step")
        axes[i].tick_params(labelsize=8);massaxes[i].tick_params(labelsize=8)
    axes[0].set_ylabel("Mean cumulative honest deliveries")
    massaxes[0].set_ylabel("Mean cumulative pheromone units")
    axes[-1].legend(fontsize=7);massaxes[-1].legend(fontsize=7)
    fig.suptitle("Delivery over time (finished episodes carry their final value forward)")
    massfig.suptitle("Requested vs cap-applied injection: requested mass is not exposure")
    fig.tight_layout();massfig.tight_layout()
    _save(fig, output, "delivery_over_time");_save(massfig, output, "injection_mass")
    (output / "SOURCE.json").write_text(json.dumps({"root": str(root), "summary": summary,
        "note": "Every declared profile shown. Development only, no defense or significance claim."}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plot(args.root, args.output)

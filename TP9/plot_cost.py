"""Graphique coût total contre CRPS."""

import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from data import FOLDS, load_windows

rows = list(csv.DictReader(open("results.csv")))

models = [
    "naive",
    "snaive24",
    "snaive168",
    "dlinear",
    "lstm",
    "tcn",
    "patchtst",
    "chronos-2-small",
    "chronos-2",
    "chronos-2-synth"
]

by = defaultdict(dict)

for row in rows:
    if row["model"] in models:
        by[row["model"]][int(row["fold"])] = row

n_windows = {
    k: len(load_windows(k)["y_test"])
    for k in FOLDS
}

fig, ax = plt.subplots(figsize=(11, 6))

for model in models:

    if set(by[model]) != set(FOLDS):
        print(f"{model} : résultats incomplets")
        continue

    records = by[model]

    total = sum(
        float(r["train_s"])
        + float(r["infer_s_per_1k"]) * n_windows[k] / 1000
        for k, r in records.items()
    )

    crps = mean(
        float(r["CRPS"])
        for r in records.values()
    )

    ax.scatter(total, crps, s=60)

    ax.annotate(
        model,
        (total, crps),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

    print(
        f"{model} : coût total {total:.2f} s, "
        f"CRPS moyen {crps:.4f}"
    )

ax.set_xscale("log")
ax.set_xlabel("Coût total sur les trois plis (s)")
ax.set_ylabel("CRPS moyen (WQL)")
ax.set_title("Comparaison du coût et de la précision")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("figs/cout_crps.png", dpi=150)

print("figs/cout_crps.png")

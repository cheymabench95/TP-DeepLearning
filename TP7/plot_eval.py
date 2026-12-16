import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results_eval.csv") as f:
    rows = list(csv.DictReader(f))

teacher = [
    r for r in rows
    if r["tag"].startswith("teacher-ep")
    and r["space"] == "h"
    and float(r["label_frac"]) == 1.0
]

teacher.sort(key=lambda r: int(r["ckpt_epoch"]))

epochs = [int(r["ckpt_epoch"]) for r in teacher]
knn = [100 * float(r["knn"]) for r in teacher]
probe = [100 * float(r["probe"]) for r in teacher]

own = next(
    r for r in rows
    if r["tag"] == "e30"
    and r["space"] == "h"
    and float(r["label_frac"]) == 1.0
)

plt.figure(figsize=(10, 6))

plt.plot(epochs, knn, "o-", label="Enseignant - k-NN")
plt.plot(epochs, probe, "s-", label="Enseignant - sonde linéaire")

plt.scatter(int(own["ckpt_epoch"]), 100 * float(own["knn"]),
            marker="*", s=180, label="Mon SimCLR - k-NN")

plt.scatter(int(own["ckpt_epoch"]), 100 * float(own["probe"]),
            marker="*", s=180, label="Mon SimCLR - sonde linéaire")

plt.xscale("log")
plt.xticks([10, 25, 30, 50, 100, 200, 500],
           [10, 25, 30, 50, 100, 200, 500])

plt.xlabel("Nombre d'époques")
plt.ylabel("Précision (%)")
plt.title("Influence de la durée du pré-entraînement SimCLR")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("evaluation_simclr.png", dpi=200)
plt.close()

print("Graphique enregistré : evaluation_simclr.png")

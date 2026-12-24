"""Étape 3 — Analyse exploratoire (figures + statistiques pour la section « Données » du rapport).
Usage : python src/explore.py --corpus tunizi
"""
import argparse, collections, re
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load, RESULTS

ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True); args = ap.parse_args()
c = args.corpus
df = pd.concat([load(c, s).assign(split=s) for s in ("train", "val", "test")])
df["n_mots"] = df.text.str.split().str.len()
out = [f"=== Exploration : {c} ===",
       "Répartition des classes par split :", df.groupby(["split", "label"]).size().unstack().to_string(),
       "\nLongueur (mots) par classe :", df.groupby("label").n_mots.describe().round(1).to_string()]

checks = {
    "script arabe": r"[\u0600-\u06FF]",
    "chiffres arabizi (3,5,7,9 dans un mot)": r"[a-z][3579]|[3579][a-z]",
    "lettres allongées (aaa, iii, hhh…)": r"(?:a{3}|e{3}|i{3}|o{3}|u{3}|h{3}|y{3})",
    "mots français courants": r"\b(?:merci|bravo|vraiment|trop|pour|les|c'est)\b",
    "négation (mouch, mich, ma...ch, pas, مش, ما)": r"\b(?:mouch|mich|mech|pas|مش|موش|ما)\b|\bma\w+ch\b",
}
low = df.text.str.lower()
tab = pd.DataFrame({k: [low[df.label == y].str.contains(r, regex=True).mean() for y in (1, -1)]
                    for k, r in checks.items()}, index=["positif", "négatif"]).T
out += ["\nProportion de textes présentant chaque phénomène :", tab.round(3).to_string()]

train = load(c, "train")
for y, nom in ((1, "positif"), (-1, "négatif")):
    cnt = collections.Counter(w for t in train[train.label == y].text.str.lower() for w in t.split())
    out.append(f"\n20 mots les plus fréquents ({nom}) : " + ", ".join(w for w, _ in cnt.most_common(20)))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for y, nom in ((1, "positif"), (-1, "négatif")):
    df[df.label == y].n_mots.clip(upper=40).hist(ax=ax[0], bins=40, alpha=.6, label=nom)
ax[0].set(title=f"{c} — longueur des textes (plafonnée à 40 mots)", xlabel="mots"); ax[0].legend()
df.label.map({1: "positif", -1: "négatif"}).value_counts().plot.bar(ax=ax[1], title="Répartition des classes", rot=0)
plt.tight_layout(); plt.savefig(RESULTS / f"{c}_exploration.png", dpi=120)

text = "\n".join(out); print(text)
(RESULTS / f"{c}_exploration.txt").write_text(text, encoding="utf-8")
print(f"\n-> results/{c}_exploration.txt et results/{c}_exploration.png")

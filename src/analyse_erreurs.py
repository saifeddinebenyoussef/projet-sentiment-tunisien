"""Étape 8 — Après annotation manuelle des erreurs : comptage par catégorie + accord inter-annotateurs.
Remplir dans le CSV d'erreurs :
  - 'categorie'   : catégorie choisie par l'annotateur 1 (toutes les lignes)
  - 'categorie_2' : catégorie de l'annotateur 2 (au moins 20 lignes en commun)
Catégories conseillées : negation, sarcasme, code_switching, orthographe, nom_propre,
                         religieux_condoleances, etiquette_douteuse, trop_court, autre
Usage : python src/analyse_erreurs.py --file results/erreurs_tunizi_meilleur_sur_tunizi.csv
"""
import argparse
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser(); ap.add_argument("--file", required=True); a = ap.parse_args()
df = pd.read_csv(a.file, dtype={"categorie": str, "categorie_2": str, "commentaire": str}, encoding="utf-8-sig").fillna("")
for col in ("categorie", "categorie_2"):
    if col not in df: df[col] = ""
ann = df[df.categorie.str.strip() != ""]
print(f"{len(ann)} / {len(df)} erreurs annotées")
if ann.empty:
    raise SystemExit("Aucune ligne annotée : remplissez la colonne 'categorie' puis relancez.")
counts = ann.categorie.str.strip().value_counts()
print("\nRépartition :\n" + (counts / counts.sum()).map("{:.1%}".format).to_string())
both = df[(df.categorie.str.strip() != "") & (df.categorie_2.str.strip() != "")]
if len(both) >= 10:
    k = cohen_kappa_score(both.categorie.str.strip(), both.categorie_2.str.strip())
    print(f"\nAccord inter-annotateurs (kappa de Cohen, {len(both)} lignes) : {k:.3f}")
    print("Repère : < 0,4 faible ; 0,4–0,6 modéré ; 0,6–0,8 bon ; > 0,8 très bon")
ax = counts.sort_values().plot.barh(figsize=(7, 4), title="Erreurs par catégorie")
ax.set_xlabel("nombre d'erreurs"); plt.tight_layout()
out = a.file.replace(".csv", "_categories.png"); plt.savefig(out, dpi=120); print("->", out)
for cat in counts.index[:5]:
    print(f"\n[{cat}] exemples :")
    for _, r in ann[ann.categorie.str.strip() == cat].head(3).iterrows():
        print(f"  « {r.text[:90]} »  vrai={r.label} prédit={r.prediction}")

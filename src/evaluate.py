"""Étape 5 — Évaluation sur un jeu de TEST (à lancer une seule fois par modèle final).
Usage :
  python src/evaluate.py --model tunizi_meilleur --test tunizi          (dans le domaine)
  python src/evaluate.py --model tunizi_meilleur --test tsac            (hors domaine)
Sorties : results/eval_<model>_sur_<test>.json, matrice de confusion .png, erreurs .csv
"""
import argparse, json
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from common import load, macro_f1, bootstrap_ci, MODELS, RESULTS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--test", required=True)
args = ap.parse_args()
model = joblib.load(MODELS / f"{args.model}.joblib")
test = load(args.test, "test")
pred = model.predict(test.text)
f1 = macro_f1(test.label, pred); lo, hi = bootstrap_ci(test.label, pred)
rep = classification_report(test.label, pred, labels=[-1, 1], target_names=["négatif", "positif"], digits=3, zero_division=0)
print(f"Modèle {args.model} — test {args.test} ({len(test)} exemples)")
print(f"macro-F1 = {f1:.4f}  IC95 [{lo:.4f}, {hi:.4f}]   accuracy = {accuracy_score(test.label, pred):.4f}\n{rep}")

tag = f"{args.model}_sur_{args.test}"
json.dump(dict(model=args.model, test=args.test, n=len(test), macroF1=round(f1, 4),
               IC95=[round(lo, 4), round(hi, 4)], accuracy=round(accuracy_score(test.label, pred), 4)),
          open(RESULTS / f"eval_{tag}.json", "w"), indent=2)
np.save(RESULTS / f"pred_{tag}.npy", pred)         # pour le test de significativité

ConfusionMatrixDisplay.from_predictions(test.label, pred, labels=[-1, 1],
                                        display_labels=["négatif", "positif"], cmap="Blues")
plt.title(f"{args.model} sur {args.test}"); plt.tight_layout()
plt.savefig(RESULTS / f"confusion_{tag}.png", dpi=120)

# Export des erreurs pour l'annotation manuelle
err = test.assign(prediction=pred)[test.label != pred].copy()
if hasattr(model, "decision_function"):
    err["score"] = np.round(model.decision_function(err.text), 3)   # >0 = positif ; loin de 0 = très confiant
err["categorie"] = ""; err["categorie_2"] = ""; err["commentaire"] = ""
err.to_csv(RESULTS / f"erreurs_{tag}.csv", index=False, encoding="utf-8-sig")
print(f"-> {len(err)} erreurs exportées dans results/erreurs_{tag}.csv")

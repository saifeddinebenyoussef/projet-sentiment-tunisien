"""Étape 7 — Mots les plus associés à chaque classe (modèle « mots seuls »).
Usage : python src/interpret.py --model tunizi_mots_logreg
"""
import argparse
import joblib, numpy as np
from common import MODELS, RESULTS

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--k", type=int, default=25)
a = ap.parse_args()
m = joblib.load(MODELS / f"{a.model}.joblib")
voc, w = m["tfidf"].get_feature_names_out(), m["clf"].coef_[0]
o = np.argsort(w)
txt = (f"Indices vers NÉGATIF : {', '.join(voc[o[:a.k]])}\n"
       f"Indices vers POSITIF : {', '.join(voc[o[-a.k:][::-1]])}\n"
       "À vérifier : y a-t-il des noms propres (artistes, animateurs) ? -> biais du corpus à discuter.")
print(txt); (RESULTS / f"interpretation_{a.model}.txt").write_text(txt, encoding="utf-8")

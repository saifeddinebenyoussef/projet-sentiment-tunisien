"""Étape 6 — Les deux modèles sont-ils vraiment différents ? Test de McNemar (exact).
Usage : python src/significance.py --a tunizi_meilleur --b tunizi_mots_logreg --test tunizi
(lancer d'abord evaluate.py pour les deux modèles)
"""
import argparse
import numpy as np
from scipy.stats import binomtest
from common import load, RESULTS

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--test", required=True)
a = ap.parse_args()
y = load(a.test, "test").label.values
pa = np.load(RESULTS / f"pred_{a.a}_sur_{a.test}.npy"); pb = np.load(RESULTS / f"pred_{a.b}_sur_{a.test}.npy")
ok_a, ok_b = pa == y, pb == y
n01, n10 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
print(f"{a.a} correct / {a.b} faux : {n01}")
print(f"{a.a} faux / {a.b} correct : {n10}")
print(f"p-valeur McNemar exacte = {p:.4g} -> " + ("différence significative (p < 0,05)" if p < .05 else "différence NON significative"))

"""Étape 9 — Tableau récapitulatif de toutes les évaluations (pour le rapport).
Usage : python src/summary.py   -> results/tableau_resultats.csv / .md
"""
import json, glob
import pandas as pd
from common import RESULTS
rows = [json.load(open(f)) for f in sorted(glob.glob(str(RESULTS / "eval_*.json")))]
df = pd.DataFrame(rows)
df["IC95"] = df.IC95.map(lambda x: f"[{x[0]:.3f} ; {x[1]:.3f}]")
df["entraîné sur"] = df.model.str.split("_").str[0]
df["type"] = df.apply(lambda r: "dans le domaine" if r["entraîné sur"] == r.test else "HORS domaine", axis=1)
df = df[["model", "test", "type", "n", "macroF1", "IC95", "accuracy"]].sort_values(["test", "macroF1"], ascending=[True, False])
df.to_csv(RESULTS / "tableau_resultats.csv", index=False)
try:
    md = df.to_markdown(index=False)          # nécessite le paquet « tabulate »
except ImportError:
    md = df.to_string(index=False)
(RESULTS / "tableau_resultats.md").write_text(md, encoding="utf-8")
print(df.to_string(index=False))

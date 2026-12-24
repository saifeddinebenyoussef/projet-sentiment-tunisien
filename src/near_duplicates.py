"""Étape 5 bis — Contrôle des quasi-doublons entre test et train+val.
Le score reste-t-il le même si on retire les phrases du test très proches d'une phrase d'entraînement ?
Usage : python src/near_duplicates.py --corpus tsac
"""
import argparse
import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from common import load, normalise, macro_f1, MODELS, RESULTS

ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True); c = ap.parse_args().corpus
tr = pd.concat([load(c, "train"), load(c, "val")]); te = load(c, "test")
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(tr.text.map(normalise))
nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(tr.text.map(normalise)))
dist, idx = nn.kneighbors(vec.transform(te.text.map(normalise)))
te = te.assign(similarite=(1 - dist[:, 0]).round(3), plus_proche_train=tr.text.values[idx[:, 0]])
pred = joblib.load(MODELS / f"{c}_meilleur.joblib").predict(te.text)
lines = [f"=== Quasi-doublons : {c} (test = {len(te)}) — macro-F1 total = {macro_f1(te.label, pred):.4f}"]
for s in (0.9, 0.8, 0.7):
    k = (te.similarite >= s).values
    lines.append(f"similarité ≥ {s}: {k.sum():4d} phrases ({k.mean():.1%}) | macro-F1 sans elles = {macro_f1(te.label[~k], pred[~k]):.4f}")
txt = "\n".join(lines); print(txt)
(RESULTS / f"quasi_doublons_{c}.txt").write_text(txt, encoding="utf-8")
te.sort_values("similarite", ascending=False).head(50).to_csv(RESULTS / f"quasi_doublons_{c}.csv", index=False, encoding="utf-8-sig")
print(f"-> results/quasi_doublons_{c}.txt et .csv (50 paires les plus proches, à regarder à la main)")

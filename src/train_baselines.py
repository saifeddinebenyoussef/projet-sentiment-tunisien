"""Étape 4 — Baseline + modèles TF-IDF. Toute la sélection se fait sur la VALIDATION.
Usage : python src/train_baselines.py --corpus tunizi
Sorties :
  results/<corpus>_grille_validation.csv   (toutes les configurations testées)
  results/<corpus>_meilleure_config.json
  models/<corpus>_majoritaire.joblib, models/<corpus>_meilleur.joblib (réentraîné sur train+val)
  models/<corpus>_mots_logreg.joblib       (modèle « mots seuls » pour la comparaison et l'interprétation)
"""
import argparse, itertools, json, time
import joblib, pandas as pd
from sklearn.dummy import DummyClassifier
from common import load, build_pipeline, macro_f1, MODELS, RESULTS

ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True); args = ap.parse_args()
c = args.corpus
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
train, val = load(c, "train"), load(c, "val")
trval = pd.concat([train, val])

# 1) Baseline : classe majoritaire
dummy = DummyClassifier(strategy="most_frequent").fit(train.text, train.label)
rows = [dict(features="classe majoritaire", classifieur="-", C="-", prep="-",
             macroF1_val=macro_f1(val.label, dummy.predict(val.text)))]
joblib.dump(dummy, MODELS / f"{c}_majoritaire.joblib")

# 2) Grille TF-IDF
grid = itertools.product(["mots", "caracteres", "mots+caracteres"], ["logreg", "svm"],
                         [0.1, 0.3, 1, 3, 10], ["brut", "norm"])
t0 = time.time()
for feats, clf, C, prep in grid:
    p = build_pipeline(feats, clf, C, prep).fit(train.text, train.label)
    rows.append(dict(features=feats, classifieur=clf, C=C, prep=prep,
                     macroF1_val=macro_f1(val.label, p.predict(val.text))))
res = pd.DataFrame(rows)
res.to_csv(RESULTS / f"{c}_grille_validation.csv", index=False)
print(f"{len(res)} configurations testées en {time.time()-t0:.0f} s\n")

# Tableau lisible : meilleur C pour chaque (features, classifieur, prep)
tfidf = res[res.classifieur != "-"]
best_each = tfidf.loc[tfidf.groupby(["features", "classifieur", "prep"]).macroF1_val.idxmax()]
print(best_each.sort_values("macroF1_val", ascending=False).round(4).to_string(index=False))
print(f"\nClasse majoritaire : {rows[0]['macroF1_val']:.4f}")

# 3) Meilleure configuration -> réentraînement sur train+val, sauvegarde
b = tfidf.loc[tfidf.macroF1_val.idxmax()]
cfg = dict(features=b.features, classifieur=b.classifieur, C=float(b.C), prep=b.prep,
           macroF1_val=round(float(b.macroF1_val), 4))
json.dump(cfg, open(RESULTS / f"{c}_meilleure_config.json", "w"), indent=2, ensure_ascii=False)
print("\nMeilleure configuration (validation) :", cfg)
best = build_pipeline(cfg["features"], cfg["classifieur"], cfg["C"], cfg["prep"]).fit(trval.text, trval.label)
joblib.dump(best, MODELS / f"{c}_meilleur.joblib")

# 4) Modèle « mots seuls » (meilleur C sur la validation) pour comparaison
m = tfidf[(tfidf.features == "mots") & (tfidf.classifieur == "logreg")]
mb = m.loc[m.macroF1_val.idxmax()]
joblib.dump(build_pipeline("mots", "logreg", float(mb.C), mb.prep).fit(trval.text, trval.label),
            MODELS / f"{c}_mots_logreg.joblib")
print(f"-> modèles sauvegardés dans models/ (préfixe {c}_)")

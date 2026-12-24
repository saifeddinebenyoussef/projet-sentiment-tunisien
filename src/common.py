"""Fonctions partagées : chargement, prétraitement, construction des modèles, métriques."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 42
LABELS = {-1: "négatif", 1: "positif"}


def load(corpus, split):
    """Charge data/processed/<corpus>_<split>.csv (colonnes : text, label ∈ {-1, 1})."""
    df = pd.read_csv(DATA / f"{corpus}_{split}.csv")
    df["text"] = df["text"].astype(str)
    return df


def fix_encoding(s):
    """Répare le « mojibake » (ex. 'mÃ©tou' -> 'métou'). Ne touche pas l'arabe."""
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


# ---------- Prétraitement (choisi sur la validation, jamais sur le test) ----------
AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")   # harakat + tatweel


def normalise(s):
    """Normalisation légère et justifiée :
    - minuscules ;
    - lettres répétées 3+ fois réduites à 2 ('bravooooo' -> 'bravoo') ;
    - diacritiques arabes et tatweel supprimés ;
    - unification de quelques lettres arabes (أ إ آ -> ا, ى -> ي, ة -> ه) ;
    - ponctuation remplacée par un espace.
    On NE supprime PAS les mots vides ni la négation ('mouch', 'ma...ch', 'pas', 'ما', 'مش')."""
    s = s.lower()
    s = AR_DIACRITICS.sub("", s)
    s = re.sub("[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"(\w)\1{2,}", r"\1\1", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def apply_prep(X, prep="brut"):
    return [normalise(x) for x in X] if prep == "norm" else list(X)


def make_features(kind):
    word = lambda: TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    if kind == "mots":
        return word()
    if kind == "caracteres":
        return char()
    if kind == "mots+caracteres":
        return FeatureUnion([("w", word()), ("c", char())])
    raise ValueError(kind)


def make_classifier(name, C):
    if name == "logreg":
        return LogisticRegression(C=C, max_iter=3000)
    if name == "svm":
        return LinearSVC(C=C)
    raise ValueError(name)


def build_pipeline(features, clf, C, prep):
    """Le prétraitement fait partie du pipeline : le modèle sauvegardé l'applique tout seul.
    Le TF-IDF est ajusté uniquement sur les données passées à .fit() (pas de fuite)."""
    return Pipeline([
        ("prep", FunctionTransformer(apply_prep, kw_args={"prep": prep})),
        ("tfidf", make_features(features)),
        ("clf", make_classifier(clf, C)),
    ])


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def bootstrap_ci(y, p, n=1000, seed=SEED):
    """Intervalle de confiance à 95 % du macro-F1 par rééchantillonnage du test."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        scores.append(macro_f1(y[i], p[i]))
    return np.percentile(scores, [2.5, 97.5])

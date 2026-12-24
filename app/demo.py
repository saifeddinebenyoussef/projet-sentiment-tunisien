"""Démonstration (livrable 6) — interface web : on tape un commentaire, le modèle donne le sentiment.
Usage : python app/demo.py            (puis ouvrir l'adresse affichée, ex. http://127.0.0.1:7860)
Options : --model tsac_meilleur   (modèle à charger, par défaut tsac_meilleur)
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
from common import MODELS, normalise

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="tsac_meilleur"); ap.add_argument("--share", action="store_true")
args = ap.parse_args()
model = joblib.load(MODELS / f"{args.model}.joblib")


def predire(texte):
    texte = (texte or "").strip()
    if not texte:
        return "Écrivez un commentaire.", "", ""
    if len(normalise(texte).split()) < 1:
        return "Texte vide après normalisation.", "", ""
    score = float(model.decision_function([texte])[0])     # > 0 positif, < 0 négatif
    proba = 1 / (1 + np.exp(-2 * score))                    # indication de confiance (non calibrée)
    label = "😊 POSITIF" if score > 0 else "😠 NÉGATIF"
    conf = max(proba, 1 - proba)
    avert = "⚠️ Faible confiance : le modèle hésite." if conf < 0.65 else ""
    # mots qui ont le plus pesé (si le pipeline expose ses poids)
    expl = ""
    try:
        vec, clf = model["tfidf"], model["clf"]
        X = vec.transform(model["prep"].transform([texte]))
        contrib = X.toarray()[0] * clf.coef_[0]
        noms = vec.get_feature_names_out() if hasattr(vec, "get_feature_names_out") else None
        if noms is not None:
            vus, morceaux = set(), []
            for i in np.argsort(-np.abs(contrib)):
                n = noms[i].strip()
                if contrib[i] == 0 or len(morceaux) == 6: break
                if n in vus or len(n) < 2: continue
                vus.add(n); morceaux.append(f"«{n}» {'+' if contrib[i] > 0 else '−'}")
            expl = "  ".join(morceaux)
    except Exception:
        pass
    return f"{label}  (confiance ≈ {conf:.0%})", avert, expl


EXEMPLES = ["bravo 3lik ya m3alem", "ma7leha el ghneya", "mouch normal barcha tfousid",
            "برافو عليك", "ماسط برشا", "c'est pas mal walah", "chnowa hedha"]

if __name__ == "__main__":
    import gradio as gr
    demo = gr.Interface(
        fn=predire,
        inputs=gr.Textbox(label="Commentaire en dialecte tunisien (arabizi ou script arabe)", lines=2),
        outputs=[gr.Textbox(label="Sentiment prédit"), gr.Textbox(label="Avertissement"),
                 gr.Textbox(label="N-grammes les plus influents (+ positif / − négatif)")],
        examples=EXEMPLES,
        title="Analyse de sentiments — dialecte tunisien",
        description=f"Modèle : {args.model} (TF-IDF + classifieur linéaire). Projet NLP 2026–2027. "
                    "Limites : textes courts, ironie et sarcasme mal compris ; neutre non géré.",
    )
    demo.launch(share=args.share)

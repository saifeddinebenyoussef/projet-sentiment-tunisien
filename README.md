# Analyse de sentiments en dialecte tunisien (arabizi et script arabe)

Projet semestriel NLP 2026–2027 — Saif eddine Ben Youssef & Chaima Ben Hania

Classification binaire (positif / négatif) de commentaires de réseaux sociaux en dialecte tunisien,
sur deux corpus publics : **TUNIZI** (arabizi) et **TSAC** (arabizi + script arabe).
Baselines, TF-IDF (mots / caractères) + modèles linéaires, évaluation dans le domaine et inter-corpus,
extension Transformer (Colab).

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
Python ≥ 3.10. Aucun GPU nécessaire pour les modèles classiques.

## Données
Les données ne sont **pas** incluses dans le dépôt. Elles sont téléchargées depuis les dépôts des auteurs :
- TUNIZI — https://github.com/chaymafourati/TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset (Fourati et al., 2020)
- TSAC — https://github.com/fbougares/TSAC (Medhaffar et al., WANLP 2017)

```bash
python src/download_data.py
```

## Reproduire tous les résultats
```bash
cd src && bash run_all.sh          # ≈ 2 minutes sur un portable
```
Ou étape par étape :
| Commande | Rôle |
|---|---|
| `python src/prepare_data.py` | nettoyage, dédoublonnage, découpage, retrait des fuites |
| `python src/explore.py --corpus tunizi` | statistiques et figures |
| `python src/train_baselines.py --corpus tunizi` | baseline + grille TF-IDF (sélection sur la validation) |
| `python src/evaluate.py --model tunizi_meilleur --test tunizi` | évaluation finale (test) |
| `python src/evaluate.py --model tunizi_meilleur --test tsac` | évaluation hors domaine |
| `python src/significance.py --a tunizi_meilleur --b tunizi_mots_logreg --test tunizi` | test de McNemar |
| `python src/interpret.py --model tunizi_mots_logreg` | mots les plus discriminants |
| `python src/analyse_erreurs.py --file results/erreurs_...csv` | analyse des erreurs annotées |
| `python src/summary.py` | tableau récapitulatif |
| `python app/demo.py` | démonstration web (Gradio) |
| `notebooks/transformer_colab.ipynb` | fine-tuning Transformer (Google Colab, GPU) |

Graine aléatoire fixée : 42 (`src/common.py`).

## Structure
```
src/        scripts (common.py = fonctions partagées)
notebooks/  transformer_colab.ipynb
app/        demo.py
data/       raw/ et processed/ (non versionnés)
models/     modèles entraînés (non versionnés)
results/    tableaux, figures, erreurs exportées
docs/       guide du projet
```

## Licences
Le dépôt TSAC ne précise pas de licence ; TUNIZI : voir le dépôt des auteurs. Usage strictement académique ;
les données ne sont pas redistribuées.

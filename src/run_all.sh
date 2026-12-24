#!/usr/bin/env bash
# Reproduit tous les résultats classiques du rapport (≈ quelques minutes sur un portable).
set -e
cd "$(dirname "$0")"
python download_data.py
python prepare_data.py
for c in tunizi tsac; do
  python explore.py --corpus $c
  python train_baselines.py --corpus $c
  python evaluate.py --model ${c}_majoritaire --test $c
  python evaluate.py --model ${c}_mots_logreg --test $c
  python evaluate.py --model ${c}_meilleur    --test $c
  python significance.py --a ${c}_meilleur --b ${c}_mots_logreg --test $c
  python interpret.py --model ${c}_mots_logreg
  python near_duplicates.py --corpus $c
done
# Hors domaine (inter-corpus)
python evaluate.py --model tunizi_meilleur --test tsac
python evaluate.py --model tsac_meilleur   --test tunizi
python summary.py

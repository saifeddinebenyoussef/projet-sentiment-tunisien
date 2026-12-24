"""Étape 1 — Télécharge les corpus bruts depuis les dépôts GitHub des auteurs.
Usage : python src/download_data.py
"""
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    # TUNIZI — Fourati, Messaoudi & Haddad (2020)
    "tunizi/TUNIZI-Dataset.txt":
        "https://raw.githubusercontent.com/chaymafourati/TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset/master/TUNIZI-Dataset.txt",
    # TSAC — Medhaffar, Bougares, Estève & Hadrich-Belguith (WANLP 2017)
    **{f"tsac/{n}": f"https://raw.githubusercontent.com/fbougares/TSAC/master/{n}"
       for n in ["train_pos.txt", "train_neg.txt", "test_pos.txt", "test_neg.txt"]},
}

for rel, url in FILES.items():
    dest = RAW / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print("déjà présent :", rel); continue
    print("téléchargement :", rel)
    urllib.request.urlretrieve(url, dest)
print("Terminé. Fichiers dans", RAW)

"""Étape 2 — Nettoyage et découpage des deux corpus.
Usage : python src/prepare_data.py
Sorties : data/processed/{tunizi,tsac}_{train,val,test}.csv + results/fiche_donnees.txt
"""
import random, re, collections
import pandas as pd
from common import ROOT, DATA, RESULTS, SEED, fix_encoding, normalise

RAW = ROOT / "data" / "raw"
DATA.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
log = []
def say(*a):
    s = " ".join(map(str, a)); print(s); log.append(s)


def dedup(rows):
    """Supprime les doublons exacts (insensible à la casse). Signale les doublons à étiquettes contradictoires."""
    seen, out, conflicts = {}, [], 0
    for t, y in rows:
        k = t.lower().strip()
        if not k: continue
        if k in seen:
            conflicts += seen[k] != y
            continue
        seen[k] = y; out.append((t, y))
    return out, conflicts


def save(corpus, name, rows):
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(DATA / f"{corpus}_{name}.csv", index=False)
    c = collections.Counter(y for _, y in rows)
    say(f"  {corpus}_{name}: {len(rows)} exemples (positifs={c[1]}, négatifs={c[-1]})")


def script_stats(corpus, rows):
    ar = sum(bool(re.search(r"[\u0600-\u06FF]", t)) for t, _ in rows)
    say(f"  {corpus}: {ar/len(rows):.1%} des textes contiennent du script arabe")


def remove_leak(train, other, name):
    """Retire de val/test les textes déjà présents dans train (après normalisation)."""
    tr = {normalise(t) for t, _ in train}
    kept = [(t, y) for t, y in other if normalise(t) not in tr]
    say(f"  {name}: {len(other) - len(kept)} textes retirés car déjà présents dans train (fuite)")
    return kept


# ------------------------------- TUNIZI -------------------------------
say("== TUNIZI ==")
rows, bad = [], 0
for line in open(RAW / "tunizi" / "TUNIZI-Dataset.txt", encoding="utf-8"):
    lab, _, txt = line.rstrip("\n").partition(";")
    lab = re.sub(r"[^\d-]", "", lab)          # '%1' ou '"1' -> '1'
    if lab not in ("1", "-1"):
        bad += 1; continue
    rows.append((fix_encoding(txt).strip(), int(lab)))
say(f"  brut : {len(rows)} lignes lisibles, {bad} illisibles")
rows, conf = dedup(rows)
say(f"  après dédoublonnage : {len(rows)} (doublons contradictoires : {conf})")
script_stats("tunizi", rows)
random.Random(SEED).shuffle(rows)               # le fichier est trié par classe !
n = len(rows); a, b = int(.7 * n), int(.8 * n)
tr, va, te = rows[:a], rows[a:b], rows[b:]
va, te = remove_leak(tr, va, "val"), remove_leak(tr, te, "test")
for name, part in (("train", tr), ("val", va), ("test", te)):
    save("tunizi", name, part)

# -------------------------------- TSAC --------------------------------
say("== TSAC ==")
def read_tsac(split):
    out = []
    for pol, y in (("pos", 1), ("neg", -1)):
        for line in open(RAW / "tsac" / f"{split}_{pol}.txt", encoding="utf-8", errors="replace"):
            t = fix_encoding(line.strip())
            if t: out.append((t, y))
    return out
tr_all, te = read_tsac("train"), read_tsac("test")
say(f"  brut : train={len(tr_all)}, test={len(te)}")
tr_all, c1 = dedup(tr_all); te, c2 = dedup(te)
say(f"  après dédoublonnage : train={len(tr_all)} (contradictoires {c1}), test={len(te)} (contradictoires {c2})")
script_stats("tsac", tr_all)
random.Random(SEED).shuffle(tr_all)
k = int(.9 * len(tr_all))                       # 10 % du train officiel -> validation
tr, va = tr_all[:k], tr_all[k:]
va, te = remove_leak(tr, va, "val"), remove_leak(tr_all, te, "test")
for name, part in (("train", tr), ("val", va), ("test", te)):
    save("tsac", name, part)

(RESULTS / "fiche_donnees.txt").write_text("\n".join(log), encoding="utf-8")
print("\nRésumé enregistré dans results/fiche_donnees.txt")

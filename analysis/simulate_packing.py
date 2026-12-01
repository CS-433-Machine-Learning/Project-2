"""Simulates the nanochat dataloader, without a GPU (step 5).

The dataloader fills rows of 1025 tokens with whole documents. When nothing fits any more, it
crops a document and drops the rest. We replay the same rules on our data to measure, per source,
the share of read tokens that is really trained, each source's real share of training, and the
number of files to build.

Run from the repo root: python -m analysis.simulate_packing  (~4 min)
With the lever (the rest of cropped docs goes back to the buffer): LEVIER=1 python -m analysis.simulate_packing
"""
import json
import os

import numpy as np

from nanochat.dataloader import _source_batches, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataset import load_mixture
from nanochat.tokenizer import get_tokenizer

LIGNE = 1025  # the dataloader's row_capacity (T + 1)
BUFFER = 1000  # the dataloader's buffer_size
CHAUFFE = 20_000  # rows skipped at the start, while the buffer settles
LIGNES = 100_000  # rows measured afterwards
LEVIER = os.environ.get("LEVIER") == "1"

MELANGES = {
    "M0 web seul": "fineweb:1",
    "maths seules": "finemath:1",
    "code seul": "codeparrot:1",
    "M1 web + maths (70/30)": "fineweb:0.7,finemath:0.3",
    "M2 web + code (80/20)": "fineweb:0.8,codeparrot:0.2",
    "M3 les trois (50/30/20)": "fineweb:0.5,finemath:0.3,codeparrot:0.2",
}
RUNS = {"baseline": 1.32e9, "final d12": 3.83e9}  # trained tokens

with open("analysis/token_counts.json") as f:
    comptage = json.load(f)

tokenizer = get_tokenizer()
bos = tokenizer.get_bos_token_id()


def simuler(melange, lignes, chauffe=0):
    """Tokens read and tokens placed in rows, per source, counted after the warm-up."""
    flux = {nom: _source_batches(nom, "train", None, 128) for nom, _ in melange}
    lus = {nom: 0 for nom, _ in melange}
    places = {nom: 0 for nom, _ in melange}
    longueurs, sources = [], []  # the buffer

    for ligne in range(chauffe + lignes):
        if ligne == chauffe:
            lus_avant, places_avant = dict(lus), dict(places)
        pos = 0
        while pos < LIGNE:
            while len(longueurs) < BUFFER:
                # same rule as the dataloader: read from the source most behind its weight
                total = sum(lus.values())
                nom = max(melange, key=lambda nw: nw[1] * (total + 1) - lus[nw[0]])[0]
                textes, _ = next(flux[nom])
                for tokens in tokenizer.encode(textes, prepend=bos):
                    longueurs.append(len(tokens))
                    sources.append(nom)
                    lus[nom] += len(tokens)

            reste = LIGNE - pos
            tailles = np.array(longueurs)
            rentre = tailles <= reste
            if rentre.any():  # the longest doc that fits whole
                i = int(np.argmax(np.where(rentre, tailles, -1)))
                pris = int(tailles[i])
            else:  # nothing fits: crop the shortest
                i = int(np.argmin(tailles))
                pris = reste
            longueur, nom = longueurs.pop(i), sources.pop(i)
            places[nom] += pris
            pos += pris
            if LEVIER and longueur > pris:  # the rest goes back to the buffer, after a BOS
                longueurs.append(longueur - pris + 1)
                sources.append(nom)

    return {n: lus[n] - lus_avant[n] for n in lus}, {n: places[n] - places_avant[n] for n in places}


# Check: over 2000 rows, we must read exactly the same tokens as the real dataloader
os.environ["NANOCHAT_KEEP_TAILS"] = "1" if LEVIER else "0"
melange = load_mixture("fineweb:0.5,finemath:0.3,codeparrot:0.2")
vrai = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, 8, 1024, "train", melange, device="cpu")
for _ in range(250):  # 250 batches of 8 rows
    _, _, etat = next(vrai)
lus, _ = simuler(melange, 2000)
assert lus == etat["tokens"], f"la simulation diverge du dataloader : {lus} vs {etat['tokens']}"
print("vérification OK :", lus)

resultats = {}
for nom_melange, spec in MELANGES.items():
    melange = load_mixture(spec)
    lus, places = simuler(melange, LIGNES, CHAUFFE)
    # Over a full run, the dataloader reads each source by its weight. In the simulated window the read share
    # moves a little (code is read in batches of 128 files), so we start from the weights.
    garde = {nom: places[nom] / lus[nom] for nom, _ in melange}
    garde_totale = sum(poids * garde[nom] for nom, poids in melange)

    sources = {}
    for nom, poids in melange:
        sources[nom] = {
            "poids": poids,
            "plafond": comptage[nom]["plafond_tokens_utilisables"],
            "part_gardee": garde[nom],
            "part_entrainee": poids * garde[nom] / garde_totale,
        }
        for run, tokens in RUNS.items():
            # files = trained tokens x weight / total kept share / tokens per file
            sources[nom][f"fichiers_run_{run}"] = tokens * poids / garde_totale / comptage[nom]["tokens_par_fichier"]
    resultats[nom_melange] = {"part_gardee_totale": garde_totale, "sources": sources}

    print(f"\n{nom_melange} : on garde {garde_totale:.1%} des tokens lus")
    for nom, s in sources.items():
        print(f"  {nom:11s} gardé {s['part_gardee']:6.1%} (plafond {s['plafond']:.1%}), part réelle {s['part_entrainee']:6.1%}, "
              f"fichiers {s['fichiers_run_baseline']:.1f} (baseline) / {s['fichiers_run_final d12']:.1f} (final d12)")

fichier = "analysis/packing_simulation_levier.json" if LEVIER else "analysis/packing_simulation.json"
with open(fichier, "w") as f:
    json.dump({"reglages": {"lignes": LIGNES, "chauffe": CHAUFFE, "T": 1024}, "melanges": resultats}, f, indent=2, ensure_ascii=False)
print("\nrésultats dans", fichier)

"""Simule le dataloader de nanochat, sans GPU (étape 5).

Le dataloader remplit des lignes de 1025 tokens avec des documents entiers. Quand plus rien ne
rentre, il coupe un document et jette la suite. On rejoue la même chose sur nos données pour
mesurer, par source, la part des tokens lus qui est vraiment entraînée, la vraie part de chaque
source dans l'entraînement, et le nombre de fichiers à construire.

Lancer depuis la racine du repo : python -m analysis.simulate_packing  (~4 min)
Avec le levier (la suite des docs coupés revient dans le buffer) : LEVIER=1 python -m analysis.simulate_packing
"""
import json
import os

import numpy as np

from nanochat.dataloader import _source_batches, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataset import load_mixture
from nanochat.tokenizer import get_tokenizer

LIGNE = 1025  # row_capacity du dataloader (T + 1)
BUFFER = 1000  # buffer_size du dataloader
CHAUFFE = 20_000  # lignes ignorées au début, le temps que le buffer se stabilise
LIGNES = 100_000  # lignes mesurées ensuite
LEVIER = os.environ.get("LEVIER") == "1"

MELANGES = {
    "M0 web seul": "fineweb:1",
    "maths seules": "finemath:1",
    "code seul": "codeparrot:1",
    "M1 web + maths (70/30)": "fineweb:0.7,finemath:0.3",
    "M2 web + code (80/20)": "fineweb:0.8,codeparrot:0.2",
    "M3 les trois (50/30/20)": "fineweb:0.5,finemath:0.3,codeparrot:0.2",
}
RUNS = {"baseline": 1.32e9, "final d12": 3.83e9}  # tokens entraînés

with open("analysis/token_counts.json") as f:
    comptage = json.load(f)

tokenizer = get_tokenizer()
bos = tokenizer.get_bos_token_id()


def simuler(melange, lignes, chauffe=0):
    """Tokens lus et tokens placés dans les lignes, par source, comptés après la chauffe."""
    flux = {nom: _source_batches(nom, "train", None, 128) for nom, _ in melange}
    lus = {nom: 0 for nom, _ in melange}
    places = {nom: 0 for nom, _ in melange}
    longueurs, sources = [], []  # le buffer

    for ligne in range(chauffe + lignes):
        if ligne == chauffe:
            lus_avant, places_avant = dict(lus), dict(places)
        pos = 0
        while pos < LIGNE:
            while len(longueurs) < BUFFER:
                # même règle que le dataloader : on lit dans la source la plus en retard sur son poids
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
            if rentre.any():  # le plus long doc qui rentre en entier
                i = int(np.argmax(np.where(rentre, tailles, -1)))
                pris = int(tailles[i])
            else:  # rien ne rentre : on coupe le plus court
                i = int(np.argmin(tailles))
                pris = reste
            longueur, nom = longueurs.pop(i), sources.pop(i)
            places[nom] += pris
            pos += pris
            if LEVIER and longueur > pris:  # la suite revient dans le buffer, avec un BOS devant
                longueurs.append(longueur - pris + 1)
                sources.append(nom)

    return {n: lus[n] - lus_avant[n] for n in lus}, {n: places[n] - places_avant[n] for n in places}


# Vérification : sur 2000 lignes, on doit lire exactement les mêmes tokens que le vrai dataloader
os.environ["NANOCHAT_KEEP_TAILS"] = "1" if LEVIER else "0"
melange = load_mixture("fineweb:0.5,finemath:0.3,codeparrot:0.2")
vrai = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, 8, 1024, "train", melange, device="cpu")
for _ in range(250):  # 250 batchs de 8 lignes
    _, _, etat = next(vrai)
lus, _ = simuler(melange, 2000)
assert lus == etat["tokens"], f"la simulation diverge du dataloader : {lus} vs {etat['tokens']}"
print("vérification OK :", lus)

resultats = {}
for nom_melange, spec in MELANGES.items():
    melange = load_mixture(spec)
    lus, places = simuler(melange, LIGNES, CHAUFFE)
    # Sur un run entier, le dataloader lit chaque source selon son poids. Sur la fenêtre simulée la part lue
    # bouge un peu (le code est lu par paquets de 128 fichiers), donc on part des poids.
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
            # fichiers = tokens entraînés x poids / part gardée totale / tokens par fichier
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

# %%

import os
import collections
import numpy as np
import pyarrow.parquet as pq

brut = pq.ParquetFile(os.path.expanduser("~/.cache/nanochat/raw/HuggingFaceFW--fineweb/sample-10BT/train/00000.parquet"))
textes, urls, scores, longueurs = [], [], [], []
for i in range(0, brut.num_row_groups, 20):  # un bloc sur 20
    table = brut.read_row_group(i, columns=["text", "url", "language_score", "token_count"])
    textes += table.column("text").to_pylist()
    urls += table.column("url").to_pylist()
    longueurs += table.column("token_count").to_pylist()
    scores +=table.column("language_score").to_pylist()
scores = np.array(scores)
longueurs=np.array(longueurs)
# %%
print("documents :", len(textes))
print("score    : min", np.min(scores), "médiane", np.median(scores), "max", np.max(scores))
print("longueur : min", np.min(longueurs), "médiane", np.median(longueurs), "max", np.max(longueurs))
# %%
for seuil in [0.65, 0.7, 0.8, 0.9, 0.95]:
    garde = scores >= seuil  # True pour chaque document gardé
    part_docs = np.mean(garde)
    part_tokens = longueurs[garde].sum()/longueurs.sum()
    print(f"seuil {seuil} : docs {part_docs:.1%}, tokens {part_tokens:.1%}")

# %%
faibles = np.where(scores < 0.7)[0]  # positions des documents de score < 0,7
for j in faibles[:5]:
    print(round(scores[j], 3), urls[j])
    print(textes[j][:300])
    print("-----")
# %%
for minimum in [100, 200, 500]:
    garde = longueurs>=minimum
    part_docs = np.mean(garde)
    part_tokens = longueurs[garde].sum() / longueurs.sum()
    print(f"minimum {minimum} tokens : docs {part_docs:.1%}, tokens {part_tokens:.1%}")

# %%
courts = np.where(longueurs<60)[0]  # positions des documents de moins de 60 tokens
for j in courts[:5]:
    print(longueurs[j], round(scores[j], 3), urls[j])
    print(textes[j][:300])
    print("-----")
# %%
dossier = os.path.expanduser("~/.cache/nanochat/raw/HuggingFaceFW--fineweb/sample-10BT/train/")
toutes_urls = []
for nom in sorted(os.listdir(dossier)):
    toutes_urls += pq.read_table(dossier + nom, columns=["url"]).column("url").to_pylist()

compte = collections.Counter(toutes_urls)  # pour chaque URL, son nombre d'apparitions
nombres = np.array(list(compte.values()))  # le tableau de ces nombres
repetees = np.sum(nombres>1) # combien d'URL apparaissent plus d'une fois
print("documents :", len(toutes_urls), "URL répétées :", repetees)


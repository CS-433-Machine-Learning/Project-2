"""Counts the tokens of the pretraining sources (step 4).

For fineweb, finemath and codeparrot built with configs/data/explore.json: number of tokens
(our tokenizer, train split, BOS included), document lengths, and the share of tokens that can
at best fit in the dataloader's rows of 1024 tokens.

Run from the repo root: python -m analysis.count_tokens  (~7 min)
"""
import glob
import json

import numpy as np
import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.tokenizer import get_tokenizer

SOURCES = {"fineweb": 4, "finemath": 1, "codeparrot": 1}  # number of built files
LIGNE = 1025  # one dataloader row: 1024 tokens + 1

base_dir = get_base_dir()
tokenizer = get_tokenizer()
bos = tokenizer.get_bos_token_id()


def longueurs_docs(source):
    """Length in tokens of every train document, BOS included (as in the dataloader)."""
    longueurs = []
    for fichier in sorted(glob.glob(f"{base_dir}/data/{source}/train/*.parquet")):
        for batch in pq.ParquetFile(fichier).iter_batches(batch_size=1000, columns=["text"]):
            tokens = tokenizer.encode(batch.column("text").to_pylist(), prepend=bos)
            longueurs += [len(t) for t in tokens]
    return np.array(longueurs)


resultats = {}
for source, n_fichiers in SOURCES.items():
    l = longueurs_docs(source)
    total = int(l.sum())
    longs = l > LIGNE  # never fit whole in a row
    with open(f"{base_dir}/data/{source}/manifest.json") as f:
        caracteres = json.load(f)["train_chars"]

    resultats[source] = {
        "documents": len(l),
        "tokens": total,
        "tokens_par_fichier": total / n_fichiers,
        "longueur_moyenne": float(l.mean()),
        "longueur_mediane": float(np.median(l)),
        "longueur_p90": float(np.percentile(l, 90)),
        "longueur_p99": float(np.percentile(l, 99)),
        "longueur_max": int(l.max()),
        "part_docs_trop_longs": float(longs.mean()),
        "part_tokens_dans_docs_trop_longs": float(l[longs].sum() / total),
        # at best one row per too-long doc is kept (its beginning), the rest is dropped
        "plafond_tokens_utilisables": float(np.minimum(l, LIGNE).sum() / total),
        "caracteres_par_token": caracteres / (total - len(l)),  # BOS not counted
    }
    r = resultats[source]
    print(f"{source}: {r['documents']:,} docs, {total / 1e6:,.0f} M tokens, médiane {r['longueur_mediane']:.0f}, "
          f"trop longs {r['part_docs_trop_longs']:.0%}, plafond {r['plafond_tokens_utilisables']:.0%}")

# FineWeb: our tokenizer vs the token_count column (counted with GPT-2), on 1 row group in 20 of the first raw file
brut = pq.ParquetFile(f"{base_dir}/raw/HuggingFaceFW--fineweb/sample-10BT/train/00000.parquet")
nous, gpt2 = 0, 0
for i in range(0, brut.num_row_groups, 20):
    table = brut.read_row_group(i, columns=["text", "token_count"])
    nous += sum(len(t) for t in tokenizer.encode(table.column("text").to_pylist()))
    gpt2 += sum(table.column("token_count").to_pylist())
resultats["fineweb"]["ratio_nos_tokens_sur_gpt2"] = nous / gpt2
print(f"fineweb: nos tokens / tokens GPT-2 = {nous / gpt2:.3f}")

with open("analysis/token_counts.json", "w") as f:
    json.dump(resultats, f, indent=2)

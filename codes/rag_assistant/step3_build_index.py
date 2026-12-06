"""Step 3: build the retrieval index (the "R" in RAG).

Embedding all 1.36M narratives on a CPU would take days, so the index
holds a stratified sample: every month gets the same number of
narratives per product group, so no period dominates the examples.
"""
import numpy as np
import pandas as pd
import config as C

PER_MONTH = {C.CREDIT_GROUP: 300}   # credit reporting is the project focus
PER_MONTH_OTHER = 40                 # each of the other four product groups
MAX_CHARS = 1200                     # MiniLM reads ~256 tokens anyway

meta = pd.read_parquet(C.COMPLAINTS_PARQUET)
meta = meta[meta["narrative_chars"] >= 50]

rng = np.random.default_rng(42)
meta["_r"] = rng.random(len(meta))
meta["_quota"] = meta["product_group"].map(PER_MONTH).fillna(PER_MONTH_OTHER)
meta["_rank"] = meta.groupby(["month", "product_group"])["_r"].rank(method="first")
picked = meta[meta["_rank"] <= meta["_quota"]].drop(columns=["_r", "_quota", "_rank"])
wanted = set(picked["row_id"])
print(f"Sampled {len(picked):,} narratives for the index")

# Pull the narrative text for the sampled rows only
texts = {}
for chunk in pd.read_csv(C.SOURCE_CSV, usecols=["Unnamed: 0", "narrative"],
                         chunksize=200_000, low_memory=False):
    hit = chunk[chunk["Unnamed: 0"].isin(wanted)]
    texts.update(zip(hit["Unnamed: 0"], hit["narrative"]))

picked["narrative"] = picked["row_id"].map(texts)
picked = picked.dropna(subset=["narrative"]).reset_index(drop=True)
picked["narrative"] = picked["narrative"].str.strip()

print("Embedding... (roughly 10-20 minutes on CPU)")
encoder = C.load_encoder()
emb = encoder.encode(
    picked["narrative"].str.slice(0, MAX_CHARS).tolist(),
    batch_size=64, show_progress_bar=True, normalize_embeddings=True,
)

np.save(C.INDEX_EMB_NPY, emb.astype(np.float32))
picked.to_parquet(C.INDEX_META_PARQUET, index=False)
print(f"Saved {len(picked):,} embeddings to {C.INDEX_EMB_NPY}")

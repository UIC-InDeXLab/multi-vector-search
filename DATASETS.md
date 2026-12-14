# DATASETS

Two standard multi-vector benchmarks, embedded with ColBERTv2. We use one subset of each:

| name (folder in `data/emb/`) | source | documents | document vectors | queries | size |
|---|---|---|---|---|---|
| `lotte_lifestyle_dev` | LoTTE lifestyle, dev split, search queries | 268,893 (all) | 40,756,586 (avg 151.6, max 294) | 417 (all) | 9.8 GB |
| `msmarco_1M` | MS MARCO passage v1, random sample (seed 0) | 1,000,000 of 8.8M | 67,484,671 (avg 67.5, max 180) | 1,000 of dev.small's 6,980 (seed 0) | 17 GB |

The data is not in git. To make it:

```bash
scripts/data/download.sh                 # raw collections + queries -> data/raw/  (about 4 GB download)
scripts/data/encode.sh lotte             # -> data/emb/lotte_lifestyle_dev   (one GPU, ~10 min on an A40)
scripts/data/encode.sh msmarco           # -> data/emb/msmarco_1M            (~25 min)
.venv/bin/python src/prep/sanity_encode.py --raw data/raw/msmarco --log logs/sanity.log   # optional encoder check
```

For quick tests, cut a small subset out of a full folder (seconds; every stage runs on it unchanged):

```bash
.venv/bin/python src/prep/subset.py --emb data/emb/lotte_lifestyle_dev --out data/emb/lotte_small --docs 20000 --queries 5
```

## Encoder: ColBERTv2 (`src/prep/encode.py`)

A reimplementation of colbert-ai's encoder (checkpoint `colbert-ir/colbertv2.0` from HuggingFace), with the same
tokenization:

- vectors: 128 numbers, L2-normalized, stored as fp16 (256 bytes per vector);
- query: always 32 vectors (`[CLS] [unused0] tokens [SEP]`, padded with `[MASK]`; every output is kept);
- document: one vector per token, punctuation dropped, at most 300 tokens (LoTTE) or 180 (MS MARCO);
- checked: MaxSim MRR@10 = 0.924 on 200 MS MARCO dev.small queries against 20K passages (`sanity_encode.py`).

## Files of an embedding folder

| file | content |
|---|---|
| `doc_emb.f16` | all document vectors, [N, 128] fp16, document after document |
| `doclens.i32` | number of vectors of each document, [n] |
| `pids.i64` | original passage id of each document |
| `query_emb.f16` | query vectors, [Q, 32, 128] fp16 |
| `qids.i64` | original query id of each query |
| `meta.json` | settings and counts |

Ground truth (the true top-K under Eq. 1 of `METHOD.md`) is not stored. Every stage computes it per query with an
exact pass on the GPU and does not count it as work.

## Downloads

- MS MARCO: `https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz`
- LoTTE: `https://downloads.cs.stanford.edu/nlp/data/colbert/colbertv2/lotte.tar.gz`
  (layout `lotte/<topic>/{dev,test}/{collection.tsv, questions.search.tsv, ...}`)

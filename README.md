# Exact multi-vector top-K search

Exact top-K retrieval for multi-vector (ColBERTv2) documents. It runs a threshold algorithm on per-query-vector
HNSW lists, then an exact check with compressed copies of the vectors. Recall is 100% by proof.

Best so far, exact top-10: **9.3%** (LoTTE) and **8.9%** (MS MARCO) of a linear scan's work.

- `METHOD.md`: the method in three stages, and how work is counted
- `RESULTS.md`: numbers and run times
- `DATASETS.md`: data and how to make it
- `AGENTS.md`: layout, how to run, rules (for people and coding agents)

Quick start:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/data/download.sh && scripts/data/encode.sh lotte
scripts/run_local.sh data/emb/lotte_lifestyle_dev runs/lotte
```

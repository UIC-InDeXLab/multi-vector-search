# HNSW-TA benchmark

A small harness that builds, times and evaluates multi-vector (late-interaction) retrieval methods on
ColBERTv2 embeddings, with one method included: **HNSW-TA** (`methods/hnsw_ta/`; how it works:
[NOTES.md](methods/hnsw_ta/NOTES.md)). Everything runs on CPU, except that encoding is much faster on a GPU.

No datasets or embeddings are in this repo.

## Install

Linux, Python 3.11:

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -e ".[run]"
pytest
```

## How the datasets are encoded

- **Model:** ColBERTv2 (`colbert-ir/colbertv2.0`, pinned revision in `src/mvrbench/encode.py`), with
  ColBERT's own code. One 128-dimensional, L2-normalized vector per token, stored in fp16.
- **Documents:** `title | text` when there is a title, cut at 180 tokens. The number of vectors varies per
  document.
- **Queries:** always 32 vectors (shorter queries are padded, longer ones cut). Only queries with at least
  one relevant document are kept.
- **Score:** MaxSim: for each query vector, its largest inner product with the document's vectors, summed
  over the 32 query vectors.

The harness reads these files. Embeddings from elsewhere work too, in the same format:

| Folder | Files |
| --- | --- |
| documents | `emb_00000.npy`, `emb_00001.npy`, … (fp16, vectors × 128, documents one after the other, none split across files); `doclens.npy` (int32, vectors per document); `ids.txt` (one ID per line) |
| queries | `emb.npy` (fp16, queries × 32 × 128); `ids.txt` |

To encode a dataset yourself, use a second environment, with torch installed first (CPU or CUDA). ColBERT
compiles C++ extensions, so it needs `g++` and `ninja`. ArguAna is the smallest dataset and a good start:

```bash
pip install torch==2.11.0         # CPU or CUDA build; much newer versions break transformers 4.46.3
pip install -e ".[encode]" huggingface_hub ninja

scripts/download_data.sh --datasets arguana data
mvrbench-encode docs    --dataset-dir data/arguana --out emb/arguana/docs
mvrbench-encode queries --dataset-dir data/arguana --split test --out emb/arguana/queries-test
```

| Dataset | Split | Documents | Queries |
| --- | --- | --- | --- |
| `arguana` | test | 8,674 | 1,406 |
| `quora` | test | 522,931 | 10,000 |
| `lotte-pooled` | dev | 2,428,854 | 2,931 |
| `nq` | test | 2,681,468 | 3,452 |
| `hotpotqa` | test | 5,233,329 | 7,405 |
| `msmarco` | dev | 8,841,823 | 6,980 |

HNSW-TA indexes every document vector and keeps the index in memory: 131 GiB for `lotte-pooled`.

## Run HNSW-TA

In the first environment, from the repo root:

```bash
export PYTHONPATH=methods OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # searches use one thread

mvrbench-run build  --config methods/hnsw_ta/configs/build.json --docs emb/arguana/docs \
    --index idx/arguana --threads 8
mvrbench-run search --config methods/hnsw_ta/configs/k10.json --index idx/arguana \
    --queries emb/arguana/queries-test --k 10 --remove-self --out out/arguana-k10
```

- `--k` is 10, 100 or 1000, with the matching config.
- `--remove-self` is only for ArguAna and Quora, whose queries are also documents.
- Search makes one warm-up pass over all queries, then three timed passes. It writes `run.trec`,
  `timings.npy` and `summary.json` (latency, load time, memory).
- Output folders must not exist yet.
- **Compare latencies only between runs on the same, otherwise idle machine.** Putting `taskset -c 8` in
  front of the search keeps it on one core.

For the work done per query (documents scored, HNSW distances) without the timed passes:
`python -m hnsw_ta.stats`, with the same arguments as the search and another `--out`.

## Evaluate

First the exact top 10 by brute force, to measure how much of it a method finds (ExactR):

```bash
echo '{"method": "mvrbench.testmethods:Exact", "params": {}}' > exact.json
mvrbench-run build  --config exact.json --docs emb/arguana/docs --index idx/arguana-exact --threads 1
mvrbench-run search --config exact.json --index idx/arguana-exact \
    --queries emb/arguana/queries-test --k 10 --remove-self --out out/arguana-exact-k10

mvrbench-eval --run out/arguana-k10/run.trec --k 10 --remove-self \
    --qrels data/arguana/qrels/test.tsv --exact-run out/arguana-exact-k10/run.trec
```

On ArguAna, HNSW-TA should give nDCG@10 ≈ 0.448 and ExactR@10 ≈ 0.9996. On large datasets brute force is
slow on a CPU; `mvrbench-exact` does it on a GPU (in the encoding environment).

| `--k` | Metrics |
| --- | --- |
| 10 | RR@10, nDCG@10, R@10, Success@5, ExactR@10 |
| 100 | nDCG@100, R@100, Success@100, ExactR@100 |
| 1000 | R@1000, ExactR@1000 |

## Change it or add a method

HNSW-TA is in `methods/hnsw_ta/adapter.py`. A new method is a class with three functions (base class
`Method`, `src/mvrbench/harness.py`), in `methods/<name>/adapter.py`:

```python
class MyMethod(Method):
    def build(self, docs_dir, index_dir, threads): ...   # write the index into index_dir
    def load(self, index_dir): ...                       # not timed as search
    def search(self, q, k): ...                          # q: float32 (32, 128); returns (document positions int64, scores float32)
```

Positions count documents from 0, in the order of `ids.txt`. The config names the class:
`{"method": "<name>.adapter:MyMethod", "params": {}}`; `params` is available as `self.params`.

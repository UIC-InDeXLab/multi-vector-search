# AGENTS.md: start here

**Project:** exact top-K search over multi-vector documents (ColBERTv2: a query has 32 vectors, a document has one
vector per token). "Exact" means the answer is provably the true top-K, with recall 100% on every query. The method
runs a threshold algorithm on per-query-vector HNSW lists (fast but approximate), then an exact check with
compressed copies of the vectors. The goal is the least work, as a % of a linear scan.

## Read in this order

1. `METHOD.md`: the problem, the three stages, and how work is counted. Read section 5 before reporting any number.
2. `RESULTS.md`: the best numbers so far (the numbers to beat) and run times.
3. `DATASETS.md`: the two datasets, how to download and encode them, the embedding file format.
4. `AGENTS.local.md`, **if it exists**: the owner's private setup (machines, cloud account, cluster access) and
   extra rules. It is not in git.

## Layout

```
src/
  shared/        log.py (progress log + ETA), data.py (load embeddings, exact distances), ta.py (TA on full lists)
  prep/          encode.py (ColBERTv2 encoder), sanity_encode.py, subset.py (small test folders)
  hnsw_ta.py     stage 1: HNSW index + threshold algorithm                 (approximate)
  pq_check.py    stage 2: PQ copies + exact check, K = 10/100/1000; also the checkpointed HNSW build
  ta_state.py    stage 3a: saved TA state for top-10 + plain PQ baseline
  ivf_check.py   stage 3b: IVF residual copies + tiny groups, exact top-10 (best method)
  report/        one script per stage: results/ -> reports/*.md; summary.py = the best-so-far table
scripts/
  run_local.sh   the whole pipeline for one dataset on one GPU (resumable)
  data/          download.sh, encode.sh
  gcloud/        the same pipeline on a Google Cloud spot VM (config.example.sh -> config.sh)
reports/         tables and figures (in git)
results/         raw results per stage and dataset (not in git, too large)
data/            embeddings (not in git; see DATASETS.md)
logs/            progress logs (not in git)
archive/         old experiments and notes, kept locally, not maintained, not in git
overleaf/, drafts/   the papers: separate Overleaf projects; ignore them unless the owner asks
```

Each stage imports the one before it (`ivf_check` → `ta_state` → `pq_check` → `hnsw_ta` → `shared`). Python files
add `src/` to the import path themselves, so run them as `.venv/bin/python src/<file>.py`.

## Running

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once

# quick test (a few minutes): a 20,000-document subset, small IVF center counts
.venv/bin/python src/prep/subset.py --emb data/emb/lotte_lifestyle_dev --out data/emb/lotte_small --docs 20000 --queries 4
IVF_CS=8,10 scripts/run_local.sh data/emb/lotte_small runs/lotte_small

# full dataset on this machine (hours; the IVF stage needs ~40 GB GPU memory on MS MARCO)
scripts/run_local.sh data/emb/lotte_lifestyle_dev runs/lotte

# on Google Cloud: fill scripts/gcloud/config.sh, then
scripts/gcloud/upload.sh && scripts/gcloud/create_vm.sh && nohup scripts/gcloud/mirror.sh > /dev/null 2>&1 &
```

`run_local.sh` writes `WORK/logs/pipeline.log` (one line per step) and a log per step with done/total, speed and
ETA. Results go to `WORK/results/<stage>/`. To make reports, copy them to `results/<stage>/<dataset>/` and run
`.venv/bin/python src/report/<stage>.py` (or `summary.py`). The cloud mirror copies results there itself.

## Rules

- **Ask before running anything heavy, and ask where** (this machine, a cloud VM, a cluster). Do not assume; the
  owner decides. Small tests on a subset are fine.
- **Exactness is checked, never assumed.** Every exact method must report recall (must be 1.0 on every query),
  missed vectors and bound violations (both must be 0). Keep the float margin EPS. A new bound needs a short proof
  in `METHOD.md`.
- **Count all the work**, with the rules of `METHOD.md` section 5. In particular a PQ code costs (B+2)/128 of a
  distance, not /256. Report the median over queries, as a % of a linear scan; give real and total.
- **Compare with the best so far** (`RESULTS.md`) on the same queries, shown as `old → new` in one table cell.
  When a method beats it, update `RESULTS.md` and `src/report/summary.py`.
- **Progress logs** for every run: which step, done/total, rate, ETA. Long runs must resume after a stop (skip
  finished steps, append results per query).
- **Keep results here.** After a remote run, copy logs and results back into `logs/` and `results/` before calling
  the run done. Remote machines and buckets only hold large data that can be made again.
- **Names say what the code does** (`ivf_check.py`), not when it was made (no `task14.py`). New stages get a file
  in `src/`, a report script in `src/report/`, a step in `scripts/run_local.sh`, and a section in `METHOD.md`.
- **Nothing private in git**: account names, project IDs, bucket names, hostnames and usernames go in
  `scripts/gcloud/config.sh` or `AGENTS.local.md`, which git ignores.
- **Writing:** plain words, short sentences, spell out abbreviations once, tables narrow enough to read.
- Do not build on `archive/` unless the owner asks; `METHOD.md` section 6 says what was tried there and why it
  was dropped.

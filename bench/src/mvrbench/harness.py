"""Harness: builds, loads and times a method, writes the run file, raw timings and summary.

    mvrbench-run build  --config C --docs D --index I --threads T
    mvrbench-run search --config C --index I --queries Q --k K --out O

Config (JSON): {"method": "<module>:<Class>", "params": {...}}; the class subclasses Method.
Build writes I/build.json. Search writes O/run.trec, O/timings.npy (int64 ns, n_queries x 3)
and O/summary.json. Python >= 3.8, numpy only: every method environment installs this module.
"""

import argparse
import gc
import importlib
import importlib.metadata
import json
import os
import platform
import resource
import socket
import time

import numpy as np

from .io import write_run

N_PASSES = 3


class Method:
    """Base class of every method adapter."""

    def __init__(self, params: dict):
        self.params = params

    def build(self, docs_dir: str, index_dir: str, threads: int) -> None:
        raise NotImplementedError

    def load(self, index_dir: str) -> None:
        raise NotImplementedError

    def search(self, q, k):
        """q: float32 (query_maxlen, 128), C-contiguous. Returns (positions int64, scores float32), at most k each."""
        raise NotImplementedError


def make_method(config):
    module, name = config["method"].split(":")
    return getattr(importlib.import_module(module), name)(config["params"])


def _read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _read_ids(folder):
    with open(os.path.join(folder, "ids.txt"), encoding="utf-8") as f:
        return f.read().splitlines()


def environment():
    cpuinfo = _read_text("/proc/cpuinfo") or ""
    cpu = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), None)
    thp = _read_text("/sys/kernel/mm/transparent_hugepage/enabled")
    try:
        direct_url = importlib.metadata.distribution("mvrbench").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        direct_url = None
    return {
        "host": socket.gethostname(),
        "cpu_model": cpu,
        "affinity": sorted(os.sched_getaffinity(0)),
        "env": {v: os.environ.get(v) for v in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MVR_NUMACTL",
                 "MVR_IMAGE", "MVR_IMAGE_SHA256", "MVR_DOCS_ORIGIN", "MVR_CLEAR_GB", "MVR_BENCH_COMMIT",
                 "MVR_UPSTREAM_COMMIT", "MVR_GPU")},
        "transparent_hugepage": thp.strip() if thp is not None else None,
        "mvrbench_direct_url": json.loads(direct_url) if direct_url else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def dir_bytes(path):
    """Total bytes of every file under path, following links."""
    return sum(os.stat(os.path.join(root, f)).st_size
               for root, _, files in os.walk(path, followlinks=True) for f in files)


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def build(config, docs_dir, index_dir, threads):
    docs_dir = os.path.abspath(docs_dir)
    os.makedirs(index_dir)
    method = make_method(config)
    t = time.perf_counter()
    method.build(docs_dir, index_dir, threads)
    build_time = time.perf_counter() - t
    peak_kb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    # docs_dir: the embeddings the index was built from, which searches read. When the build read a
    # temporary local copy, that is the original folder, MVR_DOCS_ORIGIN.
    info = {"method": config["method"], "params": config["params"], "threads": threads,
            "docs_dir": os.environ.get("MVR_DOCS_ORIGIN") or docs_dir, "build_time_s": build_time, "peak_rss_bytes": peak_kb * 1024,
            "index_bytes": dir_bytes(index_dir), "environment": environment()}
    _write_json(os.path.join(index_dir, "build.json"), info)
    return info


def latency_stats(timings):
    """latency_ms (mean), p50/p95/p99_ms of the per-query medians of timings (int64 ns, n_queries x passes)."""
    medians_ms = np.median(timings, axis=1) / 1e6
    return {
        "latency_ms": float(medians_ms.mean()),
        "p50_ms": float(np.percentile(medians_ms, 50)),
        "p95_ms": float(np.percentile(medians_ms, 95)),
        "p99_ms": float(np.percentile(medians_ms, 99)),
    }


def check_results(results, qids, n_docs, k):
    for qid, (pos, scores) in zip(qids, results):
        if (not np.issubdtype(pos.dtype, np.integer) or len(pos) > k or len(scores) != len(pos)
                or (len(pos) and (pos.min() < 0 or pos.max() >= n_docs))
                or len(np.unique(pos)) != len(pos) or not np.all(np.isfinite(scores))):
            raise ValueError(f"query {qid}: invalid result (positions {pos!r}, scores {scores!r})")


def search(config, index_dir, queries_dir, k, out_dir, remove_self=False):
    k_req = k + 1 if remove_self else k
    # Prepare (untimed).
    if os.path.exists(out_dir):
        raise FileExistsError(out_dir)
    with open(os.path.join(index_dir, "build.json"), encoding="utf-8") as f:
        built = json.load(f)
    if built["method"] != config["method"]:
        raise ValueError(f"index built with {built['method']}, config is {config['method']}")
    qids = _read_ids(queries_dir)
    Q = np.load(os.path.join(queries_dir, "emb.npy"))
    queries = [np.ascontiguousarray(q, dtype=np.float32) for q in Q]
    del Q
    method = make_method(config)

    t = time.perf_counter()
    method.load(index_dir)
    load_time = time.perf_counter() - t

    run_search, clock = method.search, time.perf_counter_ns
    timings = np.zeros((len(queries), N_PASSES), dtype=np.int64)
    passes = [[None] * len(queries) for _ in range(N_PASSES)]
    gc.disable()
    try:
        for q in queries:
            run_search(q, k_req)
        threads_seen = len(os.listdir("/proc/self/task")) if os.path.exists("/proc/self/task") else None
        for p in range(N_PASSES):
            results = passes[p]
            for i, q in enumerate(queries):
                t0 = clock()
                r = run_search(q, k_req)
                t1 = clock()
                timings[i, p] = t1 - t0
                results[i] = r
    finally:
        gc.enable()
    # Peak memory before the harness loads anything else, so the document IDs are not charged to the method.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    # Check, outside the timer.
    doc_ids = _read_ids(built["docs_dir"])
    passes = [[(np.asarray(pos), np.asarray(s)) for pos, s in results] for results in passes]
    for results in passes:
        check_results(results, qids, len(doc_ids), k_req)
    deterministic = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                        for results in passes[1:] for a, b in zip(passes[0], results))

    # Write.
    os.makedirs(out_dir)
    run = {qid: [(doc_ids[p], float(s)) for p, s in zip(pos, scores)]
           for qid, (pos, scores) in zip(qids, passes[-1]) if len(pos)}
    write_run(os.path.join(out_dir, "run.trec"), run, type(method).__name__)
    np.save(os.path.join(out_dir, "timings.npy"), timings)
    summary = {
        "method": config["method"], "params": config["params"], "index_dir": os.path.abspath(index_dir),
        "queries_dir": os.path.abspath(queries_dir), "k": k, "k_requested": k_req, "n_queries": len(queries),
        **latency_stats(timings),
        "load_time_s": load_time,
        "peak_rss_bytes": peak_rss,
        "deterministic": deterministic, "threads_seen": threads_seen, "environment": environment(),
    }
    _write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="Build or search a method's index, timed.")
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--docs", required=True)
    b.add_argument("--threads", type=int, required=True)
    s = sub.add_parser("search")
    s.add_argument("--queries", required=True)
    s.add_argument("--k", type=int, required=True, choices=[10, 100, 1000])
    s.add_argument("--out", required=True)
    s.add_argument("--remove-self", action="store_true")
    for x in (b, s):
        x.add_argument("--config", required=True)
        x.add_argument("--index", required=True)
    a = p.parse_args(argv)

    with open(a.config, encoding="utf-8") as f:
        config = json.load(f)
    if a.mode == "build":
        out = build(config, a.docs, a.index, a.threads)
    else:
        out = search(config, a.index, a.queries, a.k, a.out, a.remove_self)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

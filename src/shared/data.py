"""Loading the embeddings written by src/prep/encode.py, and exact document distances on the GPU.

An embedding folder (data/emb/<dataset>/) holds:
  doc_emb.f16    all document vectors, [N, 128] fp16, document after document
  doclens.i32    vectors per document, [n]
  query_emb.f16  query vectors, [Q, 32, 128] fp16
  qids.i64, pids.i64, meta.json
"""
import json

import numpy as np
import torch


def load(emb_dir, dev):
    """Everything on `dev` (used by hnsw_ta.py, needs the vectors to fit in GPU memory)."""
    meta = json.load(open(f"{emb_dir}/meta.json"))
    V = np.fromfile(f"{emb_dir}/doc_emb.f16", dtype=np.float16).reshape(-1, 128)
    lens = np.fromfile(f"{emb_dir}/doclens.i32", dtype=np.int32)
    Q = np.fromfile(f"{emb_dir}/query_emb.f16", dtype=np.float16).reshape(-1, 32, 128)
    qids = np.fromfile(f"{emb_dir}/qids.i64", dtype=np.int64)
    pids = np.fromfile(f"{emb_dir}/pids.i64", dtype=np.int64)
    return meta, torch.from_numpy(V).to(dev), torch.from_numpy(lens).to(dev), torch.from_numpy(Q).float().to(dev), qids, pids


def load_emb(emb):
    """Numpy only, document vectors memory-mapped (used by pq_check.py, ta_state.py, ivf_check.py)."""
    V = np.memmap(f"{emb}/doc_emb.f16", dtype=np.float16, mode="r").reshape(-1, 128)
    lens = np.fromfile(f"{emb}/doclens.i32", dtype=np.int32)
    Q = np.fromfile(f"{emb}/query_emb.f16", dtype=np.float16).reshape(-1, 32, 128)
    qids = np.fromfile(f"{emb}/qids.i64", dtype=np.int64)
    assert lens.sum() == V.shape[0]
    return V, lens, Q, qids


class Corpus:
    """Computes min-over-document-vectors Euclidean distances for many probe points at once."""

    def __init__(self, V, lens, max_vecs=1 << 18):
        self.V, self.lens = V, lens
        self.n = lens.numel()
        self.vn = torch.cat([(V[i:i + (1 << 22)].float() ** 2).sum(1)  # exact |v|^2 of the stored fp16
                             for i in range(0, V.shape[0], 1 << 22)])     # vectors, chunked to save memory
        offs = torch.cumsum(lens, 0).cpu()
        # chunk boundaries aligned to documents, ~max_vecs vectors each
        self.chunks, d0, v0 = [], 0, 0
        while d0 < self.n:
            d1 = int(torch.searchsorted(offs, v0 + max_vecs, right=True))
            d1 = max(d1, d0 + 1)
            v1 = int(offs[d1 - 1])
            self.chunks.append((d0, d1, v0, v1))
            d0, v0 = d1, v1

    def min_dist(self, P, score="l2"):
        """P [c, 128] fp32 probes -> [n, c] fp32: min_l ‖p − v_il‖ for every doc i (score "l2"), or
        2 − max_l ⟨p, v_il⟩ (score "maxsim": MaxSim as a distance, see METHOD.md §2, "MaxSim variant")."""
        pn = (P ** 2).sum(1)
        out = torch.empty(self.n, P.shape[0], device=P.device)
        for d0, d1, v0, v1 in self.chunks:
            G = self.V[v0:v1].float() @ P.T                    # [vecs, c]
            if score == "maxsim":
                out[d0:d1] = torch.segment_reduce(G, "max", lengths=self.lens[d0:d1], axis=0)
                continue
            D2 = self.vn[v0:v1, None] + pn[None, :] - 2 * G
            out[d0:d1] = torch.segment_reduce(D2, "min", lengths=self.lens[d0:d1], axis=0)
        return 2 - out if score == "maxsim" else out.clamp_(min=0).sqrt_()

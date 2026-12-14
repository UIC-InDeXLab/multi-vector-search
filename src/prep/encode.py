"""ColBERTv2 encoder (reimplementation of colbert-ai's Checkpoint.queryFromText / docFromText).

Matches stanford-futuredata/ColBERT tokenization exactly:
  query: [CLS] [unused0] tokens [SEP] [MASK]...  -> always query_maxlen (32) vectors; [MASK] padding
         is not attended to (attend_to_mask_tokens=False) but all 32 outputs are kept.
  doc:   [CLS] [unused1] tokens [SEP]  truncated to doc_maxlen; punctuation tokens dropped.
All vectors are L2-normalized, stored as fp16.

Outputs (in --out):
  doc_emb.f16   flat [total_vectors, 128] float16 (np.memmap)
  doclens.i32   [n_docs] vectors per doc, in pids order
  pids.i64      [n_docs] original passage ids
  query_emb.f16 [n_queries, 32, 128] float16
  qids.i64      [n_queries]
  meta.json
"""
import argparse, json, os, random, string, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import AutoTokenizer, BertModel
from huggingface_hub import hf_hub_download

from shared.log import Log, fmt_eta

CKPT = "colbert-ir/colbertv2.0"


class ColBERTv2(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(CKPT)
        self.bert = BertModel.from_pretrained(CKPT, add_pooling_layer=False)
        self.linear = torch.nn.Linear(768, 128, bias=False)
        path = hf_hub_download(CKPT, "pytorch_model.bin")
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.linear.weight.data.copy_(sd["linear.weight"])
        self.to(device).eval()
        self.device = device
        t = self.tok
        self.q_marker = t.convert_tokens_to_ids("[unused0]")
        self.d_marker = t.convert_tokens_to_ids("[unused1]")
        self.skip = {t.encode(s, add_special_tokens=False)[0] for s in string.punctuation}

    @staticmethod
    def _insert(ids, tok):
        return torch.cat([ids[:, :1], torch.full_like(ids[:, :1], tok), ids[:, 1:]], dim=1)

    @torch.no_grad()
    def queries(self, texts, maxlen=32):
        obj = self.tok(texts, padding="max_length", truncation=True, max_length=maxlen - 1, return_tensors="pt")
        ids = self._insert(obj["input_ids"], self.q_marker)
        mask = self._insert(obj["attention_mask"], 1)
        ids[ids == self.tok.pad_token_id] = self.tok.mask_token_id
        with torch.autocast("cuda", dtype=torch.float16):
            Q = self.linear(self.bert(ids.to(self.device), attention_mask=mask.to(self.device))[0])
        return torch.nn.functional.normalize(Q.float(), dim=2).half().cpu()  # [B, 32, 128]

    @torch.no_grad()
    def docs(self, texts, maxlen):
        """Returns (flat fp16 vectors [sum_len, 128], lengths [B]) in input order."""
        obj = self.tok(texts, padding="longest", truncation="longest_first", max_length=maxlen - 1, return_tensors="pt")
        ids = self._insert(obj["input_ids"], self.d_marker)
        mask = self._insert(obj["attention_mask"], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            D = self.linear(self.bert(ids.to(self.device), attention_mask=mask.to(self.device))[0])
        D = torch.nn.functional.normalize(D.float(), dim=2).half()
        keep = (ids != self.tok.pad_token_id)
        for s in self.skip:
            keep &= ids != s
        keep = keep.to(self.device)
        return D[keep].cpu(), keep.sum(1).cpu()


def read_tsv(path, ids=None, log=None):
    """Read `id\ttext` lines; if ids is given (set of ints), keep only those."""
    out, size, t0, nbytes = {}, os.path.getsize(path), time.time(), 0
    with open(path, "rb") as f:
        for k, raw in enumerate(f):
            nbytes += len(raw)
            i, t = raw.decode("utf-8").rstrip("\n").split("\t", 1)
            i = int(i)
            if ids is None or i in ids:
                out[i] = t
            if log and k % 1_000_000 == 999_999:
                el = time.time() - t0
                frac = nbytes / size
                log(f"read {os.path.basename(path)}: {k + 1:,} lines ({100 * frac:.0f}%) | ETA {fmt_eta(el / frac * (1 - frac))}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--doc_maxlen", type=int, required=True)
    ap.add_argument("--n_docs", type=int, default=0, help="random sample size (0 = all)")
    ap.add_argument("--n_queries", type=int, default=0, help="random sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bsize", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=20000, help="docs per length-sorted chunk")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    log(f"STEP encode | args: {vars(a)}")
    torch.manual_seed(a.seed)
    model = ColBERTv2("cuda")

    # ---- queries
    queries = read_tsv(a.queries)
    qids = sorted(queries)
    if a.n_queries and a.n_queries < len(qids):
        qids = sorted(random.Random(a.seed).sample(qids, a.n_queries))
    Q = torch.cat([model.queries([queries[q] for q in qids[i:i + 256]]) for i in range(0, len(qids), 256)])
    Q.numpy().tofile(f"{a.out}/query_emb.f16")
    np.asarray(qids, dtype=np.int64).tofile(f"{a.out}/qids.i64")
    log(f"queries encoded: {len(qids)} x {tuple(Q.shape[1:])}")

    # ---- documents
    log("scanning collection for passage ids")
    all_pids = []
    with open(a.collection, encoding="utf-8") as f:
        for line in f:
            all_pids.append(int(line.split("\t", 1)[0]))
    pids = all_pids
    if a.n_docs and a.n_docs < len(all_pids):
        pids = sorted(random.Random(a.seed).sample(all_pids, a.n_docs))
    docs = read_tsv(a.collection, set(pids) if len(pids) < len(all_pids) else None, log)
    pids = [p for p in pids if p in docs]
    n = len(pids)
    log(f"docs to encode: {n} (of {len(all_pids)} in collection)")

    vec_path = f"{a.out}/doc_emb.f16"
    fout = open(vec_path, "wb")
    doclens = np.zeros(n, dtype=np.int32)
    total_vecs, t0 = 0, time.time()
    for c0 in range(0, n, a.chunk):
        idx = list(range(c0, min(n, c0 + a.chunk)))
        texts = [docs[pids[i]] for i in idx]
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))  # length-sort for speed
        embs, lens = [None] * len(texts), [0] * len(texts)
        for b in range(0, len(order), a.bsize):
            bo = order[b:b + a.bsize]
            D, L = model.docs([texts[k] for k in bo], a.doc_maxlen)
            parts = torch.split(D, L.tolist())
            for k, p, l in zip(bo, parts, L.tolist()):
                embs[k], lens[k] = p, l
        flat = torch.cat(embs).numpy()
        fout.write(flat.tobytes())
        doclens[c0:c0 + len(idx)] = lens
        total_vecs += flat.shape[0]
        done = c0 + len(idx)
        el = time.time() - t0
        rate = done / el
        log(f"encode docs: {done}/{n} ({100 * done / n:.1f}%) | vecs {total_vecs:,} "
            f"(avg {total_vecs / done:.1f}/doc) | {rate:.0f} docs/s | elapsed {fmt_eta(el)} | ETA {fmt_eta((n - done) / rate)}")
    fout.close()
    doclens.tofile(f"{a.out}/doclens.i32")
    np.asarray(pids, dtype=np.int64).tofile(f"{a.out}/pids.i64")
    meta = dict(checkpoint=CKPT, dim=128, query_maxlen=32, doc_maxlen=a.doc_maxlen, n_docs=n,
                n_collection=len(all_pids), n_queries=len(qids), total_vectors=int(total_vecs),
                avg_vectors_per_doc=total_vecs / n, max_vectors_per_doc=int(doclens.max()),
                min_vectors_per_doc=int(doclens.min()), seed=a.seed, collection=a.collection,
                queries=a.queries, bytes_doc_emb=os.path.getsize(vec_path))
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    log(f"DONE encode | {json.dumps(meta)}")


if __name__ == "__main__":
    main()

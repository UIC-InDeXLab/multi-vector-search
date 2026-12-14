"""Threshold-algorithm cost on a FULL table (every list holds all n documents), on the GPU.
Used by hnsw_ta.py to check the HNSW threshold algorithm against exact lists.

Given, for one query:
  delta [n]       exact δ(q, D_i)                         (Eq. 1)
  H     [n, kq]   landmark-to-document distances h_{a(j), i}  (column j = landmark of q_j)
  Pq    [kq]      ‖q_j − p_j‖
returns the exact stopping row t and |S| that the row-by-row algorithm would produce.

Why a binary search is exact: after row t, T_t = mean_j [τ_j(t) − Pq_j]_+ is nondecreasing in t, and
b_t = K-th smallest δ among documents seen in the first t rows is nonincreasing in t. So the
predicate (b_t ≤ T_t) is monotone in t, and the first row satisfying it is found by binary search.
The algorithm also stops once every document has been seen (t_all = max_i first_seen_i).
`ta_literal` is a direct row-by-row implementation used to validate this.
"""
import heapq

import torch


def ta_cost(delta, H, Pq, Ks):
    n, kq = H.shape
    vals, order = torch.sort(H, dim=0, stable=True)            # ties -> fixed doc-id order
    T = torch.clamp(vals - Pq[None, :], min=0).mean(1)          # T[t-1] = threshold after row t
    rank = torch.empty_like(order)
    ar = torch.arange(1, n + 1, device=H.device).unsqueeze(1).expand(n, kq)
    rank.scatter_(0, order, ar)                                 # 1-based row of doc i in column j
    first = rank.min(1).values                                  # row at which doc i is first seen
    return ta_from_threshold(delta, T, first, Ks)


def ta_from_threshold(delta, T, first, Ks):
    """Core of ta_cost: T [n] threshold after each row (nondecreasing), first [n] 1-based row at which each doc
    is first seen. Used directly when the threshold is not a plain mean over columns (e.g. several landmarks per query vector)."""
    t_all = int(first.max())
    fs, arrival = torch.sort(first, stable=True)                # docs in order of first sighting
    d_arr = delta[arrival]
    out = {}
    for K in Ks:
        def stops(t):  # b_t <= T_t ?
            c = int(torch.searchsorted(fs, t, right=True))      # number of docs seen after row t
            if c < K:
                return False
            b = torch.kthvalue(d_arr[:c], K).values
            return bool(b <= T[t - 1])
        lo, hi = 1, t_all                                       # stop row is in [1, t_all]
        if not stops(hi):
            t = t_all
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                if stops(mid):
                    hi = mid
                else:
                    lo = mid + 1
            t = lo
        S = int(torch.searchsorted(fs, t, right=True))
        out[K] = (t, S)
    return out, t_all


def ta_literal(delta, H, Pq, K):
    """Row-by-row TA exactly as in METHOD.md §4 (slow; for validation on small n)."""
    delta, H, Pq = delta.double().cpu().numpy(), H.double().cpu(), Pq.double().cpu().numpy()
    n, kq = H.shape
    vals, order = torch.sort(H, dim=0, stable=True)
    vals, order = vals.numpy(), order.numpy()
    seen, heap = set(), []                                      # heap: max-heap via negatives
    for t in range(1, n + 1):
        for j in range(kq):
            i = int(order[t - 1, j])
            if i not in seen:
                seen.add(i)
                if len(heap) < K:
                    heapq.heappush(heap, -delta[i])
                elif delta[i] < -heap[0]:
                    heapq.heapreplace(heap, -delta[i])
        Tt = sum(max(0.0, vals[t - 1, j] - Pq[j]) for j in range(kq)) / kq
        if len(heap) == K and -heap[0] <= Tt:
            return t, len(seen)
        if len(seen) == n:
            return t, len(seen)
    return n, len(seen)

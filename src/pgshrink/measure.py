"""Pure numpy: exact neighbors, compressed layouts, top-k fidelity with bootstrap CI.

Fidelity = share of the exact top-k (on the current vectors) that a layout also returns in its top-k.
It measures "same results as today", not task quality: no labels are needed or used.

The corpus is streamed in chunks, so queries are compared against the whole table, not a sample of it:
on a sample, "rerank 100 candidates" would cover a much larger share of the rows and look better than it is.
"""
from dataclasses import dataclass

import numpy as np

METRICS = ("cosine", "ip", "l2")
RERANKS = (4, 10)  # default oversampling factors; "no rerank" (1) is always measured


@dataclass(frozen=True)
class Layout:
    name: str
    kind: str  # "halfvec" | "binary"
    dims: int  # dims kept (prefix truncation via subvector when < full)
    rerank: int = 1  # oversampling factor; 1 = no rerank. Rerank reads the original column.

    def payload_bytes(self) -> int:
        """Bytes of one indexed value (pgvector on-disk format: 8-byte header + data)."""
        return 8 + (2 * self.dims if self.kind == "halfvec" else (self.dims + 7) // 8)


def truncations(dim: int) -> list[int]:
    return [m for m in (dim // 2, dim // 4) if m >= 64]


def layouts(dim: int, reranks=RERANKS) -> list[Layout]:
    out = [Layout("halfvec", "halfvec", dim)] + [Layout(f"halfvec, {m} dims", "halfvec", m) for m in truncations(dim)]
    rr = sorted({1, *reranks})
    out += [Layout("binary" + (f" + rerank x{o}" if o > 1 else ", no rerank"), "binary", dim, o) for o in rr]
    out += [Layout(f"binary {m} dims + rerank x{rr[-1]}", "binary", m, rr[-1]) for m in truncations(dim) if rr[-1] > 1]
    return out


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def scores(D, Q, metric):
    """Higher = closer, with the same ranking as pgvector's <=> (cosine), <#> (ip), <-> (l2)."""
    if metric == "cosine":
        return _unit(Q) @ _unit(D).T
    if metric == "ip":
        return Q @ D.T
    if metric == "l2":
        return 2 * (Q @ D.T) - (D * D).sum(1)[None, :]
    raise ValueError(f"metric must be one of {METRICS}")


def topk(S, k):
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
    order = np.take_along_axis(S, idx, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)


def _f16(x):
    return x.astype(np.float16).astype(np.float32)


def _bits(x):
    return np.where(x > 0, 1.0, -1.0).astype(np.float32)  # binary_quantize: 1 where > 0; ±1 dot ranks like -hamming


class Running:
    """Per-query running top-c of (score, row id[, exact score]) across chunks."""

    def __init__(self, nq, c):
        self.c, self.s, self.i, self.x = c, np.full((nq, 0), -np.inf), np.zeros((nq, 0), np.int64), None

    def add(self, S, ids, exact=None):
        s = np.concatenate([self.s, S], 1)
        i = np.concatenate([self.i, np.broadcast_to(ids, S.shape)], 1)
        sel = topk(s, self.c)
        self.s, self.i = np.take_along_axis(s, sel, 1), np.take_along_axis(i, sel, 1)
        if exact is not None:
            x = exact if self.x is None else np.concatenate([self.x, exact], 1)
            self.x = np.take_along_axis(x, sel, 1)


def neighbors(chunks, Q, q_keys=None, metric="cosine", k=10, reranks=RERANKS):
    """chunks: iterable of (row_keys int64[n], D float32[n, d]); rows whose key equals a query's key are skipped
    for that query (a query must not find itself). Row ids are positions in the stream.
    Returns (exact top-k scores, {layout: top-k ids}, {layout: exact scores of those ids}, rows scanned)."""
    Q = np.asarray(Q, np.float32)
    dim = Q.shape[1]
    q_keys = np.full(len(Q), -1, np.int64) if q_keys is None else np.asarray(q_keys, np.int64)
    exact = Running(len(Q), k)
    half = {m: Running(len(Q), k) for m in [dim, *truncations(dim)]}
    cmax = k * max(1, *reranks)
    binary = {m: Running(len(Q), cmax) for m in [dim, *truncations(dim)]}
    Qh = {m: _f16(Q[:, :m]) for m in half}
    Qb = {m: _bits(Q[:, :m]) for m in binary}
    seen = 0
    for keys, D in chunks:
        D = np.asarray(D, np.float32)
        ids = np.arange(seen, seen + len(D), dtype=np.int64)[None, :]
        self_hit = q_keys[:, None] == np.asarray(keys, np.int64)[None, :]
        Se = np.where(self_hit, -np.inf, scores(D, Q, metric)).astype(np.float32)
        exact.add(Se, ids)
        for m, r in half.items():
            r.add(np.where(self_hit, -np.inf, scores(_f16(D[:, :m]), Qh[m], metric)).astype(np.float32), ids, Se)
        for m, r in binary.items():
            # Hamming scores are integers and tie a lot: break ties by row (lower first) so results don't depend on chunking
            hb = (Qb[m] @ _bits(D[:, :m]).T).astype(np.float64) - ids * 1e-9
            r.add(np.where(self_hit, -np.inf, hb), ids, Se)
        seen += len(D)
    got, gotx = {}, {}
    for lay in layouts(dim, reranks):
        if lay.kind == "halfvec":
            got[lay], gotx[lay] = half[lay.dims].i, half[lay.dims].x
        else:
            r, n = binary[lay.dims], k * lay.rerank
            cand_i, cand_x = r.i[:, :n], r.x[:, :n]
            sel = np.tile(np.arange(k), (len(Q), 1)) if lay.rerank == 1 else topk(cand_x, k)
            got[lay], gotx[lay] = np.take_along_axis(cand_i, sel, 1), np.take_along_axis(cand_x, sel, 1)
    return exact.s, got, gotx, seen


def evaluate(chunks, Q, q_keys=None, metric="cosine", k=10, seed=0, reranks=RERANKS):
    """One row per layout (fidelity mean and 95% CI) and the number of rows scanned."""
    truth, _, gotx, seen = neighbors(chunks, Q, q_keys, metric, k, reranks)
    rows = []
    for lay, x in gotx.items():
        f = fidelity(truth, x)
        lo, hi = bootstrap_ci(f, seed=seed)
        rows.append({"layout": lay, "fidelity": float(f.mean()), "ci": (lo, hi)})
    return rows, seen


def fidelity(exact, approx):
    """Per-query share of the exact top-k found in the approximate top-k, from exact scores (higher = closer):
    a result counts if it is as close as the k-th exact neighbor. Identical vectors tie, and the index returns
    any of them, so another copy of the same vector is not a miss."""
    kth = exact[:, -1:]
    return (approx >= kth - 1e-5 * np.abs(kth) - 1e-6).sum(1) / exact.shape[1]


def bootstrap_ci(x, n=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))

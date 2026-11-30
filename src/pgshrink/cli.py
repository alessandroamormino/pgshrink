"""pgshrink analyze: sample a pgvector column, measure each compressed layout, print savings and SQL."""
import argparse
import json
import sys
import textwrap
import time

import numpy as np

from . import __version__, db, measure, sql

PAGE, PAGE_FREE = 8192, 8168


def hnsw_index_bytes(rows: int, value_bytes: int, m: int = 16) -> int:
    """Estimated pgvector HNSW index size. Rows pack whole into 8 KB pages; each costs its value plus ~98 + 12*m bytes
    of tuple headers and layer-0 links. Fitted on real indexes (171k x 1024 dims, m=16, within 3%; checked at m=8..32
    within 2%): a 4 KB vector
    fills a page alone, so halfvec shrinks the index ~3x, not 2x."""
    return -(-rows // rows_per_page(value_bytes, m)) * PAGE


def rows_per_page(value_bytes: int, m: int = 16) -> int:
    return max(1, PAGE_FREE // (value_bytes + 98 + 12 * m))


def rows_fitting(limit_bytes: int, value_bytes: int, m: int = 16) -> int:
    """Most rows whose estimated HNSW index stays within limit_bytes. Size only: rerank fidelity drops as rows grow."""
    return limit_bytes // PAGE * rows_per_page(value_bytes, m)


def hnsw_nodes(hashes) -> int:
    """pgvector's HNSW stores identical vectors once, up to 10 rows per node: the index holds nodes, not rows."""
    if not hashes:
        return 0
    _, counts = np.unique(np.concatenate(hashes), return_counts=True)
    return int((-(-counts // 10)).sum())


def pick(ok: list) -> dict | None:
    """Among layouts that pass, sizes within 25% of the smallest count as equal: then less rerank work wins,
    then the higher lower bound. Avoids trading fidelity and 2x rerank cost for a few MB."""
    if not ok:
        return None
    floor = min(o["index_bytes_est"] for o in ok)
    near = [o for o in ok if o["index_bytes_est"] <= floor * 1.25]
    return min(near, key=lambda o: (o["rerank"], -o["ci95"][0], o["index_bytes_est"]))


def verdict(current_index: int, best_index: int, shared_buffers: int, cache: int) -> dict:
    """Is shrinking worth it now? Based on whether today's index already fits in the memory Postgres can use."""
    headroom = current_index / max(best_index, 1)
    if current_index <= shared_buffers:
        level, why = "not needed now", (
            f"Your current index ({human(current_index)}) already fits in shared_buffers ({human(shared_buffers)}): "
            "searches are served from memory, so a smaller index won't make them noticeably faster.")
    elif current_index <= cache:
        level, why = "optional", (
            f"Your current index ({human(current_index)}) is larger than shared_buffers ({human(shared_buffers)}) but "
            f"within effective_cache_size ({human(cache)}, a setting your admin chose, not measured RAM): the OS may "
            "already cache it. Shrinking frees memory and keeps searches fast as the table grows.")
    else:
        level, why = "recommended", (
            f"Your current index ({human(current_index)}) is larger than effective_cache_size ({human(cache)}): "
            "searches likely read pages from disk. An index that fits in memory can make them much faster.")
    return {"level": level, "why": why, "headroom": round(headroom, 1)}


def count(n):
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return str(n)


def human(b):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024 or unit == "TB":
            return f"{b:.1f} {unit}" if unit != "B" else f"{int(b)} B"
        b /= 1024


def analyze(a):
    t0 = time.time()
    with db.connect(a.dsn) as conn:
        col = db.inspect(conn, a.table, a.column)
        metric = a.metric or col.metric
        if metric is None:
            raise SystemExit("no single vector index tells the distance: pass --metric cosine|ip|l2")
        q_keys, Q = db.queries(conn, col, a.queries, a.seed)
        R = np.random.default_rng(0).integers(1, 2**63, col.dims, dtype=np.uint64) | np.uint64(1)
        hashes = []

        def hashed(chunks):  # one 64-bit hash per vector, to count the distinct ones the index stores
            for keys, X in chunks:
                hashes.append(X.view(np.uint32).astype(np.uint64) @ R)
                yield keys, X

        rows, scanned = measure.evaluate(hashed(db.stream(conn, col, a.max_rows, a.seed)), Q, q_keys, metric, a.k,
                                         a.seed, a.rerank)
    # on a --max-rows subset, duplicates are undercounted, so sizes err on the large side
    nodes = min(col.rows, round(col.rows * hnsw_nodes(hashes) / max(scanned, 1)))

    current = 8 + 4 * col.dims
    hnsw = [i for i in col.indexes if i["method"] == "hnsw"]
    m = hnsw[0]["m"] if hnsw else 16
    out = []
    for r in rows:
        lay = r["layout"]
        out.append({
            "layout": lay.name, "kind": lay.kind, "dims": lay.dims, "rerank": lay.rerank,
            "bytes_per_value": lay.payload_bytes(),
            "index_bytes_est": hnsw_index_bytes(nodes, lay.payload_bytes(), m),
            "fidelity": round(r["fidelity"], 4), "ci95": [round(x, 4) for x in r["ci"]],
            "needs_full_column": lay.rerank > 1,
        })
    ok = [o for o in out if o["ci95"][0] >= a.target]
    best = pick(ok)
    report = {
        "pgshrink": __version__,
        "pgvector": col.pgvector, "column": f"{col.schema}.{col.table}.{col.column}", "dims": col.dims, "rows": col.rows, "where": col.where, "index_nodes": nodes, "metric": metric,
        "scanned": scanned, "full_scan": scanned >= col.rows * 0.99, "queries": len(Q), "k": a.k, "seed": a.seed, "target": a.target,
        "current": {"bytes_per_value": current, "index_bytes": hnsw[0]["bytes"] if hnsw else None,
                    "table_bytes": col.table_bytes, "indexes": col.indexes},
        "layouts": out, "recommended": best["layout"] if best else None,
        "memory": {"shared_buffers": col.shared_buffers, "effective_cache_size": col.effective_cache_size},
        "seconds": round(time.time() - t0, 1),
    }
    if best:
        current_index = hnsw[0]["bytes"] if hnsw else hnsw_index_bytes(nodes, current, m)
        report["verdict"] = verdict(current_index, best["index_bytes_est"], col.shared_buffers, col.effective_cache_size)
        report["verdict"]["current_index_bytes"] = current_index
        report["verdict"]["current_index_measured"] = bool(hnsw)
        report["verdict"]["fits_up_to_rows"] = {
            name: {"shared_buffers": rows_fitting(col.shared_buffers, vb, m) * col.rows // max(nodes, 1),
                   "effective_cache_size": rows_fitting(col.effective_cache_size, vb, m) * col.rows // max(nodes, 1)}
            for name, vb in (("current", current), ("recommended", best["bytes_per_value"]))}
        lay = next(r["layout"] for r in rows if r["layout"].name == best["layout"])
        report["sql"] = sql.migration(col.schema, col.table, col.column, lay, col.dims, metric, a.k, m,
                                      col.iterative_scan, col.where)
    return report


def print_report(r, out=sys.stdout):
    w = out.write
    cur = r["current"]
    w(f"\n{r['column']}  vector({r['dims']}), {r['rows']:,} rows with a vector, {r['metric']} distance\n")
    if r["where"]:
        w(f"partial index: only rows WHERE {r['where']} are counted, sampled and indexed\n")
    w(f"{r['queries']} sampled queries vs exact search over {r['scanned']:,} rows, top-{r['k']}  ({r['seconds']} s)\n")
    if r["index_nodes"] < r["rows"] * 0.98:
        w(f"note: {r['rows']:,} rows hold {r['index_nodes']:,} distinct vectors; pgvector indexes identical vectors once,"
          " so sizes count those\n")
    if not r["full_scan"]:
        w(f"note: only {r['scanned']:,} of {r['rows']:,} rows were scanned (--max-rows); rerank results are optimistic\n")
    w("\n")
    head = f"{'layout':<30}{'bytes/vec':>10}  {'index size (est.)':>18}  {'same top-' + str(r['k']) + ' as today':>24}\n"
    w(head)
    idx = human(cur["index_bytes"]) if cur["index_bytes"] else "no HNSW index"
    w(f"{'vector (current)':<30}{cur['bytes_per_value']:>10}  {idx:>18}  {'100%':>24}\n")
    for o in r["layouts"]:
        lo, hi = o["ci95"]
        mark = "  <- recommended" if o["layout"] == r["recommended"] else ""
        fid = f"{o['fidelity']:.1%} [{lo:.1%}, {hi:.1%}]"
        w(f"{o['layout']:<30}{o['bytes_per_value']:>10}  {human(o['index_bytes_est']):>18}  {fid:>24}{mark}\n")
    w("\n")
    if not r["recommended"]:
        w(f"No layout keeps the lower 95% bound above {r['target']:.0%}: keep the current index.\n")
        return
    best = next(o for o in r["layouts"] if o["layout"] == r["recommended"])
    v = r["verdict"]
    w(f"Recommended layout: {r['recommended']} (lower 95% bound >= {r['target']:.0%}, near-smallest index, least rerank work).\n")
    w(f"Headroom: the index can be {v['headroom']:g}x smaller "
      f"({human(v['current_index_bytes'])} -> {human(best['index_bytes_est'])}) and keep these results.\n\n")
    w(f"Verdict: {v['level'].upper()}\n")
    for line in textwrap.wrap(v["why"], 100):
        w(f"  {line}\n")
    f = v["fits_up_to_rows"]
    grow = (f"Room to grow (index size only): today's layout fits shared_buffers up to ~{count(f['current']['shared_buffers'])} "
            f"rows and effective_cache_size up to ~{count(f['current']['effective_cache_size'])}; the recommended one up to "
            f"~{count(f['recommended']['shared_buffers'])} and ~{count(f['recommended']['effective_cache_size'])}. "
            f"Today: {count(r['rows'])} rows.")
    for line in textwrap.wrap(grow, 100):
        w(f"  {line}\n")
    if best["needs_full_column"]:
        w("  Rerank reads the original column: the index shrinks, the table does not.\n")
        w("  Rerank gets harder as the table grows (the same candidates cover fewer rows): re-run pgshrink\n"
          "  when the table has grown a few times.\n")
    w("\n" + ("-- For later, when the index outgrows memory:\n" if v["level"] == "not needed now" else "") + r["sql"] + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(prog="pgshrink", description=__doc__)
    p.add_argument("--version", action="version", version=f"pgshrink {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="measure compressed layouts for one vector column (read-only)")
    an.add_argument("dsn", help="PostgreSQL connection string, e.g. postgresql://user@host/db")
    an.add_argument("--table", required=True, help="table, optionally schema-qualified")
    an.add_argument("--column", required=True)
    an.add_argument("--metric", choices=measure.METRICS, help="distance; default: read from the existing index")
    an.add_argument("--queries", type=int, default=200, help="random rows used as queries (default 200)")
    an.add_argument("--max-rows", type=int, default=2_000_000,
                    help="scan at most this many rows; bigger tables use a random subset (default 2,000,000)")
    an.add_argument("--k", type=int, default=10, help="top-k to compare (default 10)")
    an.add_argument("--target", type=float, default=0.95, help="minimum lower 95%% bound of fidelity (default 0.95)")
    an.add_argument("--rerank", type=lambda v: tuple(int(x) for x in v.split(",")), default=measure.RERANKS,
                    help="rerank oversampling factors to try, comma-separated (default 4,10); try 20,40 on millions of rows")
    an.add_argument("--seed", type=int, default=0)
    an.add_argument("--json", action="store_true", help="print the full report as JSON")
    a = p.parse_args(argv)
    report = analyze(a)
    if a.json:
        report.pop("seconds")
        print(json.dumps(report, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()

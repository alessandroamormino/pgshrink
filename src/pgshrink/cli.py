"""pgshrink analyze: sample a pgvector column, measure each compressed layout, print savings and SQL."""
import argparse
import json
import sys
import time

from . import __version__, db, measure, sql

PAGE, PAGE_FREE = 8192, 8168


def hnsw_index_bytes(rows: int, value_bytes: int, m: int = 16) -> int:
    """Estimated pgvector HNSW index size. Rows pack whole into 8 KB pages; each costs its value plus ~98 + 12*m bytes
    of tuple headers and layer-0 links. Fitted on real indexes (171k x 1024 dims, m=16, within 3%): a 4 KB vector
    fills a page alone, so halfvec shrinks the index ~3x, not 2x."""
    per_page = max(1, PAGE_FREE // (value_bytes + 98 + 12 * m))
    return -(-rows // per_page) * PAGE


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
        rows, scanned = measure.evaluate(db.stream(conn, col, a.max_rows, a.seed), Q, q_keys, metric, a.k, a.seed)

    current = 8 + 4 * col.dims
    hnsw = [i for i in col.indexes if i["method"] == "hnsw"]
    m = hnsw[0]["m"] if hnsw else 16
    out = []
    for r in rows:
        lay = r["layout"]
        out.append({
            "layout": lay.name, "kind": lay.kind, "dims": lay.dims, "rerank": lay.rerank,
            "bytes_per_value": lay.payload_bytes(),
            "index_bytes_est": hnsw_index_bytes(col.rows, lay.payload_bytes(), m),
            "fidelity": round(r["fidelity"], 4), "ci95": [round(x, 4) for x in r["ci"]],
            "needs_full_column": lay.rerank > 1,
        })
    ok = [o for o in out if o["ci95"][0] >= a.target]
    best = min(ok, key=lambda o: (o["index_bytes_est"], o["rerank"])) if ok else None
    report = {
        "pgshrink": __version__,
        "column": f"{col.schema}.{col.table}.{col.column}", "dims": col.dims, "rows": col.rows, "metric": metric,
        "scanned": scanned, "full_scan": scanned >= col.rows * 0.99, "queries": len(Q), "k": a.k, "seed": a.seed, "target": a.target,
        "current": {"bytes_per_value": current, "index_bytes": hnsw[0]["bytes"] if hnsw else None,
                    "table_bytes": col.table_bytes, "indexes": col.indexes},
        "layouts": out, "recommended": best["layout"] if best else None,
        "seconds": round(time.time() - t0, 1),
    }
    if best:
        lay = next(r["layout"] for r in rows if r["layout"].name == best["layout"])
        report["sql"] = sql.migration(col.schema, col.table, col.column, lay, col.dims, metric, a.k)
    return report


def print_report(r, out=sys.stdout):
    w = out.write
    cur = r["current"]
    w(f"\n{r['column']}  vector({r['dims']}), {r['rows']:,} rows, {r['metric']} distance\n")
    w(f"{r['queries']} sampled queries vs exact search over {r['scanned']:,} rows, top-{r['k']}  ({r['seconds']} s)\n")
    if not r["full_scan"]:
        w(f"note: only {r['scanned']:,} of {r['rows']:,} rows were scanned (--max-rows); rerank results are optimistic\n")
    w("\n")
    head = f"{'layout':<30}{'bytes/vec':>10}  {'index size (est.)':>18}  {'same top-' + str(r['k']) + ' as today':>22}\n"
    w(head)
    idx = human(cur["index_bytes"]) if cur["index_bytes"] else "no HNSW index"
    w(f"{'vector (current)':<30}{cur['bytes_per_value']:>10}  {idx:>18}  {'100%':>22}\n")
    for o in r["layouts"]:
        lo, hi = o["ci95"]
        mark = "  <- recommended" if o["layout"] == r["recommended"] else ""
        fid = f"{o['fidelity']:.1%} [{lo:.1%}, {hi:.1%}]"
        w(f"{o['layout']:<30}{o['bytes_per_value']:>10}  {human(o['index_bytes_est']):>18}  {fid:>22}{mark}\n")
    w("\n")
    if not r["recommended"]:
        w(f"No layout keeps the lower 95% bound above {r['target']:.0%}: keep the current index.\n")
        return
    w(f"Recommended: {r['recommended']} (smallest index whose 95% lower bound is >= {r['target']:.0%}).\n")
    if any(o["layout"] == r["recommended"] and o["needs_full_column"] for o in r["layouts"]):
        w("Rerank reads the original column: the index shrinks, the table does not.\n")
    w("\n" + r["sql"] + "\n")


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

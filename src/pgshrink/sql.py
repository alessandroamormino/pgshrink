"""SQL to adopt a layout. pgshrink only prints it; it never runs it."""
from .measure import Layout

OPS = {"cosine": ("<=>", "cosine"), "ip": ("<#>", "ip"), "l2": ("<->", "l2")}


def _q(ident):
    """Quoted (optionally schema-qualified) identifier."""
    return ".".join('"' + p.replace('"', '""') + '"' for p in ident)


def _expr(col: str, lay: Layout, full_dims: int, value: str) -> str:
    v = value if lay.dims == full_dims else f"subvector({value}, 1, {lay.dims})"
    if lay.kind == "halfvec":
        return f"({v})::halfvec({lay.dims})"
    return f"binary_quantize({v})::bit({lay.dims})"


def migration(schema: str, table: str, column: str, lay: Layout, full_dims: int, metric: str, k: int = 10,
              m: int = 16, iterative: bool = True, where: str | None = None) -> str:
    """m: keep the current index's m, which the size estimate assumes. iterative: pgvector 0.8+ has hnsw.iterative_scan.
    where: the current index's partial predicate; the new index covers the same rows and queries must imply it."""
    op, suffix = OPS[metric]
    t, c = _q((schema, table)), _q((column,))
    idx = _q((f"{table}_{column}_{lay.kind}{lay.dims}_idx",))
    col_expr = _expr(c, lay, full_dims, c)
    q_expr = _expr(c, lay, full_dims, f"$1::vector({full_dims})")
    if lay.kind == "halfvec":
        ops, dist = f"halfvec_{suffix}_ops", op
    else:
        ops, dist = "bit_hamming_ops", "<~>"
    lines = [
        "-- 1. Build the new index without blocking writes (test on a copy first).",
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {idx} ON {t} USING hnsw (({col_expr}) {ops})"
        + (f" WITH (m = {m})" if m != 16 else "") + (f" WHERE {where}" if where else "") + ";",
        "",
        "-- 2. Query through the same expression, so the planner uses the new index.",
    ]
    if where:
        lines += ["-- The index is partial, like today's: keep its WHERE in every query, or the planner skips it."]
    w = f" WHERE {where}" if where else ""
    if lay.rerank == 1:
        lines += [f"SELECT * FROM {t}{w} ORDER BY {col_expr} {dist} {q_expr} LIMIT {k};"]
    else:
        n = k * lay.rerank
        lines += [
            f"-- Rerank: {n} candidates from the compressed index, exact order from the original column.",
            "-- ef_search at 2x the candidates: the graph misses fewer of them (about +1 point on 1M rows).",
            f"SET hnsw.ef_search = {min(2 * n, 1000)};",
            *([f"-- HNSW applies a WHERE filter after searching: iterative scan keeps going until it has {n} candidates.",
               "SET hnsw.iterative_scan = relaxed_order;"] if iterative else
              [f"-- HNSW applies a WHERE filter after searching, so a selective filter can leave fewer than {n} candidates",
               "-- and lower fidelity. pgvector 0.8+ fixes this with SET hnsw.iterative_scan = relaxed_order."]),
            "SELECT * FROM (",
            f"  SELECT * FROM {t}{w}  -- put any {'other ' if where else ''}WHERE filter here, inside the subquery",
            f"  ORDER BY {col_expr} {dist} {q_expr} LIMIT {n}",
            f") candidates ORDER BY {c} {op} $1::vector({full_dims}) LIMIT {k};",
        ]
    lines += ["", "-- 3. When the new queries are live, drop the old index on the column to free its space."]
    return "\n".join(lines)

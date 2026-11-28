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


def migration(schema: str, table: str, column: str, lay: Layout, full_dims: int, metric: str, k: int = 10) -> str:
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
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {idx} ON {t} USING hnsw (({col_expr}) {ops});",
        "",
        "-- 2. Query through the same expression, so the planner uses the new index.",
    ]
    if lay.rerank == 1:
        lines += [f"SELECT * FROM {t} ORDER BY {col_expr} {dist} {q_expr} LIMIT {k};"]
    else:
        n = k * lay.rerank
        lines += [
            f"-- Rerank: {n} candidates from the compressed index, exact order from the original column.",
            *([f"SET hnsw.ef_search = {max(n, 40)};"] if n > 40 else []),
            "SELECT * FROM (",
            f"  SELECT * FROM {t} ORDER BY {col_expr} {dist} {q_expr} LIMIT {n}",
            f") candidates ORDER BY {c} {op} $1::vector({full_dims}) LIMIT {k};",
        ]
    lines += ["", "-- 3. When the new queries are live, drop the old index on the column to free its space."]
    return "\n".join(lines)

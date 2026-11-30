"""Read-only access to the pgvector column: introspection and a reproducible random sample."""
import re
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

OPCLASS_METRIC = {"vector_cosine_ops": "cosine", "vector_ip_ops": "ip", "vector_l2_ops": "l2"}


@dataclass
class Column:
    schema: str
    table: str
    column: str
    dims: int
    rows: int  # rows the index covers: with a vector, and matching `where` for a partial index
    indexes: list  # [{"name", "method", "opclass", "bytes", "m", "where"}]
    table_bytes: int
    shared_buffers: int  # bytes, from the server settings
    effective_cache_size: int  # bytes: the admin's estimate of memory available for caching (a setting, not measured RAM)
    pgvector: str  # extension version, e.g. "0.8.0"
    where: str | None = None  # the vector indexes' partial-index predicate, as Postgres prints it

    @property
    def iterative_scan(self) -> bool:
        return tuple(int(x) for x in re.findall(r"\d+", self.pgvector)[:2]) >= (0, 8)

    @property
    def metric(self):
        found = {OPCLASS_METRIC[i["opclass"]] for i in self.indexes if i["opclass"] in OPCLASS_METRIC}
        return found.pop() if len(found) == 1 else None


def connect(dsn: str, timeout_s: int = 300) -> psycopg.Connection:
    """Every transaction read-only: pgshrink never writes."""
    conn = psycopg.connect(dsn, options=f"-c default_transaction_read_only=on -c statement_timeout={timeout_s * 1000}")
    register_vector(conn)
    return conn


def _split(table: str):
    schema, _, name = table.rpartition(".")
    return schema or "public", name


def inspect(conn, table: str, column: str) -> Column:
    schema, name = _split(table)
    rel = f"{schema}.{name}"
    with conn.cursor() as cur:
        cur.execute(
            "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
            "WHERE a.attrelid = to_regclass(%s) AND a.attname = %s AND NOT a.attisdropped",
            (sql.Identifier(schema, name).as_string(conn), column),
        )
        row = cur.fetchone()
        if row is None:
            raise SystemExit(f"column {column!r} not found in {rel}")
        m = re.fullmatch(r"vector\((\d+)\)", row[0])
        if not m:
            raise SystemExit(f"{rel}.{column} is {row[0]}; pgshrink v0.1 supports vector(n) columns only")
        ident = sql.Identifier(schema, name).as_string(conn)
        cur.execute("SELECT GREATEST(reltuples, 0)::bigint, pg_table_size(to_regclass(%s)) FROM pg_class WHERE oid = to_regclass(%s)",
                    (ident, ident))
        rows, table_bytes = cur.fetchone()
        cur.execute(
            "SELECT i.relname, am.amname, opc.opcname, pg_relation_size(i.oid), "
            "COALESCE((SELECT split_part(o, '=', 2)::int FROM unnest(i.reloptions) o WHERE o LIKE 'm=%%'), 16), "
            "pg_get_expr(x.indpred, x.indrelid) "
            "FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am am ON am.oid = i.relam "
            "JOIN pg_opclass opc ON opc.oid = x.indclass[0] "
            "JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = x.indkey[0] "
            "WHERE x.indrelid = to_regclass(%s) AND a.attname = %s",
            (ident, column),
        )
        indexes = [dict(zip(("name", "method", "opclass", "bytes", "m", "where"), r)) for r in cur.fetchall()]
        # a partial index covers only the rows matching its WHERE: size, sample and rebuild that same set
        preds = {i["where"] for i in indexes}
        if len(preds) > 1:
            raise SystemExit(f"the vector indexes on {rel}.{column} cover different rows "
                             f"({', '.join(sorted(p or 'all rows' for p in preds))}): pgshrink sizes one row set; "
                             "this is not supported yet")
        where = preds.pop() if preds else None
        # rows with a NULL vector are not indexed: count only rows that have one
        if rows == 0 or where:  # never analyzed, or partial: count once
            # exact count, a full scan for a partial index; estimate from the sample if that's too slow
            cur.execute(sql.SQL("SELECT count({}) FROM {} WHERE {}").format(
                sql.Identifier(column), sql.Identifier(schema, name), sql.SQL(where or "true")))
            rows = cur.fetchone()[0]
        else:
            cur.execute("SELECT null_frac FROM pg_stats WHERE schemaname = %s AND tablename = %s AND attname = %s "
                        "ORDER BY inherited LIMIT 1", (schema, name, column))
            nf = cur.fetchone()
            rows = round(rows * (1 - nf[0])) if nf else rows
        cur.execute("SELECT pg_size_bytes(current_setting('shared_buffers')), "
                    "pg_size_bytes(current_setting('effective_cache_size'))")
        sb, ecs = cur.fetchone()
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        version = cur.fetchone()[0]
    return Column(schema, name, column, int(m.group(1)), int(rows), indexes, int(table_bytes), int(sb), int(ecs), version,
                  where)


def _key(ctid: str) -> int:
    blk, off = ctid.strip("()").split(",")
    return int(blk) * 65536 + int(off)


def _from(col: Column, pct: float | None, seed: int):
    t = sql.Identifier(col.schema, col.table)
    if pct is None or pct >= 100:
        return sql.SQL("{}").format(t)
    return sql.SQL("{} TABLESAMPLE BERNOULLI ({}) REPEATABLE ({})").format(t, sql.Literal(pct), sql.Literal(seed))


def _rows(col: Column):
    """Rows the index covers. The predicate is catalog text (pg_get_expr), run in a read-only transaction."""
    c = sql.Identifier(col.column)
    return sql.SQL("{} IS NOT NULL AND ({})").format(c, sql.SQL(col.where)) if col.where else sql.SQL("{} IS NOT NULL").format(c)


def queries(conn, col: Column, n: int, seed: int = 0):
    """About n random rows used as queries: (row keys from ctid, vectors). Same rows on every run with the same seed."""
    pct = min(100.0, 100.0 * n * 1.5 / max(col.rows, 1))
    q = sql.SQL("SELECT ctid::text, {c} FROM {f} WHERE {w} LIMIT {n}").format(
        c=sql.Identifier(col.column), f=_from(col, pct, seed + 1), w=_rows(col), n=sql.Literal(n))
    with conn.cursor() as cur:
        rows = cur.execute(q).fetchall()
    if not rows:
        raise SystemExit("no non-null vectors found")
    return np.array([_key(r[0]) for r in rows], np.int64), np.array([r[1].to_numpy() for r in rows], np.float32)


def stream(conn, col: Column, max_rows: int, seed: int = 0, chunk_rows: int = 50_000):
    """Yield (row keys, vectors) for every non-null row (or a random max_rows subset), via COPY ... (FORMAT BINARY).

    Fixed-size records (ctid + vector(d)) are decoded with one numpy view per chunk, no per-row Python work."""
    d = col.dims
    rec = np.dtype([("nf", ">i2"), ("l1", ">i4"), ("blk", ">u4"), ("off", ">u2"),
                    ("l2", ">i4"), ("dim", ">i2"), ("unused", ">i2"), ("v", ">f4", (d,))])
    pct = None if col.rows <= max_rows else 100.0 * max_rows / col.rows
    q = sql.SQL("COPY (SELECT ctid, {c} FROM {f} WHERE {w}) TO STDOUT (FORMAT BINARY)").format(
        c=sql.Identifier(col.column), f=_from(col, pct, seed), w=_rows(col))
    buf, header = bytearray(), True
    want = rec.itemsize * chunk_rows
    with conn.cursor() as cur, cur.copy(q) as cp:
        for data in cp:
            buf += data
            if header and len(buf) >= 19:
                ext = int.from_bytes(buf[15:19], "big")
                del buf[: 19 + ext]
                header = False
            while not header and len(buf) >= want:
                yield _decode(buf[:want], rec, d)
                del buf[:want]
    n = len(buf) // rec.itemsize  # the 2-byte trailer is left over
    if n:
        yield _decode(buf[: n * rec.itemsize], rec, d)


def _decode(b, rec, d):
    a = np.frombuffer(bytes(b), dtype=rec)
    if (a["dim"] != d).any() or (a["l2"] != 4 + 4 * d).any():
        raise SystemExit("unexpected vector format in COPY output")
    return a["blk"].astype(np.int64) * 65536 + a["off"], a["v"].astype(np.float32)

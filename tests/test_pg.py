"""Integration tests against a real pgvector. Run with:

    docker run -d --name pgshrink-test -e POSTGRES_PASSWORD=pg -p 55432:5432 pgvector/pgvector:pg17
    PGSHRINK_TEST_DSN=postgresql://postgres:pg@localhost:55432/postgres uv run pytest
"""
import argparse
import os

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector
from test_measure import data

from pgshrink import cli, measure, sql

DSN = os.environ.get("PGSHRINK_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="PGSHRINK_TEST_DSN not set")


@pytest.fixture(scope="module")
def table():
    D, _ = data(n=3000, q=0, d=256)
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(c)
        c.execute("DROP TABLE IF EXISTS docs")
        c.execute("CREATE TABLE docs (id bigint PRIMARY KEY, embedding vector(256))")
        with c.cursor().copy("COPY docs (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "vector"])
            for i, v in enumerate(D):
                cp.write_row((i, v))
        c.execute("CREATE INDEX ON docs USING hnsw (embedding vector_cosine_ops)")
        c.execute("ANALYZE docs")
    return D


def test_analyze_end_to_end(table):
    r = cli.analyze(argparse.Namespace(dsn=DSN, table="docs", column="embedding", metric=None, max_rows=2_000_000,
                                       queries=200, k=10, target=0.95, seed=0,
                                       rerank=(4, 10)))
    assert r["metric"] == "cosine" and r["dims"] == 256 and r["rows"] == 3000
    assert r["scanned"] == 3000 and r["full_scan"]
    assert r["current"]["index_bytes"] > 0
    names = [o["layout"] for o in r["layouts"]]
    assert "halfvec" in names and "binary + rerank x10" in names
    assert r["recommended"] in names and "CREATE INDEX CONCURRENTLY" in r["sql"]
    # a 3k-row index fits in the default 128 MB shared_buffers: shrinking it is not worth doing yet
    assert r["verdict"]["level"] == "not needed now" and r["verdict"]["current_index_measured"]
    assert r["memory"]["shared_buffers"] > 0


def test_null_vectors_are_not_counted():
    """Rows without a vector aren't in the index: counting them made halfvec look bigger than today's index."""
    D, _ = data(n=2000, q=0, d=256)
    with psycopg.connect(DSN, autocommit=True) as c:
        register_vector(c)
        c.execute("DROP TABLE IF EXISTS docs_nulls")
        c.execute("CREATE TABLE docs_nulls (id bigint PRIMARY KEY, embedding vector(256))")
        with c.cursor().copy("COPY docs_nulls (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "vector"])
            for i, v in enumerate(D):
                cp.write_row((i, v if i % 2 else None))
        c.execute("CREATE INDEX ON docs_nulls USING hnsw (embedding vector_cosine_ops)")
        c.execute("ANALYZE docs_nulls")
    r = cli.analyze(argparse.Namespace(dsn=DSN, table="docs_nulls", column="embedding", metric=None,
                                       max_rows=2_000_000, queries=200, k=10, target=0.95, seed=0, rerank=(4, 10)))
    assert r["rows"] == 1000 and r["scanned"] == 1000 and r["full_scan"]
    est = cli.hnsw_index_bytes(r["rows"], r["current"]["bytes_per_value"])
    assert abs(est / r["current"]["index_bytes"] - 1) < 0.05


def test_duplicate_vectors_are_indexed_once():
    """A table where rows share vectors: pgvector's HNSW stores each distinct vector once, so size by those."""
    D, _ = data(n=800, q=0, d=256)
    with psycopg.connect(DSN, autocommit=True) as c:
        register_vector(c)
        c.execute("DROP TABLE IF EXISTS docs_dups")
        c.execute("CREATE TABLE docs_dups (id bigint PRIMARY KEY, embedding vector(256))")
        with c.cursor().copy("COPY docs_dups (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "vector"])
            for i in range(2000):
                cp.write_row((i, D[i % 800]))
        c.execute("CREATE INDEX ON docs_dups USING hnsw (embedding vector_cosine_ops)")
        c.execute("ANALYZE docs_dups")
    r = cli.analyze(argparse.Namespace(dsn=DSN, table="docs_dups", column="embedding", metric=None,
                                       max_rows=2_000_000, queries=200, k=10, target=0.95, seed=0, rerank=(4, 10)))
    assert r["rows"] == 2000 and r["index_nodes"] == 800
    est = cli.hnsw_index_bytes(r["index_nodes"], r["current"]["bytes_per_value"])
    assert abs(est / r["current"]["index_bytes"] - 1) < 0.05


def test_partial_index_sizes_and_rebuilds_its_own_rows():
    """CREATE INDEX ... WHERE tenant = 1 holds a quarter of the table: size that, and keep the WHERE in the SQL."""
    D, _ = data(n=4000, q=0, d=256)
    with psycopg.connect(DSN, autocommit=True) as c:
        register_vector(c)
        c.execute("DROP TABLE IF EXISTS docs_partial")
        c.execute("CREATE TABLE docs_partial (id bigint PRIMARY KEY, tenant int, embedding vector(256))")
        with c.cursor().copy("COPY docs_partial (id, tenant, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "int4", "vector"])
            for i, v in enumerate(D):
                cp.write_row((i, i % 4, v))
        c.execute("CREATE INDEX ON docs_partial USING hnsw (embedding vector_cosine_ops) WHERE tenant = 1")
        c.execute("ANALYZE docs_partial")
    args = argparse.Namespace(dsn=DSN, table="docs_partial", column="embedding", metric=None, max_rows=2_000_000,
                              queries=200, k=10, target=0.95, seed=0, rerank=(4, 10))
    r = cli.analyze(args)
    assert r["where"] == "(tenant = 1)" and r["rows"] == 1000 and r["scanned"] == 1000
    est = cli.hnsw_index_bytes(r["index_nodes"], r["current"]["bytes_per_value"])
    assert abs(est / r["current"]["index_bytes"] - 1) < 0.05
    assert "WHERE (tenant = 1);" in r["sql"]
    with psycopg.connect(DSN, autocommit=True) as c:  # a second index over other rows: refuse, don't guess
        c.execute("CREATE INDEX docs_partial_all ON docs_partial USING hnsw (embedding vector_cosine_ops)")
    with pytest.raises(SystemExit, match="cover different rows"):
        cli.analyze(args)


def test_read_only(table):
    with cli.db.connect(DSN) as c, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        c.execute("CREATE TABLE should_fail (x int)")


@pytest.mark.parametrize("lay", [lay for lay in measure.layouts(256)], ids=lambda lay: lay.name)
def test_generated_sql_runs_and_matches_numpy(table, lay):
    """The printed SQL is valid, and pgvector returns what measure.py predicts (exact scan, index disabled)."""
    D = table
    stmts = sql.migration("public", "docs", "embedding", lay, 256, "cosine", k=10, m=8)
    create = next(s for s in stmts.split("\n") if s.startswith("CREATE INDEX")).replace(" CONCURRENTLY", "")  # CONCURRENTLY is fine, but slower in a test
    query = "\n".join(l for l in stmts.split("\n") if not l.startswith(("--", "CREATE", "SET")) and l.strip())
    query = query.replace("SELECT * FROM", "SELECT id FROM", 1)
    qv = D[:5]
    with psycopg.connect(DSN, autocommit=True) as c:
        register_vector(c)
        c.execute(create)
        for s in stmts.split("\n"):
            if s.startswith("SET"):
                c.execute(s)
        c.execute("SET enable_indexscan = off")  # exact scan: compare the math, not HNSW recall
        got = [[r[0] for r in c.execute(query.replace("$1", "%s"), (v,) * query.count("$1")).fetchall()] for v in qv]
    _, pred, _, _ = measure.neighbors([(np.arange(len(D)), D)], qv, metric="cosine", k=10)
    want = pred[lay]
    overlap = np.mean([len(set(g) & set(w)) / 10 for g, w in zip(got, want)])
    # hamming ties are broken differently by pgvector; everything else must match
    assert overlap >= (0.9 if lay.kind == "binary" else 0.98), overlap


def test_iterative_scan_keeps_rerank_candidates_under_a_filter(table):
    """A selective WHERE starves the candidate subquery through HNSW; the printed SET hnsw.iterative_scan fixes it."""
    lay = measure.Layout("binary + rerank x10", "binary", 256, 10)
    stmts = sql.migration("public", "docs", "embedding", lay, 256, "cosine", k=10)
    create = next(s for s in stmts.split("\n") if s.startswith("CREATE INDEX")).replace(" CONCURRENTLY", "")
    query = "\n".join(l for l in stmts.split("\n") if not l.startswith(("--", "CREATE", "SET")) and l.strip())
    query = query.replace("SELECT * FROM", "SELECT id FROM", 1).replace(
        "-- put any WHERE filter here, inside the subquery", "WHERE id %% 50 = 0")  # 2% of rows (%% for psycopg)
    with psycopg.connect(DSN, autocommit=True) as c:
        register_vector(c)
        c.execute(create)
        c.execute("SET enable_seqscan = off")
        c.execute("SET hnsw.ef_search = 100")
        run = lambda: len(c.execute(query.replace("$1", "%s"), (table[0],) * query.count("$1")).fetchall())
        starved = run()
        c.execute("SET hnsw.iterative_scan = relaxed_order")
        assert starved < 10 and run() == 10, starved

from pgshrink import cli

MB = 2**20


def row(size_mb, rerank, lo):
    return {"index_bytes_est": size_mb * MB, "rerank": rerank, "ci95": [lo, 1.0]}


def test_pick_prefers_less_rerank_when_sizes_are_close():
    ok = [row(60.8, 20, 0.950), row(70.5, 10, 0.982), row(70.5, 20, 0.993), row(446, 1, 1.0)]
    assert cli.pick(ok) is ok[1]  # 10 MB more, half the rerank work, better lower bound


def test_pick_takes_the_much_smaller_index():
    ok = [row(446, 1, 1.0), row(70.5, 10, 0.982)]
    assert cli.pick(ok) is ok[1]
    assert cli.pick([]) is None


def test_verdict_levels():
    assert cli.verdict(90 * MB, 4 * MB, 128 * MB, 4096 * MB)["level"] == "not needed now"
    assert cli.verdict(1300 * MB, 70 * MB, 128 * MB, 4096 * MB)["level"] == "optional"
    v = cli.verdict(30 * 1024 * MB, 1400 * MB, 8 * 1024 * MB, 24 * 1024 * MB)
    assert v["level"] == "recommended" and v["headroom"] > 20


def test_size_model_across_m():
    """Real pg_relation_size pages, 20k rows x 1024 dims, pgvector 0.8 (docs/validation.md section 4)."""
    for value_bytes, m, real_pages in [(2056, 16, 6668), (2056, 32, 6668), (136, 8, 818), (136, 16, 1062), (136, 32, 1547)]:
        est = cli.hnsw_index_bytes(20_000, value_bytes, m) / cli.PAGE
        assert abs(est / real_pages - 1) < 0.03, (value_bytes, m, est, real_pages)


def test_migration_keeps_m_and_iterative_scan():
    from pgshrink import measure, sql
    lay = measure.Layout("binary + rerank x10", "binary", 1024, 10)
    s = sql.migration("public", "docs", "embedding", lay, 1024, "cosine", m=32)
    assert "WITH (m = 32);" in s and "SET hnsw.iterative_scan = relaxed_order;" in s and "SET hnsw.ef_search = 200;" in s
    s = sql.migration("public", "docs", "embedding", lay, 1024, "cosine", iterative=False)
    assert "WITH (m" not in s and "\nSET hnsw.iterative_scan" not in s


def test_rows_fitting_is_the_inverse_of_the_size_model():
    for value_bytes, m in [(4104, 16), (2056, 16), (136, 16), (136, 32)]:
        n = cli.rows_fitting(1024 * MB, value_bytes, m)
        assert cli.hnsw_index_bytes(n, value_bytes, m) <= 1024 * MB < cli.hnsw_index_bytes(n + 1, value_bytes, m)
    assert cli.rows_fitting(1024 * MB, 136) > 15 * cli.rows_fitting(1024 * MB, 4104)  # binary grows ~19x further

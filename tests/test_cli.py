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

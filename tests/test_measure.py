import numpy as np
import pytest

from pgshrink import measure


def data(n=3000, q=200, d=256, seed=0):
    """Clustered vectors with a decaying spectrum: binary loses information, fp16 almost none."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(30, d)) * np.linspace(2, 0.2, d)
    X = centers[rng.integers(0, 30, n + q)] + rng.normal(size=(n + q, d)) * np.linspace(1, 0.1, d)
    return X[:n].astype(np.float32), X[n:].astype(np.float32)


@pytest.mark.parametrize("metric", measure.METRICS)
def test_exact_layout_matches_itself(metric):
    D, Q = data()
    S = measure.scores(D, Q, metric)
    x = np.take_along_axis(S, measure.topk(S, 10), 1)
    assert measure.fidelity(x, x).mean() == 1.0


def test_l2_scores_rank_like_distance():
    D, Q = data(n=500, q=20)
    dist = ((Q[:, None, :] - D[None, :, :]) ** 2).sum(-1)
    assert (measure.topk(measure.scores(D, Q, "l2"), 10) == np.argsort(dist, axis=1)[:, :10]).all()


def run(D, Q, chunk=1000, **kw):
    keys = np.arange(len(D))
    chunks = [(keys[i : i + chunk], D[i : i + chunk]) for i in range(0, len(D), chunk)]
    rows, seen = measure.evaluate(chunks, Q, **kw)
    assert seen == len(D)
    return {r["layout"].name: r for r in rows}


def test_ordering_of_layouts():
    D, Q = data()
    rows = run(D, Q)
    assert rows["halfvec"]["fidelity"] > 0.99
    assert rows["binary, no rerank"]["fidelity"] < rows["binary + rerank x4"]["fidelity"] <= rows["binary + rerank x10"]["fidelity"]
    for r in rows.values():
        lo, hi = r["ci"]
        assert 0 <= lo <= r["fidelity"] <= hi <= 1


def test_payload_bytes():
    assert measure.Layout("h", "halfvec", 1024).payload_bytes() == 8 + 2048
    assert measure.Layout("b", "binary", 1024, 10).payload_bytes() == 8 + 128
    assert measure.Layout("b", "binary", 100).payload_bytes() == 8 + 13


def test_layouts_skip_tiny_truncations():
    names = [lay.name for lay in measure.layouts(128)]
    assert "halfvec, 64 dims" in names and "halfvec, 32 dims" not in names


def test_chunking_does_not_change_results():
    D, Q = data()
    a, b = run(D, Q, chunk=3000), run(D, Q, chunk=257)
    assert {n: r["fidelity"] for n, r in a.items()} == {n: r["fidelity"] for n, r in b.items()}


def test_query_does_not_find_itself():
    D, _ = data()
    Q = D[:50]
    keys = np.arange(len(D))
    rows, _ = measure.evaluate([(keys, D)], Q, q_keys=keys[:50])
    exact = measure.topk(measure.scores(D, Q, "cosine"), 11)
    assert (exact[:, 0] == np.arange(50)).all()  # without exclusion, each query's nearest row is itself
    half = {r["layout"].name: r for r in rows}["halfvec"]
    assert half["fidelity"] > 0.99  # still near-perfect once the self-match is excluded


def test_rerank_is_harder_on_more_rows():
    """Why pgshrink scans the whole table: a fixed rerank budget covers less of a bigger table."""
    D, Q = data(n=20000)
    small, full = run(D[:2000], Q), run(D, Q)
    assert full["binary + rerank x4"]["fidelity"] < small["binary + rerank x4"]["fidelity"]


def test_custom_rerank_factors():
    names = [lay.name for lay in measure.layouts(256, reranks=(20, 40))]
    assert "binary + rerank x40" in names and "binary + rerank x10" not in names
    assert "binary, no rerank" in names and "binary 128 dims + rerank x40" in names
    D, Q = data()
    rows = run(D, Q, reranks=(20,))
    assert rows["binary + rerank x20"]["fidelity"] >= rows["binary, no rerank"]["fidelity"]


def test_duplicate_vectors_are_not_misses():
    """Copies of a vector tie on distance and the index returns any of them: picking another copy is not a miss."""
    D, Q = data()
    rng = np.random.default_rng(1)
    dup = np.concatenate([D, D[rng.integers(0, len(D), 4000)]])  # 57% of rows are copies, like a real report
    assert run(dup, Q)["halfvec"]["fidelity"] > 0.99  # was 0.96: copies were scored by row id
    # rerank does lose here, and that is real: copies fill the candidate LIMIT, as they do in pgvector

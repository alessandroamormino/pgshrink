# Validation

This page checks whether pgshrink's predictions hold on a real pgvector, using real embeddings.

## Setup

- **Data:** TREC-COVID corpus (BEIR), 171,332 documents, embedded with `Qwen/Qwen3-Embedding-0.6B` (1024 dims, normalized, title + text, 512 tokens).
- **Database:** `pgvector/pgvector:pg17` in Docker on an Apple M-series laptop, with default settings (`shared_buffers = 128MB`) and `maintenance_work_mem = 1GB` for index builds.
- **Table:** `trec_covid (id bigint primary key, embedding vector(1024))`, with an HNSW index `vector_cosine_ops` and pgvector's defaults (`m = 16`, `ef_construction = 64`).
- **pgshrink:** `pgshrink analyze ... --table trec_covid --column embedding`, with the defaults (200 queries, k = 10, seed 0). It runs in 6 s.

## 1. Index size model

We built each layout's index for real (`CREATE INDEX ... USING hnsw (<expression>)`) and compared `pg_relation_size` with pgshrink's estimate:

| layout | value bytes | estimated | real | error |
|---|---|---|---|---|
| `vector(1024)` | 4104 | 1339 MB | 1338 MB | +0.0% |
| `halfvec(1024)` | 2056 | 446 MB | 446 MB | +0.0% |
| `subvector(…, 1, 512)::halfvec(512)` | 1032 | 223 MB | 223 MB | +0.0% |
| `binary_quantize(…)::bit(1024)` | 136 | 70.5 MB | 70 MB | +0.6% |
| `binary_quantize(subvector(…, 1, 256))::bit(256)` | 40 | 55.8 MB | 54 MB | +3.3% |

**The model:** rows are packed whole into 8 KB pages. Each row costs its value plus about `98 + 12·m` bytes of tuple headers and layer-0 neighbor links, so `rows per page = floor(8168 / (value + 98 + 12·m))`. The model also explains why `halfvec` shrinks the index about 3× instead of 2×: one 4 KB `vector` row fills a page alone, while three `halfvec` rows fit in one.

## 2. Fidelity: prediction vs real HNSW

We drew 200 random rows as queries (BERNOULLI, seed 7). For each query, the exact top-10 comes from a sequential scan, with the query itself excluded. Each layout then answered the same queries through its real HNSW index, using exactly the query shape pgshrink prints:

| layout | `ef_search` | pgshrink (exact search) | real HNSW | p50 | p95 |
|---|---|---|---|---|---|
| `vector` (current index) | 40 | 100% | 100% | 324 ms | 357 ms |
| `halfvec` | 40 | 100.0% | 98.1% | 2.2 ms | 4.0 ms |
| `binary_quantize` + rerank ×10 | 100 | 98.9% | 97.6% | 2.0 ms | 2.9 ms |

- pgshrink measures what the compression costs. HNSW then adds its own approximation, which pgshrink doesn't simulate. Here, on 171k rows, that is 1–2 points; on 1M rows it is 3–4 ([section 6](#6-one-million-rows)). A higher `ef_search` recovers part of it.
- The latency gap reflects memory, not compute. With `shared_buffers = 128MB` inside a Docker VM, the 1.3 GB `vector` index is read from outside shared memory on every search, while the compressed indexes stay cached. On a server whose RAM already holds the full index the gap will be much smaller. It reappears when the index outgrows memory, which is exactly when you need pgshrink.

## 3. Why the whole table is scanned

Rerank layouts reorder a fixed number of candidates (`k × rerank`). On a 5,000-row sample, 100 candidates cover 2% of the rows; on the full 171k table they cover 0.06%. A sample would therefore overstate reranking fidelity. That is why pgshrink streams the whole column up to `--max-rows` (default 2M). `tests/test_measure.py::test_rerank_is_harder_on_more_rows` checks this effect.

## 4. Other `m` values and IVFFlat

pgshrink keeps your current index's `m`, so the model must hold beyond the default. We built real indexes on 20,000 rows × 1024 dims (pgvector 0.8.7; random values, since index size depends on the value size, not on the values) and compared the page count with the model:

| index | real pages | estimated | error |
|---|---|---|---|
| `halfvec(1024)` HNSW, `m = 16` | 6668 | 6667 | −0.0% |
| `halfvec(1024)` HNSW, `m = 32` | 6668 | 6667 | −0.0% |
| `bit(1024)` HNSW, `m = 8` | 818 | 834 | +2.0% |
| `bit(1024)` HNSW, `m = 16` | 1062 | 1053 | −0.8% |
| `bit(1024)` HNSW, `m = 32` | 1547 | 1539 | −0.5% |
| `halfvec(1024)` IVFFlat, `lists = 100` | 6735 | — | — |
| `bit(1024)` IVFFlat, `lists = 100` | 412 | — | — |

- `m` barely changes a `halfvec(1024)` index: a 2 KB row fits 3 to a page with or without the extra links. On a binary index, each link is a large share of the row, and the index almost doubles from `m = 8` to `m = 32`.
- For the same reason, IVFFlat on `halfvec(1024)` is as large as HNSW. Dropping the graph frees no pages, and you pay for it with `probes` and with rebuilds as the data changes. On `bit` it is about 2.6× smaller than HNSW, but that index is already small.

`tests/test_cli.py::test_size_model_across_m` checks the model against these numbers.

## 5. Write cost

pgshrink predicts size and fidelity, not write speed. HNSW writes are slow in general, so we measured them separately. For each layout we copied the 171k-row table and built its index (`maintenance_work_mem = 1GB`, default `m` and `ef_construction`). Then we inserted 10,000 new rows and updated the embedding of 10,000 existing rows, one statement per row in a single transaction, and finally ran `VACUUM`. The new vectors are random unit vectors, and the numbers come from a single run on the same laptop:

| layout | index | build | inserts | updates | `VACUUM` after 10k updates |
|---|---|---|---|---|---|
| `vector` | 1338 MB | 53 s | 134 rows/s | 112 rows/s | 429 s |
| `halfvec` | 446 MB | 32 s | 176 rows/s | 158 rows/s | 297 s |
| `binary_quantize` | 71 MB | 12 s | 845 rows/s | 769 rows/s | 62 s |

- The binary index is about 6× faster for inserts and updates, and `VACUUM` is 7× faster. Each graph step compares 128-byte bit strings instead of 4 KB vectors, and the whole graph stays in `shared_buffers`.
- `halfvec` helps writes much less than it helps size: inserts are only about 1.3× faster.
- `VACUUM` on an HNSW index is the expensive part with every layout, because it repairs the neighbor links of deleted rows. If your table changes a lot, test it under your real write rate.

## 6. One million rows

We repeated the test at a larger scale on [dbpedia-entities-openai-1M](https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M): 1,000,000 × 1536 dims (OpenAI `text-embedding-ada-002`), an 8 GB table, same Docker setup. As in section 2, the truth is the exact cosine top-10 of 200 random rows, and every query runs through a real index with the query shape pgshrink prints, using `binary_quantize` + rerank. For reference, a `vector(1536)` HNSW index here would be about 7.8 GB (estimated, not built).

**Rerank and `ef_search`** on a binary HNSW index (`m = 16`, 479 MB, built in 104 s):

| rerank | `ef_search` | pgshrink (exact search) | real HNSW | p50 | p95 |
|---|---|---|---|---|---|
| ×10 | 100 | 98.6% | 95.1% | 1.8 ms | 2.4 ms |
| ×10 | 200 | 98.6% | 96.1% | 2.5 ms | 3.7 ms |
| ×20 | 200 | 99.6% | 96.8% | 3.2 ms | 4.2 ms |
| ×20 | 400 | 99.6% | 97.5% | 4.5 ms | 6.3 ms |
| ×40 | 400 | 99.9% | 97.7% | 6.0 ms | 7.9 ms |
| ×40 | 800 | 99.9% | 98.4% | 9.1 ms | 23.6 ms |

- The HNSW loss grows with the table: about 1 point on 171k rows, 3–4 points on 1M rows. HNSW builds are not deterministic (a second build gave 93.8% at ×10 / 100), so read these numbers as ±1 point.
- `ef_search` at 2× the candidates recovers about a point for under 1 ms. The SQL pgshrink prints uses that.
- On large tables a bigger rerank pays off: ×20 keeps 97.5% at 4.5 ms.

**A smaller graph, or none** (rerank ×10):

| index | size | build | setting | real fidelity | p50 |
|---|---|---|---|---|---|
| HNSW `m = 16` | 479 MB | 104 s | `ef_search` 200 | 95–96% | 2.5 ms |
| HNSW `m = 8` | 382 MB | 57 s | `ef_search` 200 | 92.0% | 2.4 ms |
| IVFFlat `lists = 1000` | 210 MB | 32 s | `probes` 40 | 93.2% | 6.9 ms |
| | | | `probes` 80 | 96.1% | 13.9 ms |
| | | | `probes` 160 | 97.1% | 28.1 ms |
| IVFFlat `lists = 250` | 207 MB | 19 s | `probes` 40 | 96.5% | 27.7 ms |

- `m = 8` makes the index 20% smaller and loses 2–4 points: not worth it.
- IVFFlat on `bit` is 2.3× smaller than HNSW and reaches 96–97%, but it is slower, and its latency grows with `probes` and with the table size. On 171k rows, `lists = 171` with `probes = 40` gave 98.2% at 6.3 ms. It suits a server short on RAM that can accept 15–30 ms per search. pgshrink sizes and recommends HNSW only.

## 7. Which rows the index holds

The size model counts index entries, and a table's row count can overstate them in two ways. We measured both on copies of the TREC-COVID table, building every index for real.

**Partial index.** A copy of the table with an HNSW index `WHERE featured`, true for 42,833 of the 171,332 rows. pgshrink 0.4.0 sized, sampled and searched the whole table, and printed a `CREATE INDEX` without the `WHERE`:

| | 0.4.0 | 0.4.1 | real |
|---|---|---|---|
| rows counted | 171,332 | 42,833 | 42,833 |
| `halfvec` index | 446 MB (+300%) | 111.5 MB | 111.6 MB |
| `binary` + rerank ×10 index | 70.5 MB (+296%) | 17.6 MB (−1%) | 17.8 MB |
| headroom | 4.7× | 19.0× | 18.8× (334.6 → 17.8 MB) |
| fidelity, `binary` + rerank ×10 | 98.9% (whole table) | 98.5% (indexed rows) | |
| printed `CREATE INDEX` | all rows | `WHERE featured` | |

pgshrink 0.4.1 reads the predicate from `pg_index`, counts, samples and searches only the rows it covers, and keeps it in the printed index and queries. The 0.4.0 SQL would have replaced a 43k-row index with a 171k-row one. If the vector indexes on the column cover different rows, it stops instead of guessing.

**Duplicate vectors.** pgvector's HNSW stores each distinct vector once, with up to 10 rows per entry. We copied 4,400 distinct documents up to 10,000 rows. The real `vector` index is 34.5 MB, which the model gives for 4,400 entries (34.4 MB), not for 10,000 (78 MB):

| layout | 0.4.0 | 0.4.1 | real |
|---|---|---|---|
| `halfvec` | 26.0 MB (+126%) | 11.5 MB | 11.5 MB |
| `binary` + rerank ×10 | 4.1 MB (+128%) | 1.8 MB | 1.8 MB |
| headroom | 8.4× | 19.1× | 19.2× |

pgshrink 0.4.1 hashes every vector while streaming the column and sizes the index on the distinct ones. On the original table, 29 of the 171,332 vectors are duplicates, and the estimates move by 0.1 MB. With `--max-rows`, duplicates in the rows left out are not seen, so the estimate errs on the large side.

## Reproduce

```bash
docker run -d --name pgshrink-test -e POSTGRES_PASSWORD=pg -p 55432:5432 pgvector/pgvector:pg17
# load any (id, embedding vector(n)) table, then:
PGPASSWORD=pg pgshrink analyze postgresql://postgres@localhost:55432/postgres --table <table> --column embedding
```

The integration tests (`tests/test_pg.py`) run every SQL statement pgshrink prints against a real pgvector. They check that the neighbors it returns under an exact scan match pgshrink's numpy model.

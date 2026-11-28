# pgshrink

> Status: early design, not usable yet.

Point `pgshrink` at a pgvector column. It samples your vectors, measures how often each compressed layout returns the same nearest neighbors as your current one, and prints what you would save and the SQL to switch. It needs no labels or test queries, and it never writes to your database.

```
$ pgshrink analyze postgresql://localhost/app --table docs --column embedding

layout                      index bytes/vec   same top-10 as today   index RAM (2.1M rows)
vector (current)                       4096   100%                   8.6 GB
halfvec                                2048   100.0% [99.9, 100]     4.3 GB
halfvec, 512 dims                      1024   99.1% [98.8, 99.4]     2.1 GB
binary + rerank x10                     128   99.3% [99.0, 99.6]     0.27 GB   <- recommended
binary, no rerank                       128   71.4% [70.2, 72.5]     0.27 GB
```
*(illustrative output: the format is still being designed, the numbers are made up)*

## Why

pgvector already supports `halfvec`, `binary_quantize()` and `subvector()`, and the documentation recommends quantizing at scale. What it doesn't tell you is how much quality *your* embeddings lose. That depends on the model and the data, so you have to measure it. `pgshrink` does the measuring:

- The ground truth is the exact nearest neighbors computed from your current vectors, so you don't need labeled queries.
- Every number comes with a bootstrap confidence interval.
- Disk and index RAM are reported separately. Reranking keeps the full-precision column, so it shrinks the index, not the table.

## License

Apache-2.0

# Solr kNN recall benchmark

Solr's `{!knn}` search is approximate, so with a small `topK` it can miss some of the true nearest documents. This script measures how many it finds, compared with an exact cosine search, and how long each query takes.

It backs [haystack-core-integrations#4533](https://github.com/deepset-ai/haystack-core-integrations/issues/4533), which proposes a `num_candidates` option for Haystack's Solr retriever.

## Results

Share of the true 10 nearest documents found (recall@10). Every query returns 10 documents (`limit=10`). The time is the median HTTP response time over 5 rounds of 200 queries, after one warm-up round and with Solr's query cache off.

### Real embeddings

5,831 docstrings from Python 3.12's standard library, embedded with `BAAI/bge-small-en-v1.5` (384 dimensions, 3 index segments). The 200 queries are other docstrings that are not in the index.

| `{!knn}` parameters | Solr 9.11 recall@10 | Solr 9.11 median ms | Solr 10.0 recall@10 | Solr 10.0 median ms |
|---|---|---|---|---|
| `topK=10` | 0.955 | 1.6 | 0.993 | 1.2 |
| `topK=10 efSearchScaleFactor=2.0` | 0.955 | 1.7 | 0.997 | 1.3 |
| `topK=10 efSearchScaleFactor=5.0` | 0.955 | 1.7 | 0.999 | 1.4 |
| `topK=10 efSearchScaleFactor=10.0` | 0.955 | 1.7 | 1.000 | 1.5 |
| `topK=50` | 0.997 | 2.2 | 0.999 | 1.4 |
| `topK=100` | 0.999 | 2.5 | 1.000 | 1.5 |

### Synthetic vectors

10,000 generated vectors (768 dimensions, 5 index segments).

| `{!knn}` parameters | Solr 9.11 recall@10 | Solr 9.11 median ms | Solr 10.0 recall@10 | Solr 10.0 median ms |
|---|---|---|---|---|
| `topK=10` | 0.800 | 2.6 | 0.956 | 2.2 |
| `topK=10 efSearchScaleFactor=2.0` | 0.800 | 2.6 | 0.982 | 2.3 |
| `topK=10 efSearchScaleFactor=5.0` | 0.800 | 2.6 | 0.997 | 2.6 |
| `topK=10 efSearchScaleFactor=10.0` | 0.800 | 2.6 | 1.000 | 2.9 |
| `topK=50` | 0.989 | 4.4 | 0.997 | 2.6 |
| `topK=100` | 0.997 | 5.5 | 1.000 | 2.9 |

### What this shows

- A larger `topK` with the same `limit` improves recall on both versions.
- The gain is smaller on the real embeddings than on the synthetic vectors, and on Solr 10 it is under one point. The two datasets also differ in size and dimensions, so this does not isolate the cause.
- The better recall costs some time. On the real embeddings, `topK=50` instead of `topK=10` adds about 0.6 ms per query on Solr 9.11 and 0.2 ms on Solr 10. On the synthetic vectors it adds about 1.8 ms and 0.4 ms.
- `efSearchScaleFactor` was added in Solr 10. Solr 9.11 ignores it without an error, and its response times stay within 0.1 ms.

## Limits

- Both datasets are small. Larger indexes and other embedding models can give different numbers. Recall can also change by about 0.001 between runs.
- The times come from one laptop, with one query at a time and Solr in Docker. Compare the rows with each other; do not read them as production latency.

## Run it

You need Docker and [uv](https://docs.astral.sh/uv/). Start Solr:

```bash
docker run -d --rm --name knnbench -p 8983:8983 solr:10.0.0 bash -c "mkdir -p /var/solr/data/configsets && cp -r /opt/solr/server/solr/configsets/_default /var/solr/data/configsets/ && exec solr-fg --user-managed"
```

For Solr 9, use the `solr:9` image and leave out `--user-managed`. Then run:

```bash
uv run bench.py
```

For the real embeddings, start a fresh Solr container first, because this setup fixes the vector dimension on the first run. The first command downloads the embedding model:

```bash
uv run embed_docstrings.py
```

```bash
uv run bench.py --vectors vectors.npz
```

You can also pass your own `.npz` file with normalized `docs` and `queries` arrays.

The script creates a temporary core and deletes it at the end.

Written with the help of Claude.

# Solr kNN recall benchmark

Solr's `{!knn}` search is approximate, so with a small `topK` it can miss some of the true nearest documents. This script measures how many it finds, compared with an exact cosine search.

It backs [haystack-core-integrations#4533](https://github.com/deepset-ai/haystack-core-integrations/issues/4533), which proposes a `num_candidates` option for Haystack's Solr retriever.

## Results

Share of the true 10 nearest documents found (recall@10). Every query returns 10 documents (`limit=10`).

### Real embeddings

5,831 docstrings from Python 3.12's standard library, embedded with `BAAI/bge-small-en-v1.5` (384 dimensions, 3 index segments). The 200 queries are other docstrings that are not in the index.

| `{!knn}` parameters | Solr 9.11.0 | Solr 10.0.0 |
|---|---|---|
| `topK=10` | 0.955 | 0.993 |
| `topK=10 efSearchScaleFactor=2.0` | 0.955 | 0.996 |
| `topK=10 efSearchScaleFactor=5.0` | 0.955 | 0.999 |
| `topK=10 efSearchScaleFactor=10.0` | 0.955 | 1.000 |
| `topK=50` | 0.997 | 0.999 |
| `topK=100` | 0.998 | 1.000 |

### Synthetic vectors

10,000 generated vectors (768 dimensions, 5 index segments).

| `{!knn}` parameters | Solr 9.11.0 | Solr 10.0.0 |
|---|---|---|
| `topK=10` | 0.799 | 0.956 |
| `topK=10 efSearchScaleFactor=2.0` | 0.799 | 0.982 |
| `topK=10 efSearchScaleFactor=5.0` | 0.799 | 0.998 |
| `topK=10 efSearchScaleFactor=10.0` | 0.799 | 1.000 |
| `topK=50` | 0.989 | 0.998 |
| `topK=100` | 0.997 | 1.000 |

### What this shows

- A larger `topK` with the same `limit` improves recall on both versions.
- The gain is smaller on the real embeddings than on the synthetic vectors, and on Solr 10 it is under one point. The two datasets also differ in size and dimensions, so this does not isolate the cause.
- `efSearchScaleFactor` was added in Solr 10. Solr 9.11 ignores it without an error.

## Limits

- Both datasets are small. Larger indexes and other embedding models can give different numbers.
- It measures recall only, not speed.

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

# /// script
# requires-python = ">=3.11"
# dependencies = ["solr-haystack==2.2.0", "httpx", "numpy"]
# ///
"""Compare Solr's approximate {!knn} search with exact cosine search: recall@10 and response time."""

import argparse
import uuid

import httpx
import numpy as np
from haystack import Document
from haystack_integrations.document_stores.solr import SolrDocumentStore

DIM, LATENT, QUERIES, K = 768, 48, 200, 10
ROUNDS = 6  # the first round is warm-up and is not counted
VARIANTS = [
    "topK=10",
    "topK=10 efSearchScaleFactor=2.0",
    "topK=10 efSearchScaleFactor=5.0",
    "topK=10 efSearchScaleFactor=10.0",
    "topK=50",
    "topK=100",
]


def make_vectors(rng: np.random.Generator, projection: np.ndarray, count: int) -> np.ndarray:
    # Low-rank plus noise: closer to real embeddings than pure random vectors.
    vectors = rng.normal(size=(count, LATENT)) @ projection + rng.normal(size=(count, DIM))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def search(client: httpx.Client, core: str, query: np.ndarray, params: str) -> tuple[set[int], float]:
    vector = "[" + ",".join(repr(float(value)) for value in query) + "]"
    # `limit` stays at K, so a larger topK widens the search but not the result.
    # `cache=false` stops Solr from answering a repeated query from its result cache.
    body = {"query": f"{{!knn f=embedding {params} cache=false}}{vector}", "limit": K, "fields": ["id"]}
    response = client.post(f"/{core}/query", json=body)
    response.raise_for_status()
    ids = {int(doc["id"]) for doc in response.json()["response"]["docs"]}
    return ids, response.elapsed.total_seconds() * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8983/solr")
    parser.add_argument("--docs", type=int, default=10_000, help="number of synthetic documents")
    parser.add_argument("--vectors", help=".npz file with normalized `docs` and `queries` arrays, instead of synthetic")
    args = parser.parse_args()

    if args.vectors:
        data = np.load(args.vectors)
        docs, queries = data["docs"], data["queries"]
    else:
        rng = np.random.default_rng(0)
        projection = rng.normal(size=(LATENT, DIM))
        docs, queries = make_vectors(rng, projection, args.docs), make_vectors(rng, projection, QUERIES)
    exact = [set(row) for row in np.argsort(-(queries @ docs.T), axis=1)[:, :K].tolist()]

    core = f"bench_{uuid.uuid4().hex}"
    store = SolrDocumentStore(
        url=args.url,
        core=core,
        embedding_dim=docs.shape[1],
        create_core=True,
        auth=None,
        batch_size=2000,
        timeout=120,
    )
    with httpx.Client(base_url=args.url, timeout=120) as client:
        try:
            store.write_documents(
                [Document(id=str(i), content="x", embedding=vector.tolist()) for i, vector in enumerate(docs)]
            )
            version = client.get("/admin/info/system").json()["lucene"]["solr-spec-version"]
            index = client.get(f"/{core}/admin/luke", params={"numTerms": 0}).json()["index"]
            print(f"Solr {version}, {len(docs)} documents, {index['segmentCount']} segments, {len(queries)} queries\n")

            recalls = {params: [] for params in VARIANTS}
            times = {params: [] for params in VARIANTS}
            shuffle = np.random.default_rng(1)
            for round_number in range(ROUNDS):
                for query, want in zip(queries, exact, strict=True):
                    # Shuffled, so no variant always runs first or last.
                    for params in shuffle.permutation(VARIANTS):
                        got, milliseconds = search(client, core, query, params)
                        if round_number > 0:
                            recalls[params].append(len(got & want) / K)
                            times[params].append(milliseconds)

            print("| `{!knn}` parameters | recall@10 | median ms | p95 ms |\n|---|---|---|---|")
            for params in VARIANTS:
                median, p95 = np.percentile(times[params], [50, 95])
                print(f"| `{params}` | {np.mean(recalls[params]):.3f} | {median:.1f} | {p95:.1f} |")
        finally:
            client.get(
                "/admin/cores",
                params={"action": "UNLOAD", "core": core, "deleteIndex": True, "deleteInstanceDir": True},
            )
            store.close()


if __name__ == "__main__":
    main()

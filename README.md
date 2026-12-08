# Temporal ANN Benchmark

Measure how a timestamp filter changes nearest-neighbor recall, result count, and latency. Every strategy receives the same query vector, top-k limit, and half-open time window `[start, end)`. An exact L2 scan inside that window provides ground truth.

## Run locally

Use Python 3.12 for the environment used in CI. A C++ compiler may be needed to install hnswlib.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
temporal-ann benchmark
temporal-ann report results/benchmark.json
```

Open `site/index.html` to compare methods by window width and embedding drift. The report is a standalone file and includes a download of the original result data.

## Interactive search playground

The playground runs exact search and three HNSW strategies in your browser. Choose a bundled vector or enter 48 coordinates, set a time window and top k, and inspect the results against the exact neighbors. **Test window sizes** compares all four methods over the bundled queries at five window widths.

To build and serve the playground locally after installing the Python package, run the following with Node.js 24 or later.

```bash
npm ci --prefix frontend --ignore-scripts
python -m frontend.build
temporal-ann report results/benchmark.json --output site/benchmark.html
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local playground](http://127.0.0.1:8000/). It uses the seeded Python workload and the WebAssembly build of hnswlib, with work running in a background worker. Browser timings reflect the local device. The benchmark report shows the separate Python and database runs.

## Search strategies

| Method | What it measures |
| --- | --- |
| `exact` | Find the eligible timestamp slice, compute exact squared L2 distances, and take the top k. |
| `hnsw-post` | Query one global HNSW graph for up to `k × overfetch` candidates, then apply the time window. |
| `hnsw-filter` | Use one global HNSW graph and a label callback to admit eligible results during graph search. |
| `hnsw-buckets` | Build an HNSW graph per time bucket. Search fully covered buckets, scan the eligible rows in partial buckets exactly, and rerank the combined candidates. |
| `pgvector` | Apply a SQL time predicate with a global HNSW index and iterative scans off. |
| `pgvector-iterative` | Run the same query using HNSW strict-order iterative scans. |
| `milvus` | Use a scalar time filter with an HNSW collection in Milvus Lite. |
| `pinecone` | Search a managed Pinecone document index with a numeric metadata filter. |

## Run the database adapters

### PostgreSQL with pgvector and Milvus Lite

```bash
python -m pip install -e '.[pgvector,milvus]'
docker compose up -d --wait
docker compose exec -T pgvector psql -v ON_ERROR_STOP=1 -U benchmark -d temporal_ann \
  -c 'CREATE EXTENSION IF NOT EXISTS vector'
export PGVECTOR_DSN='postgresql://benchmark:benchmark@127.0.0.1:5433/temporal_ann'

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 temporal-ann benchmark \
  --methods exact hnsw-post hnsw-filter hnsw-buckets pgvector pgvector-iterative milvus
temporal-ann report results/benchmark.json
docker compose down
```

The Compose service is a local, disposable Postgres instance. To use an existing server, point `PGVECTOR_DSN` to a database with pgvector 0.8+ installed and permission to create temporary tables. The adapter checks that PostgreSQL plans an HNSW index scan. It uses a session-scoped table without a scalar timestamp index so the effects of iterative scanning can be measured. Milvus Lite uses a temporary database and a local gRPC server started by PyMilvus. To run Milvus on its own, install `.[milvus]` and pass `--methods exact milvus`.

- [pgvector filtering and iterative scans](https://github.com/pgvector/pgvector#filtering)
- [Milvus Lite index and filter support](https://milvus.io/docs/milvus_lite.md)

### Pinecone

Install `.[pinecone]` and set `PINECONE_API_KEY` through your shell or a secret manager. Use a Pinecone document index with a dense field named `embedding`, an `euclidean` metric, and dimensions matching the benchmark. For example, run the following once if you need to create a 48-dimensional index in your Pinecone account.

```bash
python -m pip install -e '.[pinecone]'
export PINECONE_INDEX='temporal-ann-bench'
python - <<'PY'
import os
from pinecone import Pinecone

with Pinecone() as client:
    client.indexes.create(
        name=os.environ["PINECONE_INDEX"],
        schema={"fields": {"embedding": {
            "type": "dense_vector", "dimension": 48, "metric": "euclidean",
        }}},
        deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        timeout=120,
    )
PY
temporal-ann benchmark --methods exact pinecone --dimensions 48 \
  --rows 2000 --queries 15 --drift 0.9 --output results/pinecone.json
```

The run writes synthetic vectors to a unique namespace, waits for the search index to catch up with the writes, and cleans up its namespace when the run exits normally or raises a handled exception. The index is reused across runs. Managed request and storage usage depends on your Pinecone plan. [Pinecone document index quickstart](https://sdk.pinecone.io/python/getting-started/quickstart.html)

## Experiment design

The default corpus has 12,000 vectors per drift setting, 48 dimensions, 8 recurring topics, and timestamps uniformly sampled over 90 days. Topic centers can shift across 12 epochs. Drift 0 keeps topic centers fixed and 0.9 adds a time-dependent offset. Each window width reuses the same 100 independently sampled query vectors and query times. The window moves inward at the ends of the timeline to preserve its width. Window width is expressed as a share of elapsed time, and selectivity is the measured share of rows inside the window.

```bash
temporal-ann benchmark --rows 50000 --queries 200 --drift 0 0.9 \
  --windows 0.001 0.01 0.05 0.25 1 --k 10 --ef-search 96 \
  --overfetch 12 --bucket-hours 168 --seed 42 --output results/sweep.json
```

- **Recall@k** measures how many exact neighbor IDs were returned. **Fill rate** measures how many eligible IDs were returned, regardless of their exact rank. Each uses `min(k, eligible rows)` as the denominator. Queries with no eligible rows still count toward latency.
- **Short queries** returned fewer distinct eligible results than possible. **Filter violations** count returned IDs outside the time window.
- **Latency** measures warmed-up single-query calls, including client and network overhead where applicable. **Setup time** includes loading data, indexing, and waiting for readiness. Setup is shared across all window widths for a method and drift setting.
- Post-filtering requests up to `k × overfetch` neighbors, which can raise the graph's effective search breadth above `ef-search`. The bucketed method uses exact scans when only part of a bucket is visible, so small windows may be answered entirely by exact search.

### Example local result

At a 1% time window with 12,000 rows and k=10, the full run recorded the following recall. All 7,000 measured queries respected their timestamp bounds.

| Method | Recall at drift 0 | Recall at drift 0.9 |
| --- | ---: | ---: |
| Exact scan | 100% | 100% |
| HNSW post-filter | 8.2% | 84.7% |
| HNSW filter callback | 100% | 100% |
| Time-bucketed HNSW | 100% | 100% |
| pgvector HNSW | 6.8% | 72.2% |
| pgvector HNSW iterative | 99.3% | 98.1% |
| Milvus Lite HNSW | 68.3% | 97.0% |

This run used pgvector 0.8.6 and Milvus Lite 3.2.2. A 1% window spans 21.6 hours, so it can be answered via exact scans of partial 168-hour buckets. The results describe this synthetic workload. Latency also depends on the host and service placement.

## Tests

```bash
python -m unittest discover -s temporal_ann/tests -v
```

The tests cover time boundaries, ties, window reproducibility, sparse result sets, and metric accounting.

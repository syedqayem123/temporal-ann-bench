from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter_ns
import platform

import numpy as np

from temporal_ann.app.data import Dataset, Query, make_workload
from temporal_ann.app.databases import open_milvus, open_pgvector, open_pinecone
from temporal_ann.app.local import BucketHNSW, Exact, GlobalHNSW, GraphSettings, SearchIndex

LOCAL_METHODS = ("exact", "hnsw-post", "hnsw-filter", "hnsw-buckets")
METHODS = LOCAL_METHODS + ("pgvector", "pgvector-iterative", "milvus", "pinecone")
LABELS = {
    "exact": "Exact scan",
    "hnsw-post": "HNSW post-filter",
    "hnsw-filter": "HNSW filter callback",
    "hnsw-buckets": "Time-bucketed HNSW",
    "pgvector": "pgvector HNSW",
    "pgvector-iterative": "pgvector HNSW iterative",
    "milvus": "Milvus Lite HNSW",
    "pinecone": "Pinecone filtered ANN",
}


@dataclass(frozen=True)
class Settings:
    rows: int
    dimensions: int
    days: int
    queries: int
    windows: list[float]
    drifts: list[float]
    k: int
    overfetch: int
    bucket_hours: int
    graph: GraphSettings
    methods: list[str]


def open_backend(method: str, dataset: Dataset, settings: Settings):
    graph = settings.graph
    if method == "exact":
        return nullcontext(Exact(dataset))
    if method == "hnsw-post":
        return nullcontext(GlobalHNSW(dataset, graph, settings.overfetch))
    if method == "hnsw-filter":
        return nullcontext(GlobalHNSW(dataset, graph, None))
    if method == "hnsw-buckets":
        return nullcontext(BucketHNSW(dataset, graph, settings.bucket_hours * 3600))
    if method in ("pgvector", "pgvector-iterative"):
        mode = "strict_order" if method == "pgvector-iterative" else "off"
        return open_pgvector(dataset, graph, settings.k, mode)
    if method == "milvus":
        return open_milvus(dataset, graph)
    if method == "pinecone":
        return open_pinecone(dataset, settings.k)
    raise ValueError(f"Unknown backend {method!r}.")


def measure(index: SearchIndex, dataset: Dataset, queries: list[Query], gold: list[set[int]], k: int) -> dict:
    for query in queries[:3]:
        index.search(query, k)
    latency_ms, recalls, fills, selectivities = [], [], [], []
    violations = short_queries = empty_windows = 0
    for query, expected in zip(queries, gold, strict=True):
        start = perf_counter_ns()
        found = index.search(query, k)
        latency_ms.append((perf_counter_ns() - start) / 1_000_000)

        lower, upper = dataset.bounds(query.start, query.end)
        selectivities.append((upper - lower) / len(dataset.vectors))
        eligible = {int(label) for label in found if lower <= label < upper}
        violations += sum(1 for label in found if not lower <= label < upper)
        if not expected:
            empty_windows += 1
            continue
        limit = len(expected)
        recalls.append(len(eligible & expected) / limit)
        fills.append(min(len(eligible), limit) / limit)
        short_queries += len(eligible) < limit

    return {
        "queries": len(queries),
        "mean_selectivity": float(np.mean(selectivities)),
        "recall_at_k": float(np.mean(recalls)) if recalls else None,
        "fill_rate": float(np.mean(fills)) if fills else None,
        "short_queries": short_queries,
        "empty_windows": empty_windows,
        "filter_violations": violations,
        "p50_ms": float(np.percentile(latency_ms, 50)),
        "p95_ms": float(np.percentile(latency_ms, 95)),
    }


def run(settings: Settings, progress=None) -> dict:
    records = []
    for drift in settings.drifts:
        dataset, groups = make_workload(
            settings.rows, settings.dimensions, settings.days * 86400, settings.queries,
            settings.windows, drift, settings.graph.seed,
        )
        exact = Exact(dataset)
        gold = [[set(exact.search(query, settings.k).tolist()) for query in queries] for queries in groups]
        # One index setup per method and dataset, shared by all window widths.
        for method in settings.methods:
            if progress is not None:
                progress(f"Drift {drift:g} · {LABELS[method]}")
            start = perf_counter_ns()
            with open_backend(method, dataset, settings) as index:
                setup_ms = (perf_counter_ns() - start) / 1_000_000
                for width, queries, expected in zip(settings.windows, groups, gold, strict=True):
                    records.append({
                        "method": method,
                        "label": LABELS[method],
                        "drift": drift,
                        "window_fraction": width,
                        "setup_ms": setup_ms,
                        "details": getattr(index, "details", {}),
                        **measure(index, dataset, queries, expected, settings.k),
                    })

    versions = {}
    for package in ("numpy", "hnswlib", "psycopg", "pymilvus", "milvus-lite", "pinecone"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "system": platform.platform(), "packages": versions},
        "settings": asdict(settings),
        "results": records,
    }

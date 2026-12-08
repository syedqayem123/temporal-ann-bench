from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Callable, Protocol

import hnswlib
import numpy as np

from temporal_ann.app.data import Dataset, Ids, Query, Vector


class SearchIndex(Protocol):
    def search(self, query: Query, k: int) -> Ids: ...


@dataclass(frozen=True)
class GraphSettings:
    m: int = 16
    ef_construction: int = 100
    ef_search: int = 64
    seed: int = 42


def rank(dataset: Dataset, ids: Ids, vector: Vector, k: int) -> Ids:
    """Return the nearest candidates by squared L2, breaking ties by ID."""
    if len(ids) == 0:
        return ids
    delta = dataset.vectors[ids] - vector
    squared = np.einsum("ij,ij->i", delta, delta)
    if len(ids) > k:
        cutoff = np.partition(squared, k - 1)[k - 1]
        closer = np.flatnonzero(squared < cutoff)
        tied = np.flatnonzero(squared == cutoff)
        # Callers pass IDs in ascending order so ties at the boundary are stable.
        take = np.concatenate((closer, tied[: k - len(closer)]))
        ids, squared = ids[take], squared[take]
    return ids[np.lexsort((ids, squared))]


class Exact:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def search(self, query: Query, k: int) -> Ids:
        lower, upper = self.dataset.bounds(query.start, query.end)
        return rank(self.dataset, np.arange(lower, upper, dtype=np.int64), query.vector, k)


def build_graph(vectors: Vector, first_id: int, settings: GraphSettings) -> hnswlib.Index:
    graph = hnswlib.Index(space="l2", dim=vectors.shape[1])
    graph.init_index(
        max_elements=len(vectors),
        M=settings.m,
        ef_construction=settings.ef_construction,
        random_seed=settings.seed,
    )
    graph.add_items(vectors, np.arange(first_id, first_id + len(vectors)), num_threads=1)
    graph.set_ef(settings.ef_search)
    return graph


def graph_search(
    graph: hnswlib.Index, vector: Vector, limit: int, eligible: Callable[[int], bool] | None = None,
) -> Ids:
    # hnswlib raises instead of returning a short list if the graph cannot
    # reach enough matching labels. Retry with a smaller result target.
    while limit:
        try:
            ids, _ = graph.knn_query(vector, k=limit, num_threads=1, filter=eligible)
            return ids[0].astype(np.int64, copy=False)
        except RuntimeError as error:
            if "contiguous 2D array" not in str(error):
                raise
            limit //= 2
    return np.empty(0, dtype=np.int64)


class GlobalHNSW:
    def __init__(self, dataset: Dataset, settings: GraphSettings, overfetch: int | None):
        self.dataset = dataset
        self.overfetch = overfetch
        self.graph = build_graph(dataset.vectors, 0, settings)

    def search(self, query: Query, k: int) -> Ids:
        lower, upper = self.dataset.bounds(query.start, query.end)
        if lower == upper:
            return np.empty(0, dtype=np.int64)
        if self.overfetch is not None:
            candidates = min(k * self.overfetch, len(self.dataset.vectors))
            ids = graph_search(self.graph, query.vector, candidates)
            return ids[(lower <= ids) & (ids < upper)][:k]

        def eligible(label: int) -> bool:
            return lower <= label < upper

        return graph_search(self.graph, query.vector, min(k, upper - lower), eligible)


@dataclass(frozen=True)
class Bucket:
    start: int
    end: int
    lower: int
    upper: int
    graph: hnswlib.Index


class BucketHNSW:
    def __init__(self, dataset: Dataset, settings: GraphSettings, bucket_seconds: int):
        self.dataset = dataset
        bucket_numbers = dataset.timestamps // bucket_seconds
        offsets = np.r_[0, np.flatnonzero(np.diff(bucket_numbers)) + 1, len(bucket_numbers)]
        self.buckets = []
        for lower, upper in zip(offsets[:-1], offsets[1:], strict=True):
            start = int(bucket_numbers[lower]) * bucket_seconds
            graph = build_graph(dataset.vectors[lower:upper], int(lower), settings)
            self.buckets.append(Bucket(start, start + bucket_seconds, int(lower), int(upper), graph))
        self.starts = [bucket.start for bucket in self.buckets]
        self.ends = [bucket.end for bucket in self.buckets]

    def search(self, query: Query, k: int) -> Ids:
        candidates = []
        first = bisect_right(self.ends, query.start)
        stop = bisect_left(self.starts, query.end)
        lower, upper = self.dataset.bounds(query.start, query.end)
        for bucket in self.buckets[first:stop]:
            if lower <= bucket.lower and bucket.upper <= upper:
                limit = min(k, bucket.upper - bucket.lower)
                candidates.append(graph_search(bucket.graph, query.vector, limit))
            else:
                ids = np.arange(max(lower, bucket.lower), min(upper, bucket.upper), dtype=np.int64)
                candidates.append(rank(self.dataset, ids, query.vector, k))
        if not candidates:
            return np.empty(0, dtype=np.int64)
        return rank(self.dataset, np.sort(np.concatenate(candidates)), query.vector, k)

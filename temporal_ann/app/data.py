from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]
Ids = NDArray[np.int64]


@dataclass(frozen=True)
class Dataset:
    # The row position is the ID. Timestamps are in ascending order.
    vectors: Vector
    timestamps: Ids

    def bounds(self, start: int, end: int) -> tuple[int, int]:
        lower, upper = self.timestamps.searchsorted([start, end], side="left")
        return int(lower), int(upper)


@dataclass(frozen=True)
class Query:
    vector: Vector
    start: int
    end: int


def make_workload(
    rows: int,
    dimensions: int,
    duration: int,
    query_count: int,
    window_fractions: list[float],
    drift: float,
    seed: int,
) -> tuple[Dataset, list[list[Query]]]:
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.integers(0, duration, size=rows, dtype=np.int64))

    # Topics repeat across epochs. Drift controls how far their centers move.
    topics, epochs = 8, 12
    base = rng.standard_normal((topics, dimensions), dtype=np.float32)
    offsets = rng.standard_normal((epochs, topics, dimensions), dtype=np.float32)

    def sample(times: Ids) -> Vector:
        epoch = times * epochs // duration
        topic = rng.integers(topics, size=len(times))
        noise = rng.standard_normal((len(times), dimensions), dtype=np.float32)
        return base[topic] + np.float32(drift) * offsets[epoch, topic] + np.float32(0.45) * noise

    dataset = Dataset(sample(timestamps), timestamps)
    centers = rng.integers(0, duration, size=query_count, dtype=np.int64)
    query_vectors = sample(centers)
    groups = []
    for fraction in window_fractions:
        width = max(1, round(duration * fraction))
        starts = (centers - width // 2).clip(0, duration - width)
        groups.append([
            Query(vector, int(start), int(start) + width)
            for vector, start in zip(query_vectors, starts, strict=True)
        ])
    return dataset, groups

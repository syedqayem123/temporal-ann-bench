import math
import unittest

import numpy as np

from temporal_ann.app.data import Dataset, Query, make_workload
from temporal_ann.app.local import BucketHNSW, Exact, GlobalHNSW, GraphSettings
from temporal_ann.benchmarks.runner import measure


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.dataset = Dataset(
            np.array([[5], [3], [1], [2], [0], [8]], dtype=np.float32),
            np.array([2, 9, 10, 10, 20, 33], dtype=np.int64),
        )
        self.vector = np.array([0], dtype=np.float32)

    def test_exact_and_bucketed_search_at_boundaries(self):
        for index in [Exact(self.dataset), BucketHNSW(self.dataset, GraphSettings(), 10)]:
            for start, end, expected in [
                (9, 20, [2, 3, 1]), (10, 20, [2, 3]), (20, 33, [4]),
                (2, 34, [4, 2, 3]), (21, 32, []), (100, 110, []),
            ]:
                with self.subTest(method=type(index).__name__, start=start, end=end):
                    self.assertEqual(index.search(Query(self.vector, start, end), 3).tolist(), expected)

    def test_filtered_graph_handles_windows_with_fewer_than_k(self):
        index = GlobalHNSW(self.dataset, GraphSettings(), overfetch=None)
        self.assertEqual(index.search(Query(self.vector, 10, 20), 5).tolist(), [2, 3])
        self.assertEqual(index.search(Query(self.vector, 11, 20), 5).tolist(), [])

    def test_fixed_post_filter_budget_can_return_no_hits(self):
        index = GlobalHNSW(self.dataset, GraphSettings(), overfetch=1)
        self.assertEqual(index.search(Query(self.vector, 10, 20), 1).tolist(), [])

    def test_exact_ties_at_top_k_use_ascending_id(self):
        dataset = Dataset(np.array([[-1], [1], [1]], dtype=np.float32), np.array([1, 2, 3]))
        self.assertEqual(Exact(dataset).search(Query(self.vector, 1, 4), 2).tolist(), [0, 1])

    def test_quality_uses_number_of_available_neighbors_and_tracks_violations(self):
        class FixedResults:
            def search(self, query, k):
                return np.array([2, 4])

        queries = [Query(self.vector, 10, 20), Query(self.vector, 11, 20)]
        result = measure(FixedResults(), self.dataset, queries, [{2, 3}, set()], k=5)
        self.assertEqual(result["recall_at_k"], 0.5)
        self.assertEqual(result["fill_rate"], 0.5)
        self.assertEqual(result["short_queries"], 1)
        self.assertEqual(result["filter_violations"], 3)
        self.assertEqual(result["empty_windows"], 1)
        self.assertTrue(math.isfinite(result["p95_ms"]))

    def test_workload_reuses_queries_across_windows_and_preserves_seed(self):
        workload = (100, 8, 900, 4, [0.01, 1], 0.9, 42)
        dataset, groups = make_workload(*workload)
        repeat, _ = make_workload(*workload)
        np.testing.assert_array_equal(dataset.vectors, repeat.vectors)
        for narrow, full in zip(*groups, strict=True):
            np.testing.assert_array_equal(narrow.vector, full.vector)
            self.assertEqual(narrow.end - narrow.start, 9)
            self.assertEqual((full.start, full.end), (0, 900))


if __name__ == "__main__":
    unittest.main()

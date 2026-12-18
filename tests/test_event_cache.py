"""In-memory event cache: reuse, invalidation, eviction and unchanged results."""

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from ultracold_analyst import txy692


class EventCacheTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(prefix="event-cache-")
        self.root = Path(self._temporary.name)
        rng = np.random.default_rng(12)
        for shot in range(4):
            events = np.column_stack((np.sort(rng.uniform(0.25, 0.35, 300)),
                                      rng.normal(0, 4e-3, 300), rng.normal(0, 4e-3, 300)))
            np.savetxt(self.root / f"shot_{shot}.txt", events, delimiter=",")

    def tearDown(self):
        self._temporary.cleanup()

    def test_reuse_invalidation_and_read_only_arrays(self):
        cache = txy692.EventCache()
        load = lambda: cache.load("shot_0.txt", path=self.root, delimiter=",", order_list=[0, 1, 2])
        first = load()
        self.assertIs(load(), first)
        self.assertEqual((cache.hits, cache.misses), (1, 1))
        with self.assertRaises(ValueError):
            first[0, 0] = 1.0
        # A rewritten file (new size and mtime) is read again.
        time.sleep(0.01)
        np.savetxt(self.root / "shot_0.txt", np.array([[0.3, 0.0, 0.0]]), delimiter=",")
        os.utime(self.root / "shot_0.txt", None)
        self.assertEqual(load().shape, (1, 3))
        # Another column order is a different entry.
        swapped = cache.load("shot_1.txt", path=self.root, delimiter=",", order_list=[0, 2, 1])
        plain = cache.load("shot_1.txt", path=self.root, delimiter=",", order_list=[0, 1, 2])
        np.testing.assert_array_equal(swapped[:, 1], plain[:, 2])

    def test_least_recently_used_entries_are_evicted(self):
        one_file = txy692.load_event_file("shot_0.txt", path=self.root, delimiter=",", order_list=[0, 1, 2])
        cache = txy692.EventCache(max_bytes=2 * one_file.nbytes + 1)
        for shot in (0, 1, 0, 2):
            cache.load(f"shot_{shot}.txt", path=self.root, delimiter=",", order_list=[0, 1, 2])
        self.assertLessEqual(cache.bytes, cache.max_bytes)
        cached = {Path(key[0]).name for key in cache._entries}
        self.assertEqual(cached, {"shot_0.txt", "shot_2.txt"})

    def test_cached_runs_equal_uncached_runs(self):
        with mock.patch.object(txy692, "EVENT_CACHE", txy692.EventCache()):
            for cached in (False, True):
                xy = txy692.XYProcessor_t(str(self.root), [0.25, 0.35], [-0.02, 0.02], [-0.02, 0.02],
                                          [20, 20], 30, rotation_deg=11.0)
                xy.use_event_cache = cached
                g2 = txy692.G2Processor_t([2e-3, 2e-3, 2e-3], str(self.root), 6, [0.25, 0.35], 1.0, 0.0, 0,
                                          x_range=[-0.02, 0.02], y_range=[-0.02, 0.02])
                g2.use_event_cache = cached
                results = (xy.run(), g2.run(), xy.run())  # the second XY run is served from the cache
                if not cached:
                    reference = results
            self.assertGreater(txy692.EVENT_CACHE.hits, 0)
        for got, expected in zip(results, reference):
            for a, b in zip(got, expected):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
    unittest.main()

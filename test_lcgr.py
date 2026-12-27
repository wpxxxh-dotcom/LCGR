"""Regression tests for LCGR on synthetic telemetry."""

import unittest

import numpy as np

from example import sample
from lcgr import align_auxiliary, reconstruct_window


class TestLCGR(unittest.TestCase):
    def setUp(self):
        self.t, self.x, self.y, self.a, self.b = sample()
        self.h = (self.t >= self.a) & (self.t < self.b)

    def test_example_and_mask(self):
        t, h = self.t, self.h
        truth_free = reconstruct_window(t[~h], self.y[~h], t, self.x, self.a, self.b)
        changed = self.y.copy()
        changed[h] = 1e9
        second = reconstruct_window(t, changed, t, self.x, self.a, self.b)
        np.testing.assert_array_equal(truth_free.values, second.values)
        rmse = np.sqrt(np.mean((truth_free.values - self.y[h]) ** 2))
        self.assertAlmostEqual(rmse, 0.02671766, places=7)

    def test_constant_target(self):
        r = reconstruct_window(
            self.t, np.full(len(self.t), 0.1), self.t, self.x, self.a, self.b
        )
        self.assertEqual(r.diagnostics["n_iter"], 0)
        self.assertTrue(r.diagnostics["analytic_constant_target"])
        np.testing.assert_array_equal(r.values, np.full(24, 0.1))

    def test_product_mask_and_short_gap(self):
        valid = np.ones(len(self.t), bool)
        valid[[20, 80, 100]] = False
        self.x[[20, 35, 52, 53], 1] = np.nan
        r = reconstruct_window(
            self.t[valid],
            self.y[valid],
            self.t,
            self.x,
            self.a,
            self.a + 900,
            observed_target=valid,
        )
        self.assertEqual(r.diagnostics["support_size"], 123)
        np.testing.assert_array_equal(r.times, [self.a, self.a + 600])
        self.assertTrue(np.isfinite(r.values).all())

    def test_masked_endpoint_never_leaks(self):
        valid = np.ones(len(self.t), bool)
        valid[76] = False

        def query(t, y):
            return reconstruct_window(
                t,
                y,
                self.t,
                self.x,
                self.a,
                self.b,
                [self.b - 300],
                observed_target=valid,
            ).values

        expected = query(self.t[valid], self.y[valid])
        for dummy in [np.nan, 9999.0]:
            y = self.y.copy()
            y[76] = dummy
            np.testing.assert_array_equal(expected, query(self.t, y))

    def test_history_and_endpoints(self):
        days = 86400
        times = np.r_[self.a - np.array([49, 48, 4, 3]) * days, self.t]
        vals = np.r_[-100.0, -25.0, 25.0, 100.0, self.y]
        r = reconstruct_window(
            times, vals, self.t, self.x, self.a, self.b, [self.a + 300, self.b - 300]
        )
        self.assertEqual(r.diagnostics["history_count"], 2)
        np.testing.assert_allclose(
            r.values, [r.grid_values[:2].mean(), (r.grid_values[-1] + self.y[76]) / 2]
        )
        no_history = reconstruct_window(self.t, self.y, self.t, self.x, self.a, self.b)
        np.testing.assert_array_equal(
            r.diagnostics["coefficients"], no_history.diagnostics["coefficients"]
        )

    def test_clipping(self):
        self.x[self.h, 0] = 1.0e4
        r = reconstruct_window(self.t, self.y, self.t, self.x, self.a, self.b)
        flank = np.r_[self.y[40:52], self.y[76:88]]
        upper = min(self.y[~self.h].max(), flank.max() + 3 * flank.std())
        np.testing.assert_allclose(r.values, upper)

    def test_alignment(self):
        x = align_auxiliary([0.3, 4.9, 10.4], [0, 8, 2], [0, 2, 6, 9])
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(x, [0, 4, 6, 3])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            reconstruct_window(self.t, self.y, self.t, self.x, self.a, self.b, [self.b])
        with self.assertRaises(ValueError):
            reconstruct_window(
                self.t,
                self.y,
                self.t,
                self.x,
                self.a,
                self.b,
                observed_target=np.zeros(len(self.t), dtype=bool),
            )


if __name__ == "__main__":
    unittest.main()

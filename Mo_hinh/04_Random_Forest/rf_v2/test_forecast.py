"""Kiểm tra dự báo từng giờ trên chuỗi giả, không cần dữ liệu taxi."""
import unittest

import numpy as np
import pandas as pd

from importlib import import_module
rf = import_module("Mo_hinh.04_Random_Forest.rf_v2.train_random_forest")


def make_panel(counts):
    # 168 giờ đầu làm lịch sử trước mẫu đầu tiên. Chuỗi đi qua ngày đổi giờ.
    n = len(counts) - 168
    t = pd.date_range("2023-03-01", periods=n, freq="h", tz="America/New_York")
    blocks = [np.tile(np.eye(10), (n, 1))]
    for values, size in [(t.hour, 24), (t.dayofweek, 7), ((t.dayofweek >= 5).astype(int), 2)]:
        blocks.append(np.repeat(np.eye(size)[values], 10, axis=0))
    for k in (1, 2, 24, 168):
        blocks.append(counts[168-k:-k].ravel())
    means = pd.DataFrame(counts).rolling(24).mean().to_numpy()
    blocks.append(means[167:-1].ravel())
    return np.column_stack(blocks)


class TestHourlyForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = np.random.default_rng(42).poisson(8, (168 + 24 * 24, 10))
        cls.X = make_panel(cls.counts)
        cls.end = 24 * 14 * 10
        cls.future = cls.X[cls.end:]
        cls.model = rf.SeasonalForest(n_estimators=8, n_jobs=1)
        cls.model.fit(cls.X[:cls.end], cls.counts[168:].ravel()[:cls.end])

    def test_no_future_counts(self):
        # Thay đổi luôn số lượt thực của chính giờ đang dự báo.
        hour = 24 * 18
        changed = self.counts.copy()
        changed[168 + hour:] += 100
        stop = (hour + 1) * 10
        first = rf.features(self.X, .25, 84, .5, .1)
        second = rf.features(make_panel(changed), .25, 84, .5, .1)
        for x, y in zip(first, second):
            np.testing.assert_array_equal(x[:stop], y[:stop])
        self.assertFalse(np.array_equal(first[0][stop:], second[0][stop:]))

    def test_prefix_and_repeated_prediction(self):
        full = self.model.predict(self.future)
        self.assertTrue(np.isfinite(full).all() and (full >= 0).all())
        for n in (10, 360, 1680):
            np.testing.assert_array_equal(self.model.predict(self.future[:n]), full[:n])
        np.testing.assert_array_equal(self.model.predict(self.future), full)

    def test_invalid_order_and_missing_history(self):
        swapped = self.future.copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        for rows in [swapped, self.future[:-1], self.future[10:], self.future[1680:]]:
            with self.subTest(size=len(rows)), self.assertRaises(ValueError):
                self.model.predict(rows)

    def test_dst_skips_missing_hour(self):
        # 03h ngày 19/03 phải tra đúng 03h ngày 12/03 dù đã đổi giờ.
        h, d, lags = rf.unpack(self.X)
        typical, _ = rf.seasonal_profile(h, d, lags, pool=0, days=7)
        times = pd.date_range("2023-03-01", periods=len(h), freq="h", tz="America/New_York")
        for timestamp in ("2023-03-12 03:00", "2023-03-19 03:00"):
            pos = times.get_loc(timestamp)
            prev = times.get_loc(times[pos] - pd.DateOffset(days=7))
            np.testing.assert_array_equal(typical[pos], self.counts[168 + prev])


if __name__ == "__main__":
    unittest.main()

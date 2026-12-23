"""Kiểm tra dự báo từng giờ trên chuỗi giả, không cần dữ liệu taxi."""
import unittest
import contextlib
import io
import subprocess
import sys
import runpy
import types
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np
import pandas as pd

from importlib import import_module
rf = import_module("Mo_hinh.04_Random_Forest.rf_v2.train_random_forest")
report = import_module("Mo_hinh.04_Random_Forest.rf_v2.report_by_zone")


class TestForestCLI(unittest.TestCase):
    def test_valid_cli_delegates_to_shared_training(self):
        entry = rf.__file__
        delegate = Mock()
        with patch.dict(sys.modules, {"training": types.SimpleNamespace(main=delegate)}), \
                patch.object(sys, "argv", [entry, "--service", "green", "--feature-group=F1", "--smoke"]), \
                patch.object(sys, "path", sys.path.copy()):
            runpy.run_path(entry, run_name="__main__")
        delegate.assert_called_once()
        args = delegate.call_args.args
        self.assertEqual(args[:2], ("random_forest", "tree"))
        self.assertIsInstance(args[2], rf.SeasonalForest)
        self.assertEqual(args[3:5], (rf.PARAM_GRID, rf.SMOKE_GRID))

    def test_supported_options_and_defaults(self):
        self.assertEqual(rf.parse_args([]).feature_group, "F1")
        args = rf.parse_args(["--service", "green", "--feature-group=F1", "--smoke"])
        self.assertEqual(args.service, "green")
        self.assertTrue(args.smoke)

    def test_reject_unsupported_groups_before_training(self):
        # Lỗi phải đến từ parser RF, trước cả khi import bộ huấn luyện chung.
        script = str(Path(rf.__file__).resolve())
        for value in ["F0", "F_lag"]:
            for option in [["--feature-group", value], ["--feature-group=" + value]]:
                with self.subTest(option=option):
                    result = subprocess.run([sys.executable, "-B", "-X", "utf8", script, *option],
                                            capture_output=True, text=True, encoding="utf8")
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("invalid choice", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_help_shows_only_supported_group(self):
        with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as exit:
            rf.parse_args(["--help"])
        self.assertEqual(exit.exception.code, 0)
        self.assertIn("--feature-group {F1}", output.getvalue())


class TestZoneReport(unittest.TestCase):
    def fixture(self):
        keys = pd.DataFrame(dict(service_type=["green"] * 4, zone_id=[7, 74, 7, 74],
                                target_hour=pd.date_range("2023-06-01", periods=2, freq="h",
                                                          tz="America/New_York").repeat(2)))
        actual = np.array([1., 10., 3., 14.])
        pred = np.array([2., 12., 2., 12.])
        table = report.evaluation.make_prediction_table(
            keys, actual, pred, "random_forest_v2", "test", report.RUN)
        return table, keys.assign(pickup_count=actual, lag_168=[1., 8., 1., 10.])

    def test_group_metrics_and_pooled_r2_are_distinct(self):
        table, reference = self.fixture()
        rows, summary = report.summarize("green", "test", table, reference)
        self.assertEqual([r["n_samples"] for r in rows], [2, 2])
        np.testing.assert_allclose([r["MAE"] for r in rows], [1., 2.])
        np.testing.assert_allclose([r["R2"] for r in rows], [0., 0.])
        np.testing.assert_allclose([r["WAPE_pct"] for r in rows], [50., 100 * 4 / 24])
        self.assertEqual(summary["R2_zone_mean"], 0.)
        self.assertGreater(summary["R2"], .8)

    def test_degenerate_targets_have_explicit_undefined_metrics(self):
        table, _ = self.fixture()
        zero = table.iloc[:2].copy()
        zero["y_true"] = 0.
        zero["y_pred"] = 0.
        result = report.stats(zero, np.zeros(2))
        self.assertTrue(np.isnan(result["R2"]))
        self.assertTrue(np.isnan(result["WAPE_pct"]))
        self.assertTrue(np.isnan(result["MAE_reduction_pct"]))
        result = report.stats(zero.assign(y_true=2., y_pred=2.), np.ones(2))
        self.assertTrue(np.isnan(result["R2"]))
        self.assertEqual(result["WAPE_pct"], 0.)

    def test_misaligned_labels_keys_or_split_are_rejected(self):
        table, reference = self.fixture()
        bad_label = reference.copy()
        bad_label.loc[0, "pickup_count"] += 1
        for ref in [reference.iloc[::-1].reset_index(drop=True), bad_label]:
            with self.assertRaises((ValueError, AssertionError)):
                report.summarize("green", "test", table, ref)
        with self.assertRaises(ValueError):
            report.summarize("green", "validation", table, reference)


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

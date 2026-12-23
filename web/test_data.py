"""Run with python -B -m unittest discover -s web -v from the repository."""
import json
import unittest
from unittest.mock import patch

import pandas as pd

import data


class AdapterTests(unittest.TestCase):
    def test_all_real_slices(self):
        for service in ("yellow", "green"):
            for month, days in ((5, 31), (6, 30)):
                with self.subTest(service=service, month=month):
                    result = data.load(service, month)
                    self.assertEqual(len(result["zones"]), 10)
                    self.assertEqual(len(result["actual"]), days * 240)
                    self.assertEqual(len(result["baseline"]), days * 240)
                    self.assertEqual(set(result["predictions"]), {"rf"})
                    for values in result["predictions"].values():
                        self.assertEqual(len(values), days * 240)
                    json.dumps(result, allow_nan=False)

    def test_reference_june(self):
        for service, total, mae, base_mae, zeros in (
            ("yellow", 1284758, 19.75330258, 34.03194444, 48),
            ("green", 41641, 1.73849494, 2.48902778, 1476),
        ):
            d = data.load(service, 6)
            self.assertEqual(sum(d["actual"]), total)
            self.assertEqual(d["actual"].count(0), zeros)
            errors = [abs(a-b) for a, b in zip(d["actual"], d["predictions"]["rf"], strict=True)]
            self.assertAlmostEqual(sum(errors) / 7200, mae)
            base_errors = [abs(a-b) for a, b in zip(d["actual"], d["baseline"], strict=True)]
            self.assertAlmostEqual(sum(base_errors) / 7200, base_mae)

    def test_scope_whitelist(self):
        for pair in (("yellow", 7), ("../", 5)):
            with self.assertRaises(ValueError):
                data.load(*pair)

    def test_unavailable_truth_blocks_scope(self):
        with patch.object(pd, "read_parquet", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(data.DataError, "yellow_test.parquet"):
                data.load("yellow", 6)

    def test_reject_corrupt_model_in_isolation(self):
        original = pd.read_parquet
        selected = data.sources("green", 5)["rf"]

        def altered(path):
            if path != data.ROOT / selected:
                return original(path)
            if case == "missing":
                raise FileNotFoundError
            df = original(path)
            if case == "duplicate":
                df.iloc[0] = df.iloc[1]
            if case == "partial":
                return df.iloc[1:]
            if case == "nonfinite":
                df.loc[df.index[0], "y_pred"] = float("nan")
            if case == "label":
                df.loc[df.index[0], "y_true"] += 1
            if case == "metric":
                df["y_pred"] += 1
                df["error"] += 1
            return df

        for case in ("missing", "duplicate", "partial", "nonfinite", "label", "metric"):
            with self.subTest(case=case), patch.object(pd, "read_parquet", side_effect=altered):
                with self.assertRaises(data.DataError) as failure:
                    data.load("green", 5)
                if case == "metric":
                    self.assertIn("validation_metrics.json", str(failure.exception))

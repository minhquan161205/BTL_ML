"""Offline replay and rejected-input tests for the web adapter only."""
from datetime import timedelta
import unittest
from unittest.mock import patch

import numpy as np

from data import DataError, load
import forecast


class ForecastTests(unittest.TestCase):
    def test_replay_both_months_and_services(self):
        for service in forecast.TRUSTED:
            with self.subTest(service=service):
                may, june = load(service, 5), load(service, 6)
                zones = may["zones"]
                counts = may["actual"] + june["actual"]
                start = forecast.START
                target = forecast.END_LOCAL - timedelta(hours=1)
                # Omit the final label. Every earlier row must use only preceding counts.
                history = {(start + timedelta(hours=i//10), zones[i%10]): n
                           for i, n in enumerate(counts[:-10])}
                frame = forecast.features(service, start, target, history, zones)
                model = forecast.frozen(service)
                pred = model.predict(frame)
                np.testing.assert_array_equal(pred, may["predictions"]["rf"] + june["predictions"]["rf"])
                np.testing.assert_array_equal(pred[:10], model.predict(frame.iloc[:10]))

    def test_csv_sample(self):
        for service in forecast.TRUSTED:
            result = forecast.predict(forecast.sample(service), service)
            self.assertEqual(result["target"], "2023-06-29T18:00:00-04:00")
            offset = (28 * 24 + 18) * 10
            self.assertEqual(result["predictions"], load(service, 6)["predictions"]["rf"][offset:offset+10])

    def test_bad_csv_never_calls_model(self):
        rows = forecast.sample("green").splitlines()
        invalid = [b"", b"\xff", b"\n".join(rows[:-1]), b"\n".join(rows[:-1]+[rows[1]]),
                   b"\n".join(rows).replace(b"-04:00", b"-05:00", 1),
                   b"\n".join(rows).replace(b"green,", b"yellow,", 1),
                   b"\n".join(rows).replace(b"-04:00,7,", b"-04:00,999,", 1),
                   b"\n".join(rows).replace(b"2023-06-22", b"2023-06-19"),
                   b"\n".join(rows[:-1]+[rows[-1].rsplit(b",",1)[0]+b",-1"])]
        with patch.object(forecast, "frozen") as model:
            for payload in invalid:
                with self.assertRaises(DataError):
                    forecast.predict(payload, "green")
            model.assert_not_called()

    def test_new_hour_and_gap(self):
        zones = forecast.zones_for("yellow")
        def payload(date):
            rows = [",".join(forecast.COLUMNS)]
            rows.extend(f"yellow,{date},{z},5" for z in zones)
            return "\n".join(rows).encode()
        result = forecast.predict(payload("2023-07-01T00:00:00-04:00"), "yellow")
        self.assertEqual(result["target"], "2023-07-01T01:00:00-04:00")
        self.assertEqual(result["last"], [5]*10)
        for date in ("2023-07-01T01:00:00-04:00", "2023-04-30T23:00:00-04:00",
                     "2024-11-03T01:00:00-05:00"):
            with self.assertRaises(DataError):
                forecast.predict(payload(date), "yellow")

    def test_model_pin(self):
        with patch("pathlib.Path.read_bytes", return_value=b"invalid"), patch("joblib.load") as loader:
            with self.assertRaises(DataError):
                forecast.frozen("yellow")
            loader.assert_not_called()

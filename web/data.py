"""Read-only adapter for the 2023 validation and test artifacts."""
import calendar
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = Path("Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua")
RF = Path("Mo_hinh/04_Random_Forest/rf_v2/Ket_qua")
RUN = "20261214T104804Z_3d7f77ea"
KEY = ["target_hour", "zone_id"]
ZERO = "assumed_zero_source_complete"
INVALID = "Dữ liệu thiếu, trùng hoặc không khớp. Kiểm tra lại tệp nguồn."


class DataError(ValueError):
    pass


def require(ok):
    if not ok:
        raise DataError(INVALID)


def sources(service, month):
    if service not in ("yellow", "green") or month not in (5, 6):
        raise ValueError("Unsupported scope")
    test = month == 6
    part = "03_Test" if test else "02_Validation"
    split = "test" if test else "validation"
    run = RF / service.title() / RUN
    return {
        "actual": SHARED / service.title() / part / f"{service}_{split}.parquet",
        "rf": RF / "Test_thang_6" / f"{service}_test.parquet" if test else run / "validation_predictions.parquet",
    }


def metric_file(service, month):
    if month == 5:
        return RF / service.title() / RUN / "validation_metrics.json"
    return RF / "Test_thang_6/metrics.csv"


def check_metrics(path, service, errors):
    if path.suffix == ".json":
        row = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["service"] == service and r["split"] == "test"]
        require(len(rows) == 1)
        row = rows[0]
    require(int(row["n_samples"]) == len(errors))
    for key, result in (("MAE", np.abs(errors).mean()), ("RMSE", np.sqrt((errors**2).mean()))):
        require(math.isclose(result, float(row[key]), abs_tol=1e-9, rel_tol=1e-10))


def read_table(path, service, index):
    df = pd.read_parquet(path)
    require(len(df) == len(index) and df.service_type.eq(service).all())
    require(str(df.target_hour.dt.tz) == "America/New_York")
    df = df.set_index(KEY, verify_integrity=True).sort_index()
    require(df.index.equals(index))
    return df


def check_predictions(df, actual, month):
    name = "random_forest" if month == 5 else "random_forest_v2"
    split = "validation" if month == 5 else "test"
    require(df.model_name.eq(name).all() and df.split.eq(split).all())
    require(df.run_id.eq(RUN).all())
    require(np.array_equal(df.y_true, actual))
    pred = df.y_pred.to_numpy(dtype=float)
    require(np.isfinite(pred).all() and (pred >= 0).all())
    require(np.allclose(pred - actual, df.error, atol=1e-9, rtol=0))
    return pred


def message(exc):
    if isinstance(exc, FileNotFoundError):
        return "Không tìm thấy tệp. Kiểm tra đường dẫn hoặc khôi phục từ bản bàn giao."
    return INVALID


def load(service, month, root=ROOT):
    files = sources(service, month)
    days = calendar.monthrange(2023, month)[1]
    path = SHARED / "selected_zones.json"
    try:
        zones = json.loads((root / path).read_text(encoding="utf-8"))["services"][service]["selected_zone_ids"]
        require(len(zones) == len(set(zones)) == 10 and all(type(z) is int for z in zones))
        times = pd.date_range(f"2023-{month:02}-01", periods=days * 24, freq="h", tz="America/New_York")
        index = pd.MultiIndex.from_product([times, sorted(zones)], names=KEY)
        path = files["actual"]
        truth = read_table(root / path, service, index)
        actual = truth.pickup_count.to_numpy(dtype=float)
        lag = truth.lag_168.to_numpy(dtype=float)
        for values in (actual, lag):
            require(np.isfinite(values).all() and (values >= 0).all() and (values % 1 == 0).all())
        require(truth.quality_flag.isin([ZERO, "observed_pickups"]).all())
        require(np.array_equal(actual == 0, truth.quality_flag.eq(ZERO)))
        path = files["rf"]
        df = read_table(root / path, service, index)
        pred = check_predictions(df, actual, month)
        path = metric_file(service, month)
        check_metrics(root / path, service, pred - actual)
    except Exception as exc:
        raise DataError(f"{message(exc)} {path.as_posix()}") from exc

    return dict(zones=sorted(zones), days=days, actual=actual.astype(int).tolist(),
                baseline=lag.astype(int).tolist(),
                predictions={"rf": pred.tolist()}, runs={"rf": RUN}, sources={
                    "actual": [files["actual"].as_posix(), (SHARED / "selected_zones.json").as_posix()],
                    "rf": [files["rf"].as_posix(), path.as_posix()]})

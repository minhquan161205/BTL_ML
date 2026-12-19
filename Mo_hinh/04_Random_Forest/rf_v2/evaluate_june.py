"""Chấm lại RF V2 đã khóa trên tháng 6/2023. Chỉ dùng pipeline tin cậy của dự án."""
import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
step5 = import_module("Chuan_bi_chung.05_Chia_tap_va_tien_xu_ly.split_data")
evaluation = import_module("Chuan_bi_chung.06_Baseline_va_danh_gia.evaluation")
DATA = Path(step5.__file__).parent / "Ket_qua"
BASELINE = Path(evaluation.__file__).parent / "Ket_qua/selected_baseline.json"
RUN = "20261214T104804Z_3d7f77ea"
OUT = HERE / "Ket_qua/Test_thang_6"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_panel(keys, service, zones, start, end):
    hours = pd.date_range(start, end, inclusive="left", freq="h", tz="America/New_York")
    if (len(zones) != 10 or not keys.service_type.eq(service).all()
            or not pd.DatetimeIndex(keys.target_hour).equals(hours.repeat(10))
            or not np.array_equal(keys.zone_id, np.tile(zones, len(hours)))):
        raise ValueError(f"{service}: sai dịch vụ, khung giờ hoặc thứ tự vùng từ {start}")


def load_frozen(service):
    run = HERE / "Ket_qua" / service.title() / RUN
    manifest = read(run / "run_manifest.json")
    config = read(run / "run_configuration.json")
    for name, digest in config["code_sha256"].items():
        snapshot = run / "Ma_nguon_lan_chay" / Path(name.replace("\\", "/")).name
        if sha(snapshot) != digest:
            raise ValueError(f"Bản sao mã nguồn đã thay đổi: {snapshot}")
    best = read(run / "best_params.json")
    cv = pd.read_csv(run / "cv_results.csv")
    if (manifest["status"] != "completed" or manifest["smoke_only"]
            or manifest["run_id"] != RUN or manifest["service"] != service
            or manifest["feature_group"] != "F1" or not manifest["pipeline_reload_matches"]
            or manifest["best_params"] != best["params"] or len(cv) != 6
            or best["n_folds"] != 3 or best["n_candidates"] != len(cv)):
        raise ValueError(f"{service}: hồ sơ huấn luyện không hợp lệ")
    for rel, digest in manifest["source_sha256"].items():
        if sha(ROOT / rel.replace("\\", "/")) != digest:
            raise ValueError(f"Dữ liệu đã thay đổi: {rel}")
    if (sha(BASELINE) != manifest["baseline_sha256"]
            or read(BASELINE)["services"][service]["model_name"] != "lag_168"):
        raise ValueError("Baseline khác lần chọn trên validation")
    winner = cv.loc[cv.mean_cv_MAE.idxmin()]
    np.testing.assert_allclose(winner.mean_cv_MAE, best["best_cv_MAE"], rtol=1e-12)
    pipe = joblib.load(run / "pipeline.joblib")
    for key, value in best["params"].items():
        if pipe.get_params()[key] != value or winner["param_" + key] != value:
            raise ValueError(f"{service}: tham số không khớp CV: {key}")
    train, _, tk = step5.load_split(DATA / service.title() / "01_Train" / f"{service}_train.parquet")
    zones = np.sort(tk.zone_id.unique())
    check_panel(tk, service, zones, "2023-01-08", "2023-05-01")
    np.testing.assert_array_equal(pipe["model"].history_, pipe["preprocess"].transform(train))
    may, y, keys = step5.load_split(DATA / service.title() / "02_Validation" / f"{service}_validation.parquet")
    check_panel(keys, service, zones, "2023-05-01", "2023-06-01")
    saved = pd.read_parquet(run / "validation_predictions.parquet")
    evaluation.score_prediction_table(saved, reference_keys=keys.assign(pickup_count=y))
    pred = pipe.predict(may)
    np.testing.assert_array_equal(pred, saved.y_pred_raw)
    return pipe, zones, may, pred


def evaluate(service, frozen):
    pipe, zones, may, may_pred = frozen
    path = DATA / service.title() / "03_Test" / f"{service}_test.parquet"
    june, actual, keys = step5.load_split(path)
    check_panel(keys, service, zones, "2023-06-01", "2023-07-01")
    # Giữ đủ lịch sử ngay sau train. Kiểm tra dự báo trước và sau ranh giới tháng.
    panel = pd.concat([may, june], ignore_index=True)
    full = pipe.predict(panel)
    np.testing.assert_array_equal(full[:len(may)], may_pred)
    for end in (len(may) + 10, len(may) + 1680):
        np.testing.assert_array_equal(pipe.predict(panel.iloc[:end]), full[:end])
    table = evaluation.make_prediction_table(
        keys, actual, full[len(may):], "random_forest_v2", "test", RUN)
    table["lag_168"] = june.lag_168.to_numpy()
    scores = evaluation.score_prediction_table(table, keys.assign(pickup_count=actual))
    baseline = evaluation.regression_metrics(actual, table.lag_168)
    for metrics, pred in [(scores, table.y_pred), (baseline, table.lag_168)]:
        metrics["R2"] = r2_score(actual, pred)
        metrics["WAPE_pct"] = 100 * metrics["MAE"] / actual.mean()
    metrics = dict(service=service, split="test", **scores)
    for name in ("MAE", "RMSE", "R2", "WAPE_pct"):
        metrics["baseline_" + name] = baseline[name]
    for name in ("MAE", "RMSE"):
        metrics[name + "_reduction_pct"] = 100 * (1 - scores[name] / baseline[name])
    return table, metrics


def breakdown(service, table):
    # Các ngưỡng tứ phân vị chỉ dùng mô tả sai số sau chấm.
    p25, p75 = table.y_true.quantile([.25, .75])
    demand = np.select([table.y_true <= p25, table.y_true > p75], ["low", "high"], "medium")
    groups = {"zone": table.zone_id, "hour": table.target_hour.dt.hour, "demand": demand}
    for group, values in groups.items():
        for value, t in table.groupby(values):
            stats = evaluation.regression_metrics(t.y_true, t.y_pred)
            yield dict(service=service, group=group, value=value, **stats,
                       demand_min=t.y_true.min(), demand_max=t.y_true.max(),
                       baseline_MAE=(t.lag_168 - t.y_true).abs().mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="Thư mục mới hoặc kết quả cần kiểm tra")
    out = parser.parse_args().output
    frozen = {s: load_frozen(s) for s in ("yellow", "green")}
    tables, rows, details, hashes = {}, [], [], {}
    for service, model in frozen.items():
        table, metrics = evaluate(service, model)
        tables[service] = table
        rows.append(metrics)
        details.extend(breakdown(service, table))
        run = HERE / "Ket_qua" / service.title() / RUN
        files = [run / name for name in ("pipeline.joblib", "validation_predictions.parquet",
                                         "best_params.json", "cv_results.csv", "run_manifest.json")]
        files.append(DATA / service.title() / "03_Test" / f"{service}_test.parquet")
        hashes.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    summary, slices = pd.DataFrame(rows), pd.DataFrame(details)
    manifest = dict(status="completed", run_id=RUN, feature_group="F1", test_evaluated=True,
                    fit_period="2023-01..2023-04", refit=False, history_months=[5, 6],
                    scored_month=6, baseline="lag_168", validation_matches=True,
                    prefix_hours_checked=[1, 168], input_sha256=hashes)
    if out.exists():
        # Chạy lại chỉ đối chiếu kết quả, tránh ghi đè bộ đã bàn giao.
        if read(out / "manifest.json") != manifest:
            raise ValueError("Manifest không khớp")
        for s, table in tables.items():
            pd.testing.assert_frame_equal(table, pd.read_parquet(out / f"{s}_test.parquet"), check_exact=True)
        for name, frame in [("metrics", summary), ("errors", slices)]:
            saved = pd.read_csv(out / f"{name}.csv")
            if name == "errors":
                frame["value"] = frame.value.astype(str)
            pd.testing.assert_frame_equal(frame, saved, rtol=1e-12, atol=1e-12)
        print("PASS: verified both June results")
    else:
        out.mkdir(parents=True)
        for s, table in tables.items():
            table.to_parquet(out / f"{s}_test.parquet", index=False)
        summary.to_csv(out / "metrics.csv", index=False)
        slices.to_csv(out / "errors.csv", index=False)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

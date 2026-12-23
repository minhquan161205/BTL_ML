"""Mô tả dự báo RF V2 đã khóa theo vùng. Không fit hoặc lựa chọn mô hình."""
import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
evaluation = import_module("Chuan_bi_chung.06_Baseline_va_danh_gia.evaluation")
DATA = ROOT / "Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua"
RUN = "20261214T104804Z_3d7f77ea"
OUT = HERE / "Ket_qua/Danh_gia_theo_vung"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats(table, baseline):
    result = evaluation.regression_metrics(table.y_true, table.y_pred)
    y = table.y_true.to_numpy(dtype=float)
    error = table.y_pred.to_numpy(dtype=float) - y
    variance = np.square(y - y.mean()).sum()
    # Với target hằng hoặc tổng lượt bằng 0, ghi thiếu thay vì gán điểm hoàn hảo.
    result["R2"] = float(1 - np.square(error).sum() / variance) if variance > 0 else np.nan
    result["WAPE_pct"] = float(100 * np.abs(error).sum() / y.sum()) if y.sum() > 0 else np.nan
    ref = evaluation.regression_metrics(table.y_true, baseline)
    result["baseline_MAE"] = ref["MAE"]
    result["MAE_reduction_pct"] = 100 * (1 - result["MAE"] / ref["MAE"]) if ref["MAE"] > 0 else np.nan
    return result


def summarize(service, split, table, reference):
    # So cả nhãn và khóa trước khi ghép baseline theo vị trí.
    evaluation.score_prediction_table(table, reference_keys=reference)
    if not table.model_name.isin(["random_forest", "random_forest_v2"]).all():
        raise ValueError("Sai mô hình dự báo")
    if not table.split.eq(split).all() or not table.run_id.eq(RUN).all():
        raise ValueError("Sai split hoặc lượt huấn luyện")
    if not table.service_type.eq(service).all():
        raise ValueError("Sai dịch vụ")
    if not np.array_equal(reference.zone_id.unique(), np.sort(reference.zone_id.unique())):
        raise ValueError("Thứ tự vùng không hợp lệ")
    t = table.reset_index(drop=True).copy()
    t["baseline"] = reference.lag_168.to_numpy()
    rows = [dict(service=service, split=split, zone_id=int(zone),
                 **stats(group, group.baseline)) for zone, group in t.groupby("zone_id")]
    zones = pd.DataFrame(rows)
    pooled = stats(t, t.baseline)
    summary = dict(service=service, split=split, n_zones=len(zones), **pooled,
                   R2_zone_mean=zones.R2.mean(), R2_zones_defined=int(zones.R2.notna().sum()),
                   MAE_zone_mean=zones.MAE.mean())
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output
    sources = {}
    rows, summaries = [], []
    for service in ["yellow", "green"]:
        run = HERE / "Ket_qua" / service.title() / RUN
        for split, folder, prediction in [
            ("validation", "02_Validation", run / "validation_predictions.parquet"),
            ("test", "03_Test", HERE / "Ket_qua/Test_thang_6" / f"{service}_test.parquet"),
        ]:
            reference_path = DATA / service.title() / folder / f"{service}_{split}.parquet"
            table, reference = pd.read_parquet(prediction), pd.read_parquet(reference_path)
            group_rows, summary = summarize(service, split, table, reference)
            rows.extend(group_rows)
            summaries.append(summary)
            for path in [prediction, reference_path]:
                sources[path.relative_to(ROOT).as_posix()] = digest(path)
    frames = {"by_zone": pd.DataFrame(rows), "summary": pd.DataFrame(summaries)}
    provenance = dict(run_id=RUN, purpose="descriptive only; no fit, selection or test tuning",
                      undefined_metrics="NaN for constant-target R2 or zero-total WAPE",
                      source_sha256=sources,
                      code_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                                   for p in [Path(__file__), Path(evaluation.__file__)]})
    if out.exists():
        if json.loads((out / "manifest.json").read_text(encoding="utf8")) != provenance:
            raise ValueError("Nguồn hoặc code khác kết quả đã lưu; dùng thư mục đích mới.")
        for name, frame in frames.items():
            pd.testing.assert_frame_equal(frame, pd.read_csv(out / f"{name}.csv"), rtol=1e-12, atol=1e-12)
        print("PASS: verified per-zone report")
    else:
        out.mkdir(parents=True)
        for name, frame in frames.items():
            frame.to_csv(out / f"{name}.csv", index=False)
        (out / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
    print(frames["summary"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()


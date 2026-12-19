"""Luồng huấn luyện dùng chung: CV trên train, refit train, chấm validation.

Mỗi thành viên định nghĩa estimator và grid trong thư mục thuật toán của mình.
Không có lệnh mở test trong module này. Chạy smoke chỉ để thử giao diện.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import uuid
import shutil
from importlib.metadata import version
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / 'Chuan_bi_chung'
sys.path.insert(0, str(SHARED / '05_Chia_tap_va_tien_xu_ly'))
sys.path.insert(0, str(SHARED / '06_Baseline_va_danh_gia'))
from split_data import load_split, get_cv_indices
from preprocessing import make_model_pipeline
from evaluation import make_scorers, make_prediction_table, score_prediction_table


def digest(path):
    """Ghi dấu phiên bản đầu vào để biết kết quả đã dùng chính xác file nào."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main(model_name, family, estimator, grid, smoke_grid, model_folder):
    """Nhận cấu hình thuật toán; điều phối cùng một cách thử và lưu cho cả nhóm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--feature-group', choices=['F0', 'F_lag', 'F1'], default='F1')
    parser.add_argument('--smoke', action='store_true', help='Thử một cấu hình nhỏ, không dùng làm kết quả báo cáo')
    args = parser.parse_args()
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    data = SHARED / '05_Chia_tap_va_tien_xu_ly/Ket_qua'
    schema = json.loads((data / 'feature_schema.json').read_text(encoding='utf-8'))
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    mode = 'Thu_chay' if args.smoke else 'Ket_qua'

    for service in services:
        # Chỉ định rõ hai đường dẫn phát triển; không liệt kê/đọc tập test.
        train_path = data / service.capitalize() / '01_Train' / f'{service}_train.parquet'
        val_path = data / service.capitalize() / '02_Validation' / f'{service}_validation.parquet'
        destination = Path(model_folder) / mode / service.capitalize() / run_id
        destination.mkdir(parents=True, exist_ok=False)
        receipt = dict(status='running', run_id=run_id, model_name=model_name, service=service,
                       smoke_only=args.smoke, feature_group=args.feature_group, test_evaluated=False)
        write_json(destination / 'run_manifest.json', receipt)
        try:
            # Giữ bản code/cấu hình thực sự đã chạy: thành viên có thể chỉnh grid
            # sau đó mà vẫn truy lại được nguồn của từng run_id cũ.
            snapshot = destination / 'Ma_nguon_lan_chay'
            snapshot.mkdir()
            code_paths = [Path(__file__).resolve(), Path(model_folder) / f'train_{model_name}.py',
                          SHARED / '05_Chia_tap_va_tien_xu_ly/split_data.py',
                          SHARED / '05_Chia_tap_va_tien_xu_ly/preprocessing.py',
                          SHARED / '06_Baseline_va_danh_gia/evaluation.py']
            for path in code_paths:
                shutil.copy2(path, snapshot / path.name)
            configuration = dict(model_name=model_name, family=family, feature_group=args.feature_group,
                                 estimator_class=type(estimator).__name__, estimator_params=estimator.get_params(),
                                 searched_grid=smoke_grid if args.smoke else grid,
                                 python=sys.version, packages={p:version(p) for p in
                                     ['numpy','pandas','scikit-learn','pyarrow','joblib','scipy']},
                                 code_sha256={str(p.relative_to(ROOT)):digest(p) for p in code_paths})
            write_json(destination / 'run_configuration.json', configuration)
            before = {str(p.relative_to(ROOT)): digest(p) for p in [train_path, val_path, data / 'feature_schema.json']}
            # Kiểm tra baseline trước khi fit để không mất thời gian chạy trên
            # đầu vào đã lệch phiên bản với mốc so sánh.
            baseline_path = SHARED / '06_Baseline_va_danh_gia/Ket_qua/selected_baseline.json'
            baseline_hash = digest(baseline_path)
            baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
            if baseline['status'] != 'completed' or baseline['selection_split'] != 'validation':
                raise ValueError('Baseline selection is not frozen on validation')
            for path in [train_path, val_path]:
                if baseline['development_source_hashes'].get(path.relative_to(data).as_posix()) != digest(path):
                    raise ValueError('Baseline and model input versions differ')
            X, y, keys = load_split(train_path, args.feature_group)
            V, vy, vkeys = load_split(val_path, args.feature_group)
            # CV lấy vị trí trên chính thứ tự train đã dùng để tạo X/y.
            frame = pd.read_parquet(train_path)
            pd.testing.assert_frame_equal(frame[keys.columns], keys)
            folds = get_cv_indices(frame)
            pipeline = make_model_pipeline(estimator, args.feature_group, family, schema)
            search = GridSearchCV(pipeline, smoke_grid if args.smoke else grid,
                                  scoring=make_scorers(), refit='MAE', cv=folds,
                                  n_jobs=1, error_score='raise', return_train_score=False)
            # GridSearchCV clone cả pipeline trong từng fold. Sau chọn cấu hình,
            # refit='MAE' tự fit lại trên TOÀN BỘ train, không gồm tháng 5.
            search.fit(X, y)
            cv = pd.DataFrame(search.cv_results_)
            for metric in ['MAE', 'RMSE']:
                cv[f'mean_cv_{metric}'] = -cv[f'mean_test_{metric}']
                cv[f'std_cv_{metric}'] = cv[f'std_test_{metric}']
            cv.to_csv(destination / 'cv_results.csv', index=False)
            write_json(destination / 'best_params.json', dict(params=search.best_params_,
                       criterion='lowest mean CV MAE; ties follow grid order',
                       best_cv_MAE=float(-search.best_score_), n_candidates=len(cv), n_folds=len(folds)))
            predicted = search.predict(V)
            table = make_prediction_table(vkeys, vy, predicted, model_name, 'validation', run_id)
            metrics = score_prediction_table(table, reference_keys=pd.read_parquet(val_path))
            table.to_parquet(destination / 'validation_predictions.parquet', index=False)
            write_json(destination / 'validation_metrics.json', metrics)
            # Baseline đã cố định từ bước 6; so trên đúng validation và cùng quy tắc.
            reference = baseline['services'][service]
            write_json(destination / 'baseline_comparison.json', dict(baseline=reference,
                       model_validation=metrics, MAE_difference=metrics['MAE']-reference['validation_MAE'],
                       interpretation='negative MAE_difference means lower validation error than baseline'))
            artifact = destination / 'pipeline.joblib'
            joblib.dump(search.best_estimator_, artifact)
            # Xác nhận file lưu chứa đủ tiền xử lý và mô hình, nạp lại dự đoán như cũ.
            np.testing.assert_allclose(joblib.load(artifact).predict(V), predicted, rtol=0, atol=0)
            if before != {str(p.relative_to(ROOT)): digest(p) for p in [train_path, val_path, data / 'feature_schema.json']}:
                raise ValueError('Input data changed while training')
            if baseline_hash != digest(baseline_path):
                raise ValueError('Baseline changed while training')
            if configuration['code_sha256'] != {str(p.relative_to(ROOT)):digest(p) for p in code_paths}:
                raise ValueError('Training code changed during the run')
            receipt.update(status='completed', source_sha256=before, baseline_sha256=baseline_hash,
                           train_rows=len(X), validation_rows=len(V),
                           cv_sizes=[dict(train=len(a), validation=len(b)) for a,b in folds],
                           best_params=search.best_params_, validation_metrics=metrics,
                           pipeline_reload_matches=True, finished_utc=datetime.now(timezone.utc).isoformat())
            print(f'PASS {model_name} {service}: {destination}', flush=True)
        except Exception as exc:
            receipt.update(status='failed', error=str(exc))
            raise
        finally:
            write_json(destination / 'run_manifest.json', receipt)


# ĐẦU VÀO: estimator/grid do thành viên định nghĩa; train/validation/schema bước 5,
# các hàm tiền xử lý bước 5 và đánh giá/baseline bước 6. CV nằm trong train.
# ĐẦU RA: thư mục lần chạy riêng, pipeline, tham số, CV, dự đoán/điểm validation,
# đối chiếu baseline và manifest. --smoke ghi Thu_chay/, không ghi Ket_qua/.
# DÙNG TIẾP: so sánh các thuật toán, thí nghiệm mở rộng, chuẩn bị đánh giá cuối.
# Không dùng kết quả smoke để báo cáo; chưa triển khai thao tác chấm test cuối.

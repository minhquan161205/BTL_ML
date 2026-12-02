"""Thử gói mô hình độc lập và nhánh từ chối baseline lệch phiên bản.

Mọi chỉnh sửa giả lỗi chỉ ở bản sao trong thư mục tạm, không sửa nguồn dự án.
"""
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys
import json
from datetime import datetime, timezone


def main():
    here = Path(__file__).resolve().parent
    shared = here.parent
    root = shared.parent
    output = here / 'Ket_qua/Ban_giao_buoc_7'
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat())
    target = output / 'kiem_tra_goi_mo_hinh.json'
    target.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    try:
        # Dùng đường dẫn thông thường trong workspace; Temp của ứng dụng Windows
        # có thể được ảo hóa khác giữa tiến trình cha và con.
        temporary_root = root / 'outputs'
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='taxi-model-package-', dir=temporary_root) as temporary:
            sandbox = Path(temporary)
            # Không mang theo kết quả cũ hoặc raw để lộ phụ thuộc đường dẫn ngầm.
            shutil.copytree(root / 'Mo_hinh', sandbox / 'Mo_hinh',
                            ignore=shutil.ignore_patterns('Ket_qua','Thu_chay','__pycache__'))
            copied = sandbox / 'Chuan_bi_chung'
            shutil.copytree(shared / '05_Chia_tap_va_tien_xu_ly', copied / '05_Chia_tap_va_tien_xu_ly',
                            ignore=shutil.ignore_patterns('__pycache__'))
            step6 = copied / '06_Baseline_va_danh_gia'
            (step6 / 'Ket_qua').mkdir(parents=True)
            for source in ['evaluation.py','Ket_qua/selected_baseline.json']:
                shutil.copy2(shared / '06_Baseline_va_danh_gia' / source, step6 / source)
            entry = sandbox / 'Mo_hinh/01_Linear_Regression/train_linear_regression.py'
            args = [sys.executable, '-X', 'utf8', str(entry), '--smoke', '--service', 'green']
            # cwd cố ý khác thư mục dự án; entry phải tự tìm dữ liệu tương đối file.
            run = subprocess.run(args, cwd=here, capture_output=True, text=True, encoding='utf-8')
            (output / 'thu_goi_mo_hinh.log').write_text(run.stdout + '\n' + run.stderr, encoding='utf-8')
            if run.returncode:
                raise RuntimeError('Copied model package failed; inspect log')
            manifests = list(entry.parent.glob('Thu_chay/Green/*/run_manifest.json'))
            assert len(manifests) == 1
            first = json.loads(manifests[0].read_text(encoding='utf-8'))
            assert first['status'] == 'completed' and first['smoke_only'] is True
            baseline_path = step6 / 'Ket_qua/selected_baseline.json'
            baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
            baseline['development_source_hashes']['Green/01_Train/green_train.parquet'] = 'wrong-hash-for-test'
            baseline_path.write_text(json.dumps(baseline), encoding='utf-8')
            rejected = subprocess.run(args, cwd=here, capture_output=True, text=True, encoding='utf-8')
            (output / 'tu_choi_baseline_lech.log').write_text(rejected.stdout + '\n' + rejected.stderr, encoding='utf-8')
            assert rejected.returncode != 0 and 'Baseline and model input versions differ' in rejected.stderr
            failed = set(entry.parent.glob('Thu_chay/Green/*/run_manifest.json')) - set(manifests)
            assert len(failed) == 1
            last = next(iter(failed))
            assert json.loads(last.read_text(encoding='utf-8'))['status'] == 'failed'
            assert not (last.parent / 'cv_results.csv').exists()
            assert not (last.parent / 'pipeline.joblib').exists()
            receipt.update(status='passed', copied_package_runs=True, no_raw_required=True,
                           different_cwd_works=True, stale_baseline_rejected_before_fit=True,
                           final_test_scored=False, finished_utc=datetime.now(timezone.utc).isoformat())
        print('PASS: copied model works; stale baseline rejected before fit.', flush=True)
    except Exception as exc:
        receipt.update(status='failed', error=str(exc))
        raise
    finally:
        target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

# ĐẦU VÀO: Mo_hinh, đầu ra/code bước 5, evaluation và baseline đã chốt bước 6.
# ĐẦU RA: log và kiem_tra_goi_mo_hinh.json ở Ket_qua/Ban_giao_buoc_7.
# DÙNG TIẾP: kiểm chứng khả năng bàn giao và xử lý lỗi trước khi chạy chính.

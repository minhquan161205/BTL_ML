"""Thử bốn entry point bàn giao, hai dịch vụ, CV/pipeline/lưu/nạp thật.

Chặn mọi pd.read_parquet tới 03_Test; dùng --smoke để tách kết quả thử.
Không chạy grid chính và không chọn mô hình để báo cáo từ lần thử này.
"""
from pathlib import Path
import json
import subprocess
import sys
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    output = HERE / 'Ket_qua/Ban_giao_buoc_7'
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(), models=[])
    target = output / 'kiem_tra_ban_giao.json'
    target.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    # Guard đặt trong từng tiến trình trước khi chạy entry point. Nếu code mở
    # test qua pandas, thử nghiệm thất bại ngay thay vì chỉ kiểm tra không có điểm.
    guarded = '''
import sys,runpy
from pathlib import Path
import pandas as pd
original=pd.read_parquet
def guard(path,*args,**kwargs):
    if '03_Test' in Path(path).parts: raise AssertionError('Test must not be opened')
    return original(path,*args,**kwargs)
pd.read_parquet=guard
entry=sys.argv[1]
sys.argv=[entry,'--smoke','--service','both','--feature-group',sys.argv[2]]
runpy.run_path(entry,run_name='__main__')
'''
    try:
        for folder in sorted((ROOT / 'Mo_hinh').glob('0*')):
            entry = next(folder.glob('train_*.py'))
            before = set((folder / 'Thu_chay').glob('*/*/run_manifest.json'))
            print('Checking:', folder.name, flush=True)
            for group in ['F0', 'F_lag', 'F1']:
                result = subprocess.run([sys.executable, '-X', 'utf8', '-c', guarded, str(entry), group],
                                        cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
                (output / f'{folder.name}_{group}.log').write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
                if result.returncode:
                    raise RuntimeError(f'{folder.name} {group}: see log')
            created = set((folder / 'Thu_chay').glob('*/*/run_manifest.json')) - before
            assert len(created) == 6
            services = []
            for manifest in sorted(created):
                info = json.loads(manifest.read_text(encoding='utf-8'))
                assert info['status'] == 'completed' and info['smoke_only'] is True
                assert info['test_evaluated'] is False and info['pipeline_reload_matches'] is True
                assert info['train_rows'] == 27110 and info['validation_rows'] == 7440
                assert len(info['cv_sizes']) == 3
                for file in ['pipeline.joblib', 'best_params.json', 'cv_results.csv',
                             'validation_predictions.parquet', 'validation_metrics.json', 'baseline_comparison.json',
                             'run_configuration.json']:
                    assert (manifest.parent / file).is_file()
                config = json.loads((manifest.parent / 'run_configuration.json').read_text(encoding='utf-8'))
                assert config['feature_group'] == info['feature_group']
                for source, expected in config['code_sha256'].items():
                    saved = manifest.parent / 'Ma_nguon_lan_chay' / Path(source).name
                    assert hashlib.sha256(saved.read_bytes()).hexdigest() == expected
                table = pd.read_parquet(manifest.parent / 'validation_predictions.parquet')
                metrics = json.loads((manifest.parent / 'validation_metrics.json').read_text(encoding='utf-8'))
                np.testing.assert_array_equal(table.y_pred, np.maximum(table.y_pred_raw, 0))
                np.testing.assert_allclose(metrics['MAE'], mean_absolute_error(table.y_true, table.y_pred), rtol=1e-12)
                np.testing.assert_allclose(metrics['RMSE'], root_mean_squared_error(table.y_true, table.y_pred), rtol=1e-12)
                cv = pd.read_csv(manifest.parent / 'cv_results.csv')
                np.testing.assert_allclose(cv.mean_cv_MAE, -cv.mean_test_MAE, rtol=1e-12)
                best = json.loads((manifest.parent / 'best_params.json').read_text(encoding='utf-8'))
                np.testing.assert_allclose(best['best_cv_MAE'], cv.mean_cv_MAE.min(), rtol=1e-12)
                services.append(dict(service=info['service'], feature_group=info['feature_group'],
                                     manifest=str(manifest.relative_to(ROOT))))
            assert {x['service'] for x in services} == {'yellow', 'green'}
            assert {(x['service'],x['feature_group']) for x in services} == {
                (s,g) for s in ['yellow','green'] for g in ['F0','F_lag','F1']}
            receipt['models'].append(dict(folder=folder.name, status='passed', services=services))
        assert len(receipt['models']) == 4
        receipt.update(status='passed', finished_utc=datetime.now(timezone.utc).isoformat(),
                       pipelines_checked=24, test_opened=False, mode='smoke only; not final model results')
        print('PASS: 24 smoke pipelines across all feature groups, three CV folds each, test access blocked.', flush=True)
    except Exception as exc:
        receipt.update(status='failed', error=str(exc))
        raise
    finally:
        target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

# ĐẦU VÀO: bốn thư mục Mo_hinh, dữ liệu bước 5 và baseline bước 6 đã hoàn thành.
# ĐẦU RA: Thu_chay từng thuật toán; log/JSON tại Ket_qua/Ban_giao_buoc_7.
# DÙNG TIẾP: nghiệm thu bộ bàn giao trước khi thành viên chạy grid chính.

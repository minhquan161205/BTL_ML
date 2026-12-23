"""Refresh the website's Linear results from verified saved predictions; no model load/fit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'web/static/comparison-data.js'
BASE = ROOT/'Mo_hinh/01_Linear_Regression/Ket_qua_v2'


def main():
    text = DATA.read_text(encoding='utf8')
    prefix = 'window.TAXI_DATA='
    if not text.startswith(prefix):
        raise ValueError('Unexpected comparison data format')
    data = json.loads(text[len(prefix):].strip().removesuffix(';'))
    manifest = json.loads((BASE/'Test_thang_6/manifest.json').read_text(encoding='utf8'))
    reported_test = pd.read_csv(BASE/'Test_thang_6/metrics.csv')
    sources = {}
    checks = []
    for service in ['yellow', 'green']:
        run = BASE/service.title()/manifest['run_id']
        for part, expected_count in [('validation', 7440), ('test', 7200)]:
            source = run/'validation_predictions.parquet' if part == 'validation' else BASE/'Test_thang_6'/f'{service}_test.parquet'
            saved = pd.read_parquet(source)
            if len(saved) != expected_count or saved.duplicated(['target_hour', 'zone_id']).any():
                raise ValueError('Invalid prediction count/keys: '+str(source))
            panel = data['panels'][service][part]
            times = pd.to_datetime(panel['hours'], utc=True).tz_convert('America/New_York')
            keys = pd.MultiIndex.from_product([times, panel['zones']], names=['target_hour', 'zone_id'])
            saved = saved.set_index(['target_hour', 'zone_id']).reindex(keys)
            np.testing.assert_array_equal(saved.y_true, panel['y'])
            if not saved.service_type.eq(service).all() or not saved.split.eq(part).all():
                raise ValueError('Wrong prediction scope')
            predicted = saved.y_pred.to_numpy(dtype=float)
            if not np.isfinite(predicted).all() or (predicted < 0).any():
                raise ValueError('Invalid predictions')
            error = predicted-np.asarray(panel['y'])
            mae = float(np.abs(error).mean()); rmse = float(np.sqrt((error**2).mean()))
            expected = json.loads((run/'validation_metrics.json').read_text(encoding='utf8')) if part == 'validation' else reported_test.loc[reported_test.service.eq(service)].iloc[0]
            np.testing.assert_allclose([mae, rmse], [expected['MAE'], expected['RMSE']], rtol=0, atol=1e-10)
            row = next(r for r in data['results'] if r['service'] == service and r['split'] == part and r['model'] == 'linear')
            row.update(MAE=mae, RMSE=rmse, bias=float(error.mean()), n=expected_count,
                       provenance='recomputed_predictions', run_id=manifest['run_id'])
            panel['series']['linear'] = np.round(predicted, 6).tolist()
            sources[source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
            checks.append({'service': service, 'split': part, 'n': expected_count, 'MAE': mae, 'RMSE': rmse})
    linear = next(m for m in data['models'] if m['id'] == 'linear')
    linear.update(status='predictions_verified', note='Checkpoint gốc sklearn1.7 giữ nguyên; bản xuất suy luận runtime/linear_1_8 chạy1.8 đã khớp29.280 dự báo May/June, không fit lại.')
    data['meta']['limitations'] = [x for x in data['meta']['limitations'] if not x.startswith('Linear June')]
    data['meta']['linear_results_updated_at'] = datetime.now(timezone.utc).isoformat()
    output = ROOT/'outputs/linear_web_update'
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'comparison-data.before-linear.js').exists():
        shutil.copy2(DATA, output/'comparison-data.before-linear.js')
    DATA.write_text(prefix+json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+';\n', encoding='utf8')
    report = {'status': 'PASS', 'checks': checks, 'sources': sources, 'models_loaded_or_retrained': False,
              'fit_period': 'Jan-Apr', 'refit_Jan_May_used': False}
    (output/'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

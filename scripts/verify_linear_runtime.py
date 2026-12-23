"""Replay frozen Linear V2 on May/June; never fit or rewrite checkpoints.

Run: run_model.cmd linear scripts/verify_linear_runtime.py
"""
from pathlib import Path
import hashlib
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'Mo_hinh/01_Linear_Regression'
STEP = ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'


def main():
    import sklearn
    if sklearn.__version__ != '1.7.0':
        raise SystemExit('Linear requires sklearn 1.7.0. Use run_model.cmd linear scripts/verify_linear_runtime.py')
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import InconsistentVersionWarning
    sys.path[:0] = [str(MODEL), str(STEP)]
    from split_data_v2 import load_split_v2
    base = MODEL/'Ket_qua_v2'
    manifest = json.loads((base/'Test_thang_6/manifest.json').read_text(encoding='utf8'))
    metrics = pd.read_csv(base/'Test_thang_6/metrics.csv')
    hashes = []
    for relative, expected in manifest['input_sha256'].items():
        raw = (ROOT/relative).read_bytes()
        exact = hashlib.sha256(raw).hexdigest() == expected
        newline_only = relative.endswith('.json') and hashlib.sha256(raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest() == expected
        if not (exact or newline_only):
            raise ValueError('Input/checkpoint checksum mismatch: '+relative)
        hashes.append({'file': relative, 'status': 'exact' if exact else 'CRLF_only'})
    checks = []
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        for service in ['yellow', 'green']:
            run = base/service.title()/manifest['run_id']
            pipeline = joblib.load(run/'pipeline.joblib')
            for part, folder, count in [('validation', '02_Validation', 7440), ('test', '03_Test', 7200)]:
                X, y, keys = load_split_v2(STEP/'Ket_qua_v2'/service.title()/folder/f'{service}_{part}.parquet')
                saved = pd.read_parquet(run/'validation_predictions.parquet' if part == 'validation' else base/'Test_thang_6'/f'{service}_test.parquet')
                if len(saved) != count or saved.duplicated(['target_hour', 'zone_id']).any():
                    raise ValueError('Invalid saved prediction keys')
                reference = keys.copy(); reference['y_expected'] = y.to_numpy()
                joined = reference.merge(saved, on=['target_hour', 'zone_id'], how='left', validate='one_to_one')
                np.testing.assert_array_equal(joined.y_expected, joined.y_true)
                predicted = pipeline.predict(X)
                np.testing.assert_allclose(predicted, joined.y_pred, atol=1e-7, rtol=0)
                if not np.isfinite(predicted).all() or (predicted < 0).any():
                    raise ValueError('Invalid point predictions')
                error = predicted-y.to_numpy()
                mae = float(np.abs(error).mean()); rmse = float(np.sqrt((error**2).mean()))
                expected = json.loads((run/'validation_metrics.json').read_text(encoding='utf8')) if part == 'validation' else metrics.loc[metrics.service.eq(service)].iloc[0]
                np.testing.assert_allclose([mae, rmse], [expected['MAE'], expected['RMSE']], atol=1e-7, rtol=0)
                checks.append({'service': service, 'split': part, 'rows': count, 'MAE': mae, 'RMSE': rmse,
                               'max_prediction_difference': float(np.max(np.abs(predicted-joined.y_pred)))})
    output = ROOT/'outputs/environment_setup'
    output.mkdir(parents=True, exist_ok=True)
    result = {'status': 'PASS', 'sklearn': sklearn.__version__, 'checks': checks,
              'hash_checks': hashes, 'models_retrained': False}
    (output/'linear_replay.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

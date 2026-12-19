"""Chấm June bằng pipeline đã chốt; phân tích lỗi/biểu đồ, không có đường fit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import train_ridge_experiments as cv
import train_ridge_regression as val
from evaluation import KEYS, make_prediction_table, score_prediction_table

HERE = Path(__file__).resolve().parent
FIGURES = ['01_validation.png', '02_test_baseline.png', '03_test_predictions.png',
           '04_cv_alpha.png', '05_test_hour.png']
PROTOCOL = dict(baseline_selection_split='validation', test_used_for_selection=False,
                train_period='2023-01 through 2023-04; no May refit',
                prediction_protocol='hourly rolling history; stored same-hour weather; clip zero, no rounding')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def runtime_hashes():
    return dict(val.runtime_hashes(), **{'Mo_hinh/02_Ridge_Regression/evaluate_ridge.py': cv.source_digest(__file__)})


def development(meta):
    return {k: v for k, v in meta.items() if k != 'test'}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def development_digest(meta):
    return hashlib.sha256(canonical(development(meta)).encode('utf-8')).hexdigest()


def source_hashes():
    result = {}
    for service in ['yellow', 'green']:
        result[service] = dict(
            development=cv.input_hashes(service, 'F2', validation=True),
            v1_development=cv.input_hashes(service, 'F1', validation=True),
            v1_test=cv.digest(cv.data_directory('F1') / service.capitalize() / '03_Test' / f'{service}_test.parquet'),
            v2_test=cv.digest(cv.data_directory('F2') / service.capitalize() / '03_Test' / f'{service}_test.parquet'))
    result['baseline'] = cv.digest(cv.STEP6 / 'Ket_qua/selected_baseline.json')
    return result


def guard(folder, meta):
    saved = meta['test']
    if (saved['runtime_sha256'] != runtime_hashes()
            or saved['sources_sha256'] != source_hashes()
            or saved['development_metadata_sha256'] != development_digest(meta)
            or saved['selected_models'] != meta['validation']['selected_models']):
        raise ValueError('Frozen development, selection, sources or evaluation code changed')
    expected = set(meta['cv']['artifact_sha256']) | set(meta['validation']['artifact_sha256'])
    cv.check_artifacts(folder, saved['development_sha256'], expected)


def load_test(case):
    """Đối chiếu đủ June, vùng train, khóa/nhãn/thứ tự v1-v2; trả thêm y train."""
    service, group = case['service'], case['feature_group']
    data = cv.data_directory(group)
    loader = cv.load_split if group == 'F1' else cv.load_split_v2
    schema = data / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json')
    X, y, keys = loader(data / service.capitalize() / '03_Test' / f'{service}_test.parquet', group, schema_path=schema)
    _, yt, kt = loader(data / service.capitalize() / '01_Train' / f'{service}_train.parquet', group, schema_path=schema)
    val.check_period(keys, service, [6])
    expected = pd.date_range('2023-06-01', '2023-07-01', freq='h', inclusive='left', tz='America/New_York')
    if (not pd.DatetimeIndex(keys.target_hour.unique()).sort_values().equals(expected)
            or set(keys.zone_id) != set(kt.zone_id) or keys.zone_id.nunique() != 10 or len(keys) != 7200):
        raise ValueError('Test requires all 720 June hours and the ten training zones')
    other = cv.data_directory('F1')
    X1, y1, k1 = cv.load_split(other / service.capitalize() / '03_Test' / f'{service}_test.parquet',
                             'F1', schema_path=other / 'feature_schema.json')
    pd.testing.assert_frame_equal(keys.reset_index(drop=True), k1.reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(y, y1)
    np.testing.assert_array_equal(X.lag_168.to_numpy(), X1.lag_168.to_numpy())
    return X, y, keys, yt


def summarize_errors(table, quantiles):
    work = table.copy()
    work['hour'] = work.target_hour.dt.hour.astype(str)
    work['zone'] = work.zone_id.astype(str)
    work['demand'] = np.select([work.y_true.eq(0), work.y_true.le(quantiles['q50']),
                                work.y_true.le(quantiles['q90'])], ['zero', 'low', 'medium'], default='high')
    rows = []
    for group in ['hour', 'zone', 'demand']:
        for bucket, part in work.groupby(group, sort=True):
            rows.append(dict(service=part.service_type.iloc[0], group=group, bucket=str(bucket),
                             **score_prediction_table(part), mean_actual=float(part.y_true.mean()),
                             mean_predicted=float(part.y_pred.mean()),
                             p95_absolute_error=float(part.absolute_error.quantile(.95)),
                             max_absolute_error=float(part.absolute_error.max())))
    return pd.DataFrame(rows)


def candidates(meta):
    selected = meta['validation']['selected_models']
    if set(selected) != {'yellow', 'green'}:
        raise ValueError('Both services must be selected before final evaluation')
    result = []
    for service in ['yellow', 'green']:
        row = selected[service]
        case = next(c for c in meta['cv']['cases'] if c['case_id'] == row['case_id'])
        if row['feature_group'] != 'F2' or row['representation'] != 'interaction':
            raise ValueError('This final protocol freezes the approved F2 interaction candidates')
        result.append(dict(case, selected=row))
    return result


def predict_case(case, folder, run_id):
    service, selected = case['service'], case['selected']
    X, y, keys, train_y = load_test(case)
    model = joblib.load(cv.artifact_path(folder, selected['model_file']))
    with threadpool_limits(limits=1):
        raw = model.predict(X)
    table = make_prediction_table(keys, y, raw, 'ridge_regression', 'test', run_id)
    table['model_run_id'] = selected['run_id']
    baseline = make_prediction_table(keys, y, X.lag_168, 'lag_168', 'test', run_id)
    table['baseline_pred_raw'] = baseline.y_pred_raw
    table['baseline_pred'] = baseline.y_pred
    table['baseline_error'] = baseline.error
    q = dict(zip(['q50', 'q90'], map(float, np.quantile(train_y, [.5, .9]))))
    prediction_file = f'du_doan/{service}_test.parquet'
    rows = []
    for name, predictions in [('ridge', table), ('lag_168', baseline)]:
        rows.append(dict(service=service, model=name, split='test', feature_group='F2' if name == 'ridge' else 'lag_168',
                         representation='interaction' if name == 'ridge' else 'identity',
                         alpha=selected['best_alpha'] if name == 'ridge' else None,
                         model_file=selected['model_file'] if name == 'ridge' else None,
                         model_run_id=selected['run_id'] if name == 'ridge' else 'selected_baseline',
                         run_id=run_id, prediction_file=prediction_file,
                         train_rows=case['train_rows'] if name == 'ridge' else 0,
                         **score_prediction_table(predictions, reference_keys=keys)))
    return rows, table, summarize_errors(table, q), dict(train_demand_quantiles=q, test_rows=len(X))


def assert_frame(actual, expected):
    if set(actual.columns) != set(expected.columns):
        raise ValueError('Missing or unexpected result columns')
    actual = actual.where(actual.notna(), np.nan)
    expected = expected.where(expected.notna(), np.nan)
    pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False, rtol=1e-12, atol=1e-12)


def check_baseline():
    baseline = cv.read_json(cv.STEP6 / 'Ket_qua/selected_baseline.json')
    if (baseline.get('status') != 'completed' or baseline.get('selection_split') != 'validation'
            or any(baseline['services'][s]['model_name'] != 'lag_168' for s in ['yellow', 'green'])):
        raise ValueError('Baseline must already be selected on validation')
    data = cv.data_directory('F1')
    for service in ['yellow', 'green']:
        for part, split in [('01_Train', 'train'), ('02_Validation', 'validation')]:
            name = f'{service.capitalize()}/{part}/{service}_{split}.parquet'
            if cv.digest(data / name) != baseline['development_source_hashes'][name]:
                raise ValueError('Baseline selection development data changed')
        X, y, keys = cv.load_split(data / service.capitalize() / '02_Validation' / f'{service}_validation.parquet',
                                   'F1', schema_path=data / 'feature_schema.json')
        metrics = score_prediction_table(make_prediction_table(keys, y, X.lag_168, 'lag_168', 'validation'))
        if any(not np.isclose(metrics[k], baseline['services'][service][f'validation_{k}'], rtol=1e-12, atol=1e-12)
               for k in ['MAE', 'RMSE']):
            raise ValueError('Baseline receipt does not match development scores')


def verify_saved(folder):
    folder = Path(folder)
    val.validate_saved_results(folder)
    meta = cv.read_json(folder / 'cau_hinh.json')
    saved = meta['test']
    if (saved['status'] != 'completed' or saved.get('test_used_for_selection') is not False
            or any(saved.get(key) != value for key, value in PROTOCOL.items())):
        raise ValueError('Completed final evaluation required; no automatic retry or refit')
    guard(folder, meta)
    expected_names = ['test.csv', 'loi.csv', 'du_doan/yellow_test.parquet', 'du_doan/green_test.parquet']
    cv.check_artifacts(folder, saved['artifact_sha256'], expected_names)
    rows, groups, details = [], [], {}
    for case in candidates(meta):
        new, table, errors, info = predict_case(case, folder, saved['run_id'])
        actual = pd.read_parquet(folder / new[0]['prediction_file'])
        pd.testing.assert_frame_equal(actual, table, check_dtype=False, check_exact=True)
        rows.extend(new); groups.append(errors); details[case['service']] = info
    assert_frame(pd.DataFrame(saved['results']), pd.DataFrame(rows))
    assert_frame(pd.read_csv(folder / 'test.csv'), pd.DataFrame(rows))
    assert_frame(pd.read_csv(folder / 'loi.csv', dtype={'bucket': str}), pd.concat(groups, ignore_index=True))
    if saved['case_details'] != details:
        raise ValueError('Train demand thresholds or test row counts changed')
    guard(folder, meta)
    cv.check_artifacts(folder, saved['artifact_sha256'], expected_names)
    if cv.read_json(folder / 'cau_hinh.json') != meta:
        raise ValueError('Metadata changed during test verification')
    return meta


def checkpoint(folder, meta, previous):
    if cv.read_json(folder / 'cau_hinh.json') != previous:
        raise ValueError('Metadata changed before test checkpoint')
    guard(folder, meta)
    cv.check_artifacts(folder, previous.get('test', {}).get('artifact_sha256', {}),
                       previous.get('test', {}).get('artifact_sha256', {}).keys())
    cv.write_json(folder / 'cau_hinh.json', meta)
    return json.loads(json.dumps(meta))


def evaluate(folder):
    folder = Path(folder)
    val.validate_saved_results(folder)
    meta = cv.read_json(folder / 'cau_hinh.json')
    if 'test' in meta:
        verified = verify_saved(folder)
        print('PASS saved June evaluation: two frozen models, zero fits, original results reused.')
        return verified['test']['results']
    names = ['test.csv', 'loi.csv', 'du_doan/yellow_test.parquet', 'du_doan/green_test.parquet', 'Bieu_do']
    if any((folder / name).exists() for name in names):
        raise FileExistsError('Orphan test outputs exist; refusing to overwrite')
    check_baseline()
    cases = candidates(meta)
    previous = json.loads(json.dumps(meta))
    receipt = dict(status='running', run_id='test_' + uuid.uuid4().hex[:12], frozen_utc=stamp(),
                   selected_models=json.loads(json.dumps(meta['validation']['selected_models'])),
                   development_metadata_sha256=development_digest(previous),
                   development_sha256=dict(meta['cv']['artifact_sha256'], **meta['validation']['artifact_sha256']),
                   runtime_sha256=runtime_hashes(), sources_sha256=source_hashes(),
                   **PROTOCOL,
                   results=[], case_details={}, artifact_sha256={})
    meta['test'] = receipt
    groups = []
    case = None
    try:
        previous = checkpoint(folder, meta, previous)
        for case in cases:
            guard(folder, meta)
            rows, predictions, errors, details = predict_case(case, folder, receipt['run_id'])
            guard(folder, meta)
            if cv.read_json(folder / 'cau_hinh.json') != previous:
                raise ValueError('Metadata changed while predicting test')
            # Check prior receipts BEFORE changing summaries; never sign existing altered artifacts.
            cv.check_artifacts(folder, receipt['artifact_sha256'], receipt['artifact_sha256'].keys())
            name = rows[0]['prediction_file']
            predictions.to_parquet(folder / name, index=False)
            receipt['artifact_sha256'][name] = cv.digest(folder / name)
            receipt['results'].extend(rows)
            receipt['case_details'][case['service']] = details
            groups.append(errors)
            for name, frame in [('test.csv', pd.DataFrame(receipt['results'])),
                                ('loi.csv', pd.concat(groups, ignore_index=True))]:
                frame.to_csv(folder / name, index=False, encoding='utf-8-sig')
                receipt['artifact_sha256'][name] = cv.digest(folder / name)
            # The old summaries intentionally changed above; preserve the pre-write receipt check.
            disk = cv.read_json(folder / 'cau_hinh.json')
            if disk != previous:
                raise ValueError('Metadata changed while saving test predictions')
            guard(folder, meta)
            cv.write_json(folder / 'cau_hinh.json', meta)
            previous = json.loads(json.dumps(meta))
        receipt.update(status='completed', completed_utc=stamp())
        previous = checkpoint(folder, meta, previous)
        verify_saved(folder)
        guard(folder, meta)
        if cv.read_json(folder / 'cau_hinh.json') != previous:
            raise ValueError('Metadata changed after final test verification')
        print('PASS June: two selected Ridge models and frozen lag_168 baseline; 7200 samples/service, zero fits.')
        return receipt['results']
    except BaseException as exc:
        receipt.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       failed_case=case['case_id'] if case else None, error=f'{type(exc).__name__}: {exc}')
        receipt.pop('completed_utc', None)
        current = cv.read_json(folder / 'cau_hinh.json')
        if current.get('test') == previous.get('test'):
            current['test'] = receipt
            cv.write_json(folder / 'cau_hinh.json', current)
        raise


def render_figures(folder):
    from plot_ridge import render
    render(folder)


def main():
    parser=argparse.ArgumentParser(description='Final June evaluation of frozen Ridge models; no fitting.')
    parser.add_argument('--results',type=Path,default=HERE/'Ket_qua')
    parser.add_argument('--plots',action='store_true',help='Render or verify the five report PNGs')
    args=parser.parse_args()
    evaluate(args.results)
    if args.plots:render_figures(args.results)


if __name__=='__main__':
    main()


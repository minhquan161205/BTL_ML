"""Refit các ứng viên CV trên tháng 1–4, chọn bộ bằng tháng 5; không đọc test."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import train_ridge_experiments as cv
from evaluation import make_prediction_table, score_prediction_table

HERE = Path(__file__).resolve().parent


def runtime_hashes():
    return dict(cv.runtime_hashes(), **{'Mo_hinh/02_Ridge_Regression/train_ridge_regression.py': cv.source_digest(__file__)})


def check_period(keys, service, months):
    hours = keys.target_hour
    if (set(keys.service_type) != {service} or set(hours.dt.year) != {2023}
            or set(hours.dt.month) != set(months)
            or str(hours.dt.tz) != 'America/New_York'
            or keys.duplicated().any()):
        raise ValueError('Wrong service, year, month, timezone or duplicate keys')
    zones = set(keys.zone_id)
    if not keys.groupby('target_hour').zone_id.agg(lambda z: set(z) == zones).all():
        raise ValueError('Incomplete zone grid')
    if list(months) == [5]:
        expected = pd.date_range('2023-05-01', '2023-06-01', freq='h',
                                 inclusive='left', tz='America/New_York')
        if not pd.DatetimeIndex(hours.unique()).sort_values().equals(expected):
            raise ValueError('Validation must contain every hour of May')


def select_candidates(meta, services):
    cases, groups = meta['cv']['cases'], meta['cv']['configuration']['feature_groups']
    if not set(services).issubset(meta['cv']['services']):
        raise ValueError('Requested service is absent from CV')
    return [min((c for c in cases if c['service'] == service and c['feature_group'] == group),
                key=lambda c: c['best']['mean_cv_MAE']) for group in groups for service in services]


def select_validation_winners(rows):
    winners = {}
    for row in rows:
        score = (row['validation_MAE'], row['validation_RMSE'])
        if not np.isfinite(score).all():
            raise ValueError('Nonfinite validation scores')
        previous = winners.get(row['service'])
        if previous is None or score < (previous['validation_MAE'], previous['validation_RMSE']):
            winners[row['service']] = row
    return winners


def load_split(case, split):
    service, group = case['service'], case['feature_group']
    data = cv.data_directory(group)
    schema_path = data / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json')
    loader = cv.load_split if group == 'F1' else cv.load_split_v2
    part = '01_Train' if split == 'train' else '02_Validation'
    result = loader(data / service.capitalize() / part / f'{service}_{split}.parquet', group, schema_path=schema_path)
    check_period(result[2], service, [1, 2, 3, 4] if split == 'train' else [5])
    return result


def same_validation_targets(folder, rows):
    for service in dict.fromkeys(r['service'] for r in rows):
        reference = None
        for row in rows:
            if row['service'] == service:
                labels = pd.read_parquet(cv.artifact_path(folder, row['prediction_file']),
                                         columns=['service_type', 'zone_id', 'target_hour', 'y_true'])
                if reference is not None:
                    pd.testing.assert_frame_equal(labels, reference, check_dtype=False, check_exact=True)
                reference = labels


def fit_candidate(case, folder, run_id):
    service, group, representation = (case[k] for k in ['service', 'feature_group', 'representation'])
    source = cv.input_hashes(service, group, validation=True)
    if case['source_sha256'] != cv.input_hashes(service, group):
        raise ValueError('Training data changed after CV selection')
    schema = cv.read_json(cv.data_directory(group) / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json'))
    config, best = case['configuration'], case['best']
    if config['raw_features'] != schema['feature_groups'][group]:
        raise ValueError('Feature list differs from CV')
    pipeline = cv.make_experiment_pipeline(Ridge(**config['estimator_params']), group, schema, representation)
    pipeline.set_params(**best['params'])
    basis = pipeline.named_steps.get('basis')
    if json.dumps(basis.get_params() if basis else None, sort_keys=True) != json.dumps(config['basis_params'], sort_keys=True):
        raise ValueError('Basis parameters differ from CV')
    X, y, keys = load_split(case, 'train')
    cv.get_cv_indices(keys)
    Xv, yv, kv = load_split(case, 'validation')
    if len(X) != case['train_rows'] or set(keys.zone_id) != set(kv.zone_id):
        raise ValueError('Training row count or validation zones disagree')
    model_file, prediction_file = f'mo_hinh/{service}_{group}.joblib', f'du_doan/{service}_{group}.parquet'
    for name in [model_file, prediction_file]:
        target = cv.artifact_path(folder, name)
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
    with threadpool_limits(limits=1):
        pipeline.fit(X, y)
        train_raw, raw = pipeline.predict(X), pipeline.predict(Xv)
        joblib.dump(pipeline, folder / model_file)
        np.testing.assert_array_equal(joblib.load(folder / model_file).predict(Xv), raw)
    predictions = make_prediction_table(kv, yv, raw, 'ridge_regression', 'validation', run_id)
    metrics = dict(train=score_prediction_table(make_prediction_table(keys, y, train_raw, 'ridge_regression', 'train', run_id), reference_keys=keys),
                   validation=score_prediction_table(predictions, reference_keys=kv))
    predictions.to_parquet(folder / prediction_file, index=False)
    if source != cv.input_hashes(service, group, validation=True):
        raise ValueError('Input data changed during fitting')
    row = dict(service=service, feature_group=group, representation=representation, case_id=case['case_id'],
               best_alpha=best['best_alpha'], mean_cv_MAE=best['mean_cv_MAE'], mean_cv_RMSE=best['mean_cv_RMSE'],
               train_rows=len(X), validation_rows=len(Xv), run_id=run_id, model_file=model_file,
               prediction_file=prediction_file, reused=False, new_fit=True,
               **{f'{split}_{name}': values[name] for split, values in metrics.items() for name in ['MAE', 'RMSE', 'mean_error']})
    details = dict(source_sha256=source, origin_code_sha256=runtime_hashes(), run_id=run_id,
                   estimator_params=pipeline.named_steps['model'].get_params(), metrics=metrics,
                   artifact_sha256={name: cv.digest(folder / name) for name in [model_file, prediction_file]})
    print(f'PASS {service}/{group}: alpha={best["best_alpha"]:g}; May MAE={metrics["validation"]["MAE"]:.6f}', flush=True)
    return row, details


def save_validation(folder, meta, previous):
    if cv.read_json(folder / 'cau_hinh.json') != previous:
        raise ValueError('Metadata changed before checkpoint; refusing to overwrite')
    prior = previous.get('validation', {})
    if prior.get('results'):
        names = ['validation.csv'] + [r[k] for r in prior['results'] for k in ['model_file', 'prediction_file']]
        cv.check_artifacts(folder, prior['artifact_sha256'], names)
    saved = meta['validation']
    if saved['results']:
        names = [r[k] for r in saved['results'] for k in ['model_file', 'prediction_file']]
        if 'validation.csv' in saved['artifact_sha256']:
            names.append('validation.csv')
        cv.check_artifacts(folder, saved['artifact_sha256'], names)
        pd.DataFrame(saved['results']).to_csv(folder / 'validation.csv', index=False, encoding='utf-8-sig')
        saved['artifact_sha256']['validation.csv'] = cv.digest(folder / 'validation.csv')
    cv.write_json(folder / 'cau_hinh.json', meta)
    return json.loads(json.dumps(meta))


def validate_saved_results(folder, meta=None):
    """Kiểm chứng các mô hình đã lưu bằng predict, tuyệt đối không fit."""
    folder = Path(folder)
    current, _, _ = cv.load_results(folder)
    if meta is not None and current != meta:
        raise ValueError('Metadata changed during validation')
    meta, saved = current, current['validation']
    if (saved.get('status') != 'completed' or saved.get('test_evaluated') is not False
            or saved.get('validation_used_for_model_selection') is not True
            or saved['runtime_sha256'] != runtime_hashes()):
        raise ValueError('Completed compatible validation results are required; no automatic refit')
    cases = select_candidates(meta, saved['services'])
    rows = saved['results']
    expected = {(c['service'], c['feature_group']): c for c in cases}
    if (len(rows) != len(expected) or {(r['service'], r['feature_group']) for r in rows} != set(expected)
            or set(saved['case_details']) != {f'{s}_{g}' for s, g in expected}):
        raise ValueError('Incomplete validation candidate matrix')
    names = ['validation.csv'] + [r[k] for r in rows for k in ['model_file', 'prediction_file']]
    cv.check_artifacts(folder, saved['artifact_sha256'], names)
    csv = pd.read_csv(folder / 'validation.csv')
    if set(csv.columns) != set(pd.DataFrame(rows).columns):
        raise ValueError('Incomplete validation CSV columns')
    pd.testing.assert_frame_equal(csv, pd.DataFrame(rows)[csv.columns], check_dtype=False, rtol=1e-12, atol=1e-12)
    for row in rows:
        service, group = row['service'], row['feature_group']
        case = expected[service, group]
        details = saved['case_details'][f'{service}_{group}']
        metric_fields = {'n_samples', 'MAE', 'RMSE', 'mean_error', 'zero_target_fraction'}
        if (set(details['metrics']) != {'train', 'validation'}
                or any(set(values) != metric_fields for values in details['metrics'].values())):
            raise ValueError('Incomplete saved train/validation metrics')
        if (row['case_id'] != case['case_id'] or row['representation'] != case['representation']
                or row['model_file'] != f'mo_hinh/{service}_{group}.joblib'
                or row['prediction_file'] != f'du_doan/{service}_{group}.parquet'
                or row['run_id'] != details['run_id'] or not row['run_id']
                or any(row[k] != case['best'][k] for k in ['best_alpha', 'mean_cv_MAE', 'mean_cv_RMSE'])
                or details['source_sha256'] != cv.input_hashes(service, group, validation=True)):
            raise ValueError('Saved candidate, run identity or input hashes differ')
        model = joblib.load(folder / row['model_file'])
        params = Ridge(**case['configuration']['estimator_params']).set_params(alpha=row['best_alpha']).get_params()
        if model.named_steps['model'].get_params() != params or details['estimator_params'] != params:
            raise ValueError('Saved model estimator differs from its selected CV configuration')
        zones = None
        for split in ['train', 'validation']:
            X, y, keys = load_split(case, split)
            if split == 'train':
                zones = set(keys.zone_id)
                if len(X) != case['train_rows']:
                    raise ValueError('Training row count differs from CV')
            elif set(keys.zone_id) != zones:
                raise ValueError('Validation zones differ from train')
            with threadpool_limits(limits=1):
                raw = model.predict(X)
            if split == 'validation':
                table = pd.read_parquet(folder / row['prediction_file'])
                for col, value in [('model_name', 'ridge_regression'), ('split', 'validation'), ('run_id', row['run_id'])]:
                    if col not in table or not table[col].eq(value).all():
                        raise ValueError('Prediction identity mismatch')
                np.testing.assert_array_equal(table.y_true, y)
                np.testing.assert_array_equal(table.y_pred_raw, raw)
            else:
                table = make_prediction_table(keys, y, raw, 'ridge_regression', split, row['run_id'])
            actual = score_prediction_table(table, reference_keys=keys)
            if (len(X) != row[f'{split}_rows'] or any(not np.isclose(actual[k], v, rtol=1e-12, atol=1e-12)
                    for k, v in details['metrics'][split].items())
                    or any(not np.isclose(row[f'{split}_{k}'], actual[k], rtol=1e-12, atol=1e-12)
                           for k in ['MAE', 'RMSE', 'mean_error'])):
                raise ValueError('Saved validation/train metrics disagree with direct predictions')
        if details['source_sha256'] != cv.input_hashes(service, group, validation=True):
            raise ValueError('Data changed while verifying saved results')
    same_validation_targets(folder, rows)
    if saved.get('selected_models') != select_validation_winners(rows):
        raise ValueError('Saved selection differs from May MAE/RMSE')
    cv.check_artifacts(folder, saved['artifact_sha256'], names)
    if cv.read_json(folder / 'cau_hinh.json') != meta:
        raise ValueError('Metadata changed while verifying saved results')
    return rows


def run_validation_comparison(services, folder):
    folder = Path(folder)
    meta, _, _ = cv.load_results(folder)
    if 'validation' in meta:
        rows = validate_saved_results(folder, meta)
        if not set(services).issubset(meta['validation']['services']):
            raise ValueError('Requested service is absent from saved validation')
        print('PASS saved validation: verified models, predictions and selection; zero fits.', flush=True)
        return [r for r in rows if r['service'] in services]
    if any((folder / name).exists() for name in ['validation.csv', 'mo_hinh', 'du_doan']):
        raise FileExistsError('Validation artifacts exist without metadata; refusing to fit or overwrite')
    # Freeze every candidate and CV receipt before any May fitting/scoring.
    frozen = json.dumps(meta['cv'], sort_keys=True)
    previous = json.loads(json.dumps(meta))
    cases = select_candidates(meta, services)
    saved = dict(status='running', run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8],
                 services=list(services), feature_groups=meta['cv']['configuration']['feature_groups'],
                 validation_used_for_model_selection=True, test_evaluated=False,
                 selection_rule='lowest May MAE; ties May RMSE, then feature-group order',
                 results=[], case_details={}, runtime_sha256=runtime_hashes(), artifact_sha256={})
    meta['validation'] = saved
    case = None
    try:
        previous = save_validation(folder, meta, previous)
        for case in cases:
            current, _, _ = cv.load_results(folder)
            if frozen != json.dumps(current['cv'], sort_keys=True) or saved['runtime_sha256'] != runtime_hashes():
                raise ValueError('CV candidate sources or validation code changed')
            row, details = fit_candidate(case, folder, saved['run_id'])
            current, _, _ = cv.load_results(folder)
            if frozen != json.dumps(current['cv'], sort_keys=True) or saved['runtime_sha256'] != runtime_hashes():
                raise ValueError('CV candidate sources or validation code changed during fit')
            saved['results'].append(row)
            saved['case_details'][f'{row["service"]}_{row["feature_group"]}'] = details
            saved['artifact_sha256'].update(details['artifact_sha256'])
            previous = save_validation(folder, meta, previous)
        same_validation_targets(folder, saved['results'])
        current, _, _ = cv.load_results(folder)
        if frozen != json.dumps(current['cv'], sort_keys=True) or saved['runtime_sha256'] != runtime_hashes():
            raise ValueError('Frozen CV or code changed before selection')
        saved.update(status='completed', selected_models=select_validation_winners(saved['results']),
                     finished_utc=datetime.now(timezone.utc).isoformat())
        previous = save_validation(folder, meta, previous)
        validate_saved_results(folder, meta)
        print(f'Completed {len(saved["results"])} validation candidates.', flush=True)
        names = ['validation.csv'] + [r[k] for r in saved['results'] for k in ['model_file', 'prediction_file']]
        cv.check_artifacts(folder, saved['artifact_sha256'], names)
        if cv.read_json(folder / 'cau_hinh.json') != previous:
            raise ValueError('Metadata changed after final validation')
        return saved['results']
    except BaseException as exc:
        saved.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                     failed_case=case['case_id'] if case else None, error=f'{type(exc).__name__}: {exc}')
        saved.pop('selected_models', None)
        saved['finished_utc'] = datetime.now(timezone.utc).isoformat()
        # Keep original artifact receipts and external CV edits; never re-baseline on failure.
        current = cv.read_json(folder / 'cau_hinh.json')
        if current.get('validation') == previous.get('validation'):
            current['validation'] = saved
            cv.write_json(folder / 'cau_hinh.json', current)
        raise


def main():
    parser = argparse.ArgumentParser(description='Refit group winners or verify compact saved validation; May only.')
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--results', help='Compact result directory; default Ket_qua')
    args = parser.parse_args()
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    run_validation_comparison(services, Path(args.results) if args.results else HERE / 'Ket_qua')


if __name__ == '__main__':
    main()

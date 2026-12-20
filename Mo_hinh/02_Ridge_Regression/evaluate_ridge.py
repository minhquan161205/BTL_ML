"""Chấm June bằng pipeline đã chốt; phân tích lỗi/biểu đồ, không có đường fit."""
import argparse
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import train_ridge_experiments as cv
from evaluation import make_prediction_table, score_prediction_table

HERE = Path(__file__).resolve().parent
FIGURES = ['01_validation.png', '02_test_baseline.png', '03_test_predictions.png',
           '04_cv_alpha.png', '05_test_hour.png']
PROTOCOL = dict(baseline_selection_split='validation', test_used_for_selection=False,
                train_period='2023-01 through 2023-04; no May refit',
                prediction_protocol='hourly rolling history; stored same-hour weather; clip zero, no rounding')


def load_test(case):
    service, group = case['service'], case['feature_group']
    X, y, keys = cv.load_data(service, group, 'test')
    _, train_y, train_keys = cv.load_data(service, group, 'train')
    if len(keys) != 7200 or keys.target_hour.nunique() != 720 or set(keys.zone_id) != set(train_keys.zone_id):
        raise ValueError('Test requires the complete June grid and the training zones')
    return X, y, keys, train_y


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
    if set(selected) != {'yellow', 'green'} or any(
            r['feature_group'] != 'F2' or r['representation'] != 'interaction' for r in selected.values()):
        raise ValueError('Final test uses the two selected F2 interaction models')
    return [dict(row, selected=row) for row in [selected['yellow'], selected['green']]]


def predict_case(case, folder, run_id):
    service, selected = case['service'], case['selected']
    X, y, keys, train_y = load_test(case)
    model = joblib.load(folder / selected['model_file'])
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
    return rows, table, summarize_errors(table, q)


def evaluate(folder):
    folder = Path(folder)
    meta = cv.load_results(folder, 'validation')
    if 'test' in meta:
        meta = cv.load_results(folder, 'test')
        print('Loaded saved June results; zero fits.')
        return meta
    names = ['test.csv', 'loi.csv', 'du_doan/yellow_test.parquet', 'du_doan/green_test.parquet']
    if any((folder / name).exists() for name in names):
        raise FileExistsError('Use a new result folder for a new experiment')
    baseline = cv.read_json(cv.STEP6 / 'Ket_qua/selected_baseline.json')
    if baseline['status'] != 'completed' or baseline['selection_split'] != 'validation' or any(
            baseline['services'][s]['model_name'] != 'lag_168' for s in ['yellow', 'green']):
        raise ValueError('lag_168 must be selected on validation before test')
    saved = dict(status='running', run_id='test_' + uuid.uuid4().hex[:12],
                 selected_models=meta['validation']['selected_models'], **PROTOCOL, results=[])
    meta['test'] = saved
    cv.write_json(folder / 'cau_hinh.json', meta)
    groups = []
    for case in candidates(meta):
        rows, predictions, errors = predict_case(case, folder, saved['run_id'])
        predictions.to_parquet(folder / rows[0]['prediction_file'], index=False)
        saved['results'].extend(rows)
        groups.append(errors)
    cv.write_tables(folder, {'test.csv': pd.DataFrame(saved['results']),
                             'loi.csv': pd.concat(groups, ignore_index=True)})
    saved['status'] = 'completed'
    cv.write_json(folder / 'cau_hinh.json', meta)
    print('Saved June results for two selected Ridge models and lag_168; zero fits.')
    return meta


def main():
    parser = argparse.ArgumentParser(description='Evaluate frozen Ridge models on June; no fitting.')
    parser.add_argument('--results', type=Path, default=HERE / 'Ket_qua')
    parser.add_argument('--plots', action='store_true', help='Draw missing report figures')
    args = parser.parse_args()
    meta = evaluate(args.results)
    if args.plots:
        from plot_ridge import render
        render(args.results, meta=meta)


if __name__ == '__main__':
    main()

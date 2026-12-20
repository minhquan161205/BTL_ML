"""Refit các ứng viên CV trên tháng 1–4, chọn bộ bằng tháng 5; không đọc test."""
import argparse
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import train_ridge_experiments as cv
from evaluation import make_prediction_table, regression_metrics, score_prediction_table

HERE = Path(__file__).resolve().parent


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


def same_validation_targets(folder, rows):
    for service in dict.fromkeys(r['service'] for r in rows):
        reference = None
        for row in rows:
            if row['service'] == service:
                labels = pd.read_parquet(folder / row['prediction_file'],
                                         columns=['service_type', 'zone_id', 'target_hour', 'y_true'])
                if reference is not None:
                    pd.testing.assert_frame_equal(labels, reference, check_dtype=False, check_exact=True)
                reference = labels


def fit_candidate(case, folder, run_id):
    service, group, representation = (case[k] for k in ['service', 'feature_group', 'representation'])
    config, best = case['configuration'], case['best']
    schema = cv.read_json(cv.schema_path(group))
    pipeline = cv.make_experiment_pipeline(Ridge(**config['estimator_params']), group, schema, representation)
    pipeline.set_params(**best['params'])
    X, y, _ = cv.load_data(service, group, 'train')
    Xv, yv, kv = cv.load_data(service, group, 'validation')
    model_file, prediction_file = f'mo_hinh/{service}_{group}.joblib', f'du_doan/{service}_{group}.parquet'
    with threadpool_limits(limits=1):
        pipeline.fit(X, y)
        train_raw, raw = pipeline.predict(X), pipeline.predict(Xv)
    joblib.dump(pipeline, folder / model_file)
    predictions = make_prediction_table(kv, yv, raw, 'ridge_regression', 'validation', run_id)
    metrics = dict(train=regression_metrics(y, train_raw),
                   validation=score_prediction_table(predictions, reference_keys=kv))
    predictions.to_parquet(folder / prediction_file, index=False)
    row = dict(service=service, feature_group=group, representation=representation, case_id=case['case_id'],
               best_alpha=best['best_alpha'], mean_cv_MAE=best['mean_cv_MAE'], mean_cv_RMSE=best['mean_cv_RMSE'],
               train_rows=len(X), validation_rows=len(Xv), run_id=run_id, model_file=model_file,
               prediction_file=prediction_file,
               **{f'{split}_{name}': values[name] for split, values in metrics.items() for name in ['MAE', 'RMSE', 'mean_error']})
    print(f'PASS {service}/{group}: alpha={best["best_alpha"]:g}; May MAE={metrics["validation"]["MAE"]:.6f}', flush=True)
    return row


def run_validation_comparison(services, folder):
    folder = Path(folder)
    meta = cv.load_results(folder)
    if 'validation' in meta:
        saved = cv.load_results(folder, 'validation')['validation']
        if not set(services).issubset(saved['services']):
            raise ValueError('Requested service is absent from saved validation')
        print('Loaded saved validation; zero fits.')
        return [r for r in saved['results'] if r['service'] in services]
    if any((folder / name).exists() for name in ['validation.csv', 'mo_hinh', 'du_doan']):
        raise FileExistsError('Use a new result folder for a new experiment')
    cases = select_candidates(meta, services)  # Chốt ứng viên bằng CV trước khi đọc tháng 5.
    for name in ['mo_hinh', 'du_doan']:
        (folder / name).mkdir()
    saved = dict(status='running', run_id=uuid.uuid4().hex[:12], services=list(services))
    meta['validation'] = saved
    cv.write_json(folder / 'cau_hinh.json', meta)
    rows = [fit_candidate(case, folder, saved['run_id']) for case in cases]
    same_validation_targets(folder, rows)
    cv.write_tables(folder, {'validation.csv': pd.DataFrame(rows)})
    saved.update(status='completed', results=rows, selected_models=select_validation_winners(rows))
    cv.write_json(folder / 'cau_hinh.json', meta)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Refit CV winners or read saved validation; May only.')
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--results', help='Compact result directory; default Ket_qua')
    args = parser.parse_args()
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    run_validation_comparison(services, Path(args.results) if args.results else HERE / 'Ket_qua')


if __name__ == '__main__':
    main()

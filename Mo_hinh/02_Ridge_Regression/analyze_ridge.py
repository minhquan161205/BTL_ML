"""Đối chiếu L2 và độ nhạy hệ số trên train/May; chẩn đoán test đã lưu."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits

import train_ridge_experiments as cv

HERE = Path(__file__).resolve().parent
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]


class LinearInteractions(cv.RidgeInteractions):
    """Tương tác Linear v2: slim TS + holiday×temperature; không spline/poly/IRLS."""

    def fit(self, X, y=None):
        super().fit(X, y)
        self.ts_cols_ = ['numeric__'+c for c in ['lag_1', 'lag_24', 'lag_168', 'rolling_mean_24']
                         if 'numeric__'+c in X]
        names = list(self.keep_cols_)

        def cross(*groups):
            result = ['']
            for group in groups:
                result = [a+' × '+b if a else b for a in result for b in group]
            names.extend(result)

        z, h, d, w = self.zone_cols_, self.hour_cols_, self.dow_cols_, self.wknd_col_
        cross(z, h)
        cross(z, h, w)
        cross(h, w)
        cross(z, w)
        cross(d, h)
        cross(z, d)
        cross(z, self.rush_col_)
        if self.hol_col_:
            cross(self.hol_col_, self.hol_lag_cols_)
            cross(self.bef_hol_col_, self.hol_lag_cols_[:2])
            cross(self.aft_hol_col_, self.hol_lag_cols_[:2])
            cross(self.hol_col_, ['hour_sin', 'hour_cos'])
        self.temperature_position_ = len(names)
        self.add_temperature_ = bool(self.hol_col_ and 'numeric__temperature_2m' in X)
        if self.add_temperature_:
            cross(self.hol_col_, ['numeric__temperature_2m'])
        cross(self.rush_col_, self.rush_lag_cols_)
        cross(z, self.ts_cols_)
        cross(h, self.ts_cols_)
        cross(w, self.ts_cols_)
        self.names_ = np.asarray(names, dtype=object)
        return self

    def transform(self, X):
        Z = super().transform(X)
        if self.add_temperature_:
            extra = X[self.hol_col_].to_numpy()*X[['numeric__temperature_2m']].to_numpy()
            at = self.temperature_position_
            Z = np.column_stack([Z[:, :at], extra, Z[:, at:]])
        return Z

    def get_feature_names_out(self, input_features=None):
        return self.names_.copy()


def make_pipeline(estimator, representation, schema):
    pipeline = cv.make_experiment_pipeline(estimator, 'F2', schema, 'base')
    if representation == 'interaction':
        pipeline.named_steps['preprocess'].set_output(transform='pandas')
        pipeline.steps.insert(-1, ('basis', LinearInteractions()))
    elif representation != 'base':
        raise ValueError('Expected base or interaction')
    return pipeline


def fit_metrics(Z, y, Zv, yv, alpha):
    """Hai bên cùng SSE, intercept không phạt; alpha=0 dùng OLS/SVD thật."""
    model = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    model.fit(Z, y)
    values = {f'{split}_{k}': v for split, target, raw in
              [('train', y, model.predict(Z)), ('cv', yv, model.predict(Zv))]
              for k, v in cv.metrics(target, raw).items()}
    values['coef_l2'] = float(np.linalg.norm(model.coef_))
    return model, values


def coefficient_sensitivity(Z, y, keys, alpha, names, references):
    """Giữ nguyên tọa độ đã fit trên train; bỏ một tuần mỗi tháng, chỉ refit estimator."""
    hours = pd.DatetimeIndex(keys.target_hour)
    if set(hours.month) != {1, 2, 3, 4}:
        raise ValueError('Sensitivity uses Jan-Apr training only')
    masks, blocks = [], []
    for month in range(1, 5):
        removed = (hours.month == month) & (hours.day >= 8) & (hours.day < 15)
        if not removed.any() or removed.all():
            raise ValueError('Each perturbation must remove a nonempty seven-day block')
        masks.append(~removed)
        blocks.append(dict(month=month, start_day=8, end_day_exclusive=15,
                           removed_rows=int(removed.sum()), kept_rows=int((~removed).sum())))
    result, deviations = {}, {}
    for name, estimator in [('OLS', LinearRegression()), ('Ridge', Ridge(alpha=alpha))]:
        reference = references[name]
        coefs = np.stack([estimator.fit(Z[mask], np.asarray(y)[mask]).coef_.copy() for mask in masks])
        sd = coefs.std(axis=0, ddof=0)
        deviations[name] = sd
        result[name] = dict(reference_norm=float(np.linalg.norm(reference)),
                            rms_coefficient_sd=float(np.sqrt(np.mean(sd**2))),
                            max_coefficient_sd=float(sd.max()),
                            mean_change_l2=float(np.linalg.norm(coefs-reference, axis=1).mean()),
                            reference_coefficients=reference.tolist(),
                            perturbed_coefficients=coefs.tolist())
    # Chọn bằng dao động OLS trên train; không chọn theo test hoặc chọn riêng cho Ridge.
    indices = np.argsort(-deviations['OLS'], kind='stable')[:8]
    result['top_features'] = [dict(name=str(names[i]), column=int(i),
                                  OLS_sd=float(deviations['OLS'][i]),
                                  Ridge_sd=float(deviations['Ridge'][i])) for i in indices]
    result['blocks'] = blocks
    return result


def residual_diagnostics(table):
    """Sai số = dự đoán - thực tế; tương quan chỉ giữa các giờ cùng vùng."""
    columns = ['zone_id', 'target_hour', 'y_true', 'y_pred_raw', 'y_pred']
    if not set(columns).issubset(table) or table.empty:
        raise ValueError('Missing saved prediction columns or rows')
    if table.duplicated(['zone_id', 'target_hour']).any():
        raise ValueError('Duplicate zone-hour prediction')
    if not np.isfinite(table[['y_true', 'y_pred_raw', 'y_pred']].to_numpy()).all():
        raise ValueError('Nonfinite predictions')
    if (table.y_true < 0).any() or not np.array_equal(table.y_pred, np.maximum(table.y_pred_raw, 0)):
        raise ValueError('Invalid target or clipping protocol')
    summaries = []
    for kind, column in [('raw', 'y_pred_raw'), ('clipped', 'y_pred')]:
        error = (table[column]-table.y_true).to_numpy()
        summaries.append(dict(kind=kind, n=len(error), MAE=float(np.abs(error).mean()),
                              RMSE=float(np.sqrt(np.mean(error**2))), mean_error=float(error.mean())))
    correlations = []
    for zone, part in table.groupby('zone_id', sort=True):
        part = part.sort_values('target_hour')
        times = pd.DatetimeIndex(part.target_hour)
        if len(times) <= max(LAGS) or not np.all(np.diff(times.asi8) == pd.Timedelta(hours=1).value):
            raise ValueError('Lag diagnostics require complete hourly series per zone')
        for lag in LAGS:
            row = dict(zone_id=int(zone), lag=lag, pairs=len(part)-lag)
            for kind, column in [('raw', 'y_pred_raw'), ('clipped', 'y_pred')]:
                error = (part[column]-part.y_true).to_numpy()
                left, right = error[lag:], error[:-lag]
                value = np.corrcoef(left, right)[0, 1] if left.std() > 0 and right.std() > 0 else np.nan
                row[kind] = float(value) if np.isfinite(value) else None
            correlations.append(row)
    return dict(summaries=summaries, negative_raw_count=int((table.y_pred_raw < 0).sum()),
                lag_correlations=correlations)


def search_representation(X, y, keys, schema, representation, settings):
    cached = []
    for train, holdout in cv.get_cv_indices(keys):
        transform = make_pipeline(Ridge(), representation, schema)[:-1]
        Z = transform.fit_transform(X.iloc[train], y[train])
        cached.append((Z, y[train], transform.transform(X.iloc[holdout]), y[holdout]))
    rows = []

    def evaluate(alphas, phase):
        for alpha in alphas:
            fold_results = [fit_metrics(*data, alpha)[1] for data in cached]
            row = dict(alpha=float(alpha), phase=phase, folds=fold_results)
            row.update({key: float(np.mean([f[key] for f in fold_results])) for key in fold_results[0]})
            row['std_cv_MAE'] = float(np.std([f['cv_MAE'] for f in fold_results]))
            rows.append(row)

    evaluate([0.], 'OLS')
    evaluate(settings['alphas'], 'coarse')
    coarse = min(rows[1:], key=lambda r: r['cv_MAE'])['alpha']
    fine = cv.refined_alphas(coarse, settings)
    evaluate(fine, 'fine')
    best = min(rows[1:], key=lambda r: r['cv_MAE'])
    return rows, best['alpha']


def run_analysis(folder):
    folder = Path(folder)
    if (folder/'chan_doan.json').exists():
        print('Loaded saved diagnostics; zero fits.', flush=True)
        return cv.read_json(folder/'chan_doan.json')['data']
    cv.load_results(folder, 'test')
    schema = cv.read_json(cv.data_directory('F2')/'feature_schema_v2.json')
    settings = cv.read_json(HERE/'ridge_experiments.json')
    data = dict(scikit_learn_version=cv.SKLEARN_VERSION, settings=settings, cases=[], residuals={})
    with threadpool_limits(limits=1):
        for service in ['yellow', 'green']:
            X, y, keys = cv.load_data(service, 'F2', 'train')
            selected = []
            # Chọn xong mọi alpha của dịch vụ trước khi đọc nhãn May.
            for representation in ['base', 'interaction']:
                curve, alpha = search_representation(X, y, keys, schema, representation, settings)
                selected.append((representation, curve, alpha))
                print(f'PASS CV {service}/{representation}: alpha={alpha:g}', flush=True)
            Xv, yv, _ = cv.load_data(service, 'F2', 'validation')
            for representation, curve, alpha in selected:
                transform = make_pipeline(Ridge(), representation, schema)[:-1]
                Z = transform.fit_transform(X, y)
                Zv, names = transform.transform(Xv), transform.get_feature_names_out()
                comparison, references = [], {}
                for model_name, penalty in [('OLS', 0.), ('Ridge', alpha)]:
                    model, values = fit_metrics(Z, y, Zv, yv, penalty)
                    references[model_name] = model.coef_.copy()
                    comparison.append(dict(model=model_name, alpha=penalty, parameters=model.get_params(),
                                           **{k.replace('cv_', 'validation_'): v for k, v in values.items()}))
                stability = coefficient_sensitivity(Z, y, keys, alpha, names, references)
                data['cases'].append(dict(service=service, representation=representation, columns=Z.shape[1],
                                          alpha=alpha, curve=curve, comparison=comparison, stability=stability))
                print(f'PASS sensitivity and May {service}/{representation}: {Z.shape[1]} columns', flush=True)
                del Z, Zv, transform
            table = pd.read_parquet(folder/f'du_doan/{service}_test.parquet')
            residuals = residual_diagnostics(table)
            data['residuals'][service] = residuals
    from plot_ridge import draw_diagnostics
    target = folder / 'Bieu_do'
    target.mkdir(exist_ok=True)
    draw_diagnostics(folder, data, target)
    cv.write_json(folder / 'chan_doan.json', dict(data=data))
    print('PASS diagnostics: one JSON and three PNGs saved.', flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description='Compare OLS/Ridge on train/May and diagnose saved June predictions.')
    parser.add_argument('--results', type=Path, default=HERE/'Ket_qua')
    args = parser.parse_args()
    run_analysis(args.results)


if __name__ == '__main__':
    main()

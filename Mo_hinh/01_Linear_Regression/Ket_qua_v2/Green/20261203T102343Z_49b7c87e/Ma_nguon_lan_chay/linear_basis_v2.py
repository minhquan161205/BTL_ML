"""Thành phần mở rộng cho mô hình Linear Regression trên bộ đặc trưng V2.

Hỗ trợ dữ liệu đầu vào dạng DataFrame (từ preprocessing_v2.make_preprocessor_v2
với set_output='pandas') để nhận diện cột theo tên, an toàn tuyệt đối khi số
danh mục (borough, weather_code) thay đổi giữa Yellow/Green hoặc giữa các fold CV.
"""
import logging
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

LOGGER = logging.getLogger('linear_regression_v2')

# Tập con các đặc trưng trễ/trượt ít đa cộng tuyến dùng để nhân tương tác với vùng & giờ.
INT_TS_COMPACT = [
    'numeric__lag_1', 'numeric__lag_2', 'numeric__lag_24', 'numeric__lag_168',
    'numeric__rolling_mean_24', 'numeric__rolling_std_24',
]
INT_TS_MED = [
    'numeric__lag_1', 'numeric__lag_2', 'numeric__lag_3', 'numeric__lag_6',
    'numeric__lag_24', 'numeric__lag_168',
    'numeric__rolling_mean_12', 'numeric__rolling_mean_24', 'numeric__rolling_std_24',
]
# Chỉ mở rộng cơ sở phi tuyến trên chuỗi lag/rolling (không áp dụng lên nhiệt độ để tránh ngoại suy theo mùa).
BASIS_TS_ONLY = [
    'numeric__lag_1', 'numeric__lag_2', 'numeric__lag_3', 'numeric__lag_6',
    'numeric__lag_12', 'numeric__lag_24', 'numeric__lag_168',
    'numeric__rolling_mean_3', 'numeric__rolling_mean_6',
    'numeric__rolling_mean_12', 'numeric__rolling_mean_24', 'numeric__rolling_std_24',
]
# Các cột thời tiết có nguy cơ đa cộng tuyến cao hoặc ít mẫu theo từng mã WMO ở fold đầu.
REDUNDANT_WEATHER_NUMERIC = {
    'numeric__apparent_temperature',
    'numeric__rain',
    'numeric__wind_gusts_10m',
}


class RichLinearBasisV2(BaseEstimator, TransformerMixin):
    """Tạo không gian tương tác không gian-thời gian và cơ sở phi tuyến cho bộ đặc trưng V2."""

    def __init__(
        self,
        interaction_mode='compact',
        weather_mode='core',
        rush_zone_int=True,
        num_basis='spline',
        n_knots=6,
        knots='quantile',
    ):
        self.interaction_mode = interaction_mode
        self.weather_mode = weather_mode
        self.rush_zone_int = rush_zone_int
        self.num_basis = num_basis
        self.n_knots = n_knots
        self.knots = knots

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise ValueError('RichLinearBasisV2 yeu cau DataFrame tu preprocessor.set_output(transform="pandas")')

        cols = list(X.columns)
        self.feature_names_in_ = cols
        self.zone_cols_ = [c for c in cols if c.startswith('categorical__zone_id_')]
        self.hour_cols_ = [c for c in cols if c.startswith('categorical__hour_')]
        self.dow_cols_ = [c for c in cols if c.startswith('categorical__day_of_week_')]
        self.wknd_col_ = ['categorical__is_weekend_1'] if 'categorical__is_weekend_1' in cols else []
        self.rush_col_ = ['categorical__is_rush_hour_1'] if 'categorical__is_rush_hour_1' in cols else []

        # Loại cột trùng tuyến tính hoàn toàn (rolling_mean_1 == lag_1; tọa độ/borough cố định theo zone_id).
        drop_cols = {'numeric__rolling_mean_1', 'numeric__latitude', 'numeric__longitude'}
        drop_cols |= {c for c in cols if c.startswith('categorical__borough_')}
        if self.weather_mode == 'core':
            drop_cols |= REDUNDANT_WEATHER_NUMERIC
            drop_cols |= {c for c in cols if c.startswith('categorical__weather_code_')}

        self.keep_cols_ = [c for c in cols if c not in drop_cols]

        ts_source = INT_TS_COMPACT if self.interaction_mode == 'compact' else INT_TS_MED
        self.ts_cols_ = [c for c in ts_source if c in cols]
        self.basis_cols_ = [c for c in BASIS_TS_ONLY if c in cols]

        self._num_tf = None
        if self.interaction_mode != 'none' and self.basis_cols_:
            vals = X[self.basis_cols_].to_numpy(dtype=np.float64)
            if self.num_basis == 'spline':
                self._num_tf = SplineTransformer(
                    n_knots=self.n_knots,
                    degree=2,
                    knots=self.knots,
                    include_bias=False,
                )
                self._num_tf.fit(vals)
            elif self.num_basis == 'poly2':
                self._num_tf = PolynomialFeatures(degree=2, include_bias=False)
                self._num_tf.fit(vals)
        return self

    def transform(self, X):
        X_arr = X[self.keep_cols_].to_numpy(dtype=np.float64)
        if self.interaction_mode == 'none':
            return X_arr

        zones = X[self.zone_cols_].to_numpy(dtype=np.float64)
        hours = X[self.hour_cols_].to_numpy(dtype=np.float64)
        dows = X[self.dow_cols_].to_numpy(dtype=np.float64)
        wknd = X[self.wknd_col_].to_numpy(dtype=np.float64) if self.wknd_col_ else None

        blocks = [X_arr]
        if zones.shape[1] and hours.shape[1]:
            blocks.append((zones[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
        if wknd is not None:
            if hours.shape[1]:
                blocks.append(hours * wknd)
            if zones.shape[1]:
                blocks.append(zones * wknd)
        if dows.shape[1] and hours.shape[1]:
            blocks.append((dows[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
        if zones.shape[1] and dows.shape[1]:
            blocks.append((zones[:, :, None] * dows[:, None, :]).reshape(len(X), -1))

        if self.rush_zone_int and self.rush_col_ and zones.shape[1]:
            blocks.append(zones * X[self.rush_col_].to_numpy(dtype=np.float64))

        if self.ts_cols_:
            ts = X[self.ts_cols_].to_numpy(dtype=np.float64)
            if zones.shape[1]:
                blocks.append((zones[:, :, None] * ts[:, None, :]).reshape(len(X), -1))
            if hours.shape[1]:
                blocks.append((hours[:, :, None] * ts[:, None, :]).reshape(len(X), -1))
            if wknd is not None:
                blocks.append(wknd * ts)

        if self._num_tf is not None and self.basis_cols_:
            blocks.append(self._num_tf.transform(X[self.basis_cols_].to_numpy(dtype=np.float64)))

        return np.hstack(blocks)


class AdaptiveLinearRegressorV2(BaseEstimator, RegressorMixin):
    """Hồi quy tuyến tính mở rộng cho V2: OLS/WLS trên không gian đặc trưng tuyến tính hóa."""

    def __init__(
        self,
        fit_intercept=True,
        interaction_mode='compact',
        weather_mode='core',
        rush_zone_int=True,
        num_basis='spline',
        n_knots=6,
        knots='quantile',
        target_power=0.5,
        irls_steps=3,
    ):
        self.fit_intercept = fit_intercept
        self.interaction_mode = interaction_mode
        self.weather_mode = weather_mode
        self.rush_zone_int = rush_zone_int
        self.num_basis = num_basis
        self.n_knots = n_knots
        self.knots = knots
        self.target_power = target_power
        self.irls_steps = irls_steps

    def fit(self, X, y):
        t0 = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.float64)
        self.basis_ = RichLinearBasisV2(
            interaction_mode=self.interaction_mode,
            weather_mode=self.weather_mode,
            rush_zone_int=self.rush_zone_int,
            num_basis=self.num_basis,
            n_knots=self.n_knots,
            knots=self.knots,
        )
        Z = self.basis_.fit_transform(X, y_arr)
        y_t = (
            np.power(np.maximum(y_arr, 0.0), self.target_power)
            if self.target_power != 1.0
            else y_arr
        )

        self.reg_ = LinearRegression(fit_intercept=self.fit_intercept)
        self.reg_.fit(Z, y_t)

        eps = 0.25 if self.target_power < 1.0 else 1.0
        for _ in range(int(self.irls_steps)):
            residuals = np.abs(y_t - self.reg_.predict(Z))
            weights = 1.0 / np.maximum(residuals, eps)
            self.reg_.fit(Z, y_t, sample_weight=weights)

        elapsed = time.perf_counter() - t0
        LOGGER.info(
            'Fit AdaptiveLinearRegressorV2(n=%d, d_in=%d, d_exp=%d, mode=%s, weather=%s, basis=%s, p=%.2f, irls=%d) in %.2fs',
            len(y_arr),
            X.shape[1],
            Z.shape[1],
            self.interaction_mode,
            self.weather_mode,
            self.num_basis,
            self.target_power,
            self.irls_steps,
            elapsed,
        )
        return self

    def predict(self, X):
        Z = self.basis_.transform(X)
        pred_t = self.reg_.predict(Z)
        if self.target_power != 1.0:
            return np.power(np.maximum(pred_t, 0.0), 1.0 / self.target_power)
        return pred_t

"""KIẾN TRÚC LINEAR BASIS V2 (HỢP NHẤT TOÀN DIỆN TỪ V2+ & V3): TỐI ƯU HÓA MÔ HÌNH TUYẾN TÍNH.

Chạy trên bộ dữ liệu đặc trưng V2 đã dọn sạch triệt để 5 nhóm nhiễu/đa cộng tuyến
tại Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/ (21 đặc trưng cốt lõi: 9 danh mục + 12 số;
đã loại bỏ hoàn toàn rolling_mean_1, borough/lat/lon, hour/dow sin/cos, lag_3/6/12, rolling_mean_3/6/12,
weather_code, apparent_temperature, rain, wind_gusts_10m).

Kế thừa và hợp nhất toàn bộ tinh hoa tuyến tính hóa:
1. Tương tác không gian–thời gian có chọn lọc: zone x hour, zone x hour x is_weekend,
   dow x hour, zone x dow, zone x is_rush_hour, holiday/cận lễ x lag & hour_sin/cos, rush x lag,
   và trọng số lag thích nghi cho nhóm biến chuỗi thời gian cốt lõi (INT_TS_COMPACT).
2. B-Spline bậc 2 theo phân vị tinh gọn (n_knots=4) trên 12 biến lag/rolling.
3. Zone x Spline(lag_1): cho phép từng zone học đường cong phi tuyến riêng theo nhu cầu giờ liền trước.
4. Tương tác đa thức bậc 3 có chọn lọc trên 4 lag cốt lõi (lag_1, lag_24, lag_168, rolling_mean_24).
5. Biến đổi ổn định phương sai y^p (p=0.6) + Group-wise Ridge Regularization (alpha_main, alpha_int, alpha_zone_nl)
   + Pseudo-Huber IRLS chuẩn hóa trọng số (mean(w) = 1.0).
"""
import logging
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

LOGGER = logging.getLogger('linear_regression_v2')

INT_TS_COMPACT = [
    'numeric__lag_1', 'numeric__lag_2', 'numeric__lag_24', 'numeric__lag_168',
    'numeric__rolling_mean_24', 'numeric__rolling_std_24',
]
BASIS_TS_ONLY = INT_TS_COMPACT
CORE_CROSS_LAGS = [
    'numeric__lag_1',
    'numeric__lag_24',
    'numeric__lag_168',
    'numeric__rolling_mean_24',
]


class RichLinearBasisV2(BaseEstimator, TransformerMixin):
    """Tạo không gian đặc trưng tuyến tính hóa phân nhóm cho V2 tối ưu."""

    def __init__(
        self,
        interaction_mode='compact',
        rush_zone_int=True,
        zone_hour_wknd=True,
        holiday_lag_int=True,
        rush_lag_int=True,
        n_knots=4,
        knots='quantile',
        poly_core_deg=3,
        zone_spline_cols=('lag_1',),
        zone_spline_knots=5,
        alpha_main=0.5,
        alpha_int=2.0,
        alpha_zone_nl=5.0,
    ):
        self.interaction_mode = interaction_mode
        self.rush_zone_int = rush_zone_int
        self.zone_hour_wknd = zone_hour_wknd
        self.holiday_lag_int = holiday_lag_int
        self.rush_lag_int = rush_lag_int
        self.n_knots = n_knots
        self.knots = knots
        self.poly_core_deg = poly_core_deg
        self.zone_spline_cols = zone_spline_cols
        self.zone_spline_knots = zone_spline_knots
        self.alpha_main = alpha_main
        self.alpha_int = alpha_int
        self.alpha_zone_nl = alpha_zone_nl

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise ValueError('RichLinearBasisV2 yeu cau DataFrame tu preprocessor.set_output(transform="pandas")')

        cols = list(X.columns)
        self.feature_names_in_ = cols
        self.keep_cols_ = cols
        self.n_main_ = len(self.keep_cols_)

        self.zone_cols_ = [c for c in cols if c.startswith('categorical__zone_id_')]
        self.hour_cols_ = [c for c in cols if c.startswith('categorical__hour_')]
        self.dow_cols_ = [c for c in cols if c.startswith('categorical__day_of_week_')]
        self.wknd_col_ = ['categorical__is_weekend_1'] if 'categorical__is_weekend_1' in cols else []
        self.rush_col_ = ['categorical__is_rush_hour_1'] if 'categorical__is_rush_hour_1' in cols else []
        self.hol_col_ = ['categorical__is_holiday_1'] if 'categorical__is_holiday_1' in cols else []
        self.bef_hol_col_ = ['categorical__is_before_holiday_1'] if 'categorical__is_before_holiday_1' in cols else []
        self.aft_hol_col_ = ['categorical__is_after_holiday_1'] if 'categorical__is_after_holiday_1' in cols else []

        self.ts_cols_ = [c for c in INT_TS_COMPACT if c in cols]
        self.basis_cols_ = [c for c in BASIS_TS_ONLY if c in cols]
        self.hol_lag_cols_ = [c for c in CORE_CROSS_LAGS if c in cols]
        # Nếu hour_sin/cos không còn trong schema thô (tránh cộng tuyến trong Z_main),
        # dựng nội bộ vector trọng số Fourier từ các cột one-hot categorical__hour_<h> cho tương tác ngày lễ.
        self.hour_angles_ = np.array(
            [2.0 * np.pi * int(c.rsplit('_', 1)[-1]) / 24.0 for c in self.hour_cols_],
            dtype=np.float64,
        )
        self.hol_cyc_cols_ = [c for c in ['numeric__hour_sin', 'numeric__hour_cos'] if c in cols]
        self.rush_lag_cols_ = [c for c in ['numeric__lag_1', 'numeric__lag_2', 'numeric__lag_24', 'numeric__lag_168'] if c in cols]

        self._num_tf = None
        if self.interaction_mode != 'none' and self.basis_cols_ and int(self.n_knots) >= 2:
            self._num_tf = SplineTransformer(
                n_knots=int(self.n_knots),
                degree=2,
                knots=self.knots,
                include_bias=False,
            )
            self._num_tf.fit(X[self.basis_cols_].to_numpy(dtype=np.float64))

        self._poly_cols = [c for c in CORE_CROSS_LAGS if c in cols]
        self._poly_tf = None
        if self.interaction_mode != 'none' and int(self.poly_core_deg) >= 2 and self._poly_cols:
            self._poly_tf = PolynomialFeatures(degree=int(self.poly_core_deg), include_bias=False)
            self._poly_tf.fit(X[self._poly_cols].to_numpy(dtype=np.float64))

        self._zsp_cols = [f'numeric__{c}' for c in (self.zone_spline_cols or ()) if f'numeric__{c}' in cols]
        self._zsp = None
        if self.interaction_mode != 'none' and self._zsp_cols and self.zone_cols_:
            self._zsp = SplineTransformer(
                n_knots=int(self.zone_spline_knots),
                degree=2,
                knots='quantile',
                include_bias=False,
            )
            self._zsp.fit(X[self._zsp_cols].to_numpy(dtype=np.float64))

        return self

    def transform(self, X):
        Z_main = X[self.keep_cols_].to_numpy(dtype=np.float64)
        if self.interaction_mode == 'none':
            if self.alpha_main == 0.0:
                return Z_main
            return Z_main * (1.0 / np.sqrt(max(float(self.alpha_main), 1e-8)))

        zones = X[self.zone_cols_].to_numpy(dtype=np.float64)
        hours = X[self.hour_cols_].to_numpy(dtype=np.float64)
        dows = X[self.dow_cols_].to_numpy(dtype=np.float64)
        wknd = X[self.wknd_col_].to_numpy(dtype=np.float64) if self.wknd_col_ else None

        int_blocks = []
        if zones.shape[1] and hours.shape[1]:
            zh = (zones[:, :, None] * hours[:, None, :]).reshape(len(X), -1)
            int_blocks.append(zh)
            if self.zone_hour_wknd and wknd is not None:
                int_blocks.append(zh * wknd)
        if wknd is not None:
            if hours.shape[1]:
                int_blocks.append(hours * wknd)
            if zones.shape[1]:
                int_blocks.append(zones * wknd)
        if dows.shape[1] and hours.shape[1]:
            int_blocks.append((dows[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
        if zones.shape[1] and dows.shape[1]:
            int_blocks.append((zones[:, :, None] * dows[:, None, :]).reshape(len(X), -1))

        if self.rush_zone_int and self.rush_col_ and zones.shape[1]:
            int_blocks.append(zones * X[self.rush_col_].to_numpy(dtype=np.float64))

        if self.holiday_lag_int and self.hol_col_:
            hol = X[self.hol_col_].to_numpy(dtype=np.float64)
            if self.hol_lag_cols_:
                hl = X[self.hol_lag_cols_].to_numpy(dtype=np.float64)
                int_blocks.append(hol * hl)
                if self.bef_hol_col_:
                    int_blocks.append(X[self.bef_hol_col_].to_numpy(dtype=np.float64) * hl[:, :min(2, hl.shape[1])])
                if self.aft_hol_col_:
                    int_blocks.append(X[self.aft_hol_col_].to_numpy(dtype=np.float64) * hl[:, :min(2, hl.shape[1])])
            if self.hol_cyc_cols_:
                int_blocks.append(hol * X[self.hol_cyc_cols_].to_numpy(dtype=np.float64))
            elif hours.shape[1] and len(self.hour_angles_) == hours.shape[1]:
                h_sin = hours @ np.sin(self.hour_angles_)[:, None]
                h_cos = hours @ np.cos(self.hour_angles_)[:, None]
                int_blocks.append(hol * np.hstack([h_sin, h_cos]))

        if self.rush_lag_int and self.rush_col_ and self.rush_lag_cols_:
            int_blocks.append(X[self.rush_col_].to_numpy(dtype=np.float64) * X[self.rush_lag_cols_].to_numpy(dtype=np.float64))

        if self.ts_cols_:
            ts = X[self.ts_cols_].to_numpy(dtype=np.float64)
            if zones.shape[1]:
                int_blocks.append((zones[:, :, None] * ts[:, None, :]).reshape(len(X), -1))
            if hours.shape[1]:
                int_blocks.append((hours[:, :, None] * ts[:, None, :]).reshape(len(X), -1))
            if wknd is not None:
                int_blocks.append(wknd * ts)

        if self._num_tf is not None and self.basis_cols_:
            int_blocks.append(self._num_tf.transform(X[self.basis_cols_].to_numpy(dtype=np.float64)))

        Z_int = np.hstack(int_blocks) if int_blocks else np.empty((len(X), 0), dtype=np.float64)

        znl_blocks = []
        if self._poly_tf is not None and self._poly_cols:
            p_mat = self._poly_tf.transform(X[self._poly_cols].to_numpy(dtype=np.float64))
            znl_blocks.append(p_mat[:, len(self._poly_cols):])

        if self._zsp is not None and self._zsp_cols:
            z_mat = zones
            sp = self._zsp.transform(X[self._zsp_cols].to_numpy(dtype=np.float64))
            znl_blocks.append((z_mat[:, :, None] * sp[:, None, :]).reshape(len(X), -1))

        Z_znl = np.hstack(znl_blocks) if znl_blocks else np.empty((len(X), 0), dtype=np.float64)

        if self.alpha_main == 0.0 and self.alpha_int == 0.0 and self.alpha_zone_nl == 0.0:
            parts = [Z_main]
            if Z_int.shape[1] > 0:
                parts.append(Z_int)
            if Z_znl.shape[1] > 0:
                parts.append(Z_znl)
            return np.hstack(parts)

        s_main = 1.0 / np.sqrt(max(float(self.alpha_main), 1e-8))
        parts = [Z_main * s_main]
        if Z_int.shape[1] > 0:
            s_int = 1.0 / np.sqrt(max(float(self.alpha_int), 1e-8))
            parts.append(Z_int * s_int)
        if Z_znl.shape[1] > 0:
            s_znl = 1.0 / np.sqrt(max(float(self.alpha_zone_nl), 1e-8))
            parts.append(Z_znl * s_znl)
        return np.hstack(parts)


class AdaptiveLinearRegressorV2(BaseEstimator, RegressorMixin):
    """Mô hình Linear Basis V2 tối ưu: Group-wise Ridge + Pseudo-Huber IRLS chuẩn hóa trọng số."""

    def __init__(
        self,
        fit_intercept=True,
        interaction_mode='compact',
        rush_zone_int=True,
        zone_hour_wknd=True,
        holiday_lag_int=True,
        rush_lag_int=True,
        n_knots=4,
        knots='quantile',
        poly_core_deg=3,
        zone_spline_cols=('lag_1',),
        zone_spline_knots=5,
        alpha_main=0.5,
        alpha_int=2.0,
        alpha_zone_nl=5.0,
        target_power=0.6,
        irls_mode='pseudo_huber',
        irls_steps=3,
        huber_delta=1.0,
    ):
        self.fit_intercept = fit_intercept
        self.interaction_mode = interaction_mode
        self.rush_zone_int = rush_zone_int
        self.zone_hour_wknd = zone_hour_wknd
        self.holiday_lag_int = holiday_lag_int
        self.rush_lag_int = rush_lag_int
        self.n_knots = n_knots
        self.knots = knots
        self.poly_core_deg = poly_core_deg
        self.zone_spline_cols = zone_spline_cols
        self.zone_spline_knots = zone_spline_knots
        self.alpha_main = alpha_main
        self.alpha_int = alpha_int
        self.alpha_zone_nl = alpha_zone_nl
        self.target_power = target_power
        self.irls_mode = irls_mode
        self.irls_steps = irls_steps
        self.huber_delta = huber_delta

    def fit(self, X, y):
        t0 = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.float64)
        self.basis_ = RichLinearBasisV2(
            interaction_mode=self.interaction_mode,
            rush_zone_int=self.rush_zone_int,
            zone_hour_wknd=self.zone_hour_wknd,
            holiday_lag_int=self.holiday_lag_int,
            rush_lag_int=self.rush_lag_int,
            n_knots=self.n_knots,
            knots=self.knots,
            poly_core_deg=self.poly_core_deg,
            zone_spline_cols=self.zone_spline_cols,
            zone_spline_knots=self.zone_spline_knots,
            alpha_main=self.alpha_main,
            alpha_int=self.alpha_int,
            alpha_zone_nl=self.alpha_zone_nl,
        )
        Z = self.basis_.fit_transform(X, y_arr)
        self.d_expanded_ = int(Z.shape[1])

        y_t = (
            np.power(np.maximum(y_arr, 0.0), self.target_power)
            if self.target_power != 1.0
            else y_arr
        )

        use_ols = (self.alpha_main == 0.0 and self.alpha_int == 0.0 and self.alpha_zone_nl == 0.0)
        if use_ols:
            self.reg_ = LinearRegression(fit_intercept=self.fit_intercept)
        else:
            self.reg_ = Ridge(alpha=1.0, fit_intercept=self.fit_intercept)
        self.reg_.fit(Z, y_t)

        if self.irls_mode != 'none' and int(self.irls_steps) > 0:
            delta = float(self.huber_delta)
            eps = 0.25 if self.target_power < 1.0 else 1.0
            for _ in range(int(self.irls_steps)):
                res = np.abs(y_t - self.reg_.predict(Z))
                if self.irls_mode == 'pseudo_huber':
                    w = 1.0 / np.sqrt(1.0 + (res / delta) ** 2)
                elif self.irls_mode == 'l1':
                    w = 1.0 / np.maximum(res, eps)
                else:
                    raise ValueError(f'Unknown irls_mode: {self.irls_mode}')
                w = w / np.mean(w)
                self.reg_.fit(Z, y_t, sample_weight=w)

        elapsed = time.perf_counter() - t0
        LOGGER.info(
            'Fit AdaptiveLinearRegressorV2(n=%d, d_in=%d, d_exp=%d, knots=%d, poly=%d, zsp=%s, alpha=(%.2f,%.2f,%.2f), p=%.2f, irls=%s:%d@%.2f) in %.2fs',
            len(y_arr),
            X.shape[1],
            Z.shape[1],
            self.n_knots,
            self.poly_core_deg,
            self.zone_spline_cols,
            self.alpha_main,
            self.alpha_int,
            self.alpha_zone_nl,
            self.target_power,
            self.irls_mode,
            self.irls_steps,
            self.huber_delta,
            elapsed,
        )
        return self

    def predict(self, X):
        Z = self.basis_.transform(X)
        pred_t = self.reg_.predict(Z)
        if self.target_power != 1.0:
            return np.power(np.maximum(pred_t, 0.0), 1.0 / self.target_power)
        return pred_t

"""KIẾN TRÚC LINEAR BASIS V2 (100% THUẦN LINEAR REGRESSION OLS / WLS — KHÔNG DÙNG RIDGE).

Chạy trên bộ dữ liệu đặc trưng V2 sạch 21 thuộc tính (d_in = 65 cố định) tại
Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/.

Tuân thủ tuyệt đối ranh giới thuật toán của đồ án:
- Chỉ sử dụng `sklearn.linear_model.LinearRegression` (bình phương tối thiểu OLS và
  bình phương tối thiểu có trọng số WLS / Pseudo-Huber IRLS).
- Tuyệt đối KHÔNG sử dụng `Ridge` / phạt L2 (thuộc phạm vi `02_Ridge_Regression`),
  cây quyết định, hay mô hình ngoài nhánh tuyến tính.

Các cải tiến thuần Linear Basis đã kiểm chứng qua CV trên nền V2 sạch:
1. Tương tác không gian–thời gian có chọn lọc theo quy mô dịch vụ:
   - zone x hour, zone x hour x is_weekend, hour x wknd, zone x wknd.
   - Cho phép tỉa khối thưa (drop_dow_hour, drop_zone_dow) để tránh quá khớp OLS trên
     dữ liệu đếm thấp như Green, trong khi vẫn giữ đầy đủ cho Yellow.
   - Thu gọn khối tương tác chuỗi thời gian (slim_ts=True) về 4 biến cốt lõi
     [lag_1, lag_24, lag_168, rolling_mean_24] để loại bỏ 70 cột đa cộng tuyến trong OLS.
2. Chuyển mạch ngày lễ & cao điểm nâng cao:
   - holiday_lag_int + cặp Fourier giờ (sin/cos(2*pi*h/24)) dựng nội bộ từ cột one-hot hour.
   - rush_zone_int & rush_lag_int.
   - hol_temp=True: tương tác `is_holiday x temperature_2m` phân biệt lễ mùa đông lạnh vs lễ nắng ấm đầu hè.
3. Mở rộng cơ sở phi tuyến thuần tham số:
   - Quantile B-Spline tinh gọn (n_knots=4) trên 6 biến TS cốt lõi.
   - Tương tác đa thức bậc 2 có chọn lọc (poly_core_deg=2) trên 4 lag cốt lõi (giúp Yellow, tắt ở Green).
4. Biến đổi mục tiêu ổn định phương sai y^p (p=0.5 / 0.6) kết hợp Pseudo-Huber IRLS (WLS)
   chuẩn hóa trọng số (mean(w) = 1.0).
"""
import logging
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

LOGGER = logging.getLogger('linear_regression_v2')

TS_ALL = [
    'numeric__lag_1', 'numeric__lag_2', 'numeric__lag_24', 'numeric__lag_168',
    'numeric__rolling_mean_24', 'numeric__rolling_std_24',
]
CORE_LAGS = [
    'numeric__lag_1', 'numeric__lag_24', 'numeric__lag_168', 'numeric__rolling_mean_24',
]


class RichLinearBasisV2(BaseEstimator, TransformerMixin):
    """Tạo ma trận thiết kế tuyến tính hóa gọn, ít đa cộng tuyến cho V2 thuần OLS/WLS."""

    def __init__(
        self,
        interaction_mode='compact',
        drop_dow_hour=False,
        drop_zone_dow=False,
        slim_ts=True,
        rush_zone_int=True,
        zone_hour_wknd=True,
        holiday_lag_int=True,
        rush_lag_int=True,
        hol_temp=True,
        n_knots=4,
        knots='quantile',
        poly_core_deg=2,
    ):
        self.interaction_mode = interaction_mode
        self.drop_dow_hour = drop_dow_hour
        self.drop_zone_dow = drop_zone_dow
        self.slim_ts = slim_ts
        self.rush_zone_int = rush_zone_int
        self.zone_hour_wknd = zone_hour_wknd
        self.holiday_lag_int = holiday_lag_int
        self.rush_lag_int = rush_lag_int
        self.hol_temp = hol_temp
        self.n_knots = n_knots
        self.knots = knots
        self.poly_core_deg = poly_core_deg

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise ValueError('RichLinearBasisV2 yeu cau DataFrame tu preprocessor.set_output(transform="pandas")')

        cols = list(X.columns)
        self.feature_names_in_ = cols
        self.keep_cols_ = cols

        self.zone_cols_ = [c for c in cols if c.startswith('categorical__zone_id_')]
        self.hour_cols_ = [c for c in cols if c.startswith('categorical__hour_')]
        self.dow_cols_ = [c for c in cols if c.startswith('categorical__day_of_week_')]
        self.wknd_col_ = ['categorical__is_weekend_1'] if 'categorical__is_weekend_1' in cols else []
        self.rush_col_ = ['categorical__is_rush_hour_1'] if 'categorical__is_rush_hour_1' in cols else []
        self.hol_col_ = ['categorical__is_holiday_1'] if 'categorical__is_holiday_1' in cols else []
        self.bef_hol_col_ = ['categorical__is_before_holiday_1'] if 'categorical__is_before_holiday_1' in cols else []
        self.aft_hol_col_ = ['categorical__is_after_holiday_1'] if 'categorical__is_after_holiday_1' in cols else []

        self.hour_angles_ = np.array(
            [2.0 * np.pi * int(c.rsplit('_', 1)[-1]) / 24.0 for c in self.hour_cols_],
            dtype=np.float64,
        )

        self.ts_cols_ = [c for c in (CORE_LAGS if self.slim_ts else TS_ALL) if c in cols]
        self.basis_cols_ = [c for c in TS_ALL if c in cols]
        self.hol_lag_cols_ = [c for c in CORE_LAGS if c in cols]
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

        self._poly_cols = [c for c in CORE_LAGS if c in cols]
        self._poly_tf = None
        if self.interaction_mode != 'none' and int(self.poly_core_deg) >= 2 and self._poly_cols:
            self._poly_tf = PolynomialFeatures(degree=int(self.poly_core_deg), include_bias=False)
            self._poly_tf.fit(X[self._poly_cols].to_numpy(dtype=np.float64))

        return self

    def transform(self, X):
        Z_main = X[self.keep_cols_].to_numpy(dtype=np.float64)
        if self.interaction_mode == 'none':
            return Z_main

        zones = X[self.zone_cols_].to_numpy(dtype=np.float64)
        hours = X[self.hour_cols_].to_numpy(dtype=np.float64)
        dows = X[self.dow_cols_].to_numpy(dtype=np.float64)
        wknd = X[self.wknd_col_].to_numpy(dtype=np.float64) if self.wknd_col_ else None

        blocks = [Z_main]
        if zones.shape[1] and hours.shape[1]:
            zh = (zones[:, :, None] * hours[:, None, :]).reshape(len(X), -1)
            blocks.append(zh)
            if self.zone_hour_wknd and wknd is not None:
                blocks.append(zh * wknd)
        if wknd is not None:
            if hours.shape[1]:
                blocks.append(hours * wknd)
            if zones.shape[1]:
                blocks.append(zones * wknd)
        if (not self.drop_dow_hour) and dows.shape[1] and hours.shape[1]:
            blocks.append((dows[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
        if (not self.drop_zone_dow) and zones.shape[1] and dows.shape[1]:
            blocks.append((zones[:, :, None] * dows[:, None, :]).reshape(len(X), -1))

        if self.rush_zone_int and self.rush_col_ and zones.shape[1]:
            blocks.append(zones * X[self.rush_col_].to_numpy(dtype=np.float64))

        if self.holiday_lag_int and self.hol_col_:
            hol = X[self.hol_col_].to_numpy(dtype=np.float64)
            if self.hol_lag_cols_:
                hl = X[self.hol_lag_cols_].to_numpy(dtype=np.float64)
                blocks.append(hol * hl)
                if self.bef_hol_col_:
                    blocks.append(X[self.bef_hol_col_].to_numpy(dtype=np.float64) * hl[:, :min(2, hl.shape[1])])
                if self.aft_hol_col_:
                    blocks.append(X[self.aft_hol_col_].to_numpy(dtype=np.float64) * hl[:, :min(2, hl.shape[1])])
            if hours.shape[1] and len(self.hour_angles_) == hours.shape[1]:
                h_sin = hours @ np.sin(self.hour_angles_)[:, None]
                h_cos = hours @ np.cos(self.hour_angles_)[:, None]
                blocks.append(hol * np.hstack([h_sin, h_cos]))
            if self.hol_temp and 'numeric__temperature_2m' in X.columns:
                blocks.append(hol * X[['numeric__temperature_2m']].to_numpy(dtype=np.float64))

        if self.rush_lag_int and self.rush_col_ and self.rush_lag_cols_:
            blocks.append(X[self.rush_col_].to_numpy(dtype=np.float64) * X[self.rush_lag_cols_].to_numpy(dtype=np.float64))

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

        if self._poly_tf is not None and self._poly_cols:
            pm = self._poly_tf.transform(X[self._poly_cols].to_numpy(dtype=np.float64))
            blocks.append(pm[:, len(self._poly_cols):])

        return np.hstack(blocks)


class AdaptiveLinearRegressorV2(BaseEstimator, RegressorMixin):
    """Mô hình Linear Basis V2: 100% thuần LinearRegression (OLS / Pseudo-Huber WLS)."""

    def __init__(
        self,
        fit_intercept=True,
        interaction_mode='compact',
        drop_dow_hour=False,
        drop_zone_dow=False,
        slim_ts=True,
        rush_zone_int=True,
        zone_hour_wknd=True,
        holiday_lag_int=True,
        rush_lag_int=True,
        hol_temp=True,
        n_knots=4,
        knots='quantile',
        poly_core_deg=2,
        target_power=0.6,
        irls_mode='pseudo_huber',
        irls_steps=3,
        huber_delta=0.75,
    ):
        self.fit_intercept = fit_intercept
        self.interaction_mode = interaction_mode
        self.drop_dow_hour = drop_dow_hour
        self.drop_zone_dow = drop_zone_dow
        self.slim_ts = slim_ts
        self.rush_zone_int = rush_zone_int
        self.zone_hour_wknd = zone_hour_wknd
        self.holiday_lag_int = holiday_lag_int
        self.rush_lag_int = rush_lag_int
        self.hol_temp = hol_temp
        self.n_knots = n_knots
        self.knots = knots
        self.poly_core_deg = poly_core_deg
        self.target_power = target_power
        self.irls_mode = irls_mode
        self.irls_steps = irls_steps
        self.huber_delta = huber_delta

    def fit(self, X, y):
        t0 = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.float64)
        self.basis_ = RichLinearBasisV2(
            interaction_mode=self.interaction_mode,
            drop_dow_hour=self.drop_dow_hour,
            drop_zone_dow=self.drop_zone_dow,
            slim_ts=self.slim_ts,
            rush_zone_int=self.rush_zone_int,
            zone_hour_wknd=self.zone_hour_wknd,
            holiday_lag_int=self.holiday_lag_int,
            rush_lag_int=self.rush_lag_int,
            hol_temp=self.hol_temp,
            n_knots=self.n_knots,
            knots=self.knots,
            poly_core_deg=self.poly_core_deg,
        )
        Z = self.basis_.fit_transform(X, y_arr)
        self.d_expanded_ = int(Z.shape[1])

        y_t = (
            np.power(np.maximum(y_arr, 0.0), self.target_power)
            if self.target_power != 1.0
            else y_arr
        )

        self.reg_ = LinearRegression(fit_intercept=self.fit_intercept)
        self.reg_.fit(Z, y_t)

        if self.irls_mode != 'none' and int(self.irls_steps) > 0:
            delta = float(self.huber_delta)
            eps = 0.25 if self.target_power < 1.0 else 1.0
            for _ in range(int(self.irls_steps)):
                res = np.abs(y_t - self.reg_.predict(Z))
                if self.irls_mode == 'pseudo_huber':
                    w = 1.0 / np.sqrt(1.0 + (res / delta) ** 2)
                    w = w / np.mean(w)
                elif self.irls_mode == 'l1':
                    w = 1.0 / np.maximum(res, eps)
                else:
                    raise ValueError(f'Unknown irls_mode: {self.irls_mode}')
                self.reg_.fit(Z, y_t, sample_weight=w)

        elapsed = time.perf_counter() - t0
        LOGGER.info(
            'Fit AdaptiveLinearRegressorV2(n=%d, d_in=%d, d_exp=%d, drop_dh=%s, drop_zd=%s, slim=%s, knots=%d, poly=%d, holT=%s, p=%.2f, irls=%s:%d@%.2f) in %.2fs',
            len(y_arr),
            X.shape[1],
            Z.shape[1],
            self.drop_dow_hour,
            self.drop_zone_dow,
            self.slim_ts,
            self.n_knots,
            self.poly_core_deg,
            self.hol_temp,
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

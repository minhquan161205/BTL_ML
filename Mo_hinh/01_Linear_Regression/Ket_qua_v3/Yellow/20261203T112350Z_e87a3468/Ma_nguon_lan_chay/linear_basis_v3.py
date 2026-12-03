"""KIẾN TRÚC LINEAR BASIS V3: TỐI ƯU HÓA MÔ HÌNH TUYẾN TÍNH TỪ NỀN TẢNG V2+.

Kế thừa toàn bộ các cải tiến đã kiểm chứng của V2+ (linear_basis_v2.py) và bổ sung
4 nâng cấp có kiểm chứng thực nghiệm từ Error Analysis & Exp 0–7:
1. Tinh gọn knots của B-spline (n_knots=4, quantile) để giảm phương sai biên và đa cộng tuyến.
2. Tương tác đa thức bậc 3 có chọn lọc trên 4 lag cốt lõi (lag_1, lag_24, lag_168, rolling_mean_24)
   nhằm nắm bắt tương tác chéo giữa các độ trễ (lag_1 x lag_24, lag_1 x lag_168...) mà spline cộng tính bỏ sót.
3. Zone x Spline(lag_1): cho phép mỗi khu vực phản ứng phi tuyến riêng theo nhu cầu giờ liền trước.
4. Group-wise Ridge Regularization (alpha_main, alpha_int, alpha_zone_nl) kết hợp Pseudo-Huber IRLS
   chuẩn hóa trọng số (mean(w) = 1.0) giúp giữ ổn định hệ số phạt và tối ưu theo hướng MAE.
"""
import logging
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

from linear_basis_v2 import RichLinearBasisV2

LOGGER = logging.getLogger('linear_regression_v3')

CORE_CROSS_LAGS = [
    'numeric__lag_1',
    'numeric__lag_24',
    'numeric__lag_168',
    'numeric__rolling_mean_24',
]


class RichLinearBasisV3(BaseEstimator, TransformerMixin):
    """Mở rộng ma trận thiết kế V2+ kèm khối tương tác chéo lag và zone x Spline(lag_1)."""

    def __init__(
        self,
        n_knots=4,
        knots='quantile',
        poly_core_deg=3,
        zone_spline_cols=('lag_1',),
        zone_spline_knots=5,
        alpha_main=0.5,
        alpha_int=2.0,
        alpha_zone_nl=5.0,
    ):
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
            raise ValueError('RichLinearBasisV3 yeu cau DataFrame tu preprocessor.set_output(transform="pandas")')

        self.base_ = RichLinearBasisV2(
            interaction_mode='compact',
            weather_mode='core',
            rush_zone_int=True,
            zone_hour_wknd=True,
            holiday_lag_int=True,
            rush_lag_int=True,
            num_basis='spline',
            n_knots=self.n_knots,
            knots=self.knots,
        )
        Z_v2 = self.base_.fit_transform(X)
        self.n_main_ = len(self.base_.keep_cols_)
        self.n_int_ = int(Z_v2.shape[1] - self.n_main_)

        self._poly_cols = [c for c in CORE_CROSS_LAGS if c in X.columns]
        self._poly_tf = None
        if int(self.poly_core_deg) >= 2 and self._poly_cols:
            self._poly_tf = PolynomialFeatures(degree=int(self.poly_core_deg), include_bias=False)
            self._poly_tf.fit(X[self._poly_cols].to_numpy(dtype=np.float64))

        self._zsp_cols = [f'numeric__{c}' for c in (self.zone_spline_cols or ()) if f'numeric__{c}' in X.columns]
        self._zsp = None
        if self._zsp_cols and self.base_.zone_cols_:
            self._zsp = SplineTransformer(
                n_knots=self.zone_spline_knots,
                degree=2,
                knots='quantile',
                include_bias=False,
            )
            self._zsp.fit(X[self._zsp_cols].to_numpy(dtype=np.float64))
        return self

    def transform(self, X):
        Z_v2 = self.base_.transform(X)
        Z_main = Z_v2[:, :self.n_main_]
        Z_int = Z_v2[:, self.n_main_:]

        znl_blocks = []
        if self._poly_tf is not None and self._poly_cols:
            p_mat = self._poly_tf.transform(X[self._poly_cols].to_numpy(dtype=np.float64))
            # Bỏ các cột bậc 1 vì đã nằm trong Z_main.
            znl_blocks.append(p_mat[:, len(self._poly_cols):])

        if self._zsp is not None and self._zsp_cols:
            z_mat = X[self.base_.zone_cols_].to_numpy(dtype=np.float64)
            sp = self._zsp.transform(X[self._zsp_cols].to_numpy(dtype=np.float64))
            znl_blocks.append((z_mat[:, :, None] * sp[:, None, :]).reshape(len(X), -1))

        Z_znl = np.hstack(znl_blocks) if znl_blocks else np.empty((len(X), 0), dtype=np.float64)

        # Co giãn cột theo nghịch căn bậc 2 của alpha nhóm để Ridge(alpha=1.0) giải đúng phạt phân nhóm.
        if self.alpha_main == 0.0 and self.alpha_int == 0.0 and self.alpha_zone_nl == 0.0:
            return np.hstack([Z_main, Z_int, Z_znl]) if Z_znl.shape[1] > 0 else Z_v2

        s_main = 1.0 / np.sqrt(max(float(self.alpha_main), 1e-8))
        s_int = 1.0 / np.sqrt(max(float(self.alpha_int), 1e-8))
        parts = [Z_main * s_main, Z_int * s_int]
        if Z_znl.shape[1] > 0:
            s_znl = 1.0 / np.sqrt(max(float(self.alpha_zone_nl), 1e-8))
            parts.append(Z_znl * s_znl)
        return np.hstack(parts)


class AdaptiveLinearRegressorV3(BaseEstimator, RegressorMixin):
    """Mô hình Linear Basis V3: Group-wise Ridge + Pseudo-Huber IRLS chuẩn hóa trọng số."""

    def __init__(
        self,
        fit_intercept=True,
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
        self.basis_ = RichLinearBasisV3(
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
                # Chuẩn hóa mean(w)=1 để lực điều chuẩn Ridge không bị biến dạng theo quy mô sai số.
                w = w / np.mean(w)
                self.reg_.fit(Z, y_t, sample_weight=w)

        elapsed = time.perf_counter() - t0
        LOGGER.info(
            'Fit AdaptiveLinearRegressorV3(n=%d, d_in=%d, d_exp=%d, knots=%d, poly=%d, zsp=%s, alpha=(%.2f,%.2f,%.2f), p=%.2f, irls=%s:%d@%.2f) in %.2fs',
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

"""Thành phần biến đổi đặc trưng tuyến tính và hồi quy OLS mở rộng.

Giữ đúng bản chất Linear Regression (mô hình tuyến tính theo tham số w,
giải bằng bình phương tối thiểu OLS / WLS), nhưng bổ sung 3 cải tiến:
1. Tương tác không gian-thời gian (zone x hour, dow x hour, zone x dow,
   hour/zone x weekend, và trọng số lag thích nghi theo zone/hour/weekend).
2. Mở rộng cơ sở phi tuyến trên các biến lag/rolling (Polynomial bậc 2 hoặc
   B-spline theo phân vị) để nắm bắt quan hệ cong khi biến đổi mục tiêu.
3. Biến đổi ổn định phương sai y^p (mặc định sqrt(y) cho dữ liệu đếm) và
   IRLS (Iteratively Reweighted Least Squares) tiệm cận sai số tuyệt đối MAE.
"""
import logging
import time
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

LOGGER = logging.getLogger('linear_regression_train')


class RichLinearBasis(BaseEstimator, TransformerMixin):
    """Mở rộng ma trận đã tiền xử lý từ bước 5 thành không gian tương tác tuyến tính."""

    def __init__(self, interaction_mode='rich', num_basis='none', n_knots=6, knots='quantile'):
        self.interaction_mode = interaction_mode
        self.num_basis = num_basis
        self.n_knots = n_knots
        self.knots = knots

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self._num_transformer = None
        # Bảng thật bước 5 luôn có >= 43 cột danh mục (10 zone + 24 hour + 7 dow + 2 weekend).
        # Với dữ liệu kiểm thử tổng hợp nhỏ hơn 43 cột, giữ nguyên X để tương thích an toàn.
        if X.shape[1] > 43:
            nums = X[:, 43:]
            if nums.shape[1] > 0:
                if self.num_basis == 'spline':
                    self._num_transformer = SplineTransformer(
                        n_knots=self.n_knots,
                        degree=2,
                        knots=self.knots,
                        include_bias=False,
                    )
                    self._num_transformer.fit(nums)
                elif self.num_basis == 'poly2':
                    self._num_transformer = PolynomialFeatures(degree=2, include_bias=False)
                    self._num_transformer.fit(nums)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.interaction_mode == 'none' or X.shape[1] < 43:
            return X

        # Cấu trúc cột cố định từ preprocessing.make_preprocessor:
        # [0:10] zone_id (10), [10:34] hour (24), [34:41] day_of_week (7),
        # [41:43] is_weekend (2), [43:] biến số lag/rolling (0 với F0, 4 với F_lag, 5 với F1).
        zones = X[:, :10]
        hours = X[:, 10:34]
        dows = X[:, 34:41]
        wknd = X[:, 41:42]
        nums = X[:, 43:]

        blocks = [X]
        # Đường cong 24 giờ riêng cho từng vùng và sự khác biệt ngày thường / cuối tuần.
        blocks.append((zones[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
        blocks.append(hours * wknd)
        blocks.append(zones * wknd)

        if self.interaction_mode == 'rich':
            # Khác biệt theo giờ của từng thứ trong tuần và nhịp tuần riêng của từng vùng.
            blocks.append((dows[:, :, None] * hours[:, None, :]).reshape(len(X), -1))
            blocks.append((zones[:, :, None] * dows[:, None, :]).reshape(len(X), -1))

        if nums.shape[1] > 0:
            # Trọng số tự hồi quy thích nghi theo vùng và theo khung giờ trong ngày.
            blocks.append((zones[:, :, None] * nums[:, None, :]).reshape(len(X), -1))
            blocks.append((hours[:, :, None] * nums[:, None, :]).reshape(len(X), -1))
            if self.interaction_mode == 'rich':
                blocks.append(wknd * nums)
            if self._num_transformer is not None:
                blocks.append(self._num_transformer.transform(nums))

        return np.hstack(blocks)


class AdaptiveLinearRegressor(BaseEstimator, RegressorMixin):
    """Hồi quy tuyến tính mở rộng: giữ nguyên hàm giải OLS, hỗ trợ tương tác, cơ sở phi tuyến,
    biến đổi ổn định phương sai y^p và IRLS tiệm cận MAE.
    """

    def __init__(
        self,
        fit_intercept=True,
        interaction_mode='rich',
        num_basis='none',
        n_knots=6,
        knots='quantile',
        target_power=1.0,
        irls_steps=0,
    ):
        self.fit_intercept = fit_intercept
        self.interaction_mode = interaction_mode
        self.num_basis = num_basis
        self.n_knots = n_knots
        self.knots = knots
        self.target_power = target_power
        self.irls_steps = irls_steps

    def fit(self, X, y):
        t0 = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.float64)
        self.basis_ = RichLinearBasis(
            interaction_mode=self.interaction_mode,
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

        # IRLS (Iteratively Reweighted Least Squares): cập nhật trọng số w_i = 1 / max(|e_i|, eps)
        # để bài toán bình phương tối thiểu có trọng số hội tụ dần về hướng giảm thiểu L1 (MAE).
        eps = 0.25 if self.target_power < 1.0 else 1.0
        for _ in range(int(self.irls_steps)):
            residuals = np.abs(y_t - self.reg_.predict(Z))
            weights = 1.0 / np.maximum(residuals, eps)
            self.reg_.fit(Z, y_t, sample_weight=weights)

        elapsed = time.perf_counter() - t0
        LOGGER.info(
            'Fit AdaptiveLinearRegressor(n=%d, d_in=%d, d_expanded=%d, mode=%s, basis=%s, p=%.2f, irls=%d, intercept=%s) in %.2fs',
            len(y_arr),
            X.shape[1],
            Z.shape[1],
            self.interaction_mode,
            self.num_basis,
            self.target_power,
            self.irls_steps,
            self.fit_intercept,
            elapsed,
        )
        return self

    def predict(self, X):
        Z = self.basis_.transform(X)
        pred_t = self.reg_.predict(Z)
        if self.target_power != 1.0:
            # Chặn âm trước khi lũy thừa nghịch đảo để không biến dự báo âm thành số dương.
            return np.power(np.maximum(pred_t, 0.0), 1.0 / self.target_power)
        return pred_t

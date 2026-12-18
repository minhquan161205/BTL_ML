"""Bộ dự báo theo giờ dùng trong train.ipynb, có thể nạp lại bằng joblib."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted

from importlib import import_module

_rf = import_module("Mo_hinh.04_Random_Forest.rf_v2.train_random_forest")
N_ZONES, features = _rf.N_ZONES, _rf.features


WEATHER = [
    "is_precipitation", "temperature_2m", "relative_humidity_2m",
    "precipitation", "snowfall", "wind_speed_10m", "cloud_cover",
]
EXTRA = ["is_holiday", "is_before_holiday", "is_after_holiday",
         "is_rush_hour", "rolling_std_24", *WEATHER]


class SeasonalBoost(RegressorMixin, BaseEstimator):
    """Học sai lệch so với mức thường gặp theo vùng, giờ và thứ trong tuần."""

    def __init__(self, pool=.25, power=.5, max_iter=220, max_leaf_nodes=15):
        self.pool = pool
        self.power = power
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes

    def _design(self, X):
        # Phần đầu là F1 đã one-hot theo đúng quy ước của SeasonalForest.
        base, extra = X[:, :-len(EXTRA)], X[:, -len(EXTRA):]
        matrix, level = features(base, self.pool, 112, self.power, .1)
        # Biến động ở từng vùng trong giờ vừa kết thúc có thể lan sang vùng khác.
        previous = base[:, -5].reshape(-1, N_ZONES)
        expected = level.reshape(-1, N_ZONES)
        shock = (previous + .25) ** self.power - np.vstack([expected[:1], expected[:-1]])
        city = np.repeat(shock, N_ZONES, axis=0)
        return np.column_stack([matrix, extra, city]), level

    def fit(self, X, y):
        matrix, level = self._design(X)
        residual = (np.asarray(y, dtype=float) + .25) ** self.power - level
        self.boost_ = HistGradientBoostingRegressor(
            learning_rate=.055, max_iter=self.max_iter, max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=45, l2_regularization=5, early_stopping=False, random_state=42,
        ).fit(matrix, residual)
        self.history_ = X.copy()
        return self

    def predict(self, X):
        check_is_fitted(self)
        matrix, level = self._design(np.vstack([self.history_, X]))
        pred = level[-len(X):] + self.boost_.predict(matrix[-len(X):])
        return np.maximum(np.maximum(pred, 0) ** (1 / self.power) - .25, 0)


class HourlyEnsemble(RegressorMixin, BaseEstimator):
    """Nhận bảng F2 theo thứ tự giờ, vùng. Mỗi lần dự báo bắt đầu ngay sau train."""

    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def _inputs(self, X, previous=None):
        if X.empty or len(X) % N_ZONES or not np.all(
            X.zone_id.to_numpy().reshape(-1, N_ZONES) == self.zones_
        ):
            raise ValueError("Mỗi giờ phải có đủ 10 vùng đã học, theo mã tăng dần.")
        # Thời tiết lưu sẵn là số đo của giờ đích. Chỉ dùng số đo giờ trước.
        # Đầu chuỗi train chưa có số đo, điền 0. Khi dự báo nối tiếp giờ cuối train.
        data = X.copy()
        weather = X[WEATHER]
        if previous is None:
            data[WEATHER] = weather.shift(N_ZONES, fill_value=0)
        else:
            data[WEATHER] = pd.concat([previous, weather.iloc[:-N_ZONES]]).set_axis(X.index)
        return data

    def fit(self, X, y):
        self.zones_ = np.unique(X.zone_id)
        if len(self.zones_) != N_ZONES:
            raise ValueError("Cần đúng 10 vùng.")
        self.feature_names_in_ = np.asarray(X.columns)
        self.last_weather_ = X[WEATHER].tail(N_ZONES).copy()
        data = self._inputs(X)
        self.models_ = {name: clone(model).fit(data, y) for name, model in self.estimators.items()}
        return self

    def predict_members(self, X):
        check_is_fitted(self)
        data = self._inputs(X[self.feature_names_in_], self.last_weather_)
        return pd.DataFrame({name: np.maximum(model.predict(data), 0)
                             for name, model in self.models_.items()}, index=X.index)

    def predict(self, X):
        preds = self.predict_members(X)
        return preds.to_numpy() @ np.array([self.weights[name] for name in preds])

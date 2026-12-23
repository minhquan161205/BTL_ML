"""Random Forest cho panel F1 từng giờ, dùng quy trình CV và chấm điểm chung."""
from pathlib import Path
import argparse
from importlib import import_module
import sys

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_is_fitted

HERE = Path(__file__).resolve().parent
N_ZONES = 10


def unpack(X):
    """Đầu ra one-hot của bước 5: 10 vùng, 24 giờ, 7 thứ, 2 cờ, 5 biến số."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 48 or not len(X) or len(X) % N_ZONES:
        raise ValueError('Expected F1 with all ten zones per hour')
    panel = X.reshape(-1, N_ZONES, 48)
    if not np.all(panel[:, :, :N_ZONES] == np.eye(N_ZONES)):
        raise ValueError('Expected ten known zones in ascending order at each hour')
    calendar = panel[:, 0, 10:43]
    if not np.all(panel[:, :, 10:43] == calendar[:, None, :]):
        raise ValueError('All zones must refer to the same hour')
    if not all((block.sum(axis=1) == 1).all() for block in
               (calendar[:, :24], calendar[:, 24:31], calendar[:, 31:])):
        raise ValueError('Unknown calendar category')
    hour = calendar[:, :24].argmax(axis=1)
    dow = calendar[:, 24:31].argmax(axis=1)
    # Tháng 3 tại New York có một lần chuyển 01h -> 03h do DST.
    step = np.diff(dow * 24 + hour) % 168
    if not np.all((step == 1) | ((step == 2) & (dow[1:] == 6) & (hour[1:] == 3))):
        raise ValueError('Expected consecutive hours in chronological order')
    lags = panel[:, :, -5:]
    if not np.isfinite(lags).all() or (lags < 0).any():
        raise ValueError('Expected finite nonnegative counts')
    # Cũng phát hiện ghép nhầm chuỗi / bỏ qua cả tuần giữa train và dự báo.
    for j, k in enumerate((2, 24, 168), start=1):
        if not np.array_equal(lags[k-1:, :, j], lags[:1-k, :, 0]):
            raise ValueError(f'lag_{k} inconsistent with history of lag_1')
    return hour, dow, lags


def seasonal_profile(hour, dow, lags, pool, days):
    """Ước lượng mức thường gặp bằng các ngày trước, căn theo giờ địa phương."""
    lag1, _, _, lag168, _ = lags.transpose(2, 0, 1)
    # Chỉ số theo giờ địa phương, để trống giờ 02h bị thiếu do DST.
    clock = 24 * np.cumsum(np.r_[0, np.diff(hour) < 0]) + hour
    lookup = np.full(clock[-1] + 1, -1, dtype=int)
    lookup[clock[:-1]] = np.arange(1, len(clock))
    # Giá trị của giờ s nằm trong lag_1 của hàng s+1. Ở giờ t chỉ tra
    # các giờ cách ít nhất một ngày, luôn có s+1 < t.
    offsets = np.arange(1, days + 1)
    slots = clock[:, None] - 24 * offsets
    idx = lookup[slots.clip(min=0)]
    valid = (slots >= 0) & (idx >= 0)
    # Trước 04h, đêm thứ Sáu và thứ Bảy khác các đêm trong tuần.
    day = (dow - (hour < 4)) % 7
    prev_day = (day[:, None] - offsets) % 7
    # Thứ Hai và thứ Sáu có thể khác rõ nhóm giữa tuần, nhất là buổi tối.
    similar = ((day[:, None] >= 5) == (prev_day >= 5)).astype(float)
    edge = np.isin(day, [0, 4])[:, None] | np.isin(prev_day, [0, 4])
    similar[edge] *= .25
    similar[(day[:, None] >= 5) | (prev_day >= 5)] *= .3
    weights = np.where(offsets % 7 == 0, 1., pool * similar) * valid
    total = weights.sum(axis=1, keepdims=True)
    weights /= np.maximum(total, 1e-8)
    past_idx = idx.clip(min=0)
    history = lag1[past_idx]
    mean = np.einsum('ij,ijk->ik', weights, history)
    # Hạn chế ảnh hưởng của ngày đột biến đến mức điển hình.
    radius = 3 * np.sqrt(mean + 1) + .12 * mean
    trimmed = np.clip(history, (mean - radius)[:, None], (mean + radius)[:, None])
    typical = np.einsum('ij,ijk->ik', weights, trimmed)
    typical = np.where(total > 0, typical, lag168)
    # Trước/sau khung giờ tương ứng trên các ngày cũ, đều cách t ít nhất 22 giờ.
    neighbors = (lag1[(past_idx - 1).clip(min=0)]
                 + lag1[(past_idx + 1).clip(max=len(lag1) - 1)]) / 2
    side = np.einsum('ij,ijk->ik', weights, neighbors)
    return typical, np.where(total > 0, side, lag168)


def shift(a, k):
    return a[(np.arange(len(a)) - k).clip(min=0)]


def features(X, pool, days, power, smooth):
    hour, dow, lags = unpack(X)
    a, b, yesterday, week, rolling = lags.transpose(2, 0, 1)
    typical, side = seasonal_profile(hour, dow, lags, pool, days)
    profile = (1 - smooth) * typical + smooth * side
    level = (profile + .25) ** power
    pa, pb = shift(profile, 1), shift(profile, 2)
    da = np.sqrt(a + .25) - np.sqrt(pa + .25)
    db = np.sqrt(b + .25) - np.sqrt(pb + .25)
    # da, db là sai lệch của hai giờ đã kết thúc. Không dùng nhãn giờ t.
    last6 = sum(shift(da, k) for k in range(1, 7)) / 6
    last24 = sum(shift(da, k) for k in range(1, 25)) / 24
    city = da.mean(axis=1, keepdims=True)
    columns = [
        profile, a, b, yesterday, week, rolling, da, db,
        profile - pa, a - b, week - profile, yesterday - profile,
        hour[:, None], dow[:, None], city, shift(city, 1), da - city,
        (da + db + shift(db, 1)) / 3, (a + 1) / (rolling + 1),
        (profile + 1) / (rolling + 1), last6, last24, last6.mean(axis=1, keepdims=True),
        np.median(da, axis=1, keepdims=True), da - db,
        np.sqrt(yesterday + .25) - np.sqrt(shift(profile, 24) + .25),
        pa, pb, (a + b + 1) / (pa + pb + 1),
        typical - side, shift(typical - side, 1), shift(rolling, 24),
        (rolling + 1) / (shift(rolling, 168) + 1), (a + b) / 2 - rolling, shift(a, 2),
    ]
    matrix = np.column_stack([np.broadcast_to(c, a.shape).ravel() for c in columns])
    # Giữ one-hot vùng để không áp đặt thứ tự số lên mã vùng.
    return np.column_stack([matrix, X[:, :N_ZONES]]), level.ravel()


class SeasonalForest(RegressorMixin, BaseEstimator):
    """Rừng dự đoán phần dư quanh mức theo vùng, giờ và ngày trong tuần."""

    def __init__(self, n_estimators=240, max_features=.3, min_samples_leaf=15,
                 pool=.25, days=112, power=.5, smooth=.1, n_jobs=6, random_state=42):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.smooth = smooth
        self.pool = pool
        self.days = days
        self.power = power
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        matrix, level = features(X, self.pool, self.days, self.power, self.smooth)
        target = (np.asarray(y, dtype=float) + .25) ** self.power - level
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf, n_jobs=self.n_jobs,
            random_state=self.random_state).fit(matrix, target)
        # Cộng các cây theo thứ tự cố định để bản nạp lại khớp từng bit.
        self.forest_.n_jobs = 1
        self.history_ = X.copy()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        if not len(X):
            raise ValueError('Expected at least one full hour')
        matrix, level = features(np.vstack([self.history_, X]), self.pool,
                                 self.days, self.power, self.smooth)
        pred = level[-len(X):] + self.forest_.predict(matrix[-len(X):])
        return np.maximum(np.maximum(pred, 0) ** (1 / self.power) - .25, 0)


# Các tổ hợp rút gọn sau khi thử trên train. Cùng một lưới cho cả hai dịch vụ.
PARAM_GRID = [
    dict(model__n_estimators=[100, 240], model__max_features=[.3],
         model__min_samples_leaf=[15], model__pool=[.25], model__days=[112],
         model__power=[.5], model__smooth=[.1]),
    dict(model__n_estimators=[240], model__max_features=[.4],
         model__min_samples_leaf=[10], model__pool=[.25], model__days=[84],
         model__power=[.5], model__smooth=[0.]),
    dict(model__n_estimators=[240], model__max_features=[.25],
         model__min_samples_leaf=[40], model__pool=[1.], model__days=[84],
         model__power=[.4, .5], model__smooth=[.2]),
    dict(model__n_estimators=[240], model__max_features=[.3],
         model__min_samples_leaf=[25], model__pool=[.8], model__days=[112],
         model__power=[.4], model__smooth=[.1]),
]
SMOKE_GRID = {'model__n_estimators': [5], 'model__min_samples_leaf': [30]}


def parse_args(argv=None):
    """Kiểm tra giao diện riêng RF V2 trước khi tạo thư mục hoặc đọc dữ liệu."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--feature-group', choices=['F1'], default='F1',
                        help='RF V2 cần đủ lịch sử và chín cột F1.')
    parser.add_argument('--smoke', action='store_true', help='Chạy thử cấu hình nhỏ.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    parse_args()
    # Dùng tên module đầy đủ để joblib.load hoạt động từ thư mục gốc,
    # không lưu tham chiếu đến __main__ của tiến trình huấn luyện.
    root = HERE.parents[2]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(HERE.parents[1] / '_dung_chung'))
    from training import main
    module = import_module('.'.join(HERE.relative_to(root).parts + ('train_random_forest',)))
    main('random_forest', 'tree', module.SeasonalForest(), PARAM_GRID, SMOKE_GRID, HERE)

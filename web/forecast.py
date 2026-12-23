"""One-hour adapter for the project's frozen Random Forest V2 (F1), with no training path."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib import import_module
import io
import json
import math
from pathlib import Path
import re
import sys
from threading import Lock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data import ROOT, SHARED, RF, RUN, DataError, sources

NY = ZoneInfo("America/New_York")
COLUMNS = ["service_type", "target_hour", "zone_id", "pickup_count"]
# Test_thang_6/manifest.json. No user-supplied checkpoint is ever loaded.
TRUSTED = {
    "yellow": "bb95d8716ae9e07416cd376ba2123f439adde458de7625c67fda779ba8a5fcf3",
    "green": "b77213e3ec95620a252875931b473f5e6a58e9a4cbc64ab0ac4ffa7aba9f34b8",
}
FORECAST_LOCK = Lock()
START = datetime(2023, 5, 1, tzinfo=NY).astimezone(timezone.utc)
END_LOCAL = datetime(2023, 7, 1, tzinfo=NY).astimezone(timezone.utc)
# The original SeasonalForest rejects a repeated wall-clock hour at the autumn transition.
FALL_BACK = datetime(2023, 11, 5, 6, tzinfo=timezone.utc)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def zones_for(service):
    if service not in TRUSTED:
        raise DataError("Chọn Yellow Taxi hoặc Green Taxi.")
    try:
        meta = json.loads((ROOT / SHARED / "selected_zones.json").read_text(encoding="utf-8"))
        ids = sorted(meta["services"][service]["selected_zone_ids"])
        if len(set(ids)) == len(ids) == 10 and all(type(z) is int for z in ids):
            return ids
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise DataError("Kiểm tra danh sách vùng selected_zones.json của bước 5.")


def parse_history(raw, service, zones):
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, None) != COLUMNS:
            raise DataError("Sai tiêu đề CSV. Dùng đúng bốn cột của tệp mẫu, phân cách bằng dấu phẩy.")
        seen = {}
        for i, row in enumerate(reader, 2):
            if len(row) != 4 or row[0] != service:
                raise DataError(f"Dòng {i} không đúng dịch vụ {service} hoặc thiếu/thừa cột.")
            _, stamp, zone, count = row
            if not re.fullmatch(r"[0-9]{1,3}", zone) or int(zone) not in zones:
                raise DataError(f"Dòng {i} có mã vùng ngoài phạm vi. Dùng đúng 10 vùng trong tệp mẫu.")
            if not re.fullmatch(r"[0-9]{1,15}", count):
                raise DataError(f"Dòng {i} cần số lượt nguyên không âm, tối đa 15 chữ số.")
            try:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:00(:00)?-0[45]:00", stamp):
                    raise ValueError
                local = datetime.fromisoformat(stamp)
                utc = local.astimezone(timezone.utc)
                if local.utcoffset() != utc.astimezone(NY).utcoffset():
                    raise ValueError
            except (ValueError, OverflowError):
                raise DataError(f"Dòng {i} sai giờ New York. Dùng giờ tròn và độ lệch −04:00 hoặc −05:00 đúng mùa.") from None
            key = utc, int(zone)
            if key in seen:
                raise DataError(f"Dòng {i} trùng vùng và giờ.")
            seen[key] = int(count)
        if not seen:
            raise DataError("CSV chưa có lượt đón.")
        start = min(t for t, _ in seen)
        target = max(t for t, _ in seen) + timedelta(hours=1)
        if len(seen) != (target - start) // timedelta(hours=1) * len(zones):
            raise DataError("Thiếu giờ hoặc vùng. Mỗi giờ liên tục phải có đúng 10 vùng.")
        if not START <= start <= END_LOCAL:
            raise DataError("Giờ đầu CSV phải từ 00h ngày 01/05 đến 00h ngày 01/07/2023. RF V2 cần lịch sử nối tiếp sau train.")
        if target >= FALL_BACK:
            raise DataError("RF V2 không hỗ trợ giờ lặp khi New York đổi giờ ngày 05/11/2023.")
        return start, target, seen
    except (UnicodeError, csv.Error, OverflowError):
        raise DataError("Không đọc được CSV. Dùng UTF-8 và định dạng của tệp mẫu.") from None


def features(service, start, target, history, zones):
    """Complete the contiguous panel from the end of training. Never read target labels into X."""
    train = SHARED / service.title() / "01_Train" / f"{service}_train.parquet"
    parts = [train]
    if start > START:
        parts.append(sources(service, 5)["actual"])
    if start > datetime(2023, 6, 1, tzinfo=NY):
        parts.append(sources(service, 6)["actual"])
    # Only the last week of April is required to build the first F1 vector in May.
    first = START - timedelta(hours=168)
    prefix = []
    for path in parts:
        df = pd.read_parquet(ROOT / path, columns=COLUMNS)
        df = df.loc[(df.target_hour >= first) & (df.target_hour < start)]
        if not df.service_type.eq(service).all():
            raise DataError("Sai dịch vụ trong lịch sử bước 5.")
        prefix.append(df)
    prior = pd.concat(prefix).pivot(index="target_hour", columns="zone_id", values="pickup_count")
    expected = pd.date_range(first, start, freq="h", inclusive="left").tz_convert(NY)
    if (str(prior.index.tz) != "America/New_York" or len(prior) != len(expected)
            or not (prior.index == expected).all() or prior.columns.tolist() != zones):
        raise DataError("Lịch sử bước 5 thiếu giờ hoặc vùng trước tệp CSV.")
    times = pd.date_range(start, target, freq="h", inclusive="left")
    incoming = np.array([[history[t, z] for z in zones] for t in times], dtype=float)
    values = np.vstack([prior.to_numpy(dtype=float), incoming])
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1).any():
        raise DataError("Lịch sử vùng–giờ không đầy đủ hoặc có số lượt không hợp lệ.")
    hours = pd.date_range(START, target, freq="h").tz_convert(NY)
    clock = hours.repeat(len(zones))
    n = len(hours)
    frame = pd.DataFrame(dict(zone_id=np.tile(zones, n), hour=clock.hour, day_of_week=clock.dayofweek,
                              is_weekend=(clock.dayofweek >= 5).astype(int)))
    for k in (1, 2, 24, 168):
        frame[f"lag_{k}"] = values[168-k:168-k+n].ravel()
    frame["rolling_mean_24"] = pd.DataFrame(values).rolling(24).mean().to_numpy()[167:].ravel()
    return frame


def frozen(service):
    from sklearn.exceptions import InconsistentVersionWarning
    import warnings

    blob = (ROOT / RF / service.title() / RUN / "pipeline.joblib").read_bytes()
    if hashlib.sha256(blob).hexdigest() != TRUSTED[service]:
        raise DataError("Mã kiểm tra RF V2 khác bản đã khóa. Không thể dùng tệp này.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return import_module("Mo_hinh.04_Random_Forest.rf_v2").load_pipeline(io.BytesIO(blob))


def predict(raw, service):
    zones = zones_for(service)
    start, target, history = parse_history(raw, service, zones)
    try:
        with FORECAST_LOCK:
            frame = features(service, start, target, history, zones)
            model = frozen(service)
            known = model["preprocess"].named_transformers_["categorical"].categories_[0]
            if list(known) != zones:
                raise DataError("Mã vùng khác danh sách mà mô hình đã học.")
            values = model.predict(frame)[-len(zones):].tolist()
        if len(values) != 10 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise DataError("Mô hình trả về kết quả không hợp lệ.")
    except DataError:
        raise
    except FileNotFoundError as exc:
        raise DataError(f"Thiếu tệp đầu vào RF V2: {Path(exc.filename).name}") from exc
    except Exception as exc:
        raise DataError("Không chạy được RF V2. Kiểm tra lịch sử bước 5, pipeline và phiên bản thư viện.") from exc
    return dict(target=target.astimezone(NY).isoformat(), zones=zones, predictions=values,
                last=frame.lag_1.iloc[-10:].astype(int).tolist(), service=service, run=RUN,
                csv_start=start.astimezone(NY).isoformat(), sha256=hashlib.sha256(raw).hexdigest())


def sample(service):
    """A known, replayable example ending 17:00 on 29 June. No target labels."""
    zones = zones_for(service)
    source = ROOT / SHARED / service.title() / "03_Test" / f"{service}_test.parquet"
    df = pd.read_parquet(source, columns=COLUMNS).sort_values(["target_hour", "zone_id"])
    hours = pd.date_range("2023-06-22 18:00", periods=168, freq="h", tz="America/New_York")
    df = df[df.target_hour.isin(hours)]
    if list(zip(df.target_hour, df.zone_id)) != [(t, z) for t in hours for z in zones]:
        raise DataError("Thiếu dữ liệu tháng 6 để tạo mẫu.")
    if not df.service_type.eq(service).all() or not (df.pickup_count >= 0).all() or (df.pickup_count % 1 != 0).any():
        raise DataError("Dữ liệu mẫu không hợp lệ.")
    return df.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")

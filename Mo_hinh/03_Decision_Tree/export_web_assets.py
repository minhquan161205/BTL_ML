"""Export frozen F1-only Decision Tree results for a future HTML/CSS dashboard.

No model fitting, hyperparameter selection or change to the canonical package.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.tree import plot_tree

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'Ket_qua_chinh'
OUT = HERE / 'Truc_quan_web'
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from decision_tree_r2 import F1

COLORS = {'r2': '#087F75', 'original': '#52738D', 'lag_168': '#B38132'}
LABELS = {'r2': 'R2 · F1 gốc', 'original': 'Cây gốc', 'lag_168': 'Baseline lag 168'}
SERVICES = ['yellow', 'green']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf8')


def save_figure(fig, name):
    for suffix in ['svg', 'png']:
        fig.savefig(OUT / 'figures' / f'{name}.{suffix}', dpi=170,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)


def clean_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify exports against canonical predictions')
    args = parser.parse_args()
    if args.check:
        verify()
        return
    for folder in ['figures', 'data']:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'axes.titleweight': 'bold'})
    config = json.loads((SOURCE / 'cau_hinh_chot.json').read_text(encoding='utf8'))
    assert config['feature_policy']['derived_features'] == 0
    metrics = pd.read_csv(SOURCE / 'metrics.csv')
    test_metrics = metrics[metrics.month.eq(6)].copy()
    tables = {s: pd.read_parquet(SOURCE / 'predictions' / f'{s}_06_r2.parquet')
              for s in SERVICES}
    sources = [SOURCE / 'final_manifest.json', SOURCE / 'cau_hinh_chot.json',
               SOURCE / 'metrics.csv', SOURCE / 'stability_by_hour.csv',
               SOURCE / 'stability_by_zone.csv', Path(__file__)]
    for s in SERVICES:
        sources.extend([SOURCE / 'predictions' / f'{s}_06_r2.parquet',
                        SOURCE / 'models' / f'{s}_r2.joblib'])
    before = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    dashboard = dict(model='Decision Tree R2 — F1 gốc', raw_features=9,
                     encoded_columns=18, derived_features=0,
                     scope='2023-01 through 2023-06',
                     train='January-April', validation='May', test='June',
                     timezone='America/New_York', unit='lượt đón / mẫu vùng–giờ',
                     forecast_mode='Một giờ với lịch sử thật đã quan sát',
                     limitation='Test tháng 6 đã từng được xem; không phải kiểm chứng hoàn toàn độc lập.',
                     datasets={})
    for s, table in tables.items():
        assert len(table) == 7200 and table.target_hour.dt.month.eq(6).all()
        assert not table.duplicated(['zone_id', 'target_hour']).any()
        current = test_metrics[test_metrics.service.eq(s)].set_index('model')
        scores = {n: {k: float(current.loc[n, k]) for k in ['MAE', 'RMSE', 'mean_error']}
                  for n in LABELS}
        r = current.loc['r2']
        dashboard['datasets'][s] = dict(train_samples=27110, validation_samples=7440,
            test_samples=len(table), zones=10, params=config['services'][s]['params'],
            test=scores, validation=metrics[metrics.service.eq(s)&metrics.month.eq(5)&metrics.model.eq('r2')]
                [['MAE', 'RMSE']].iloc[0].to_dict(),
            MAE_reduction_vs_baseline_pct=float(r.MAE_reduction_vs_baseline_pct),
            MAE_reduction_vs_original_pct=float(100*(1-r.MAE/current.loc['original', 'MAE'])))
        times = table.target_hour.sort_values().unique()
        payload = dict(timezone='America/New_York', split='test', service=s,
                       time=[pd.Timestamp(t).isoformat() for t in times], zones={})
        for zone, part in table.groupby('zone_id', observed=True):
            part = part.sort_values('target_hour')
            assert np.array_equal(part.target_hour.to_numpy(), times)
            payload['zones'][str(int(zone))] = dict(actual=part.y_true.tolist(),
                predicted=part.y_pred.tolist(), error=part.error.tolist())
        save_json(OUT / 'data' / f'{s}_predictions.json', payload)
        table[['zone_id', 'target_hour', 'y_true', 'y_pred', 'error', 'absolute_error']].to_csv(
            OUT / 'data' / f'{s}_test_predictions.csv', index=False)
    save_json(OUT / 'data' / 'dashboard.json', dashboard)
    metrics.to_csv(OUT / 'data' / 'metrics.csv', index=False)
    for group in ['zone', 'hour']:
        frame = pd.read_csv(SOURCE / f'stability_by_{group}.csv')
        frame[frame.month.eq(6)].to_csv(OUT / 'data' / f'test_by_{group}.csv', index=False)

    # Separate axes per service: their absolute demand scales differ.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    for row, s in enumerate(SERVICES):
        part = test_metrics[test_metrics.service.eq(s)].set_index('model')
        for col, metric in enumerate(['MAE', 'RMSE']):
            ax = axes[row, col]
            values = [part.loc[n, metric] for n in LABELS]
            bars = ax.bar([LABELS[n] for n in LABELS], values,
                          color=[COLORS[n] for n in LABELS], width=.6)
            ax.bar_label(bars, fmt='%.3f', padding=4)
            ax.set(title=f'{s.title()} · {metric} tháng 6', ylabel='Lượt đón / mẫu vùng–giờ',
                   ylim=(0, max(values)*1.2))
            clean_axes(ax)
    save_figure(fig, '01_so_sanh_test')

    # Zones fixed from January selection; first seven calendar days, not a best-scoring window.
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout='constrained')
    for ax, s, zone in zip(axes, SERVICES, [132, 74]):
        t = tables[s]
        part = t[t.zone_id.eq(zone)&t.target_hour.dt.day.le(7)].sort_values('target_hour')
        ax.plot(part.target_hour, part.y_true, color='#263849', lw=1.5, label='Thực tế')
        ax.plot(part.target_hour, part.y_pred, color=COLORS['r2'], lw=1.4, label='R2 · F1 gốc')
        ax.set(title=f'{s.title()} · vùng {zone} · 01–07/06/2023', ylabel='Lượt đón / giờ', ylim=(0, None))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m', tz=part.target_hour.dt.tz))
        ax.legend(frameon=False, ncols=2); clean_axes(ax)
    save_figure(fig, '02_thuc_te_du_doan_7_ngay')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, s in zip(axes, SERVICES):
        t = tables[s].copy(); t['day'] = t.target_hour.dt.day
        daily = t.groupby('day')[['y_true', 'y_pred']].sum()
        ax.plot(daily.index, daily.y_true, color='#263849', label='Thực tế', marker='.', lw=1.5)
        ax.plot(daily.index, daily.y_pred, color=COLORS['r2'], label='Tổng dự đoán từng giờ', marker='.', lw=1.5)
        ax.set(title=s.title()+' · tổng 10 vùng', xlabel='Ngày trong tháng 6', ylabel='Lượt đón / ngày', ylim=(0, None))
        ax.legend(frameon=False); clean_axes(ax)
    save_figure(fig, '03_tong_nhu_cau_ngay')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, s in zip(axes, SERVICES):
        error = tables[s].error
        ax.hist(error, bins=50, weights=np.full(len(error), 100/len(error)), color=COLORS['r2'], alpha=.85)
        ax.axvline(0, color='#263849', lw=1, linestyle='--')
        ax.set(title=s.title()+' · 7.200 mẫu test', xlabel='Dự đoán − thực tế (lượt đón)', ylabel='Tỷ lệ mẫu trong mỗi khoảng (%)')
        clean_axes(ax)
    save_figure(fig, '04_phan_bo_sai_so')

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for ax, s in zip(axes, SERVICES):
        t = tables[s]; limit = max(t.y_true.max(), t.y_pred.max())*1.03
        density = ax.hexbin(t.y_true, t.y_pred, gridsize=38, mincnt=1, cmap='YlGnBu', bins='log')
        ax.plot([0, limit], [0, limit], ls='--', color='#A34B38', lw=1, label='Dự đoán = thực tế')
        ax.set(title=s.title()+' · toàn bộ test', xlabel='Thực tế', ylabel='Dự đoán', xlim=(0, limit), ylim=(0, limit), aspect='equal')
        fig.colorbar(density, ax=ax, label='Số mẫu / ô (thang log)')
        ax.legend(frameon=False, fontsize=8, loc='upper left')
    save_figure(fig, '05_thuc_te_vs_du_doan')

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout='constrained')
    for col, s in enumerate(SERVICES):
        for row, (group, field, label) in enumerate([('zone', 'zone_id', 'Vùng'), ('hour', 'hour', 'Giờ New York')]):
            frame = pd.read_csv(OUT/'data'/f'test_by_{group}.csv')
            ax = axes[row, col]
            for name in LABELS:
                part = frame[frame.service.eq(s)&frame.model.eq(name)].sort_values(field)
                ax.plot(part[field].astype(str), part.MAE, color=COLORS[name], marker='.', label=LABELS[name])
            if group == 'hour': ax.set_xticks(range(0, 24, 3))
            ax.set(title=s.title()+' · MAE theo '+('vùng' if row==0 else 'giờ'), xlabel=label,
                   ylabel='MAE', ylim=(0, None))
            ax.legend(frameon=False, fontsize=8); clean_axes(ax)
    save_figure(fig, '06_mae_theo_vung_gio')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    fig.suptitle('Mức quan trọng trong cây học phần dư · không đo toàn bộ pipeline', fontsize=12)
    models = {s: joblib.load(SOURCE/'models'/f'{s}_r2.joblib') for s in SERVICES}
    importance_payload = {}
    for ax, s in zip(axes, SERVICES):
        model = models[s]
        names = model.preprocess_.get_feature_names_out()
        values = model.tree_.feature_importances_
        imp = {f: 0. for f in F1}
        for name, value in zip(names, values):
            feature = 'zone_id' if name.startswith('cat__') else name.removeprefix('num__')
            imp[feature] += float(value)
        importance_payload[s] = imp
        ordered = sorted(imp, key=imp.get)
        ax.barh(ordered, [100*imp[n] for n in ordered], color=COLORS['r2'])
        ax.set(title=s.title()+' · gộp one-hot vùng', xlabel='Tỷ trọng giảm impurity (%)')
        clean_axes(ax)
    save_json(OUT/'data/feature_importance.json', dict(method='MDI on the residual tree; zone indicators summed',
              limitation='Không phải quan hệ nhân quả hoặc mức đóng góp độc lập; không dùng để chọn lại mô hình từ test.', values=importance_payload))
    save_figure(fig, '07_do_quan_trong_dac_trung')

    fig, axes = plt.subplots(2, 1, figsize=(18, 10), layout='constrained')
    for ax, s in zip(axes, SERVICES):
        m = models[s]
        plot_tree(m.tree_, feature_names=m.preprocess_.get_feature_names_out(), max_depth=2,
                  filled=True, impurity=False, precision=3, fontsize=8, ax=ax)
        ax.set_title(s.title()+' · hai tầng chia đầu; value là phần dư trên thang căn')
    save_figure(fig, '08_cau_truc_cay')

    (OUT/'README.md').write_text('''# Bộ trực quan Decision Tree R2 cho web

Nguồn duy nhất: ../Ket_qua_chinh, bản F1 gốc 9 đặc trưng (18 cột sau one-hot vùng). Bộ này chỉ xuất lại kết quả; không fit hoặc tối ưu mô hình.

## Sử dụng

- figures/: 8 biểu đồ, mỗi biểu đồ có SVG sắc nét khi co giãn và PNG dự phòng. Dùng đường dẫn tương đối khi đưa vào website.
- data/dashboard.json: thông số, điểm validation/test, mức cải thiện để làm thẻ KPI.
- data/yellow_predictions.json và green_predictions.json: đầy đủ 720 giờ × 10 vùng tháng 6; thời gian có UTC offset New York, mảng thực tế/dự đoán/sai số theo vùng.
- data/*.csv: bảng điểm, sai số theo vùng/giờ và dự đoán để tải xuống.
- data/feature_importance.json: mức quan trọng MDI gộp về 9 đặc trưng gốc; không phải quan hệ nhân quả.
- web_manifest.json: nguồn, hash tệp và kết quả kiểm chứng.

HTML/CSS có thể hiển thị các ảnh SVG/PNG và số liệu tĩnh. Bộ lọc vùng/ngày hoặc biểu đồ tương tác cần thêm JavaScript. Muốn dự báo mới từ checkpoint Python cần backend; việc hiển thị kết quả đã có không yêu cầu backend.

```html
<img src="figures/01_so_sanh_test.svg" alt="So sánh MAE và RMSE tháng 6" class="chart">
```

```css
.chart { display: block; width: 100%; height: auto; }
```

## Quy ước để trình bày đúng

MAE/RMSE càng thấp càng tốt, đơn vị lượt đón trên một mẫu vùng–giờ. Tách hai dataset khi so thang sai số. Dùng tháng 6 cho thẻ kết quả test, ghi rõ test đã từng được xem.

Biểu đồ 02 cố định tuần đầu tháng 6 và vùng đứng đầu danh sách chọn tháng 1 (Yellow 132, Green 74), không chọn đoạn dự đoán đẹp. Biểu đồ 03 là tổng các dự đoán từng giờ với lịch sử cập nhật, không phải dự báo một lần cả tháng từ đầu kỳ. Biểu đồ 04–05 dùng đủ 7.200 mẫu/dataset. Biểu đồ 08 chỉ vẽ hai tầng đầu và value thuộc thang phần dư đã biến đổi, không phải số lượt đón.

Các thẻ KPI, bảng và biểu đồ nên được dựng trực tiếp từ dữ liệu kèm theo; không nhập lại số làm tròn bằng tay.

Chạy từ gốc BTL:

```powershell
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py --check
```

Đây là bộ tài nguyên kết quả cho web, chưa phải website hoặc dịch vụ dự báo trực tiếp.
''', encoding='utf8')
    for name, sha in before.items():
        assert digest(ROOT/name) == sha, name
    save_json(OUT/'web_manifest.json', dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        raw_features=9, encoded_columns=18, no_refit=True, test_month=6,
        source_sha256=before,
        artifact_sha256={str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*')
                         if p.is_file() and p.name != 'web_manifest.json'}))
    verify()


def verify():
    manifest = json.loads((OUT/'web_manifest.json').read_text(encoding='utf8'))
    for name, sha in manifest['source_sha256'].items():
        assert digest(ROOT/name) == sha, name
    for name, sha in manifest['artifact_sha256'].items():
        assert digest(OUT/name) == sha, name
    dashboard = json.loads((OUT/'data/dashboard.json').read_text(encoding='utf8'))
    metrics = pd.read_csv(SOURCE/'metrics.csv')
    for s in SERVICES:
        table = pd.read_parquet(SOURCE/'predictions'/f'{s}_06_r2.parquet')
        payload = json.loads((OUT/'data'/f'{s}_predictions.json').read_text(encoding='utf8'))
        assert len(payload['time']) == 720 and len(payload['zones']) == 10
        total = 0
        for zone, values in payload['zones'].items():
            part = table[table.zone_id.eq(int(zone))].sort_values('target_hour')
            assert [t.isoformat() for t in part.target_hour] == payload['time']
            for field, column in [('actual', 'y_true'), ('predicted', 'y_pred'), ('error', 'error')]:
                np.testing.assert_array_equal(values[field], part[column])
            total += len(part)
        assert total == 7200
        row = metrics[metrics.service.eq(s)&metrics.month.eq(6)&metrics.model.eq('r2')].iloc[0]
        for metric in ['MAE', 'RMSE', 'mean_error']:
            np.testing.assert_allclose(dashboard['datasets'][s]['test']['r2'][metric], row[metric], rtol=1e-12)
    assert len(list((OUT/'figures').glob('*.svg'))) == 8
    assert len(list((OUT/'figures').glob('*.png'))) == 8
    print('PASS web assets: 8 SVG + 8 PNG, 14,400 predictions, KPI values, source and artifact hashes; no fitting.')


if __name__ == '__main__':
    main()

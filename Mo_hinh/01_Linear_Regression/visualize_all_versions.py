"""Trực quan hóa toàn diện quá trình tiến hóa từ Baseline -> V1 -> V2 -> V2+ -> V3.

Chạy từ thư mục dự án:
    python Mo_hinh/01_Linear_Regression/visualize_all_versions.py
Đầu ra: 5 biểu đồ PNG độ phân giải cao và bảng tổng hợp CSV tại Mo_hinh/01_Linear_Regression/Bieu_do/.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, median_absolute_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = ROOT / 'Chuan_bi_chung'

sys.path.insert(0, str(SHARED / '05_Chia_tap_va_tien_xu_ly'))
sys.path.insert(0, str(SHARED / '06_Baseline_va_danh_gia'))

from split_data import load_split
from preprocessing import make_model_pipeline
from evaluation import regression_metrics

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.25
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

V1_RUN_ID = '20261203T030733Z_4067f2c1'
V2_RUN_ID = '20261203T102343Z_49b7c87e'
V2P_RUN_ID = '20261203T105218Z_75e74de3'
V3_RUN_ID = '20261203T112350Z_e87a3468'

PALETTE = {
    'Baseline (lag_168)': '#94A3B8',
    'V1 OLS gốc': '#F59E0B',
    'V1 AdaptiveLinear': '#3B82F6',
    'V2 Cơ sở': '#06B6D4',
    'V2+ Nâng cấp': '#10B981',
    'V3 Tối ưu': '#047857',
}


def compute_all_metrics(y_true, y_pred_raw):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred_raw, dtype=float), 0.0)
    base = regression_metrics(y_true, y_pred)
    wape = 100.0 * np.sum(np.abs(y_pred - y_true)) / np.sum(y_true)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.zeros_like(denom)
    np.divide(2.0 * np.abs(y_pred - y_true), denom, out=ratio, where=denom > 0)
    return {
        'MAE': base['MAE'],
        'RMSE': base['RMSE'],
        'R2': float(r2_score(y_true, y_pred)),
        'WAPE_%': float(wape),
        'sMAPE_%': float(100.0 * np.mean(ratio)),
        'MedAE': float(median_absolute_error(y_true, y_pred)),
        'Bias': float(np.mean(y_true - y_pred)),  # actual - pred
    }


def load_service_data(service):
    svc_cap = service.capitalize()
    v1_train = SHARED / '05_Chia_tap_va_tien_xu_ly/Ket_qua' / svc_cap / '01_Train' / f'{service}_train.parquet'
    v1_val = SHARED / '05_Chia_tap_va_tien_xu_ly/Ket_qua' / svc_cap / '02_Validation' / f'{service}_validation.parquet'
    v2_val = SHARED / '05_Chia_tap_va_tien_xu_ly/Ket_qua_v2' / svc_cap / '02_Validation' / f'{service}_validation.parquet'

    val_df = pd.read_parquet(v2_val)
    y_true = val_df['pickup_count'].to_numpy(dtype=float)

    pred_bl = val_df['lag_168'].to_numpy(dtype=float)

    X_tr, y_tr, _ = load_split(v1_train, 'F1')
    X_va, _, _ = load_split(v1_val, 'F1')
    ols_pipe = make_model_pipeline(LinearRegression(fit_intercept=True), 'F1', 'linear')
    ols_pipe.fit(X_tr, y_tr)
    pred_ols = np.maximum(ols_pipe.predict(X_va), 0.0)

    p_v1 = pd.read_parquet(HERE / 'Ket_qua' / svc_cap / V1_RUN_ID / 'validation_predictions.parquet')['y_pred'].to_numpy(float)
    p_v2 = pd.read_parquet(HERE / 'Ket_qua_v2' / svc_cap / V2_RUN_ID / 'validation_predictions.parquet')['y_pred'].to_numpy(float)
    p_v2p = pd.read_parquet(HERE / 'Ket_qua_v2' / svc_cap / V2P_RUN_ID / 'validation_predictions.parquet')['y_pred'].to_numpy(float)
    p_v3 = pd.read_parquet(HERE / 'Ket_qua_v3' / svc_cap / V3_RUN_ID / 'validation_predictions.parquet')['y_pred'].to_numpy(float)

    preds = {
        'Baseline (lag_168)': pred_bl,
        'V1 OLS gốc': pred_ols,
        'V1 AdaptiveLinear': p_v1,
        'V2 Cơ sở': p_v2,
        'V2+ Nâng cấp': p_v2p,
        'V3 Tối ưu': p_v3,
    }
    return val_df, y_true, preds


def load_cv_stats(service):
    svc_cap = service.capitalize()
    def _best_row(path):
        r = pd.read_csv(path).sort_values('rank_test_MAE').iloc[0]
        return float(r['mean_cv_MAE']), float(r['std_cv_MAE'])

    # OLS gốc lấy hàng rank cuối hoặc interaction_mode=='none' từ V1 cv_results
    cv1 = pd.read_csv(HERE / 'Ket_qua' / svc_cap / V1_RUN_ID / 'cv_results.csv')
    ols_row = cv1[cv1['param_model__interaction_mode'] == 'none'].iloc[0]
    return {
        'V1 OLS gốc': (float(ols_row['mean_cv_MAE']), float(ols_row['std_cv_MAE'])),
        'V1 AdaptiveLinear': _best_row(HERE / 'Ket_qua' / svc_cap / V1_RUN_ID / 'cv_results.csv'),
        'V2 Cơ sở': _best_row(HERE / 'Ket_qua_v2' / svc_cap / V2_RUN_ID / 'cv_results.csv'),
        'V2+ Nâng cấp': _best_row(HERE / 'Ket_qua_v2' / svc_cap / V2P_RUN_ID / 'cv_results.csv'),
        'V3 Tối ưu': _best_row(HERE / 'Ket_qua_v3' / svc_cap / V3_RUN_ID / 'cv_results.csv'),
    }


def plot_01_all_metrics(summary_df, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    metrics = [
        ('MAE', 'MAE (lượt/giờ) — Thấp hơn là tốt'),
        ('RMSE', 'RMSE (lượt/giờ) — Nhạy sai số lớn'),
        ('WAPE_%', 'WAPE (%) — Tổng sai số / Tổng lượt'),
        ('R2', 'R² Score — Cao hơn là tốt (tối đa 1.0)'),
        ('MedAE', 'MedAE (Trung vị |sai số|) — Thấp hơn là tốt'),
        ('Bias', 'Bias (Actual − Pred) — Gần 0 là tốt'),
    ]
    models = list(PALETTE.keys())
    colors = [PALETTE[m] for m in models]

    for ax, (col, title) in zip(axes.flat, metrics):
        y_df = summary_df[summary_df['service'] == 'yellow'].set_index('model').loc[models]
        g_df = summary_df[summary_df['service'] == 'green'].set_index('model').loc[models]
        x = np.arange(2)
        width = 0.128
        offsets = (np.arange(len(models)) - (len(models) - 1) / 2.0) * width

        if col in ('R2', 'WAPE_%'):
            for i, m in enumerate(models):
                vals = [y_df.loc[m, col], g_df.loc[m, col]]
                bars = ax.bar(x + offsets[i], vals, width, label=m, color=colors[i], edgecolor='white')
                for b in bars:
                    h = b.get_height()
                    txt = f'{h:.3f}' if col == 'R2' else f'{h:.1f}%'
                    ax.text(b.get_x() + b.get_width() / 2, h + (0.015 if col == 'R2' else 0.7),
                            txt, ha='center', va='bottom', fontsize=7, fontweight='bold', rotation=90)
            ax.set_ylim(0, 1.15 if col == 'R2' else max(y_df[col].max(), g_df[col].max()) * 1.28)
        elif col == 'Bias':
            ax.axhline(0, color='black', linewidth=0.9)
            for i, m in enumerate(models):
                vals = [100.0 * y_df.loc[m, col] / 184.23, 100.0 * g_df.loc[m, col] / 6.13]
                raw_v = [y_df.loc[m, col], g_df.loc[m, col]]
                bars = ax.bar(x + offsets[i], vals, width, label=m, color=colors[i], edgecolor='white')
                for j, b in enumerate(bars):
                    h = b.get_height()
                    va = 'bottom' if h >= 0 else 'top'
                    off = 0.25 if h >= 0 else -0.3
                    ax.text(b.get_x() + b.get_width() / 2, h + off, f'{raw_v[j]:+.2f}',
                            ha='center', va=va, fontsize=7, rotation=90)
            ax.set_ylabel('Bias tương đối (% của mean)', fontsize=9)
            ax.set_ylim(-5.2, 6.5)
        else:
            y_base = y_df.loc['Baseline (lag_168)', col]
            g_base = g_df.loc['Baseline (lag_168)', col]
            max_rel = max(100.0 * y_df[col].max() / y_base, 100.0 * g_df[col].max() / g_base)
            for i, m in enumerate(models):
                rel = [100.0 * y_df.loc[m, col] / y_base, 100.0 * g_df.loc[m, col] / g_base]
                raw_v = [y_df.loc[m, col], g_df.loc[m, col]]
                bars = ax.bar(x + offsets[i], rel, width, label=m, color=colors[i], edgecolor='white')
                for j, b in enumerate(bars):
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f'{raw_v[j]:.2f}',
                            ha='center', va='bottom', fontsize=7, fontweight='bold', rotation=90)
            ax.axhline(100, color='#64748B', linestyle='--', linewidth=0.9, alpha=0.7)
            ax.set_ylabel('% so với Baseline (100%)', fontsize=9)
            ax.set_ylim(0, max(130, max_rel * 1.24))

        ax.set_xticks(x)
        ax.set_xticklabels(['Yellow Taxi', 'Green Taxi'], fontsize=10.5, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=6, frameon=True, fontsize=9)
    fig.suptitle('SO SÁNH TẤT CẢ CÁC PHIÊN BẢN TỪ BASELINE ĐẾN LINEAR V3 (VALIDATION THÁNG 5/2023)',
                 fontsize=14, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / '01_tong_quan_metrics_tat_ca_phien_ban.png', dpi=180)
    plt.close(fig)


def plot_02_progression_to_v3(summary_df, cv_by_svc, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), gridspec_kw={'height_ratios': [2.2, 1.1]})
    models = list(PALETTE.keys())
    short_labels = ['Baseline\n(lag_168)', 'V1 OLS\ngốc', 'V1\nAdaptive', 'V2\nCơ sở', 'V2+\nNâng cấp', 'V3\nTối ưu']

    for col_idx, (svc, title) in enumerate([('yellow', 'Yellow Taxi (Top 10 vùng đông)'), ('green', 'Green Taxi (Top 10 vùng ngoài)')]):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]
        sub = summary_df[summary_df['service'] == svc].set_index('model')
        val_maes = [sub.loc[m, 'MAE'] for m in models]
        x = np.arange(len(models))

        bars = ax_top.bar(x - 0.16, val_maes, width=0.32, color=[PALETTE[m] for m in models],
                          label='Validation MAE (Tháng 5)', edgecolor='white')
        ax_top.plot(x - 0.16, val_maes, color='#0F172A', marker='o', markersize=5, linewidth=1.5, linestyle='-', alpha=0.7)

        cv_x, cv_y, cv_std = [], [], []
        for idx, m in enumerate(models):
            if m in cv_by_svc[svc]:
                cv_x.append(idx + 0.16)
                cv_y.append(cv_by_svc[svc][m][0])
                cv_std.append(cv_by_svc[svc][m][1])
        ax_top.bar(cv_x, cv_y, width=0.32, yerr=cv_std, capsize=4, color='#334155', alpha=0.85,
                   label='CV MAE ± 1 std (3 fold)')

        for b in bars:
            h = b.get_height()
            ax_top.text(b.get_x() + b.get_width() / 2, h + (0.45 if svc == 'yellow' else 0.035),
                        f'{h:.2f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        for cx, cy, ce in zip(cv_x, cv_y, cv_std):
            ax_top.text(cx, cy + ce + (0.45 if svc == 'yellow' else 0.035),
                        f'{cy:.2f}', ha='center', va='bottom', fontsize=8, color='#1E293B')

        drop_bl = 100.0 * (val_maes[0] - val_maes[-1]) / val_maes[0]
        drop_ols = 100.0 * (val_maes[1] - val_maes[-1]) / val_maes[1]
        drop_v2p = 100.0 * (val_maes[4] - val_maes[-1]) / val_maes[4]
        ax_top.annotate(
            f'V3 vs Baseline: -{drop_bl:.1f}%\nV3 vs OLS gốc: -{drop_ols:.1f}%\nV3 vs V2+: -{drop_v2p:.2f}%',
            xy=(5 - 0.16, val_maes[-1]),
            xytext=(2.9, val_maes[0] * 0.86),
            arrowprops=dict(arrowstyle='->', color='#047857', lw=1.8),
            fontsize=9, fontweight='bold', color='#064E3B',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#ECFDF5', edgecolor='#047857'),
        )
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(short_labels, fontsize=9, fontweight='bold')
        ax_top.set_ylabel('MAE (lượt/giờ)', fontsize=10)
        ax_top.set_ylim(0, val_maes[0] * 1.15)
        ax_top.set_title(title, fontsize=12, fontweight='bold')
        ax_top.legend(loc='upper right', fontsize=8.5)

        # Bottom: CV std (độ ổn định giữa 3 fold)
        std_models = [m for m in models if m in cv_by_svc[svc]]
        stds = [cv_by_svc[svc][m][1] for m in std_models]
        sx = np.arange(len(std_models))
        sbars = ax_bot.bar(sx, stds, width=0.5, color=[PALETTE[m] for m in std_models], edgecolor='white')
        for b in sbars:
            h = b.get_height()
            ax_bot.text(b.get_x() + b.get_width() / 2, h + (0.02 if svc == 'yellow' else 0.003),
                        f'{h:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        ax_bot.set_xticks(sx)
        ax_bot.set_xticklabels(['V1 OLS\ngốc', 'V1\nAdaptive', 'V2\nCơ sở', 'V2+\nNâng cấp', 'V3\nTối ưu'], fontsize=9)
        ax_bot.set_ylabel('CV std (MAE)', fontsize=9.5)
        ax_bot.set_ylim(0, max(stds) * 1.25)
        ax_bot.set_title('Độ dao động qua 3 fold CV (Std thấp hơn = ổn định hơn)', fontsize=10.5, fontweight='bold')

    fig.suptitle('LỘ TRÌNH CẢI THIỆN DẦN QUA CÁC PHIÊN BẢN TỪ BASELINE ĐẾN LINEAR V3',
                 fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / '02_lo_trinh_cai_thien_dan_den_v3.png', dpi=180)
    plt.close(fig)


def plot_03_by_hour_and_zone(data_by_svc, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    compare = ['Baseline (lag_168)', 'V1 AdaptiveLinear', 'V2+ Nâng cấp', 'V3 Tối ưu']

    for col_idx, svc in enumerate(['yellow', 'green']):
        df, y_true, preds = data_by_svc[svc]
        ax_hr = axes[0, col_idx]
        ax_zn = axes[1, col_idx]

        for m in compare:
            err = np.abs(preds[m] - y_true)
            by_h = pd.Series(err).groupby(df['hour']).mean()
            ls = '--' if 'Baseline' in m else ('-.' if 'V1' in m else (':' if 'V2+' in m else '-'))
            lw = 1.6 if 'Baseline' in m else (1.9 if 'V1' in m else (2.1 if 'V2+' in m else 2.8))
            ax_hr.plot(by_h.index, by_h.values, marker='o', markersize=3.8, linestyle=ls, linewidth=lw,
                       color=PALETTE[m], label=m)

        ax_hr.axvspan(7, 9.5, color='#FEF3C7', alpha=0.45, label='Giờ cao điểm (7–9h, 16–19h)')
        ax_hr.axvspan(16, 19.5, color='#FEF3C7', alpha=0.45)
        ax_hr.set_xticks(range(0, 24, 2))
        ax_hr.set_xlabel('Giờ trong ngày (America/New_York)', fontsize=10)
        ax_hr.set_ylabel('MAE (lượt/giờ)', fontsize=10)
        ax_hr.set_title(f'{svc.capitalize()} Taxi — MAE theo 24 giờ', fontsize=11.5, fontweight='bold')
        ax_hr.legend(loc='upper left', fontsize=8.5)

        zone_tbl = pd.DataFrame({
            m: pd.Series(np.abs(preds[m] - y_true)).groupby(df['zone_id']).mean()
            for m in compare
        }).sort_values('V3 Tối ưu', ascending=True)

        y_pos = np.arange(len(zone_tbl))
        h = 0.2
        offsets = (np.arange(len(compare)) - (len(compare) - 1) / 2.0) * h
        for i, m in enumerate(compare):
            ax_zn.barh(y_pos + offsets[i], zone_tbl[m].values, height=h, color=PALETTE[m], label=m)
        ax_zn.set_yticks(y_pos)
        ax_zn.set_yticklabels([f'Zone {z}' for z in zone_tbl.index], fontsize=9.5, fontweight='bold')
        ax_zn.set_xlabel('MAE (lượt/giờ)', fontsize=10)
        ax_zn.set_title(f'{svc.capitalize()} Taxi — MAE theo 10 Zone', fontsize=11.5, fontweight='bold')
        ax_zn.legend(loc='lower right', fontsize=8.5)

    fig.suptitle('SO SÁNH SAI SỐ THEO KHUNG GIỜ VÀ TỪNG KHU VỰC ĐẾN V3 (VALIDATION THÁNG 5)',
                 fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / '03_sai_so_theo_gio_va_vung_den_v3.png', dpi=180)
    plt.close(fig)


def plot_04_timeseries_and_scatter(data_by_svc, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(17, 10))
    specs = [
        ('yellow', 161, 'Yellow Zone 161 — Tuần Memorial Day (25–31/05)'),
        ('green', 74, 'Green Zone 74 — Tuần Memorial Day (25–31/05)'),
    ]

    for row_idx, (svc, zid, title) in enumerate(specs):
        df, y_true, preds = data_by_svc[svc]
        ax_ts = axes[row_idx, 0]
        ax_sc = axes[row_idx, 1]

        mask_z = (df['zone_id'] == zid)
        local_t = df['target_hour'].dt.tz_convert('America/New_York')
        mask_wk = mask_z & (local_t >= '2023-05-25') & (local_t < '2023-06-01')
        t_vals = local_t[mask_wk]

        ax_ts.plot(t_vals, y_true[mask_wk], color='#0F172A', linewidth=2.2, label='Thực tế (Actual)', zorder=5)
        ax_ts.plot(t_vals, preds['Baseline (lag_168)'][mask_wk], color=PALETTE['Baseline (lag_168)'],
                   linewidth=1.3, linestyle='--', alpha=0.85, label='Baseline (lag_168)')
        ax_ts.plot(t_vals, preds['V1 AdaptiveLinear'][mask_wk], color=PALETTE['V1 AdaptiveLinear'],
                   linewidth=1.5, linestyle='-.', alpha=0.85, label='V1 AdaptiveLinear')
        ax_ts.plot(t_vals, preds['V3 Tối ưu'][mask_wk], color=PALETTE['V3 Tối ưu'],
                   linewidth=2.0, alpha=0.95, label='V3 Tối ưu')

        ax_ts.axvspan(pd.Timestamp('2023-05-29 00:00', tz='America/New_York'),
                      pd.Timestamp('2023-05-30 00:00', tz='America/New_York'),
                      color='#FEE2E2', alpha=0.45, label='Memorial Day (29/05)')
        ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax_ts.set_ylabel('Lượt đón / giờ', fontsize=10)
        ax_ts.set_title(title, fontsize=11, fontweight='bold')
        ax_ts.legend(loc='upper right', fontsize=8)

        v1_p = preds['V1 AdaptiveLinear']
        v3_p = preds['V3 Tối ưu']
        ax_sc.scatter(y_true, v1_p, s=8, alpha=0.20, color=PALETTE['V1 AdaptiveLinear'],
                      label=f"V1 (R²={r2_score(y_true, v1_p):.4f})")
        ax_sc.scatter(y_true, v3_p, s=8, alpha=0.25, color=PALETTE['V3 Tối ưu'],
                      label=f"V3 (R²={r2_score(y_true, v3_p):.4f})")
        lim = max(y_true.max(), v1_p.max(), v3_p.max()) * 1.03
        ax_sc.plot([0, lim], [0, lim], 'r--', linewidth=1.4, label='Đường lý tưởng y = ŷ')
        ax_sc.set_xlim(0, lim)
        ax_sc.set_ylim(0, lim)
        ax_sc.set_xlabel('Thực tế (Actual)', fontsize=10)
        ax_sc.set_ylabel('Dự báo (Predicted)', fontsize=10)
        ax_sc.set_title(f'{svc.capitalize()} Taxi — Thực tế vs Dự báo (7.440 mẫu)', fontsize=11, fontweight='bold')
        ax_sc.legend(loc='upper left', fontsize=9)

    fig.suptitle('TRỰC QUAN HÓA CHUỖI THỜI GIAN DỰ BÁO & ĐỘ KHỚP TỔNG THỂ ĐẾN V3',
                 fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / '04_chuoi_thoi_gian_va_scatter_v3.png', dpi=180)
    plt.close(fig)


def plot_05_scenarios_and_demand(data_by_svc, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5))
    models = ['Baseline (lag_168)', 'V1 AdaptiveLinear', 'V2+ Nâng cấp', 'V3 Tối ưu']

    for row_idx, svc in enumerate(['yellow', 'green']):
        df, y_true, preds = data_by_svc[svc]
        ax_sc = axes[row_idx, 0]
        ax_dm = axes[row_idx, 1]

        # Left: Scenarios
        slices = [
            ('Ngày lễ\n(29/05)', df['is_holiday'] == 1),
            ('Cao điểm\n(7–9, 16–19h)', df['is_rush_hour'] == 1),
            ('Cuối tuần\n(T7, CN)', df['is_weekend'] == 1),
            ('Giờ có mưa\n(precip > 0)', df['is_precipitation'] == 1),
            ('Toàn tập\nValidation', pd.Series(True, index=df.index)),
        ]
        x = np.arange(len(slices))
        w = 0.2
        offsets = (np.arange(len(models)) - (len(models) - 1) / 2.0) * w
        max_h = 0
        for i, m in enumerate(models):
            vals = [np.mean(np.abs(preds[m][mask] - y_true[mask])) for _, mask in slices]
            max_h = max(max_h, max(vals))
            bars = ax_sc.bar(x + offsets[i], vals, width=w, color=PALETTE[m], label=m)
            for b in bars:
                h = b.get_height()
                ax_sc.text(b.get_x() + b.get_width() / 2, h + (0.6 if svc == 'yellow' else 0.05),
                           f'{h:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', rotation=90)
        ax_sc.set_xticks(x)
        ax_sc.set_xticklabels([n for n, _ in slices], fontsize=9.5)
        ax_sc.set_ylabel('MAE (lượt/giờ)', fontsize=10)
        ax_sc.set_ylim(0, max_h * 1.25)
        ax_sc.set_title(f'{svc.capitalize()} — Hiệu quả theo kịch bản điều kiện', fontsize=11.5, fontweight='bold')
        ax_sc.legend(loc='upper right', fontsize=8)

        # Right: Demand bins
        if svc == 'yellow':
            bins = [-0.1, 50, 150, 300, 450, 1e9]
            labels = ['Rất thấp\n(0–50)', 'Thấp\n(51–150)', 'Trung bình\n(151–300)', 'Cao\n(301–450)', 'Cực đại\n(>450)']
        else:
            bins = [-0.1, 0.5, 3, 8, 18, 1e9]
            labels = ['Bằng 0\n(0)', 'Rất thấp\n(1–3)', 'Thấp\n(4–8)', 'Trung bình\n(9–18)', 'Cao\n(>18)']
        dbin = pd.cut(y_true, bins=bins, labels=labels)
        xd = np.arange(len(labels))
        max_hd = 0
        for i, m in enumerate(models):
            vals = [np.mean(np.abs(preds[m][dbin == lbl] - y_true[dbin == lbl])) for lbl in labels]
            max_hd = max(max_hd, max(vals))
            bars = ax_dm.bar(xd + offsets[i], vals, width=w, color=PALETTE[m], label=m)
            for b in bars:
                h = b.get_height()
                ax_dm.text(b.get_x() + b.get_width() / 2, h + (0.5 if svc == 'yellow' else 0.05),
                           f'{h:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', rotation=90)
        ax_dm.set_xticks(xd)
        ax_dm.set_xticklabels(labels, fontsize=9)
        ax_dm.set_ylabel('MAE (lượt/giờ)', fontsize=10)
        ax_dm.set_ylim(0, max_hd * 1.25)
        ax_dm.set_title(f'{svc.capitalize()} — MAE theo mức độ nhu cầu thực tế', fontsize=11.5, fontweight='bold')
        ax_dm.legend(loc='upper left', fontsize=8)

    fig.suptitle('SO SÁNH HIỆU QUẢ THEO KỊCH BẢN ĐẶC BIỆT VÀ MỨC ĐỘ NHU CẦU (TỪ BASELINE ĐẾN V3)',
                 fontsize=14, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / '05_hieu_qua_theo_kich_ban_va_muc_nhu_cau_v3.png', dpi=180)
    plt.close(fig)


def main():
    out_dir = HERE / 'Bieu_do'
    out_dir.mkdir(parents=True, exist_ok=True)
    # Xóa ảnh cũ trong Bieu_do trước khi xuất bản mới nhất đầy đủ đến V3
    for old_f in out_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    rows = []
    data_by_svc = {}
    cv_by_svc = {}
    for svc in ['yellow', 'green']:
        df, y_true, preds = load_service_data(svc)
        data_by_svc[svc] = (df, y_true, preds)
        cv_by_svc[svc] = load_cv_stats(svc)
        for model_name, y_pred in preds.items():
            m = compute_all_metrics(y_true, y_pred)
            cv_mean, cv_std = cv_by_svc[svc].get(model_name, (np.nan, np.nan))
            rows.append({'service': svc, 'model': model_name, 'CV_MAE': cv_mean, 'CV_std': cv_std, **m})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / 'bang_so_sanh_tat_ca_phien_ban.csv', index=False, encoding='utf-8-sig')
    print('=== BANG SO SANH TAT CA PHIEN BAN (VALIDATION THANG 5) ===')
    print(summary_df.round(4).to_string(index=False))

    plot_01_all_metrics(summary_df, out_dir)
    plot_02_progression_to_v3(summary_df, cv_by_svc, out_dir)
    plot_03_by_hour_and_zone(data_by_svc, out_dir)
    plot_04_timeseries_and_scatter(data_by_svc, out_dir)
    plot_05_scenarios_and_demand(data_by_svc, out_dir)
    print(f'\nDa xuat 5 bieu do va CSV tong hop den V3 tai: {out_dir}')


if __name__ == '__main__':
    main()

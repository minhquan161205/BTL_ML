"""Toàn bộ tám biểu đồ: năm hình chính và ba hình phân tích bổ sung."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_ridge as ev
import train_ridge_experiments as cv

SERVICES = ['yellow', 'green']
DIAGNOSTIC_FIGURES = ['06_regularization.png', '07_residuals.png', '08_residual_time.png']
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
COLORS = {'yellow': '#b57900', 'green': '#087f70'}
DARK, GRAY = '#26343d', '#8a939d'


def relative_gain(ridge, baseline):
    return 100 * (baseline - ridge) / baseline


def trace_window(table, train_frame):
    totals = train_frame.groupby('zone_id').y_true.sum()
    zone = min(totals[totals.eq(totals.max())].index)
    expected = pd.date_range('2023-06-01', '2023-06-03', freq='h',
                             inclusive='left', tz='America/New_York')
    window = table[table.zone_id.eq(zone) & table.target_hour.isin(expected)].sort_values('target_hour')
    if not pd.DatetimeIndex(window.target_hour).equals(expected):
        raise ValueError('Trace requires 48 consecutive June 1–2 hours in the train-selected zone')
    return int(zone), window


def draw(folder, meta, stage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    tables = {s: pd.read_parquet(folder/f'du_doan/{s}_test.parquet') for s in SERVICES}
    validation = pd.read_csv(folder/'validation.csv')
    test = pd.read_csv(folder/'test.csv')
    cv_scores = pd.read_csv(folder/'cv.csv')

    def panels():
        return plt.subplots(1, 2, figsize=(12, 4.8))

    def finish(fig, name, title, note):
        fig.suptitle(title, fontsize=15, fontweight='bold', color=DARK)
        fig.text(.5, .025, note, ha='center', fontsize=9, color=DARK)
        fig.tight_layout(rect=[0, .065, 1, .93], w_pad=3)
        fig.savefig(stage/name, dpi=180)
        plt.close(fig)

    def bars(ax, service, names, values, gain, gain_label):
        columns = ax.bar(names, values, color=[GRAY, COLORS[service]], width=.52)
        ax.bar_label(columns, fmt='%.3f', padding=5, fontweight='bold')
        ax.set(title=service.capitalize(), ylabel='MAE (lượt/vùng–giờ)',
               ylim=(0, max(values)*1.35))
        ax.text(.5, .94, f'{gain_label}: {gain:.2f}%', ha='center', va='top',
                transform=ax.transAxes, color=COLORS[service], fontweight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)

    fig, axes = panels()
    for ax, service in zip(axes, SERVICES):
        part = validation[validation.service.eq(service)].set_index('feature_group')
        values = part.loc[['F1', 'F2'], 'validation_MAE'].to_numpy()
        bars(ax, service, ['F1: cơ bản', 'F2: mở rộng'], values,
             relative_gain(values[1], values[0]), 'F2 giảm MAE so F1')
    finish(fig, ev.FIGURES[0], 'Validation tháng 5: bộ đặc trưng nào tốt hơn?',
           'Cột thấp hơn là tốt hơn. Cả hai dùng tương tác; alpha riêng được chọn bằng CV trên train tháng 1–4.')

    fig, axes = panels()
    for ax, service in zip(axes, SERVICES):
        part = test[test.service.eq(service)].set_index('model')
        values = part.loc[['lag_168', 'ridge'], 'MAE'].to_numpy()
        bars(ax, service, ['Baseline lag_168', 'Ridge F2 + tương tác'], values,
             relative_gain(values[1], values[0]), 'Ridge giảm MAE so baseline')
    finish(fig, ev.FIGURES[1], 'Test tháng 6: Ridge cải thiện bao nhiêu so với baseline?',
           'Cùng 7.200 mẫu/dịch vụ. Baseline lấy số lượt cùng giờ tuần trước; mô hình đã khóa trước khi chấm test.')

    fig, axes = panels()
    for ax, service in zip(axes, SERVICES):
        _, y, keys = cv.load_data(service, 'F2', 'train')
        zone, window = trace_window(tables[service], keys.assign(y_true=np.asarray(y)))
        ax.plot(window.target_hour, window.y_true, color=DARK, lw=2, label='Thực tế')
        ax.plot(window.target_hour, window.y_pred, color=COLORS[service], lw=1.8,
                ls='--', label='Ridge')
        tz = window.target_hour.dt.tz
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12], tz=tz))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m\n%Hh', tz=tz))
        ax.set(title=f'{service.capitalize()} — vùng {zone}', xlabel='Giờ New York, ngày 1–2/6',
               ylabel='Lượt/vùng–giờ', ylim=(0, None), xlim=(window.target_hour.min(), window.target_hour.max()))
        ax.legend(frameon=False); ax.grid(alpha=.15)
    finish(fig, ev.FIGURES[2], 'Test tháng 6: dự báo có bám theo thực tế không?',
           'Minh họa 48 giờ cố định; chọn vùng có tổng nhu cầu train cao nhất. Kết luận toàn test dùng hình 2.')

    fig, axes = panels()
    for ax, service in zip(axes, SERVICES):
        choice = meta['test']['selected_models'][service]
        part = cv_scores[cv_scores.case_id.eq(choice['case_id'])].sort_values('alpha')
        alpha = choice['best_alpha']
        score = part.loc[part.alpha.eq(alpha), 'mean_cv_MAE'].item()
        ax.plot(part.alpha, part.mean_cv_MAE, 'o-', color=COLORS[service], ms=4)
        ax.axvline(alpha, color=GRAY, ls='--', lw=1)
        ax.scatter([alpha], [score], color=DARK, s=65, zorder=3)
        ax.text(.04, .92, f'Alpha chọn = {alpha:g}\nMAE CV = {score:.4f}',
                transform=ax.transAxes, va='top', color=DARK)
        ax.set(title=service.capitalize()+' — F2 + tương tác', xscale='log',
               xlabel='Alpha (thang log)', ylabel='MAE CV trung bình (lượt/vùng–giờ)')
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(alpha=.15)
    finish(fig, ev.FIGURES[3], 'Bổ sung · CV trên train tháng 1–4: chọn alpha như thế nào?',
           'Toàn bộ alpha đã thử cho F2 + tương tác; chọn MAE trung bình 3 fold thấp nhất. Trục y không bắt đầu từ 0.')

    fig, axes = panels()
    for ax, service in zip(axes, SERVICES):
        table = tables[service]
        grouped = table.assign(hour=table.target_hour.dt.hour,
                               baseline_abs=(table.baseline_pred-table.y_true).abs())
        part = grouped.groupby('hour')[['absolute_error', 'baseline_abs']].mean().sort_index()
        ax.plot(part.index, part.baseline_abs, 'o--', color=GRAY, ms=3, label='Baseline lag_168')
        ax.plot(part.index, part.absolute_error, 'o-', color=COLORS[service], ms=3, label='Ridge')
        ax.set(title=service.capitalize(), xlabel='Giờ trong ngày (New York)',
               ylabel='MAE (lượt/vùng–giờ)', xticks=range(0, 24, 3), xlim=(0, 23), ylim=(0, None))
        ax.legend(frameon=False); ax.grid(alpha=.15)
    finish(fig, ev.FIGURES[4], 'Bổ sung · Test tháng 6: sai số tập trung vào giờ nào?',
           'Mỗi điểm là MAE của 300 mẫu cùng giờ, gộp 30 ngày × 10 vùng. Đường thấp hơn có lỗi nhỏ hơn.')


def render(folder, refresh=False, meta=None):
    folder = Path(folder)
    target = folder / 'Bieu_do'
    if not refresh and all((target / name).exists() for name in ev.FIGURES):
        print('Using five saved report figures.')
        return
    meta = meta if meta is not None else cv.load_results(folder, 'test')
    target.mkdir(exist_ok=True)
    draw(folder, meta, target)
    print('Saved five report figures.')


def draw_diagnostics(folder, data, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'base': '#b57900', 'interaction': '#087f70'}
    labels = {'base': 'Gốc', 'interaction': 'Tương tác chung'}
    services = ['yellow', 'green']

    def finish(fig, name, title, note):
        fig.suptitle(title, fontsize=15, fontweight='bold')
        fig.text(.5, .015, note, ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .045, 1, .94])
        fig.savefig(destination/name, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, service in enumerate(services):
        ratios = []
        for case in [c for c in data['cases'] if c['service'] == service]:
            rep = case['representation']
            curve = sorted([r for r in case['curve'] if r['alpha'] > 0], key=lambda r: r['alpha'])
            ols = case['curve'][0]
            for column, metric in enumerate(['cv_MAE', 'coef_l2']):
                ax = axes[row, column]
                ax.plot([r['alpha'] for r in curve], [r[metric] for r in curve], '.-',
                        color=colors[rep], label=labels[rep])
                ax.axhline(ols[metric], color=colors[rep], linestyle=':', alpha=.65)
                ax.set_xscale('log')
                ax.set_xlabel('Alpha (thang log)')
                ax.grid(alpha=.2)
            best = next(r for r in curve if r['alpha'] == case['alpha'])
            axes[row, 0].scatter([case['alpha']], [best['cv_MAE']], color=colors[rep], s=70, zorder=5)
            sensitivity = case['stability']
            denominator = sensitivity['OLS']['rms_coefficient_sd']
            ratios.append(100*sensitivity['Ridge']['rms_coefficient_sd']/denominator if denominator else np.nan)
        axes[row, 0].set_title(f'{service.title()} — Lỗi dự báo CV')
        axes[row, 0].set_ylabel('MAE trung bình 3 fold')
        axes[row, 0].legend()
        axes[row, 1].set_title(f'{service.title()} — Độ lớn hệ số')
        axes[row, 1].set_ylabel('Chuẩn L2 trung bình 3 fold')
        axes[row, 1].legend()
        ax = axes[row, 2]
        ax.bar(['Gốc', 'Tương tác chung'], ratios, color=list(colors.values()), width=.55)
        ax.axhline(100, color='#555555', linestyle='--', label='OLS = 100%')
        for i, value in enumerate(ratios):
            if np.isfinite(value):
                ax.annotate(f'{value:.3g}%', (i, value), xytext=(0, 6), textcoords='offset points', ha='center')
        ax.set_ylim(0, max(115, 1.25*max([v for v in ratios if np.isfinite(v)], default=100)))
        ax.set_title(f'{service.title()} — Dao động hệ số')
        ax.set_ylabel('RMS độ lệch chuẩn Ridge / OLS (%)')
        ax.legend()
    finish(fig, DIAGNOSTIC_FIGURES[0], 'Train tháng 1–4: chính quy hóa và độ nhạy hệ số',
           'Chấm đậm: alpha chọn bằng CV. Đường chấm: OLS cùng biểu diễn. Độ nhạy: bỏ từng tuần, giữ cố định tiền xử lý; không phải điểm test.')

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, service in enumerate(services):
        table = pd.read_parquet(folder/f'du_doan/{service}_test.parquet')
        for column, (name, label) in enumerate([('y_pred_raw', 'Dự đoán thô'), ('y_pred', 'Đã chặn âm về 0')]):
            ax = axes[row, column]
            x, error = table[name], table[name]-table.y_true
            image = ax.hexbin(x, error, gridsize=40, mincnt=1, bins='log', cmap='Blues')
            fig.colorbar(image, ax=ax, label='Số mẫu (thang log)')
            work = pd.DataFrame(dict(pred=x, error=error))
            work['bin'] = pd.qcut(x, 10, duplicates='drop')
            means = work.groupby('bin', observed=True)[['pred', 'error']].mean()
            ax.plot(means.pred, means.error, 'o-', color='#b84b28', markersize=4, label='Sai số TB theo nhóm dự báo')
            ax.axhline(0, color='#444444', linestyle='--')
            ax.set_title(f'{service.title()} — {label}')
            ax.set_xlabel('Giá trị dự báo (lượt đón)')
            ax.set_ylabel('Sai số = dự đoán − thực tế')
            ax.legend(fontsize=8)
    finish(fig, DIAGNOSTIC_FIGURES[1], 'Test đã chốt: sai số có thay đổi theo mức dự báo?',
           'Màu đậm: nhiều mẫu. Đường cam: trung bình theo nhóm phân vị dự báo. Hai cột dùng cùng mô hình cũ; không chọn lại mô hình.')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for row, service in enumerate(services):
        frame = pd.DataFrame(data['residuals'][service]['lag_correlations'])
        for column, (kind, label) in enumerate([('raw', 'Dự đoán thô'), ('clipped', 'Đã chặn âm về 0')]):
            grid = frame.pivot(index='zone_id', columns='lag', values=kind).reindex(columns=LAGS)
            ax = axes[row, column]
            image = ax.imshow(grid.to_numpy(dtype=float), cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
            ax.set_xticks(range(len(LAGS)), LAGS)
            ax.set_yticks(range(len(grid)), grid.index)
            ax.set_xlabel('Độ trễ (giờ; các cột là những độ trễ được chọn)')
            ax.set_ylabel('Mã vùng')
            ax.set_title(f'{service.title()} — {label}')
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Tương quan Pearson của sai số theo độ trễ', shrink=.8)
    fig.suptitle('Test đã chốt: sai số có liên hệ với các giờ trước trong cùng vùng?', fontsize=14, fontweight='bold')
    fig.savefig(destination/DIAGNOSTIC_FIGURES[2], dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Draw Ridge report figures; no training.')
    parser.add_argument('--results', type=Path, default=ev.HERE/'Ket_qua')
    parser.add_argument('--refresh', action='store_true', help='Redraw the five main figures')
    args = parser.parse_args()
    render(args.results, args.refresh)

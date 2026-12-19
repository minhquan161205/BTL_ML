"""Vẽ năm hình báo cáo từ kết quả đã khóa; không huấn luyện hoặc sửa điểm."""
import argparse
from importlib.metadata import version
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import evaluate_ridge as ev

RENDERER_SHA256 = ev.cv.source_digest(__file__)
SERVICES = ['yellow', 'green']
COLORS = {'yellow': '#b57900', 'green': '#087f70'}
DARK, GRAY = '#26343d', '#8a939d'
TRACE_RULE = 'June 1–2 local time; highest total train demand zone; ties: smallest zone ID'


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


def check_previous(folder, meta, refresh):
    """Verify old bytes before authorizing replacement; never sign an altered PNG."""
    if ev.cv.source_digest(__file__) != RENDERER_SHA256:
        raise ValueError('Renderer source changed after loading; restart before drawing')
    saved = meta['test'].get('figures')
    target = folder / 'Bieu_do'
    if saved:
        if saved['status'] != 'completed' or saved['runtime_sha256'] != ev.runtime_hashes():
            raise ValueError('Incomplete/incompatible figures; refusing overwrite')
        ev.cv.check_artifacts(folder, saved['artifact_sha256'], ['Bieu_do/'+n for n in ev.FIGURES])
        if saved.get('renderer_sha256') == RENDERER_SHA256:
            return True
        if not refresh:
            raise ValueError('Use --refresh to replace verified figures with the current renderer')
    elif target.exists() and any(target.iterdir()):
        raise FileExistsError('Untracked figure files; refusing overwrite')
    return False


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
    cv = pd.read_csv(folder/'cv.csv')
    traces = {}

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
        data = ev.cv.data_directory('F2')
        _, y, keys = ev.cv.load_split_v2(data/service.capitalize()/'01_Train'/f'{service}_train.parquet',
                                        'F2', schema_path=data/'feature_schema_v2.json')
        zone, window = trace_window(tables[service], keys.assign(y_true=np.asarray(y)))
        traces[service] = dict(zone_id=zone, start=str(window.target_hour.min()),
                               end=str(window.target_hour.max()), n_samples=len(window))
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
        part = cv[cv.case_id.eq(choice['case_id'])].sort_values('alpha')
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
    return traces


def render(folder, refresh=False):
    folder = Path(folder)
    meta = ev.verify_saved(folder)
    if check_previous(folder, meta, refresh):
        print('PASS five report figures: verified source/PNG hashes; existing bytes reused.')
        return
    renderer_hash = RENDERER_SHA256
    with tempfile.TemporaryDirectory(prefix='ridge_report_') as temporary:
        stage = Path(temporary)
        traces = draw(folder, meta, stage)
        hashes = {'Bieu_do/'+n: ev.cv.digest(stage/n) for n in ev.FIGURES}
        ev.guard(folder, meta)
        ev.cv.check_artifacts(folder, meta['test']['artifact_sha256'], meta['test']['artifact_sha256'].keys())
        if ev.cv.read_json(folder/'cau_hinh.json') != meta or ev.cv.source_digest(__file__) != renderer_hash:
            raise ValueError('Metadata or renderer changed while drawing')
        check_previous(folder, meta, refresh)
        target = folder/'Bieu_do'
        target.mkdir(exist_ok=True)
        old = {name: (target/name).read_bytes() if (target/name).exists() else None for name in ev.FIGURES}
        before = (folder/'cau_hinh.json').read_bytes()
        try:
            for name in ev.FIGURES:
                (target/name).write_bytes((stage/name).read_bytes())
            ev.cv.check_artifacts(folder, hashes, ['Bieu_do/'+n for n in ev.FIGURES])
            previous = meta['test'].get('figures', {})
            meta['test']['figures'] = dict(
                status='completed', matplotlib=version('matplotlib'), runtime_sha256=ev.runtime_hashes(),
                renderer_file='Mo_hinh/02_Ridge_Regression/plot_ridge.py', renderer_sha256=renderer_hash,
                rendered_utc=ev.stamp(), trace_rule=TRACE_RULE, traces=traces,
                previous_artifact_sha256=previous.get('artifact_sha256', {}),
                artifact_sha256=hashes)
            ev.cv.write_json(folder/'cau_hinh.json', meta)
        except BaseException:
            for name, content in old.items():
                if content is None: (target/name).unlink(missing_ok=True)
                else: (target/name).write_bytes(content)
            (folder/'cau_hinh.json').write_bytes(before)
            raise
    print('PASS five refreshed report figures; frozen evaluation and numerical artifacts unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ev.HERE/'Ket_qua')
    parser.add_argument('--refresh', action='store_true', help='Replace verified old figures after renderer changes')
    args = parser.parse_args()
    render(args.results, args.refresh)


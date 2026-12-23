"""Isolated Chronos-3 Mini experiment; no modifications to the four main models.

prepare: package the existing splits and exact reference scores for an online machine.
run: select one context/grouping on full May, then evaluate June once.
No fitting, weather, future labels, rounding or mixing of Yellow and Green.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_ID = 'amazon/chronos-3-mini'
SERVICES = ('yellow', 'green')
SPLITS = {'train': '01_Train', 'validation': '02_Validation', 'test': '03_Test'}
COUNTS = {'train': 27110, 'validation': 7440, 'test': 7200}
SOURCES = {
    'model': 'https://huggingface.co/amazon/chronos-3-mini',
    'api': 'https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/',
    'training_data': 'https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md',
}
PROTOCOL = dict(
    horizon_hours=1, selection_split='validation', selection_month=5,
    test_month=6, no_finetuning=True, point_forecast='median q0.5, clipped at zero, not rounded',
    context_lengths=[168, 336, 672], grouping=['independent', 'joint_zones'],
    shared_configuration=True, selection='mean(MAE / lag_168_MAE) across Yellow and Green',
    rolling_history='Only target hours strictly before the forecast origin are passed to the model.',
    cross_learning=False, snap_integers=False,
    pretraining_overlap='NYC TLC and Taxi appear in the published training sources; exact overlap with 2023 is unverified. This is not certified uncontaminated zero-shot evaluation.',
    main_models_unchanged=True,
)


def write_json(path, obj):
    path = Path(path)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y.shape != pred.shape or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Nonfinite or misaligned predictions')
    err = np.maximum(pred, 0) - y
    return dict(n_samples=int(y.size), MAE=float(np.abs(err).mean()),
                RMSE=float(np.sqrt(np.mean(err ** 2))), mean_error=float(err.mean()))


def load_panel(folder, service, include_test=False):
    frames = []
    for split in ['train', 'validation'] + (['test'] if include_test else []):
        f = pd.read_parquet(Path(folder) / f'{service}_{split}.parquet')
        if len(f) != COUNTS[split] or not f.service_type.eq(service).all():
            raise ValueError(f'Incomplete {service} {split}')
        frames.append(f.assign(split=split))
    panel = pd.concat(frames, ignore_index=True).sort_values(['target_hour', 'zone_id']).reset_index(drop=True)
    if panel.duplicated(['target_hour', 'zone_id']).any():
        raise ValueError('Duplicate zone/hour')
    wide = panel.pivot(index='target_hour', columns='zone_id', values='pickup_count')
    expected = pd.date_range('2023-01-08', '2023-07-01' if include_test else '2023-06-01',
                             inclusive='left', freq='h', tz='America/New_York')
    if len(wide.columns) != 10 or wide.isna().any().any() or not wide.index.equals(expected):
        raise ValueError('Non-contiguous hourly history or incorrect zones/scope')
    values = wide.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid pickup counts')
    return panel, wide.index, wide.columns.to_numpy(), values


def windows(values, origins, context, grouping):
    """Each element is a separate forecast origin; no future origin shares attention."""
    if context < 1 or grouping not in ['independent', 'joint_zones']:
        raise ValueError('Invalid context/grouping')
    inputs = []
    for t in origins:
        if t < context or t >= len(values):
            raise ValueError('Forecast origin outside available history')
        history = values[t-context:t].T.copy()
        if grouping == 'joint_zones':
            inputs.append(history)
        else:
            inputs.extend(row.copy() for row in history)
    return inputs


def forecast(pipe, panel, hours, zones, values, split, context, grouping, origins_per_batch=4):
    import torch
    origins = np.flatnonzero(hours.month == (5 if split == 'validation' else 6))
    if len(origins) != (744 if split == 'validation' else 720):
        raise ValueError('Evaluation must cover the whole month')
    rows = []
    started = time.perf_counter()
    for offset in range(0, len(origins), origins_per_batch):
        chunk = origins[offset:offset+origins_per_batch]
        inputs = windows(values, chunk, context, grouping)
        # cross_learning=False prevents histories from later forecast origins
        # becoming covariates of earlier origins in the same inference batch.
        with torch.inference_mode():
            q, _ = pipe.predict_quantiles(
                inputs, prediction_length=1, quantile_levels=[.1, .5, .9],
                batch_size=len(chunk)*len(zones), context_length=context,
                cross_learning=False, snap_integers=False,
                clip_nonnegative=True, context_upsampling=False,
                symmetric_averaging=True,
            )
        result = np.concatenate([x.detach().cpu().float().numpy()[:, 0, :] for x in q], axis=0)
        if result.shape != (len(chunk)*len(zones), 3) or not np.isfinite(result).all():
            raise ValueError(f'Unexpected Chronos output shape/values: {result.shape}')
        result = result.reshape(len(chunk), len(zones), 3)
        if np.any(np.diff(result, axis=-1) < -1e-5):
            raise ValueError('Crossing quantiles')
        for i, origin in enumerate(chunk):
            for j, zone in enumerate(zones):
                lo, med, hi = result[i, j].astype(float)
                rows.append(dict(target_hour=hours[origin], zone_id=int(zone),
                                 y_true=float(values[origin, j]), y_pred_raw=med,
                                 y_pred=max(0., med), q10=max(0., lo), q90=max(0., hi)))
        if offset % (origins_per_batch*12) == 0:
            print(f'{split} {context}h {grouping}: {offset+len(chunk)}/{len(origins)} hours', flush=True)
    table = pd.DataFrame(rows)
    reference = panel.loc[panel.split.eq(split)].sort_values(['target_hour','zone_id'])
    pd.testing.assert_frame_equal(table[['target_hour','zone_id']].reset_index(drop=True),
                                  reference[['target_hour','zone_id']].reset_index(drop=True),
                                  check_dtype=False)
    np.testing.assert_array_equal(table.y_true, reference.pickup_count.to_numpy(dtype=float))
    elapsed = time.perf_counter() - started
    stats = dict(metrics(table.y_true, table.y_pred), inference_seconds=elapsed,
                 interval80_coverage=float(((table.y_true >= table.q10) & (table.y_true <= table.q90)).mean()),
                 interval80_mean_width=float((table.q90-table.q10).mean()))
    return table, stats


def prepare(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    refs, hashes = [], {}
    data = root / 'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua'
    for service in SERVICES:
        for split, directory in SPLITS.items():
            source = data / service.capitalize() / directory / f'{service}_{split}.parquet'
            f = pd.read_parquet(source, columns=['service_type','zone_id','target_hour','pickup_count','lag_168'])
            f.to_parquet(destination / f'{service}_{split}.parquet', index=False)
            hashes[source.relative_to(root).as_posix()] = digest(source)
            if split != 'train':
                refs.append(dict(service=service,split=split,model='lag_168',verification='computed_from_current_data',**metrics(f.pickup_count,f.lag_168)))
        load_panel(destination,service,include_test=True)
    ridge = root/'Mo_hinh/02_Ridge_Regression/Ket_qua'
    for r in pd.read_csv(ridge/'validation.csv').query("feature_group == 'F2'").to_dict('records'):
        refs.append(dict(service=r['service'],split='validation',model='Ridge F2',verification='published_saved_artifacts',MAE=r['validation_MAE'],RMSE=r['validation_RMSE'],n_samples=r['validation_rows']))
    for r in pd.read_csv(ridge/'test.csv').query("model == 'ridge'").to_dict('records'):
        refs.append(dict(service=r['service'],split='test',model='Ridge F2',verification='published_saved_artifacts',**{k:r[k] for k in ['MAE','RMSE','n_samples']}))
    dt = pd.read_csv(root/'Mo_hinh/03_Decision_Tree/Ket_qua_chinh/metrics.csv')
    for r in dt[dt.model.eq('r2') & dt.month.isin([5,6])].to_dict('records'):
        refs.append(dict(service=r['service'],split='validation' if r['month']==5 else 'test',model='Decision Tree R2',verification='published_saved_artifacts',**{k:r[k] for k in ['MAE','RMSE','n_samples']}))
    rf = root/'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua'
    for service in SERVICES:
        runs = list((rf/service.capitalize()).glob('*/validation_metrics.json'))
        if len(runs)!=1:
            raise ValueError('Select an unambiguous RF V2 reference run')
        r = json.loads(runs[0].read_text(encoding='utf-8'))
        refs.append(dict(service=service,split='validation',model='Random Forest V2',verification='published_saved_artifacts',**{k:r[k] for k in ['MAE','RMSE','n_samples']}))
    for r in pd.read_csv(rf/'Test_thang_6/metrics.csv').to_dict('records'):
        refs.append(dict(service=r['service'],split='test',model='Random Forest V2',verification='published_saved_artifacts',**{k:r[k] for k in ['MAE','RMSE','n_samples']}))
    for r in pd.read_csv(root/'Mo_hinh/01_Linear_Regression/Bieu_do/bang_so_sanh_baseline_v1_v2.csv').query("model == 'V2 Tối ưu'").to_dict('records'):
        refs.append(dict(service=r['service'],split='validation',model='Linear V2',verification='published_summary_only_no_checkpoint_available',MAE=r['MAE'],RMSE=r['RMSE'],n_samples=7440))
    pd.DataFrame(refs).to_csv(destination/'references.csv',index=False)
    write_json(destination/'input_manifest.json',dict(protocol=PROTOCOL,sources=SOURCES,source_sha256=hashes,
                prepared_utc=datetime.now(timezone.utc).isoformat(),linear_june='Not included: only PNGs, no exact machine-readable metrics/checkpoints.'))
    print('Prepared six exact split tables and comparison references:',destination)


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='initializing',model_id=MODEL_ID,protocol=PROTOCOL,sources=SOURCES,
                    predictions_created=False,started_utc=datetime.now(timezone.utc).isoformat())
    try:
        folder = Path(args.input)
        input_manifest = json.loads((folder/'input_manifest.json').read_text(encoding='utf-8'))
        if input_manifest['protocol'] != PROTOCOL:
            raise ValueError('Prepared data protocol differs from this runner')
        manifest['input_sha256'] = {p.name:digest(p) for p in folder.glob('*') if p.is_file()}
        write_json(out/'manifest.json',manifest)
        os.environ.setdefault('HF_HOME',str(HERE.parents[1]/'outputs/chronos3_hf_cache'))
        import torch
        from chronos import Chronos3Pipeline
        torch.set_num_threads(args.threads)
        torch.manual_seed(42)
        device = args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        pipe = Chronos3Pipeline.from_pretrained(args.model_path or MODEL_ID,device_map=device)
        manifest.update(status='validation_running',device=device,
                        packages={n:version(n) for n in ['chronos-forecasting','torch','numpy','pandas','transformers']},
                        model_revision=getattr(pipe.model.config,'_commit_hash',None))
        write_json(out/'manifest.json',manifest)
        references = pd.read_csv(folder/'references.csv')
        scores = []
        for context in PROTOCOL['context_lengths']:
            for grouping in PROTOCOL['grouping']:
                for service in SERVICES:
                    panel,hours,zones,values=load_panel(folder,service)
                    table,stats=forecast(pipe,panel,hours,zones,values,'validation',context,grouping,args.batch_origins)
                    table.insert(0,'service_type',service)
                    table.to_parquet(out/f'{service}_validation_{context}_{grouping}.parquet',index=False)
                    base=references.query("service == @service and split == 'validation' and model == 'lag_168'").iloc[0].MAE
                    scores.append(dict(service=service,split='validation',context=context,grouping=grouping,normalized_MAE=stats['MAE']/base,**stats))
                    pd.DataFrame(scores).to_csv(out/'validation_search.csv',index=False)
        grid=pd.DataFrame(scores).groupby(['context','grouping']).normalized_MAE.mean().reset_index()
        chosen=grid.sort_values(['normalized_MAE','context','grouping']).iloc[0]
        context,grouping=int(chosen.context),chosen.grouping
        selection=dict(context=context,grouping=grouping,normalized_MAE=float(chosen.normalized_MAE),selected_on='May only')
        write_json(out/'selected_configuration.json',selection)  # Freeze before any June table is opened.
        manifest.update(status='test_running',selected_configuration=selection)
        write_json(out/'manifest.json',manifest)
        selected=[dict(model='Chronos-3 Mini',verification='actual_inference',**r) for r in scores if r['context']==context and r['grouping']==grouping]
        for service in SERVICES:
            panel,hours,zones,values=load_panel(folder,service,include_test=True)
            table,stats=forecast(pipe,panel,hours,zones,values,'test',context,grouping,args.batch_origins)
            table.insert(0,'service_type',service)
            table.to_parquet(out/f'{service}_test.parquet',index=False)
            selected.append(dict(service=service,split='test',model='Chronos-3 Mini',verification='actual_inference',context=context,grouping=grouping,**stats))
        comparison=pd.concat([references,pd.DataFrame(selected)],ignore_index=True)
        comparison.to_csv(out/'comparison.csv',index=False)
        gains=[]
        for row in selected:
            for baseline in ['lag_168','Random Forest V2']:
                ref=references[(references.service==row['service']) &
                               (references.split==row['split']) & (references.model==baseline)].iloc[0]
                gains.append(dict(service=row['service'],split=row['split'],reference=baseline,
                                  reference_MAE=float(ref.MAE),chronos_MAE=row['MAE'],
                                  MAE_reduction_pct=100*(1-row['MAE']/ref.MAE),
                                  RMSE_reduction_pct=100*(1-row['RMSE']/ref.RMSE)))
        pd.DataFrame(gains).to_csv(out/'improvements.csv',index=False)
        manifest.update(status='completed',predictions_created=True,finished_utc=datetime.now(timezone.utc).isoformat())
        print(comparison[['service','split','model','MAE','RMSE']].to_string(index=False))
    except Exception as exc:
        manifest.update(status='blocked' if manifest['status']=='initializing' else 'failed',
                        error=f'{type(exc).__name__}: {exc}',finished_utc=datetime.now(timezone.utc).isoformat())
        raise
    finally:
        write_json(out/'manifest.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--root',type=Path,default=HERE.parents[1]);prep.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('--input',type=Path,required=True);r.add_argument('--output',type=Path,required=True)
    r.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');r.add_argument('--threads',type=int,default=4)
    r.add_argument('--batch-origins',type=int,default=4);r.add_argument('--model-path',help='Optional already-downloaded Chronos-3 Mini checkpoint directory')
    args=p.parse_args()
    if args.action=='prepare':prepare(args.root.resolve(),args.output)
    else:
        if args.batch_origins<1 or args.threads<1:p.error('Batch origins and threads must be positive')
        run(args)


if __name__=='__main__':main()

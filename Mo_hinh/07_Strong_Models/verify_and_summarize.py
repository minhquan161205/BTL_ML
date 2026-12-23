"""Verify and summarize finished experiments, without fitting or choosing on June."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'outputs/modern_model_deps'),str(Path(__file__).resolve().parent),
              str(ROOT/'Mo_hinh/05_Chronos_3_Mini'),str(ROOT/'Mo_hinh/06_Modern_Models')]
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from run_strong_benchmark import load,ev

OLD=ROOT/'Mo_hinh/06_Modern_Models/Ket_qua_20261222'
STRONG=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_20261222'
CHRONOS=ROOT/'Mo_hinh/05_Chronos_3_Mini/Ket_qua_thuc_20261222'
OUT=ROOT/'Mo_hinh/07_Strong_Models/Tong_hop_20261222'
BLEND=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify_strong():
    manifest=read(STRONG/'manifest.json');assert manifest['status']=='completed'
    for name,digest in manifest['source_sha256'].items():assert sha(ROOT/name)==digest,name
    # StrongRegressor inherits the unchanged causal design from round 1.
    for name,digest in read(OLD/'manifest.json')['source_sha256'].items():
        assert sha(ROOT/name)==digest,name
    scores=pd.read_csv(STRONG/'validation_results.csv');cv=pd.read_csv(STRONG/'cv_results.csv')
    assert len(scores)==24 and len(cv)==72
    count=0
    for r in scores.to_dict('records'):
        V,y,k=load(r['service'],'validation')
        model=joblib.load(STRONG/r['model_file']);pred=model.predict(V)
        tab=pd.read_parquet(STRONG/'predictions'/f'{r["service"]}_{r["candidate"]}_validation.parquet')
        np.testing.assert_allclose(tab.y_pred,pred,rtol=1e-6,atol=1e-5)
        stats=ev.score_prediction_table(tab,reference_keys=k.assign(pickup_count=y))
        for key in ['MAE','RMSE']:np.testing.assert_allclose(stats[key],r[key],rtol=1e-12)
        count+=1
    comp=pd.read_csv(STRONG/'comparison.csv')
    winners=read(STRONG/'family_winners.json')['models']
    assert len(winners)==4
    grid=scores.groupby('candidate').normalized_MAE.mean()
    assert grid.idxmin()==read(STRONG/'selected_configuration.json')['candidate']
    for name in winners.values():
        for service in ['yellow','green']:
            V,_,_=load(service,'validation');T,y,k=load(service,'test')
            model=joblib.load(STRONG/'models'/f'{service}_{name}.joblib')
            pred=model.predict(pd.concat([V,T],ignore_index=True))[len(V):]
            tab=pd.read_parquet(STRONG/'predictions'/f'{service}_{name}_test.parquet')
            np.testing.assert_allclose(tab.y_pred,pred,rtol=1e-6,atol=1e-5)
            stats=ev.score_prediction_table(tab,reference_keys=k.assign(pickup_count=y))
            r=comp[(comp.service==service)&(comp.split=='test')&(comp.model==name)].iloc[0]
            for key in ['MAE','RMSE']:np.testing.assert_allclose(stats[key],r[key],rtol=1e-12)
            count+=1
    return dict(status='passed',prediction_tables=count,models=24,cv_fits=72,
                artifact_sha256={p.relative_to(STRONG).as_posix():sha(p) for p in STRONG.rglob('*') if p.is_file()})


def verify_chronos():
    manifest=read(CHRONOS/'manifest.json')
    assert manifest['status']=='completed'
    for name,digest in manifest['input_sha256'].items():
        assert sha(ROOT/'outputs/chronos3_inputs'/name)==digest,name
    provenance=read(STRONG.parent/'download_manifest.json')
    for name,digest in provenance['chronos_files'].items():
        assert sha(ROOT/'outputs/pretrained/chronos-3-mini'/name)==digest,name
    assert read(CHRONOS/'batch_isolation_check.json')['status']=='passed'
    rows=pd.read_csv(CHRONOS/'validation_search.csv');assert len(rows)==12
    selected=read(CHRONOS/'selected_configuration.json')
    rank=rows.groupby(['context','grouping']).normalized_MAE.mean().sort_values()
    assert rank.index[0]==(selected['context'],selected['grouping'])
    count=0
    for r in rows.to_dict('records'):
        service=r['service'];V,y,k=load(service,'validation')
        tab=pd.read_parquet(CHRONOS/f'{service}_validation_{r["context"]}_{r["grouping"]}.parquet')
        pd.testing.assert_frame_equal(tab[['target_hour','zone_id']].reset_index(drop=True),k[['target_hour','zone_id']].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(tab.y_true,y.to_numpy())
        stats=ev.regression_metrics(y,tab.y_pred)
        for key in ['MAE','RMSE']:np.testing.assert_allclose(stats[key],r[key],rtol=1e-12)
        assert (tab.q10<=tab.y_pred+1e-5).all() and (tab.y_pred<=tab.q90+1e-5).all()
        count+=1
    comp=pd.read_csv(CHRONOS/'comparison.csv')
    for service in ['yellow','green']:
        T,y,k=load(service,'test');tab=pd.read_parquet(CHRONOS/f'{service}_test.parquet')
        pd.testing.assert_frame_equal(tab[['target_hour','zone_id']].reset_index(drop=True),k[['target_hour','zone_id']].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(tab.y_true,y.to_numpy())
        stats=ev.regression_metrics(y,tab.y_pred)
        row=comp[(comp.service==service)&(comp.split=='test')&(comp.model=='Chronos-3 Mini')].iloc[0]
        for key in ['MAE','RMSE']:np.testing.assert_allclose(stats[key],row[key],rtol=1e-12)
        count+=1
    return dict(status='passed',prediction_tables=count,model_id='amazon/chronos-3-mini',
                pretrained_weights_sha256=sha(ROOT/'outputs/pretrained/chronos-3-mini/model.safetensors'),
                source_config_sha256=sha(ROOT/'outputs/pretrained/chronos-3-mini/config.json'),
                batch_isolation=read(CHRONOS/'batch_isolation_check.json'),
                artifact_sha256={p.relative_to(CHRONOS).as_posix():sha(p) for p in CHRONOS.rglob('*') if p.is_file()})


def summarize():
    OUT.mkdir(parents=True,exist_ok=True)
    old_check=read(OLD/'verification.json');assert old_check['status']=='passed'
    for name,digest in old_check['artifact_sha256'].items():assert sha(OLD/name)==digest,name
    verification=dict(strong=verify_strong(),chronos=verify_chronos(),
                      offline_round_1=old_check,fit_calls=0)
    if (BLEND/'manifest.json').exists():
        from blend_predictions import table
        assert read(BLEND/'manifest.json')['status']=='completed'
        selection=read(BLEND/'selected_configuration.json')
        families=read(STRONG/'family_winners.json')['models']
        search=pd.read_csv(BLEND/'validation_search.csv')
        assert len(search)==36
        assert search.groupby('candidate').normalized_MAE.mean().idxmin()==selection['candidate']
        for service in ['yellow','green']:
            for part in ['validation','test']:
                a=table(service,'Random Forest V2',part,families)
                b=table(service,selection['alternative'],part,families)
                expected=selection['forest_weight']*a.y_pred.to_numpy()+selection['alternative_weight']*b.y_pred.to_numpy()
                saved=pd.read_parquet(BLEND/'predictions'/f'{service}_{part}.parquet')
                np.testing.assert_array_equal(saved.y_pred,expected)
        verification['blend']=dict(status='passed',candidates=18,prediction_tables=4,fit_calls=0,
            artifact_sha256={p.relative_to(BLEND).as_posix():sha(p) for p in BLEND.rglob('*') if p.is_file()})
    write(OUT/'verification.json',verification)
    rows=[]
    for folder,source in [(OLD,'offline_round_1'),(STRONG,'official_libraries_round_2')]:
        for r in pd.read_csv(folder/'validation_results.csv').to_dict('records'):
            rows.append(dict(candidate=r['candidate'],service=r['service'],MAE=r['MAE'],RMSE=r['RMSE'],source=source))
    for r in pd.read_csv(CHRONOS/'validation_search.csv').to_dict('records'):
        rows.append(dict(candidate=f'Chronos3Mini_{r["context"]}_{r["grouping"]}',service=r['service'],MAE=r['MAE'],RMSE=r['RMSE'],source='pretrained_zero_shot_overlap_unverified'))
    if (BLEND/'manifest.json').exists():
        for r in pd.read_csv(BLEND/'validation_search.csv').to_dict('records'):
            rows.append(dict(candidate=r['candidate'],service=r['service'],MAE=r['MAE'],RMSE=r['RMSE'],source='pairwise_blend_selected_on_May'))
    tests=pd.read_csv(OLD/'comparison_full.csv')
    for r in tests[(tests.model=='Random Forest V2')&(tests.split=='validation')].to_dict('records'):
        rows.append(dict(candidate='Random Forest V2',service=r['service'],MAE=r['MAE'],RMSE=r['RMSE'],source='incumbent'))
    all_may=pd.DataFrame(rows)
    baseline={s:float(tests[(tests.service==s)&(tests.split=='validation')&(tests.model=='lag_168')].iloc[0].MAE) for s in ['yellow','green']}
    all_may['normalized_MAE']=[r.MAE/baseline[r.service] for r in all_may.itertuples()]
    all_may.to_csv(OUT/'all_validation.csv',index=False)
    ranking=all_may.groupby('candidate').normalized_MAE.mean().sort_values().reset_index()
    ranking.to_csv(OUT/'ranking_by_May.csv',index=False)
    selected=ranking.iloc[0].candidate
    # All June predictions below were produced only for already locked family winners.
    merged=[tests[tests.split=='test'].copy()]
    for folder in [STRONG,CHRONOS]:
        frame=pd.read_csv(folder/'comparison.csv')
        if folder==CHRONOS:
            merged.append(frame[(frame.split=='test')&frame.model.eq('Chronos-3 Mini')])
        else:
            merged.append(frame[(frame.split=='test')&~frame.model.isin(['lag_168','Random Forest V2'])])
    if (BLEND/'manifest.json').exists():
        frame=pd.read_csv(BLEND/'comparison.csv');merged.append(frame[frame.split=='test'])
    test=pd.concat(merged,ignore_index=True)
    assert not test.duplicated(['service','split','model']).any()
    test.to_csv(OUT/'test_comparison.csv',index=False)
    costs=[]
    for folder in [OLD,STRONG]:
        vals=pd.read_csv(folder/'validation_results.csv')
        cv=pd.read_csv(folder/'cv_results.csv')
        for r in vals.to_dict('records'):
            costs.append(dict(service=r['service'],candidate=r['candidate'],
                cv_seconds=float(cv[(cv.service==r['service'])&(cv.candidate==r['candidate'])].seconds.sum()),
                train_fit_May_predict_save_verify_seconds=r['fit_predict_seconds'],
                checkpoint_MiB=(folder/r['model_file']).stat().st_size/1024**2,
                timing_note='CPU wall time, includes validation and persistence checks; concurrent processes, not a controlled speed comparison'))
    pd.DataFrame(costs).to_csv(OUT/'training_costs.csv',index=False)
    write(OUT/'selection.json',dict(selected_by_May=selected,criterion='mean normalized MAE across services',
          ranked_configurations=int(all_may.candidate.nunique()-1),incumbent_included=True,test_not_used_to_revise_selection=True,
          scope='Executed single-model and optional pairwise-blend configurations plus the RF incumbent; not all models worldwide.',
          unexecuted={'TabPFN-3.5':'Requires account/license acceptance and a suitable compute setup for all 27,110 train rows.',
                      'Mitra-v2':'Not executed: complete AutoGluon/TabArena stack and suitable compute not available.',
                      'larger_time_series_foundation_models':'Not executed on the CPU/RAM budget of this machine; no reachable Playwright MCP server for Colab.'},
          repeated_test_limitation='June has been examined in previous development rounds. Do not describe it as a pristine never-seen holdout for this overall research sequence.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,service in zip(axes,['yellow','green']):
        part=test[(test.service==service)&~test.model.eq('lag_168')].sort_values('MAE',ascending=False)
        labels=part.model.replace({'Seasonal_BatchEnsemble_MLP':'Custom BatchEnsemble','TabM_official_seasonal':'TabM seasonal (official)','CatBoost_seasonal_sqrt':'CatBoost seasonal'})
        ax.barh(labels,part.MAE,color=['#d79524' if m=='Random Forest V2' else '#0d9488' for m in part.model])
        ax.set_title(service.title()+' · June test');ax.set_xlabel('MAE (lower is better)');ax.tick_params(axis='y',labelsize=8)
        for i,v in enumerate(part.MAE):ax.text(v,i,f' {v:.4f}',va='center',fontsize=8)
        ax.set_xlim(0,part.MAE.max()*1.15)
    fig.suptitle('Family settings locked on May · June used for evaluation')
    for ext in ['png','svg']:fig.savefig(OUT/f'test_comparison.{ext}',dpi=180)
    plt.close(fig)
    text=['# Tổng hợp thử nghiệm mô hình — 22/12/2026','',
          f'**Phạm vi:** {all_may.candidate.nunique()-1} cấu hình đã thực thi, không phải mọi mô hình ML hiện có. Chọn một cấu hình chung theo tháng 5; trọng số học riêng cho Yellow và Green. Bốn mô hình chính chưa bị thay đổi.','',
          f'**Ứng viên đứng đầu theo tháng 5:** `{selected}`. Xem `ranking_by_May.csv` để có toàn bộ thứ hạng.','',
          '9 cấu hình offline: 54 CV fits + 18 refits train. 12 cấu hình thư viện chính thức: 72 CV fits + 24 refits train. Chronos-3 Mini: 6 cấu hình zero-shot, không fit. Tổng 126 CV fits, 42 refits train và 12 lượt đánh giá May của Chronos. Nếu có nhánh blend, thêm 18 tổ hợp hai mô hình với trọng số chung được chọn bằng May, không fit lại. Blend là kỹ thuật kết hợp đã phổ biến, không phải một kiến trúc mới năm 2026.','',
          'GBDT/TabM học trên tháng 1–4, ba fold thời gian trong train; không early stopping bằng May, không refit May. Dự đoán rolling một giờ bằng lịch sử đã quan sát. Chọn cấu hình chung theo trung bình MAE chuẩn hóa với lag_168 trên May. Chỉ những đại diện đã khóa của mỗi họ được chấm June.','',
          '## Kết quả tháng 6','',
          '| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |','|---|---:|---:|---:|---:|']
    for model in test.model.drop_duplicates():
        a=test[test.model.eq(model)].set_index('service')
        if {'yellow','green'}.issubset(a.index):text.append(f'| {model} | {a.loc["yellow","MAE"]:.6f} | {a.loc["yellow","RMSE"]:.6f} | {a.loc["green","MAE"]:.6f} | {a.loc["green","RMSE"]:.6f} |')
    text += ['', '## Cách diễn giải và giới hạn','',
             '- Thứ hạng chọn mô hình dựa trên May. Không thay cấu hình hoặc tìm tiếp tham số từ điểm June.',
             '- TabM vòng này là package chính thức `tabm==0.0.3`; khác bản BatchEnsemble tự triển khai ở vòng trước. Đây là những cấu hình đã thử, không phải tái lập toàn bộ bài báo hoặc tối ưu mọi siêu tham số.',
             '- Tên thư viện mới nhất không làm thuật toán GBDT trở thành công trình mới năm 2026. Các foundation model lớn chưa chạy được không có điểm trong bảng.',
             '- Chronos có NYC TLC/Taxi trong nguồn pretraining công bố; chưa xác minh trùng đúng năm 2023. Không chứng nhận zero-shot hoàn toàn sạch trùng dữ liệu.',
             '- Dải q0.1/q0.9 của Chronos chỉ là phân vị; xem độ bao phủ thực nghiệm, không gọi là khoảng tin cậy đã hiệu chuẩn.',
             '- June đã được xem ở các vòng trước; toàn bộ chuỗi nghiên cứu có hạn chế do sử dụng lặp lại test. Không gọi đây là holdout hoàn toàn chưa từng nhìn thấy.',
             '- Chưa chạy nhiều seed hoặc kiểm định độ khác biệt; chênh lệch nhỏ không tự chứng minh ý nghĩa thống kê.',
             '- Linear June chỉ có PNG trong repo, thiếu checkpoint và số liệu chính xác máy đọc được; không chép số từ hình vào bảng này.',
             '- Playwright SKILL.md đã đọc nhưng MCP server không có tool khả dụng. Không tự chuyển sang bộ điều khiển khác sau yêu cầu dùng Playwright.',
             '', '## Tệp bằng chứng','',
             '`all_validation.csv`, `ranking_by_May.csv`, `test_comparison.csv`, `selection.json`, `verification.json`, hai biểu đồ PNG/SVG; checkpoint và dự đoán gốc ở các thư mục Ket_qua của phần 05, 06, 07.',
             '', 'Kiểm chứng không fit: `python -B -X utf8 Mo_hinh/07_Strong_Models/verify_and_summarize.py`.',
             '', 'Nguồn và phiên bản thư viện: `../download_manifest.json`, `../requirements_experiment.txt`, cùng manifest của từng lượt.']
    (OUT/'BAO_CAO_TONG_HOP.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('VERIFIED',verification['strong']['prediction_tables'],'strong +',verification['chronos']['prediction_tables'],'Chronos tables; zero fits.')
    print('SELECTED BY MAY',selected)
    print(test[['service','model','MAE','RMSE']].to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):summarize()

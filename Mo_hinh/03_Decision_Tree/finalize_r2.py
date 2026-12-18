"""Evaluate the frozen shared R2, summarize stability and write final figures.

No hyperparameter search. Final pipelines remain trained on January-April.
Only fixed-config CV models are refit for descriptive February-April analysis.
Scope: January-June 2023 only; May validation and June test.
"""
from pathlib import Path
import hashlib
import json
import sys
from sklearn.base import clone
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'Ket_qua_chinh'
STEP5=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
sys.path[:0]=[str(HERE),str(STEP5),str(ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
from decision_tree_r2 import F1,DecisionTreeR2Regressor
from split_data import load_split,get_cv_indices
from evaluation import make_prediction_table,score_prediction_table,regression_metrics


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,
                                 default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')


def main():
    config=json.loads((OUT/'cau_hinh_chot.json').read_text(encoding='utf8'))
    receipt=json.loads((OUT/'conversion_receipt.json').read_text(encoding='utf8'))
    for name in ['predictions','figures','evidence']:(OUT/name).mkdir(exist_ok=True)
    rows=[];tables=[];sources={}
    source_files=[HERE/'decision_tree_r2.py',Path(__file__),STEP5/'split_data.py',
                  ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia/evaluation.py',OUT/'cau_hinh_chot.json']
    for source in source_files:sources[str(source.relative_to(ROOT))]=digest(source)
    def score(service,month,stage,keys,y,X,pred,model_name,train_end):
        table=make_prediction_table(keys,y,pred,model_name,stage,'R2_final')
        metric=score_prediction_table(table,reference_keys=keys)
        path=OUT/'predictions'/f'{service}_{month:02}_{model_name}.parquet'
        table.to_parquet(path,index=False)
        row=dict(service=service,month=month,stage=stage,model=model_name,train_end=str(train_end),
                 prediction_file=str(path.relative_to(OUT)),mean_demand=float(np.mean(y)),
                 median_absolute_error=float(table.absolute_error.median()),
                 p95_absolute_error=float(table.absolute_error.quantile(.95)),**metric)
        rows.append(row)
        local=table.copy();local['month']=month;local['stage']=stage
        tables.append(local)
        print('SCORE',service,month,stage,model_name,f'MAE={metric["MAE"]:.6f}',flush=True)
    with threadpool_limits(limits=1):
        for service,info in config['services'].items():
            models={name:joblib.load(OUT/'models'/f'{service}_{name}.joblib') for name in ['r2','original']}
            assert digest(OUT/'models'/f'{service}_r2.joblib')==receipt[service]['R2_sha256']
            assert digest(OUT/'models'/f'{service}_original.joblib')==receipt[service]['original_sha256']
            data=STEP5/'Ket_qua'/service.capitalize()
            train_path=data/'01_Train'/f'{service}_train.parquet'
            X,y,keys=load_split(train_path);sources[str(train_path.relative_to(ROOT))]=digest(train_path)
            for n,(a,b) in enumerate(get_cv_indices(keys),1):
                for name,prototype in models.items():
                    fitted=clone(prototype).fit(X.iloc[a],y.iloc[a])
                    score(service,n+1,'CV_selection_affected',keys.iloc[b].reset_index(drop=True),
                          y.iloc[b].reset_index(drop=True),X.iloc[b],fitted.predict(X.iloc[b]),name,keys.target_hour.iloc[a].max())
                score(service,n+1,'CV_selection_affected',keys.iloc[b].reset_index(drop=True),
                      y.iloc[b].reset_index(drop=True),X.iloc[b],X.lag_168.iloc[b].to_numpy(),'lag_168',keys.target_hour.iloc[a].max())
            parts=[]
            for month,tag,folder,stage in [(5,'validation','02_Validation','May_adaptive_validation'),
                                            (6,'test','03_Test','June_previously_seen')]:
                path=data/folder/f'{service}_{tag}.parquet'
                V,vy,vkeys=load_split(path);sources[str(path.relative_to(ROOT))]=digest(path)
                parts.append((month,stage,V,vy,vkeys))
            for month,stage,V,vy,vkeys in parts:
                for name,model in models.items():
                    pred=model.predict(V)
                    np.testing.assert_array_equal(model.predict(V.iloc[:10]),pred[:10])
                    score(service,month,stage,vkeys,vy,V,pred,name,keys.target_hour.max())
                score(service,month,stage,vkeys,vy,V,V.lag_168.to_numpy(),'lag_168',keys.target_hour.max())
    metrics=pd.DataFrame(rows)
    reference=metrics[metrics.model=='lag_168'][['service','month','MAE','RMSE']].rename(columns={'MAE':'baseline_MAE','RMSE':'baseline_RMSE'})
    metrics=metrics.merge(reference,on=['service','month'],validate='many_to_one')
    metrics['MAE_reduction_vs_baseline_pct']=100*(1-metrics.MAE/metrics.baseline_MAE)
    metrics['RMSE_reduction_vs_baseline_pct']=100*(1-metrics.RMSE/metrics.baseline_RMSE)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    for service,info in config['services'].items():
        may=metrics[(metrics.service==service)&(metrics.month==5)&(metrics.model=='r2')].iloc[0]
        np.testing.assert_allclose([may.MAE,may.RMSE],[info['expected_May_MAE'],info['expected_May_RMSE']],rtol=1e-12)
    errors=pd.concat(tables,ignore_index=True)
    errors['hour']=errors.target_hour.dt.hour
    for group,label in [('zone_id','zone'),('hour','hour')]:
        results=[]
        for (service,month,stage,model,value),part in errors.groupby(['service_type','month','stage','model_name',group],observed=True):
            result=regression_metrics(part.y_true,part.y_pred)
            results.append(dict(service=service,month=month,stage=stage,model=model,**{group:int(value)},**result))
        pd.DataFrame(results).to_csv(OUT/f'stability_by_{label}.csv',index=False)
    errors[errors.model_name.eq('r2')].sort_values('absolute_error',ascending=False).groupby(['service_type','month']).head(10).to_csv(OUT/'largest_errors.csv',index=False)
    plot(metrics)
    write_report(metrics)
    # Hash data/code and immutable final pipelines; no fits on May/June.
    for path,hash_value in sources.items():assert digest(ROOT/path)==hash_value,path
    manifest=dict(status='completed_January_June_scope',
                  family='R2 F1-only shared for both datasets',raw_features=9,derived_features=0,encoded_features=18,no_hyperparameter_search=True,
                  final_models_refit=False,cv_fixed_configuration_fits=12,
                  scope_months=[1,2,3,4,5,6],test_previously_inspected=True,source_sha256=sources,
                  final_model_sha256={p.name:digest(p) for p in (OUT/'models').glob('*.joblib')},
                  artifacts={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['final_manifest.json','FREEZE.json']})
    save(OUT/'final_manifest.json',manifest)
    print('FINAL EVALUATION',manifest['status'],flush=True)


def write_report(metrics):
    lines=['# Tổng hợp Decision Tree — R2 dùng F1 gốc', '',
           '**Phạm vi: tháng 1–6/2023.** Train tháng 1–4, CV mở rộng bên trong train; validation tháng 5; test tháng 6.',
           'Một phiên bản R2 F1 gốc cho cả Yellow và Green, mỗi bộ huấn luyện một cây riêng. Mô hình cuối giữ nguyên; không fit lại hoặc tìm tham số trong lệnh tổng hợp.', '',
           '## Kết quả', '',
           '| Dataset | Tháng | Vai trò | Số mẫu | R2 MAE | R2 RMSE | Cây gốc MAE | Baseline MAE |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for service in ['yellow','green']:
        for month in [5,6]:
            part=metrics[metrics.service.eq(service)&metrics.month.eq(month)].set_index('model')
            r=part.loc['r2']; old=part.loc['original']; baseline=part.loc['lag_168']
            role='Validation' if month==5 else 'Test (đã từng xem)'
            lines.append(f'| {service} | {month} | {role} | {int(r.n_samples)} | {r.MAE:.6f} | {r.RMSE:.6f} | {old.MAE:.6f} | {baseline.MAE:.6f} |')
    lines+=['', '## Độ ổn định', '',
            'Tháng 2–4 dùng các mô hình fit trên quá khứ của từng fold CV; tháng 5–6 dùng nguyên mô hình cuối học tháng 1–4. Không so trực tiếp điểm khác dataset để xếp hạng.', '',
            '| Dataset | CV MAE trung bình ± độ lệch chuẩn | Thay đổi MAE tháng 5 sang 6 |',
            '|---|---:|---:|']
    for service in ['yellow','green']:
        part=metrics[metrics.service.eq(service)&metrics.model.eq('r2')].set_index('month')
        vals=part.loc[[2,3,4],'MAE'].to_numpy()
        lines.append(f'| {service} | {vals.mean():.6f} ± {vals.std():.6f} | {100*(part.loc[6,"MAE"]/part.loc[5,"MAE"]-1):+.2f}% |')
    lines+=['', 'Chi tiết theo vùng và giờ trong stability_by_zone.csv và stability_by_hour.csv; các mẫu sai nhiều nhất trong largest_errors.csv.', '',
            '## Cách mở rộng', '',
            '- Giữ nguyên 9 đặc trưng F1, chỉ one-hot zone_id: 18 cột sau mã hóa cho 10 vùng. Không tạo chênh lệch, tỷ lệ, sin/cos hoặc trung bình bổ sung.',
            '- Mức nền cố định: b = 0.5 × lag_1 + 0.25 × lag_24 + 0.25 × lag_168.',
            '- Một cây CART học sqrt(y + 0.25) − sqrt(b + 0.25).',
            '- Co giá trị lá về nút cha: (n × giá trị lá + 60 × giá trị nút cha) / (n + 60).',
            '- Cộng phần dư vào căn mức nền, chặn âm, bình phương, trừ 0.25 và chặn âm về 0. Không làm tròn.',
            '- Yellow: max_depth=12; Green: max_depth=10; cả hai min_samples_leaf=50, leaf_prior=60. Cùng phương pháp, tham số chọn riêng bằng CV.',
            '- Vẫn một cây, không dùng GBDT/Forest hay mô hình tuyến tính ở lá.',
            '- Đổi sang F1 gốc theo yêu cầu người dùng sau so sánh CV/tháng 5; giữ mọi siêu tham số, không chọn theo điểm test. Bản 34 cột được lưu sao phục hồi; bằng chứng nằm trong evidence/F1_ablation_*.csv.', '',
            '## Giới hạn đánh giá', '',
            'Tháng 5 đã dùng nhiều lần để phát triển; tháng 6 đã được xem trong quá trình trước. Vì vậy điểm tháng 6 là đánh giá trên tập test theo cách chia chung, nhưng không thể tuyên bố là kiểm chứng độc lập hoàn toàn chưa từng xem. Không bổ sung dữ liệu ngoài sáu tháng để khắc phục và không chọn lại tham số từ test.',
            'Chỉ đánh giá 10 vùng đã chọn từ tháng 1, dự báo cuốn chiếu một giờ bằng lịch sử đã quan sát. Không suy rộng thành dự báo toàn NYC hoặc dự báo nhiều bước không có dữ liệu cập nhật.', '',
            '## File và lệnh cần dùng', '',
            '- models/: hai R2 và hai cây gốc đối chứng; evidence/: kết quả CV/thử nghiệm và lý do chọn bản chung.',
            '- cau_hinh_chot.json: cấu hình hiện tại; các đường dẫn nguồn cũ là xuất xứ trong bản sao lưu.',
            '- predictions/, metrics.csv: nhãn, khóa, dự đoán và điểm có thể kiểm chứng.', '',
            '```powershell',
            'python -X utf8 Mo_hinh/03_Decision_Tree/finalize_r2.py',
            'python -X utf8 Mo_hinh/03_Decision_Tree/verify_final.py',
            'python -X utf8 -m unittest discover -s Mo_hinh/03_Decision_Tree -p test_r2_final.py -v',
            '```', '',
            '![MAE theo tháng](figures/monthly_stability.png)',
            '![MAE theo vùng](figures/zone_stability.png)',
            '![MAE theo giờ](figures/hour_stability.png)',
            '![Hai tầng chia đầu của cây](figures/tree_top_levels.png)', '',
            '## Dọn dẹp', '',
            'Đã gỡ dữ liệu ngoài phạm vi và mã xử lý đi kèm, dọn các lượt smoke/cache và đầu ra kiểm tra trùng. Giữ mô hình gốc, mô hình mở rộng, bằng chứng thử nghiệm và dữ liệu chung. Biên nhận khôi phục hiện tại nằm trong scope_cleanup_receipt.json; bản sao lưu được kiểm tra CRC và SHA256 trước khi xóa.']
    (OUT/'BAO_CAO_TONG_HOP.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def plot(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    colors={'r2':'#087F75','original':'#52738D','lag_168':'#A4ABB2'}
    for ax,service in zip(axes,['yellow','green']):
        sub=metrics[metrics.service==service]
        for name,color in colors.items():
            values=sub[sub.model==name].set_index('month').MAE.reindex([2,3,4,5,6])
            ax.plot(values.index,values.values,marker='o',color=color,label=name)
        ax.axvline(4.5,color='#B5BCC3',linestyle='--',linewidth=1)
        ax.set(title=service.title(),xlabel='Month 2023 (Feb–Apr: CV refits; May–Jul: frozen models)',ylabel='MAE, pickups per zone-hour',xticks=[2,3,4,5,6])
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.savefig(OUT/'figures/monthly_stability.png',dpi=160);plt.close(fig)
    for group,label in [('hour','hour'),('zone_id','zone')]:
        frame=pd.read_csv(OUT/f'stability_by_{label}.csv')
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
        for ax,service in zip(axes,['yellow','green']):
            for month,color in [(5,'#B27B36'),(6,'#52738D')]:
                part=frame[(frame.service==service)&frame.model.eq('r2')&frame.month.eq(month)].sort_values(group)
                if len(part):ax.plot(part[group].astype(str),part.MAE,marker='o',color=color,label=f'Month {month}')
            ax.set(title=service.title()+' — frozen R2',xlabel='Local hour' if group=='hour' else 'Zone ID',ylabel='MAE, pickups per zone-hour')
            if group=='hour':ax.set_xticks(range(0,24,3))
            ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0)
        fig.savefig(OUT/f'figures/{label}_stability.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(20,10),layout='constrained')
    for ax,service in zip(axes,['yellow','green']):
        model=joblib.load(OUT/'models'/f'{service}_r2.joblib')
        names=[s.replace('num__','').replace('cat__','') for s in model.preprocess_.get_feature_names_out()]
        plot_tree(model.tree_,feature_names=names,max_depth=2,filled=True,impurity=False,node_ids=True,
                  precision=3,fontsize=8,ax=ax)
        ax.set_title(service.title()+' — first two split levels; value = residual on square-root scale (not pickup count)')
    fig.savefig(OUT/'figures/tree_top_levels.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()

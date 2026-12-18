"""Ablate calendar/weather features around the frozen original-F1 R2.

Train Jan-Apr, compare three temporal folds and May. No June scoring or
promotion of the production model. Source weather already exists in F2.
"""
from pathlib import Path
from datetime import datetime, timezone
from importlib import import_module
import argparse
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from decision_tree_r2 import DecisionTreeR2Regressor, F1

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEP5 = ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
CANONICAL = HERE/'Ket_qua_chinh'
KEYS = ['service_type', 'zone_id', 'target_hour']
WEATHER = ['precipitation', 'temperature_2m', 'wind_speed_10m']
CALENDAR = ['is_holiday', 'is_rush_hour']
sys.path[:0] = [str(STEP5), str(ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
from split_data import load_split, get_cv_indices
from evaluation import make_prediction_table, score_prediction_table

VARIANTS = {
    'A_F1': dict(label='F1 gốc', extra=[], diagnostic=False),
    'B_rain_lag1': dict(label='+ Mưa giờ trước', extra=['precipitation_lag1'], diagnostic=False),
    'C_rain_temp_lag1': dict(label='+ Mưa, nhiệt độ giờ trước', extra=['precipitation_lag1','temperature_2m_lag1'], diagnostic=False),
    'D_calendar': dict(label='+ Ngày lễ, cao điểm', extra=CALENDAR, diagnostic=False),
    'E_calendar_weather': dict(label='+ Lịch và mưa, nhiệt độ giờ trước', extra=CALENDAR+['precipitation_lag1','temperature_2m_lag1'], diagnostic=False),
    'F_weather_lag1': dict(label='+ Mưa, nhiệt độ, gió giờ trước', extra=[c+'_lag1' for c in WEATHER], diagnostic=False),
    'X_rain_target': dict(label='Đối chứng: mưa giờ đích', extra=['precipitation'], diagnostic=True),
    'Y_rain_temp_target': dict(label='Đối chứng: mưa, nhiệt độ giờ đích', extra=['precipitation','temperature_2m'], diagnostic=True),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False, default=lambda v:v.item() if isinstance(v,np.generic) else str(v)), encoding='utf8')


class ContextR2(DecisionTreeR2Regressor):
    def __init__(self, extra_features=(), max_depth=10, min_samples_leaf=50,
                 leaf_prior=60., random_state=42):
        super().__init__(max_depth, min_samples_leaf, leaf_prior, random_state)
        self.extra_features = extra_features

    def design(self, X):
        x = DecisionTreeR2Regressor.design(X)
        allowed = set(CALENDAR+WEATHER+[c+'_lag1' for c in WEATHER])
        if len(set(self.extra_features)) != len(self.extra_features) or not set(self.extra_features).issubset(allowed):
            raise ValueError('Unapproved or duplicate contextual features')
        if not set(self.extra_features).issubset(X):
            raise ValueError('Missing contextual features')
        extra = X[list(self.extra_features)].astype(float)
        if not np.isfinite(extra.to_numpy()).all():
            raise ValueError('Nonfinite contextual features')
        return pd.concat([x, extra], axis=1)

    def fit(self, X, y):
        super().fit(X, y)
        self.feature_names_in_ = np.array(F1+list(self.extra_features))
        self.n_features_in_ = len(self.feature_names_in_)
        return self


def build_context(frame):
    """One elapsed-hour shift per service/zone, including pre-train warm-up."""
    frame = frame[KEYS+CALENDAR+WEATHER].sort_values(KEYS).reset_index(drop=True).copy()
    if frame.duplicated(KEYS).any() or frame[KEYS+CALENDAR+WEATHER].isna().any().any():
        raise ValueError('Incomplete or duplicate context')
    delta = frame.groupby(['service_type','zone_id'], observed=True).target_hour.diff().dropna()
    if not delta.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Context grid must contain consecutive elapsed hours')
    for col in WEATHER:
        frame[col+'_lag1'] = frame.groupby(['service_type','zone_id'], observed=True)[col].shift(1)
    return frame


def load_inputs(service):
    data = STEP5/'Ket_qua'/service.capitalize()
    tx, ty, tk = load_split(data/'01_Train'/f'{service}_train.parquet')
    vx, vy, vk = load_split(data/'02_Validation'/f'{service}_validation.parquet')
    source = ROOT/'Chuan_bi_chung/04_Tao_dac_trung/Ket_qua_v2'/f'{service}_features_all_v2.parquet'
    full = pd.read_parquet(source, columns=KEYS+CALENDAR+WEATHER,
        filters=[('target_hour','<',pd.Timestamp('2023-06-01',tz='America/New_York'))])
    if len(full)!=36230 or full.zone_id.nunique()!=10:
        raise ValueError('Expected full January-May context, including warm-up')
    context = build_context(full)
    extra = CALENDAR+WEATHER+[c+'_lag1' for c in WEATHER]
    def attach(X, keys):
        joined = keys.merge(context, on=KEYS, how='left', validate='one_to_one', sort=False)
        pd.testing.assert_frame_equal(joined[KEYS], keys, check_dtype=False)
        if joined[extra].isna().any().any():raise ValueError('Missing context for an original F1 sample')
        for c in CALENDAR:
            if not joined[c].isin([0,1]).all():raise ValueError('Invalid calendar flag')
        return pd.concat([X.reset_index(drop=True),joined[extra].reset_index(drop=True)],axis=1)
    train, valid = attach(tx,tk), attach(vx,vk)
    assert len(train)==27110 and len(valid)==7440
    assert tk.target_hour.dt.month.isin([1,2,3,4]).all() and vk.target_hour.dt.month.eq(5).all()
    audit = dict(service=service, source=str(source.relative_to(ROOT)),
        context_rows=len(full),train_rows=len(train),validation_rows=len(valid),
        missing_context=0,source_start=str(full.target_hour.min()),source_end=str(full.target_hour.max()),
        provenance='Extracted existing processed F2 columns, not a newly downloaded original weather CSV',
        raw_weather_csv_present=(ROOT/'nyc_zone_weather_2023.csv').exists(),
        coordinates_csv_present=(ROOT/'nyc_taxi_zone_coordinates.csv').exists(),
        availability='lag1 represents previous-hour historical weather; actual observation publication delay and original weather vintage are unverified')
    return train,ty,tk,valid,vy,vk,context,audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'Ket_qua_bo_sung_dac_trung')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    for n in ['models','predictions','data','figures']:(out/n).mkdir()
    config=json.loads((CANONICAL/'cau_hinh_chot.json').read_text(encoding='utf8'))
    source_paths=[Path(__file__),HERE/'decision_tree_r2.py',STEP5/'split_data.py',
        ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia/evaluation.py',
        CANONICAL/'cau_hinh_chot.json',CANONICAL/'final_manifest.json',
        STEP5/'Ket_qua/feature_schema.json',STEP5/'Ket_qua_v2/feature_schema_v2.json']
    for service in ['yellow','green']:
        d=STEP5/'Ket_qua'/service.capitalize()
        source_paths += [d/'01_Train'/f'{service}_train.parquet',d/'02_Validation'/f'{service}_validation.parquet',
            ROOT/'Chuan_bi_chung/04_Tao_dac_trung/Ket_qua_v2'/f'{service}_features_all_v2.parquet']
    before={str(p.relative_to(ROOT)):digest(p) for p in source_paths}
    frozen={str(p.relative_to(ROOT)):digest(p) for p in CANONICAL.rglob('*') if p.is_file()}
    protocol=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
        variants=VARIANTS,params={s:i['params'] for s,i in config['services'].items()},
        training='Jan-Apr; original shared temporal folds; May validation',
        June_scored=False,production_promoted=False,hyperparameter_search=False,
        selection_rule='Compare shared families on mean of dataset MAE divided by its F1 baseline MAE; select only lag1/calendar candidates; report CV and May separately',
        source_sha256=before,canonical_sha256_before=frozen,
        target_weather_policy='X/Y are conditional diagnostic only, excluded from deployment recommendation',
        data_acquisition='Existing F2 contains complete January-May weather/calendar; external download not required for these experiments',
        limitations=['Original weather CSV and coordinates missing; source vintage/publication time not independently verifiable',
                     'Lag1 historical weather is a proxy for data available in operation, not a verified real-time forecast',
                     'Repeated CV/May model selection can be optimistic; no new independent test is claimed'])
    save_json(out/'protocol.json',protocol)
    rows=[];audits=[]
    constructor=import_module('weather_experiments').ContextR2
    try:
        with threadpool_limits(limits=1):
            for service in ['yellow','green']:
                X,y,k,V,vy,vk,context,audit=load_inputs(service)
                audits.append(audit)
                context.to_parquet(out/'data'/f'{service}_context_Jan_May.parquet',index=False)
                save_json(out/'data_audit.json',audits)
                params=config['services'][service]['params']
                for variant,info in VARIANTS.items():
                    for stage,a,b in [(f'CV_{n}',a,b) for n,(a,b) in enumerate(get_cv_indices(k),1)]+[('May_validation',None,None)]:
                        tx,ty,qx,qy,qk=(X.iloc[a],y.iloc[a],X.iloc[b],y.iloc[b],k.iloc[b].reset_index(drop=True)) if a is not None else (X,y,V,vy,vk)
                        model=constructor(extra_features=tuple(info['extra']),**params).fit(tx,ty)
                        pred=model.predict(qx)
                        np.testing.assert_array_equal(model.predict(qx.iloc[:10]),pred[:10])
                        table=make_prediction_table(qk,qy.reset_index(drop=True),pred,variant,stage,'weather_context_fixed_R2')
                        metric=score_prediction_table(table,reference_keys=qk)
                        file=f'predictions/{service}_{variant}_{stage}.parquet'
                        table.to_parquet(out/file,index=False)
                        rows.append(dict(service=service,variant=variant,label=info['label'],diagnostic=info['diagnostic'],stage=stage,
                            raw_features=9+len(info['extra']),encoded_columns=model.expanded_features_,prediction_file=file,**metric))
                        if stage=='May_validation':
                            if variant=='A_F1':
                                fixed=joblib.load(CANONICAL/'models'/f'{service}_r2.joblib')
                                np.testing.assert_array_equal(pred,fixed.predict(V[F1]))
                            path=out/'models'/f'{service}_{variant}.joblib';joblib.dump(model,path)
                            np.testing.assert_array_equal(joblib.load(path).predict(qx),pred)
                    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
                    last=rows[-1]
                    print(service,variant,f'May MAE={last["MAE"]:.6f}',f'RMSE={last["RMSE"]:.6f}',flush=True)
        frame=pd.DataFrame(rows);summary=[]
        for service in ['yellow','green']:
            for variant,info in VARIANTS.items():
                part=frame[frame.service.eq(service)&frame.variant.eq(variant)]
                cv=part[part.stage.str.startswith('CV_')];may=part[part.stage.eq('May_validation')].iloc[0]
                summary.append(dict(service=service,variant=variant,label=info['label'],diagnostic=info['diagnostic'],
                    raw_features=may.raw_features,encoded_columns=may.encoded_columns,
                    CV_MAE=cv.MAE.mean(),CV_std=cv.MAE.std(ddof=0),CV_RMSE=cv.RMSE.mean(),
                    May_MAE=may.MAE,May_RMSE=may.RMSE))
        summary=pd.DataFrame(summary)
        for metric in ['CV_MAE','May_MAE']:
            baseline=summary[summary.variant.eq('A_F1')].set_index('service')[metric]
            summary[metric+'_change_pct']=100*(summary[metric]/summary.service.map(baseline)-1)
        summary.to_csv(out/'summary.csv',index=False)
        joint=summary.groupby(['variant','label','diagnostic'])[['CV_MAE_change_pct','May_MAE_change_pct']].mean().reset_index()
        joint=joint.sort_values(['diagnostic','May_MAE_change_pct','CV_MAE_change_pct'])
        joint.to_csv(out/'joint_comparison.csv',index=False)
        recommendation=joint[~joint.diagnostic].iloc[0].to_dict()
        save_json(out/'recommendation.json',dict(best_observed_shared_May= recommendation,
            note='Descriptive result among these fixed-feature experiments, not proof of global optimality; no production replacement',
            production_still='A_F1 in Ket_qua_chinh',June_scored=False))
        plot(summary,out)
        write_report(summary,joint,audits,out)
        for name,sha in before.items():assert digest(ROOT/name)==sha,name
        for name,sha in frozen.items():assert digest(ROOT/name)==sha,name
        protocol['status']='completed';save_json(out/'protocol.json',protocol)
        save_json(out/'manifest.json',dict(source_sha256=before,canonical_unchanged=True,
            artifacts={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}))
        verify_outputs(out)
    except BaseException as exc:
        protocol.update(status='failed',error=repr(exc));save_json(out/'protocol.json',protocol)
        raise


def plot(summary,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for row,service in enumerate(['yellow','green']):
        part=summary[summary.service.eq(service)].set_index('variant').loc[list(VARIANTS)]
        for col,metric in enumerate(['May_MAE','CV_MAE']):
            ax=axes[row,col]
            colors=['#B8B8BD' if VARIANTS[n]['diagnostic'] else '#52738D' if n=='A_F1' else '#087F75' for n in part.index]
            ax.barh([VARIANTS[n]['label'] for n in part.index],part[metric],color=colors)
            ax.invert_yaxis();ax.axvline(part.loc['A_F1',metric],color='#A34B38',ls='--',lw=1)
            ax.set(title=service.title()+' · '+('MAE tháng 5' if metric=='May_MAE' else 'MAE CV trung bình'),xlabel='MAE — càng thấp càng tốt')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Giữ lõi R2 · thêm ít đặc trưng · xám: thời tiết giờ đích chỉ là đối chứng có điều kiện',fontsize=13)
    for ext in ['png','svg']:fig.savefig(out/'figures'/f'weather_calendar_ablation.{ext}',dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def write_report(summary,joint,audits,out):
    lines=['# Thử nghiệm lịch và thời tiết cho Decision Tree R2','',
        'Giữ nguyên bản F1 chính, siêu tham số, học phần dư và co lá. Chỉ thay nhóm đầu vào, dùng một cây CART.',
        'Nguồn hiện có đã đủ: F2 có 36.230 dòng vùng–giờ từ Jan–May cho mỗi dịch vụ, bao gồm lịch sử trước mẫu train đầu tiên. Không tải thêm hoặc giả tạo lại CSV gốc.',
        'Hai CSV nguồn thời tiết/tọa độ vẫn thiếu. Cache context trong data/ được trích từ Parquet F2 đã xử lý, không phải bản gốc mới được tải về.',
        '', '| Dataset | Bản | Số đặc trưng gốc | CV MAE | CV thay đổi | MAE tháng 5 | MAE thay đổi | RMSE tháng 5 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        lines.append(f'| {r["service"]} | {r["label"]} | {r["raw_features"]} | {r["CV_MAE"]:.6f} | {r["CV_MAE_change_pct"]:+.2f}% | {r["May_MAE"]:.6f} | {r["May_MAE_change_pct"]:+.2f}% | {r["May_RMSE"]:.6f} |')
    lines+=['','Thay đổi âm là tốt hơn F1 gốc; thay đổi dương là kém hơn. CV là trung bình đều của ba fold, không phải điểm trên toàn bộ train.',
        '', '## So sánh chung hai dataset','',
        'Lấy trung bình đều phần trăm thay đổi MAE so với F1 của từng dataset để hai quy mô nhu cầu có trọng số ngang nhau. Báo riêng CV và tháng 5. X/Y không dùng để khuyến nghị triển khai.',
        '', '| Bản | Chẩn đoán có điều kiện | CV MAE thay đổi chung | Tháng 5 MAE thay đổi chung |',
        '|---|---|---:|---:|']
    for r in joint.to_dict('records'):
        lines.append(f'| {r["label"]} | {r["diagnostic"]} | {r["CV_MAE_change_pct"]:+.2f}% | {r["May_MAE_change_pct"]:+.2f}% |')
    lines+=['','## Điều kiện và giới hạn','',
        '- Mưa dùng precipitation đã lưu (tổng giáng thủy), không khẳng định là phép đo rain-only. Nhiệt độ có thể âm và được giữ nguyên.',
        '- Lag1 là giờ thực đã qua của cùng vùng/dịch vụ, tính trên lưới liên tục có timezone; không làm mất mẫu đầu train. Trước các mẫu CV, chỉ dùng dữ liệu quá khứ.',
        '- Lịch ngày lễ/cao điểm là cột đã có trong F2, biết trước thời điểm dự báo. Không chọn lịch bằng test.',
        '- Dữ liệu thời tiết lịch sử có thể được tái phân tích/sửa sau; thiếu CSV gốc nên chưa xác minh được phiên bản và độ trễ công bố. Lag1 là giả định thông tin quá khứ, không phải chứng nhận dữ liệu vận hành thật.',
        '- X/Y dùng thời tiết cùng giờ đích đã lưu, giả định sẵn có. Đây không phải thử nghiệm với dự báo thời tiết có thời điểm phát hành đã kiểm chứng; chỉ là đối chứng có điều kiện.',
        '- Chỉ dùng train Jan–Apr và validation May; không chấm June, không bổ sung tháng 7, không đổi bản sản xuất.',
        '- Dùng lại CV/tháng 5 nhiều lần có thể tạo lạc quan khi chọn bản. Kết quả chỉ so các nhóm đã thử ở siêu tham số hiện tại, không chứng minh tối ưu toàn cục.',
        '', '## Tệp cần dùng','',
        '- summary.csv, joint_comparison.csv: bảng tóm tắt và so sánh chung.',
        '- results.csv, predictions/: đủ 64 bảng dự đoán CV/validation và điểm số của 8 bản × 2 dịch vụ.',
        '- models/: 16 mô hình fit Jan–Apr để tái sử dụng; không thay mô hình F1 chính.',
        '- protocol.json, data_audit.json, manifest.json: nguồn, cấu hình, giả định, hash và kiểm chứng.',
        '- figures/weather_calendar_ablation.svg và .png: biểu đồ đưa lên web.',
        '', '![So sánh lịch và thời tiết](figures/weather_calendar_ablation.svg)']
    (out/'BAO_CAO_THU_NGHIEM.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def verify_outputs(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    for name,sha in manifest['source_sha256'].items():assert digest(ROOT/name)==sha,name
    for name,sha in manifest['artifacts'].items():assert digest(out/name)==sha,name
    frame=pd.read_csv(out/'results.csv');assert len(frame)==64
    for service in ['yellow','green']:
        X,y,k,V,vy,vk,_,_=load_inputs(service)
        folds=get_cv_indices(k)
        for r in frame[frame.service.eq(service)].to_dict('records'):
            table=pd.read_parquet(out/r['prediction_file'])
            if r['stage']=='May_validation':
                qx,qy,qk=V,vy,vk
                model=joblib.load(out/'models'/f'{service}_{r["variant"]}.joblib')
                np.testing.assert_array_equal(model.predict(qx),table.y_pred)
            else:
                _,b=folds[int(r['stage'].split('_')[1])-1]
                qy=y.iloc[b].reset_index(drop=True);qk=k.iloc[b].reset_index(drop=True)
            np.testing.assert_array_equal(table.y_true,qy)
            score=score_prediction_table(table,reference_keys=qk)
            for metric in ['MAE','RMSE']:np.testing.assert_allclose(score[metric],r[metric],rtol=1e-12)
    print('PASS 8 variants × 2 services × 4 stages; predictions, metrics, hashes and unchanged canonical package.')


if __name__=='__main__':main()

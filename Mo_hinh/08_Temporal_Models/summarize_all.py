"""Final cross-round comparison; selection remains exclusively on May."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'Mo_hinh/07_Strong_Models')]
from run_temporal import sha,write,load
import pandas as pd
import numpy as np
OUT=HERE/'Tong_hop_cuoi_20261222'
OLD=ROOT/'Mo_hinh/07_Strong_Models/Tong_hop_20261222'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
 OUT.mkdir(exist_ok=True)
 from importlib.metadata import version
 write(OUT/'runtime.json',dict(python=sys.version,device='cpu',training_threads=4,verification_threads=4,
  packages={k:version(k) for k in ['torch','numpy','pandas','scipy','scikit-learn','pyarrow']},
  note='Environment observed during verification; same installation used by the three fixed runners. Timings are not a controlled end-to-end speed benchmark.'))
 old=pd.read_csv(OLD/'all_validation.csv')
 rows=[old[['candidate','service','MAE','RMSE','normalized_MAE']].assign(round='previous_45')]
 tests=[pd.read_csv(OLD/'test_comparison.csv')]
 validations=[];cost=[];checks={}
 for name,summary in [('Ket_qua_20261222','Tong_hop_20261222'),('Ket_qua_revision_20261222','Tong_hop_revision_20261222'),('Ket_qua_normalization_20261222','Tong_hop_normalization_20261222')]:
  check=read(HERE/summary/'verification.json');assert check['status']=='passed';checks[name]=check
  manifest=read(HERE/name/'manifest.json');assert manifest['status']=='completed'
  for p,digest in {**manifest['protected_sha256'],**manifest['source_sha256']}.items():assert sha(ROOT/p)==digest,p
  for p,digest in check['artifact_sha256'].items():assert sha(HERE/name/p)==digest,p
  val=pd.read_csv(HERE/name/'validation_results.csv');validations.append(val.assign(round=name))
  avg=val.groupby(['candidate','service'])[['MAE','RMSE','normalized_MAE']].mean().reset_index()
  rows.append(avg.assign(round=name))
  t=pd.read_csv(HERE/name/'test_results.csv');t=t[t.seed==42].copy();t['round']=name;tests.append(t)
  for r in val.to_dict('records'):
   if r['seed']==42:cost.append(dict(candidate=r['candidate'],service=r['service'],parameters=r['parameter_count'],fit_seconds=r['fit_seconds'],May_inference_seconds=r['inference_seconds'],checkpoint_MiB=r['checkpoint_MiB']))
 allval=pd.concat(rows,ignore_index=True);allval.to_csv(OUT/'all_validation.csv',index=False)
 rank=allval.groupby('candidate').normalized_MAE.mean().sort_values().reset_index();rank.to_csv(OUT/'ranking_by_May.csv',index=False)
 chosen=rank.iloc[0].candidate
 single=rank[~rank.candidate.str.startswith('RF_plus_')].iloc[0].candidate
 temporal=allval[allval['round']!='previous_45'].groupby('candidate').normalized_MAE.mean().sort_values()
 bestnew=temporal.index[0]
 family_best={f:next(n for n in temporal.index if n.startswith(f)) for f in ['DeepAR','TSMixer','TFT']}
 pd.concat(validations,ignore_index=True).to_csv(OUT/'new_validation_seeds.csv',index=False)
 pd.DataFrame(cost).to_csv(OUT/'new_model_costs.csv',index=False)
 comp=pd.concat(tests,ignore_index=True);assert not comp.duplicated(['service','model','split']).any()
 comp.to_csv(OUT/'test_comparison.csv',index=False)
 write(OUT/'selection.json',dict(selected_by_May=chosen,best_single_by_May=single,best_new_temporal_by_May=bestnew,
  new_family_winners=family_best,new_configurations=21,total_experimental_configurations=66,incumbent_RF_extra=True,primary_seed=42,
  June_used_to_choose=False,models_replaced=False,not_a_global_optimum_claim=True))
 write(OUT/'verification.json',dict(status='passed',rounds={k:dict(prediction_tables=v['prediction_tables'],cv_fits=v['cv_fits'],train_refits=v['train_refits']) for k,v in checks.items()},
  preserved_old_blend=True,main_four_models_unchanged=True,new_prediction_tables=112,new_cv_fits=126,new_train_refits=84,fit_calls=0))
 # Gain against the existing averaged model, not just against the weaker RF.
 gains=[]
 for service in ['yellow','green']:
  a=comp[(comp.service==service)&(comp.model==bestnew)].iloc[0]
  b=comp[(comp.service==service)&(comp.model=='RF_plus_Chronos-3 Mini_w0.5')].iloc[0]
  gains.append(dict(service=service,new_model=bestnew,MAE=a.MAE,reference_MAE=b.MAE,MAE_reduction_pct=100*(1-a.MAE/b.MAE)))
 pd.DataFrame(gains).to_csv(OUT/'new_vs_preserved_blend.csv',index=False)
 diagnostics=[]
 for folder in [HERE/'Ket_qua_20261222',HERE/'Ket_qua_revision_20261222',HERE/'Ket_qua_normalization_20261222']:
  for p in (folder/'predictions').glob('*.parquet'):
   tab=pd.read_parquet(p)
   if 'q10' not in tab:continue
   diagnostics.append(dict(file=p.relative_to(ROOT).as_posix(),n=len(tab),
    empirical_80pct_coverage=float(((tab.y_true>=tab.q10)&(tab.y_true<=tab.q90)).mean()),
    mean_width=float((tab.q90-tab.q10).mean()),nominal_coverage=.8,
    calibrated=False))
 pd.DataFrame(diagnostics).to_csv(OUT/'uncertainty_diagnostics.csv',index=False)
 contrasts=[
  ('NB dispersion scaling','DeepAR_NB_direct_48','DeepAR_scaled_direct48'),
  ('NB training budget','DeepAR_scaled_direct48','DeepAR_scaled_direct48_long'),
  ('TSMixer seasonal residual','TSMixer_direct_168','TSMixer_residual_168'),
  ('TSMixer causal covariates','TSMixer_residual_168','TSMixer_residual168_cov45'),
  ('TSMixer normalization','TSMixer_residual168_cov45','TSMixer_BN_residual168_cov45'),
  ('TSMixer longer training','TSMixer_residual168_cov45','TSMixer_residual168_cov45_long'),
  ('TFT causal covariates','TFT_compact_residual_48','TFT_residual48_cov45'),
  ('TFT longer training','TFT_residual48_cov45','TFT_residual48_cov45_long')]
 effects=[]
 for contrast,before,after in contrasts:
  effect=dict(contrast=contrast,before=before,after=after)
  for service in ['yellow','green']:
   a=allval[(allval.candidate==before)&(allval.service==service)].iloc[0]
   b=allval[(allval.candidate==after)&(allval.service==service)].iloc[0]
   effect[f'{service}_May_MAE_reduction_pct']=100*(1-b.MAE/a.MAE)
  effects.append(effect)
 pd.DataFrame(effects).to_csv(OUT/'ablation_effects.csv',index=False)
 figures(comp,allval)
 text=['# Tổng hợp mở rộng chuỗi thời gian — 22/12/2026','',
  '**Đã hoàn thành:** 21 cấu hình mới (9 lượt đầu + 8 refinement + 4 normalization/core ablation), 126 lượt fit CV và 84 checkpoint fit train với hai seed; 112 bảng dự đoán May/June đã được nạp checkpoint và kiểm chứng. Tổng từ các vòng: 66 cấu hình thí nghiệm, thêm RF V2 làm đối chứng. Không thay bốn mô hình chính hoặc bản trung bình RF–Chronos cũ.','',
  f'**Lựa chọn theo May trên toàn bộ các lượt:** `{chosen}`. Mô hình đơn đứng đầu theo May: `{single}`. Ứng viên chuỗi thời gian mới đứng đầu theo May: `{bestnew}`.','',
  'Bản trung bình cũ là 50% RF V2 + 50% Chronos, context 672 giờ, joint_zones. Tất cả cấu hình dùng chung cho Yellow và Green, nhưng tham số học riêng trên từng dịch vụ. Dự báo rolling một giờ, chỉ dùng lịch sử đã quan sát.','',
  '## Kết quả June: đại diện đã khóa bằng May','',
  '| Phương pháp | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |','|---|---:|---:|---:|---:|']
 show=['Random Forest V2','CatBoost_seasonal_sqrt','TabM_official_seasonal','Chronos-3 Mini','RF_plus_Chronos-3 Mini_w0.5']
 for n in comp.model.drop_duplicates():
  if n not in show and n not in ['lag_168','Ridge F2','Decision Tree R2','Seasonal_BatchEnsemble_MLP','LightGBM_seasonal_MAE','XGBoost_seasonal_sqrt']:show.append(n)
 for name in show:
  r=comp[comp.model==name].set_index('service')
  text.append(f'| {name} | {r.loc["yellow","MAE"]:.6f} | {r.loc["yellow","RMSE"]:.6f} | {r.loc["green","MAE"]:.6f} | {r.loc["green","RMSE"]:.6f} |')
 text+=['','## Quyết định sau thử nghiệm','',
  f'Ứng viên mới `{bestnew}` chưa vượt bản trung bình đã giữ: MAE June cao hơn {(-gains[0]["MAE_reduction_pct"]):.3f}% ở Yellow và {(-gains[1]["MAE_reduction_pct"]):.3f}% ở Green. Lựa chọn theo May vẫn là `{chosen}`; không thay mô hình chính.',
  'Các kiến trúc mới có thêm cách học chuỗi, tương tác vùng và dự báo phân phối, nhưng chưa có phương án mới vượt trội toàn diện về sai số và độ phức tạp trong ngân sách thử này. Các lợi ích phương pháp được báo cáo riêng; không quy đổi tên kiến trúc thành ưu thế thực nghiệm.',
  '', '## Đóng góp của từng thay đổi trên May','',
  'Trung bình hai seed; số dương là giảm MAE, số âm là kém hơn. Các cặp so sánh cố định dịch vụ và cùng giao thức. Hai seed chưa đủ để khẳng định ý nghĩa thống kê.','',
  '| Thay đổi | Giảm MAE Yellow (%) | Giảm MAE Green (%) |','|---|---:|---:|']
 for r in effects:text.append(f'| {r["contrast"]} | {r["yellow_May_MAE_reduction_pct"]:.3f} | {r["green_May_MAE_reduction_pct"]:.3f} |')
 text+=['','## Cách cải tiến và ý nghĩa','',
  '| Hướng | Cách làm mới so với bốn thuật toán chính | Điều cần lưu ý |','|---|---|---|',
  '| DeepAR–NB | Một LSTM học chung 10 vùng, mô hình hóa phân phối đếm; thử shape thông thường và shape theo quy mô vùng | Dự báo xác suất phù hợp dữ liệu đếm nhưng không tự bảo đảm MAE thấp |',
  '| TSMixer | Học tương tác giữa vùng và thời gian bằng residual MLP | Không có sẵn quan hệ địa lý hay mạng đường; chỉ học từ chuỗi |',
  '| TFT compact | Static context, chọn biến, LSTM, attention chung value, dự báo phân vị | Bản CPU nhỏ tự triển khai; attention không phải giải thích nhân quả |',
  '| Seasonal residual | Cho mạng học hiệu chỉnh quanh mức nhu cầu theo giờ/ngày/vùng | Mức nền tính từ quá khứ, không dùng dự báo RF để tạo residual |',
  '| cov45 và long | Ablation thêm thông tin lịch sử nhân quả; tách riêng ngân sách 400/1200 bước | Thêm đặc trưng và tăng số bước không được coi là phát minh kiến trúc |','',
  'Bản học từ đầu có nguồn dữ liệu huấn luyện kiểm soát được, và mạng có ít tham số; đây là lợi ích về phương pháp/triển khai, không phải bằng chứng rằng điểm tốt hơn. Xem số tham số, thời gian thực đo và dung lượng trong `new_model_costs.csv`. Thời gian có tiến trình khác chạy đồng thời; thời gian inference chưa gồm bước xây Panel/tạo mức nền, không dùng để tuyên bố tốc độ end-to-end vượt trội qua benchmark có kiểm soát.','',
  '## Quy trình và giới hạn','',
  '- Ba fold mở rộng trong tháng 1–4. Hai seed42/73 ở fit đầy đủ. Chọn cấu hình theo trung bình MAE chuẩn hóa với lag168 trên May của cả hai dịch vụ và hai seed. Seed42 là kết quả chính đã định trước, không lấy seed đẹp nhất theo June.',
  '- Mọi cấu hình/refinement được cố định trước khi chạy lượt tương ứng. Đại diện mỗi họ khóa bằng May rồi mới mở June của lượt đó. Không refit May. Nhiều lượt dùng chung May gây thích nghi với validation; không mô tả kết quả là kiểm định độc lập hoàn toàn.',
  '- June đã được xem nhiều lần trong lịch sử phát triển; tháng này không còn là holdout chưa nhìn thấy của cả quá trình. Không dùng June để đổi lựa chọn trong các lượt mới.',
  '- Các bản DeepAR/TSMixer/TFT là tự triển khai, dựa trên bài báo, với mạng nhỏ, một horizon và ngân sách CPU hữu hạn. Chưa chạy các thư viện GluonTS/pytorch-forecasting chính thức do thiếu package và lỗi DNS. Không kết luận đã thử hết tiềm năng của những thuật toán đó.',
  '- Các bản mới không pretrained. Đối chứng Chronos có Taxi/NYC TLC trong nguồn pretraining; chưa xác minh trùng chính xác dữ liệu năm 2023. Hai loại mô hình không có cùng nguồn dữ liệu huấn luyện bên ngoài.',
  '- Không có một tiêu chí khoa học tự động quy đổi độ mới kiến trúc thành điểm số chung với MAE. Báo cáo riêng độ chính xác, độ phức tạp và khả năng giải thích; không gán trọng số chủ quan để ép một bản thành thắng toàn diện.',
  '- Thử nghiệm hiện tại không chứng minh tối ưu toàn cục. Mô hình chưa vượt đối chứng vẫn được giữ làm bằng chứng và ablation, không xóa các kết quả không đẹp.','',
  '## Tệp kết quả','',
  '`ranking_by_May.csv`: xếp hạng lựa chọn; `test_comparison.csv`: MAE/RMSE June; `new_validation_seeds.csv`: cả hai seed của 21 cấu hình; `new_model_costs.csv`: chi phí; `new_vs_preserved_blend.csv`: chênh lệch với bản trung bình; `verification.json`: kiểm chứng; biểu đồ PNG/SVG. Checkpoint, manifest, trace loss và dự đoán ở ba thư mục Ket_qua của phần 08.','',
  'Nguồn kiến trúc: https://arxiv.org/abs/1704.04110 ; https://arxiv.org/abs/2303.06053 ; https://arxiv.org/abs/1912.09363 .','']
 (OUT/'BAO_CAO_TONG_HOP.md').write_text('\n'.join(text),encoding='utf-8')
 print('MAY WINNER:',chosen,'NEW TEMPORAL:',bestnew)
 print(pd.DataFrame(gains).to_string(index=False))

def figures(comp,allval):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 keep=['RF_plus_Chronos-3 Mini_w0.5','Random Forest V2','Chronos-3 Mini','CatBoost_seasonal_sqrt']
 keep+=list(comp[comp.model.str.startswith(('TFT','TSMixer','DeepAR'))].model.drop_duplicates())
 fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
 for ax,s in zip(axes,['yellow','green']):
  r=comp[(comp.service==s)&comp.model.isin(keep)].sort_values('MAE',ascending=False)
  labels=r.model.replace({'RF_plus_Chronos-3 Mini_w0.5':'Preserved RF + Chronos 50/50'})
  ax.barh(labels,r.MAE,color=['#d79525' if n.startswith('RF_plus') else '#148d89' for n in r.model])
  for i,v in enumerate(r.MAE):ax.text(v,i,f' {v:.4f}',va='center',fontsize=8)
  ax.set_title(s.title()+' - June (fixed seed42 for custom models)');ax.set_xlabel('MAE - lower is better');ax.set_xlim(0,r.MAE.max()*1.15);ax.tick_params(axis='y',labelsize=8)
 for ext in ['png','svg']:fig.savefig(OUT/f'test_comparison.{ext}',dpi=180)
 plt.close(fig)
 names=['DeepAR_NB_direct_48','DeepAR_NB_residual_48','DeepAR_scaled_direct48','DeepAR_scaled_residual48','DeepAR_scaled_residual48_long','TSMixer_direct_168','TSMixer_residual_168','TSMixer_residual168_cov45','TSMixer_residual168_cov45_long','TSMixer_BN_residual168_cov45','TSMixer_reference_direct168','TSMixer_reference_residual168_cov45','TSMixer_reference_residual168_cov45_long','TFT_compact_direct_48','TFT_compact_residual_48','TFT_residual48_cov45','TFT_residual48_cov45_long']
 r=allval[allval.candidate.isin(names)].groupby('candidate').normalized_MAE.mean().reindex(names)
 fig,ax=plt.subplots(figsize=(12,7),layout='constrained');ax.barh(r.index,r.values,color='#287fb0')
 baseline=allval[allval.candidate=='RF_plus_Chronos-3 Mini_w0.5'].normalized_MAE.mean()
 ax.axvline(baseline,color='#d79525',label='Preserved RF + Chronos')
 ax.set_xlabel('May normalized MAE - average across services and seeds; lower is better');ax.legend()
 for ext in ['png','svg']:fig.savefig(OUT/f'May_ablations.{ext}',dpi=180)
 plt.close(fig)

if __name__=='__main__':main()

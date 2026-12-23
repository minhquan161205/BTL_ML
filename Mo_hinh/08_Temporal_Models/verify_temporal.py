"""Verify all new temporal forecasts and compare with the preserved incumbent."""
from pathlib import Path
import sys,json,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'Mo_hinh/07_Strong_Models')]
from run_temporal import load,combine,stats,sha,write,OUT,INC
from temporal_models import Panel,CONFIGS
import torch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
REVISION='--revision' in sys.argv
if REVISION:
 from revisions import CONFIGS
 OUT=HERE/'Ket_qua_revision_20261222'
NORMALIZATION='--normalization' in sys.argv
if NORMALIZATION:
 from normalization import CONFIGS
 OUT=HERE/'Ket_qua_normalization_20261222'
REPORT=HERE/('Tong_hop_normalization_20261222' if NORMALIZATION else ('Tong_hop_revision_20261222' if REVISION else 'Tong_hop_20261222'))

def main():
 inventory=OUT/'cleanup_inventory.json'
 if inventory.is_file() and json.loads(inventory.read_text(encoding='utf8')).get('deleted'):
  raise SystemExit('Archived unselected weights were intentionally pruned. Full checkpoint replay requires retraining those candidates into a new folder. Saved forecast tables remain available; use scripts/audit_archived_experiments.py for table integrity. See cleanup_inventory.json; verification is deferred.')
 manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'));assert manifest['status']=='completed'
 for name,digest in {**manifest['protected_sha256'],**manifest['source_sha256']}.items():assert sha(ROOT/name)==digest,name
 train={s:load(s,'train') for s in ['yellow','green']};val={s:load(s,'validation') for s in train}
 may=pd.read_csv(OUT/'validation_results.csv');june=pd.read_csv(OUT/'test_results.csv');cv=pd.read_csv(OUT/'cv_results.csv')
 assert len(may)==len(CONFIGS)*4 and len(june)==len({c['family'] for c in CONFIGS.values()})*4 and len(cv)==len(CONFIGS)*6
 count=0
 for name in CONFIGS:
  for service in train:
   for seed in manifest['seeds']:
    m=torch.load(OUT/'models'/f'{service}_{name}_seed{seed}.pt',weights_only=False,map_location='cpu')
    joint=combine([train[service],val[service]],m.train.encoder)
    pred,_,_=m.predict(joint,m.train.n)
    tab=pd.read_parquet(OUT/'predictions'/f'{service}_{name}_seed{seed}_validation.parquet')
    evcheck(tab,val[service],pred)
    row=may[(may.service==service)&(may.candidate==name)&(may.seed==seed)].iloc[0]
    for metric,value in stats(tab.y_true,tab.y_pred).items():
     if metric in ['MAE','RMSE']:np.testing.assert_allclose(value,row[metric],rtol=1e-12)
    count+=1
 for row in june.to_dict('records'):
  service,name,seed=row['service'],row['model'],row['seed'];T=load(service,'test')
  m=torch.load(OUT/'models'/f'{service}_{name}_seed{seed}.pt',weights_only=False,map_location='cpu')
  joint=combine([train[service],val[service],T],m.train.encoder)
  pred,_,_=m.predict(joint,m.train.n+len(val[service][0])//10)
  tab=pd.read_parquet(OUT/'predictions'/f'{service}_{name}_seed{seed}_test.parquet')
  evcheck(tab,T,pred)
  for metric in ['MAE','RMSE']:np.testing.assert_allclose(stats(tab.y_true,tab.y_pred)[metric],row[metric],rtol=1e-12)
  count+=1
 choice=json.loads((OUT/'selected_configuration.json').read_text(encoding='utf-8'))
 ranking=may.groupby('candidate').normalized_MAE.mean().sort_values()
 assert ranking.index[0]==choice['selected']
 REPORT.mkdir(exist_ok=True)
 incumbent=pd.read_csv(INC/'comparison.csv')
 prev=pd.read_csv(ROOT/'Mo_hinh/07_Strong_Models/Tong_hop_20261222/test_comparison.csv')
 primary=june[june.seed==42].copy();primary['implementation']='custom_compact'
 previous=prev[prev.model.isin(['Random Forest V2','CatBoost_seasonal_sqrt','TabM_official_seasonal','Chronos-3 Mini','RF_plus_Chronos-3 Mini_w0.5'])].copy()
 comparison=pd.concat([previous,primary],ignore_index=True)
 comparison.to_csv(REPORT/'test_comparison.csv',index=False)
 ablations=may.groupby(['candidate','service']).agg(MAE_mean=('MAE','mean'),MAE_seed_std=('MAE','std'),RMSE_mean=('RMSE','mean'),fit_seconds_mean=('fit_seconds','mean'),parameters=('parameter_count','first')).reset_index()
 ablations.to_csv(REPORT/'validation_ablations.csv',index=False)
 may.to_csv(REPORT/'validation_seeds.csv',index=False);june.to_csv(REPORT/'test_seeds.csv',index=False)
 incscore=[]
 for service in ['yellow','green']:
  row=incumbent[(incumbent.service==service)&(incumbent.split=='validation')].iloc[0]
  incscore.append(row.MAE/stats(val[service][1],val[service][0].lag_168)['MAE'])
 winner=choice['selected'] if ranking.iloc[0]<np.mean(incscore) else 'RF_plus_Chronos-3 Mini_w0.5'
 selection=dict(winner_by_May=winner,new_winner_by_May=choice['selected'],
  new_normalized_MAE=float(ranking.iloc[0]),incumbent_normalized_MAE=float(np.mean(incscore)),
  primary_seed=42,robustness_seed=73,model_not_replaced=True,
  selection_is_not_based_on_June=True,
  caveat='Custom compact implementations, finite training budget, no claim that original algorithms or their full official versions have been exhausted.')
 write(REPORT/'selection.json',selection)
 verification=dict(status='passed',prediction_tables=count,model_checkpoints=len(CONFIGS)*4,cv_fits=len(CONFIGS)*6,train_refits=len(CONFIGS)*4,
   fit_calls=0,protected_incumbent_and_main_code_unchanged=True,
   artifact_sha256={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()})
 write(REPORT/'verification.json',verification)
 plots(comparison)
 lines=['# Thử nghiệm mô hình chuỗi thời gian — 22/12/2026','',
  f'**Phạm vi:** {len(CONFIGS)} cấu hình mới thuộc DeepAR, TSMixer và TFT; tất cả là bản PyTorch nhỏ tự triển khai theo bài báo, không phải thư viện chính thức hay tái lập đầy đủ kết quả bài báo. Không dùng pretrained. Bản trung bình RF–Chronos cũ được giữ nguyên từng byte.','',
  '**Quy trình:** tháng 1–4 train, ba fold thời gian; CV seed42 với 120 bước, mỗi bản fit đầy đủ 400 bước ở seed42/73; các bản `_long` dùng gấp ba số bước (360/1200). Chọn một cấu hình chung bằng trung bình MAE chuẩn hóa trên May của hai seed và hai dịch vụ. Seed42 là dự báo chính đã định trước; seed73 chỉ kiểm tra độ ổn định, không lựa seed theo test. Không refit May, không early stopping bằng May.','',
  f'**Lựa chọn theo May:** `{winner}`. Ứng viên mới đứng đầu: `{choice["selected"]}`. Điểm chuẩn hóa May của ứng viên mới: {ranking.iloc[0]:.6f}; bản RF–Chronos: {np.mean(incscore):.6f}. Thấp hơn tốt hơn.','',
  '## Kết quả June — seed42 đã định trước','',
  '| Phương pháp | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |','|---|---:|---:|---:|---:|']
 for name in comparison.model.drop_duplicates():
  r=comparison[comparison.model==name].set_index('service')
  lines.append(f'| {name} | {r.loc["yellow","MAE"]:.6f} | {r.loc["yellow","RMSE"]:.6f} | {r.loc["green","MAE"]:.6f} | {r.loc["green","RMSE"]:.6f} |')
 lines+=['','## Giá trị của từng phương pháp','',
  '- DeepAR: chia sẻ LSTM giữa 10 vùng; teacher forcing trên train; negative-binomial likelihood cho số đếm, dự báo điểm là trung vị phân phối. Bản residual học log-tỷ lệ so với mức nền dương, không áp phân phối đếm lên phần dư âm.',
  '- TSMixer: trộn theo chiều thời gian và giữa 10 vùng trong một mạng. Bản residual học hiệu chỉnh quanh mức thường gặp theo vùng/giờ/ngày trong tuần. Đây là một mô hình học từ dữ liệu nhóm, không phải phép trung bình hai mô hình độc lập.',
  '- TFT compact: embedding vùng, bốn static-context GRN, chọn biến lịch sử/tương lai, LSTM encoder/decoder, gated residual, static enrichment, attention chung value giữa các head và đầu ra ba phân vị. Chỉ một bước dự báo; kiến trúc và ngân sách nhỏ hơn bản bài báo. Trọng số attention không chứng minh quan hệ nhân quả.',
  '- Ablation giữ cùng 8 biến quan sát/chu kỳ thời gian và mã vùng; thay dự báo trực tiếp bằng mức nền theo tuần + hiệu chỉnh. Lượt đầu không đưa ma trận 45 đặc trưng RF vào mạng. Lượt normalization thêm BatchNorm theo từng vị trí thời gian/vùng, với thống kê cố định khi inference, và một temporal core gần mã tham chiếu; vẫn là bản tự triển khai. Lượt revision có các bản cov45 riêng để đo thêm tác dụng đặc trưng, và các bản long riêng để đo tác dụng ngân sách huấn luyện. DeepAR revision nhân tham số shape với mức đếm trung bình theo vùng tính trên train. TSMixer có thêm thay đổi cách chuẩn hóa chuỗi khi học residual; đây là cả một phương pháp, không phải chỉ đổi hàm loss.',
  '- Cửa sổ dự báo chỉ chứa quá khứ. Các biến lag tại giờ cần dự báo đã có sẵn; nhãn giờ đó chỉ dùng để chấm. Các biến thời tiết tương lai thực đo không được sử dụng.',
  '', '## Độ ổn định và chi phí','',
  'Xem `validation_ablations.csv` cho MAE trung bình/độ lệch giữa hai seed, thời gian fit CPU và số tham số. `test_seeds.csv` công bố cả hai seed, không chọn seed tốt nhất để báo cáo. Đây là ngân sách thử hữu hạn, không phải tối ưu hết mọi siêu tham số. Không kết luận thuật toán gốc không phù hợp chỉ từ điểm một bản nhỏ.',
  '', '## Giới hạn','',
  '- June đã được xem ở các vòng trước: không phải holdout hoàn toàn chưa nhìn thấy của toàn bộ quá trình. Không dùng điểm June để đổi lựa chọn của lượt này.',
  '- RF–Chronos là đối chứng có pretrained; danh sách nguồn Chronos có NYC TLC/Taxi, chưa xác minh trùng chính xác năm 2023. Các bản mới học từ đầu nên có nguồn dữ liệu huấn luyện dễ kiểm soát hơn, nhưng điều đó không bảo đảm điểm cao hơn.',
  '- Hai seed chưa đủ ước lượng toàn diện độ biến thiên. Phân vị DeepAR/TFT chưa được hiệu chuẩn nên không gọi là khoảng tin cậy đã bảo đảm bao phủ.',
  '- TFT/DeepAR ở đây dùng cấu hình CPU nhỏ và lịch tối ưu cố định. Chưa chạy được GluonTS/pytorch-forecasting chính thức vì thiếu thư viện và DNS bị chặn. Không gắn nhãn kết quả này là kết quả của mọi bản DeepAR/TFT mạnh nhất.',
  '- Không thay bốn mô hình môn học hoặc bản trung bình đã giữ. Ensemble không được coi là một kiến trúc mới.',
  '', '## Bằng chứng và nguồn','',
  '`verification.json`: nạp lại các checkpoint, tính lại toàn bộ bảng dự báo và MAE/RMSE, kiểm tra SHA-256 đối chứng và mã nguồn chính. `../test_temporal.py`: kiểm tra likelihood, chống nhãn tương lai và checkpoint.','',
  'DeepAR: https://arxiv.org/abs/1704.04110',
  'TSMixer: https://arxiv.org/abs/2303.06053',
  'TFT: https://arxiv.org/abs/1912.09363','']
 (REPORT/'BAO_CAO_THU_NGHIEM.md').write_text('\n'.join(lines),encoding='utf-8')
 print('VERIFIED',count,'tables. WINNER BY MAY:',winner,flush=True)
 print(comparison[['service','model','MAE','RMSE']].to_string(index=False),flush=True)

def evcheck(tab,splitdata,pred):
 np.testing.assert_allclose(tab.y_pred,pred,atol=1e-4,rtol=1e-5)
 pd.testing.assert_frame_equal(tab[['target_hour','zone_id']].reset_index(drop=True),splitdata[2][['target_hour','zone_id']].reset_index(drop=True),check_dtype=False)
 np.testing.assert_array_equal(tab.y_true,splitdata[1].to_numpy())
 assert np.isfinite(tab.y_pred).all() and (tab.y_pred>=0).all()
 if 'q10' in tab:
  assert (tab.q10<=tab.y_pred+1e-5).all() and (tab.y_pred<=tab.q90+1e-5).all()

def plots(comparison):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(15,6),layout='constrained')
 for ax,s in zip(axes,['yellow','green']):
  r=comparison[comparison.service==s].sort_values('MAE',ascending=False)
  labels=r.model.replace({'RF_plus_Chronos-3 Mini_w0.5':'Preserved RF + Chronos (50/50)'})
  ax.barh(labels,r.MAE,color=['#dc9824' if m.startswith('RF_plus') else '#148b8a' for m in r.model])
  for i,v in enumerate(r.MAE):ax.text(v,i,f' {v:.4f}',va='center',fontsize=8)
  ax.set_xlim(0,r.MAE.max()*1.15);ax.set_title(s.title()+' - June');ax.set_xlabel('MAE (lower is better)');ax.tick_params(axis='y',labelsize=8)
 fig.suptitle('Custom temporal models - family settings selected on May, seed42 fixed')
 for ext in ['png','svg']:fig.savefig(REPORT/f'test_comparison.{ext}',dpi=180)
 plt.close(fig)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):main()

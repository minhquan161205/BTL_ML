"""Verify fresh backtests, preserve the old model, and issue a bounded audit report."""
from pathlib import Path
import sys,json,platform
import numpy as np
import pandas as pd
import joblib
from ensemble import *
from run_replay import OUT,HERE,references
sys.path.insert(0,str(ROOT/'Mo_hinh/07_Strong_Models'))
from run_strong_benchmark import load,split,ev
from weight_learning import fit_common_weight,objective
from threadpoolctl import threadpool_limits

def main():
 p=read(OUT/'protocol.json');assert p['status']=='completed'
 replay=read(OUT/'replay/checks.json');assert replay['status']=='passed'
 cli=pd.read_parquet(OUT/'replay/cli_prediction_yellow.parquet')
 assert len(cli)==10 and cli.service.eq('yellow').all()
 cli_reference=references('yellow',('validation',)).iloc[:10]
 np.testing.assert_allclose(cli.y_pred,cli_reference.ensemble,rtol=1e-5,atol=1e-4)
 for name,digest in {**p['protected_sha256'],**p['source_sha256']}.items():assert sha(ROOT/name)==digest,name
 old=read(ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_20261222/manifest.json')
 for name,digest in old['source_sha256'].items():assert sha(ROOT/name)==digest,name
 metrics=pd.read_csv(OUT/'backtest_metrics.csv');assert len(metrics)==36
 pipe=load_chronos();rf_models=0;chrono_checks=0;identities_count=0
 for s in ['yellow','green']:
  X,y,k=load(s,'train');raw,hours,zones,values=raw_panel(s)
  for fold,(a,b) in enumerate(split.get_cv_indices(k),1):
   tab=pd.read_parquet(OUT/'predictions'/f'{s}_fold{fold}.parquet')
   pd.testing.assert_frame_equal(tab[['target_hour','zone_id']],k.iloc[b][['target_hour','zone_id']].reset_index(drop=True),check_dtype=False)
   np.testing.assert_array_equal(tab.y_true,y.iloc[b]);np.testing.assert_array_equal(tab.ensemble,average(tab.RF,tab.Chronos))
   m=joblib.load(OUT/'models'/f'{s}_fold{fold}_RF.joblib')
   np.testing.assert_array_equal(m.predict(X.iloc[b]),tab.RF)
   np.testing.assert_array_equal(m.named_steps['model'].history_,m.named_steps['preprocess'].transform(X.iloc[a]));rf_models+=1
   if s=='green':
    m=joblib.load(OUT/'models'/f'{s}_fold{fold}_RF_common.joblib')
    np.testing.assert_array_equal(m.predict(X.iloc[b]),tab.RF_common_parameters);rf_models+=1
   for name in ['RF','Chronos','ensemble','lag_168','RF_common_parameters','ensemble_common_RF']:
    row=metrics[(metrics.service==s)&(metrics.fold==fold)&(metrics.model==name)].iloc[0]
    stats=ev.regression_metrics(tab.y_true,tab[name])
    for key in ['MAE','RMSE']:np.testing.assert_allclose(stats[key],row[key],rtol=1e-12)
   times=pd.DatetimeIndex(tab.target_hour.unique()).sort_values();selected=times[[0,len(times)//2,-1]]
   ids=hours.get_indexer(selected);contexts=[values[t-672:t].T.astype('float32') for t in ids]
   C=chronos_batch(pipe,contexts).ravel()
   expected=tab[tab.target_hour.isin(selected)].Chronos.to_numpy()
   np.testing.assert_allclose(C,expected,rtol=1e-5,atol=1e-4);chrono_checks+=3
   identities(tab.y_true,tab.RF,tab.Chronos);identities_count+=1
  for month in [5,6]:
   t=references(s)[lambda f:f.target_hour.dt.month==month]
   identities(t.y_true,t.RF,t.Chronos);identities_count+=1
 assert rf_models==9 and chrono_checks==18 and identities_count==10
 write(OUT/'verification.json',dict(status='passed',CV_checkpoint_reloads=rf_models,
  CV_Chronos_fresh_origins_checked=chrono_checks,CV_prediction_rows=42700,
  error_identity_tables=identities_count,operational_replay=replay,CLI_verified=True,CLI_prediction_rows=10,
  original_average_and_RF_checkpoints_unchanged=True,RF_source_verified_against_previous_manifest=True,
  source_sha256={q.relative_to(ROOT).as_posix():sha(q) for q in HERE.glob('*.py')},
  artifact_sha256={q.relative_to(OUT).as_posix():sha(q) for q in OUT.rglob('*') if q.is_file() and q.name!='verification.json'}))
 from importlib.metadata import version
 write(OUT/'runtime.json',dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
  threads=4,device='cpu',packages={key:version(key) for key in ['chronos-forecasting','torch','numpy','pandas','scikit-learn','scipy','joblib','psutil']}))
 report(p,replay)
 print('AUDIT PASSED:9 RF CV checkpoints,18 fresh Chronos origins,10 error identities,72 application requests.',flush=True)

def report(protocol,replay):
 analysis=OUT/'analysis';m=pd.read_csv(analysis/'metrics_by_month.csv');g=pd.read_csv(analysis/'subgroup_summary.csv')
 intervals=pd.read_csv(analysis/'paired_block_intervals.csv');decomp=pd.read_csv(analysis/'error_decomposition.csv')
 calibration=pd.read_csv(analysis/'calibrated_weight_metrics.csv');locked=read(analysis/'locked_weights.json')
 timing=pd.read_csv(OUT/'replay/timings.csv')
 cases=[]
 for s in ['yellow','green']:
  for month in [2,3,4,5,6]:
   rows=m[(m.service==s)&(m.month==month)].set_index('model')
   r,c,b=[float(rows.loc[n,'MAE']) for n in ['RF','Chronos','fixed50_50']]
   cases.append(dict(service=s,month=month,RF=r,Chronos=c,ensemble=b,gain_RF=100*(1-b/r),gain_C=100*(1-b/c),beats_both=b<min(r,c)))
 cvwins=sum(x['beats_both'] for x in cases if x['month']<5)
 lines=['# Kiểm chứng RF–Chronos 50/50','',
  '**Phạm vi:** kiểm chứng công thức, backtest, độ ổn định theo nhóm, trọng số đối chứng và ứng dụng một giờ. Không thay bản RF–Chronos cũ hay bốn mô hình chính. Toàn bộ dữ liệu đánh giá chỉ thuộc tháng 1–6/2023.','',
  f'**Kết quả kiểm tra phần mềm:** đạt. Tái nạp 9 checkpoint RF của các fold, kiểm tra 18 origin Chronos mới, đối chiếu 42.700 dự đoán backtest, kiểm tra 10 bảng đồng nhất thức sai số. Luồng ứng dụng đã chạy {replay["fresh_forecast_requests"]} yêu cầu mới, {replay["forecast_rows"]} dự đoán từ lịch sử, không nhận nhãn giờ cần dự báo.','',
  f'**Kết quả backtest:** bản 50/50 tốt hơn cả hai thành phần về MAE trong **{cvwins}/6** trường hợp dataset–tháng của tháng 2–4. Bảng bên dưới công bố cả trường hợp không thắng. Không suy ra bảo đảm cho mọi vùng, mọi giờ hoặc dữ liệu tương lai.','',
  '## 1. Công thức đúng ở nghĩa nào?','',
  r'$$\hat y_B=\tfrac12\hat y_R+\tfrac12\hat y_C.$$','',
  'Hai đầu ra phải cùng khu vực, cùng giờ, cùng đơn vị số lượt đón. Trọng số không âm và tổng bằng 1 nên kết quả nằm giữa hai dự đoán, không âm nếu hai thành phần không âm. Đây là forecast combination đã được biết, không phải phát minh một kiến trúc mới.','',
  'Đặt sai số eR = dự báo RF − thực tế, eC tương tự. Với trung bình trên cùng tập mẫu, không cần giả định sai số độc lập hoặc không chệch:','',
  r'$$MSE_B=\tfrac14(MSE_R+MSE_C+2\overline{e_Re_C})=\tfrac12(MSE_R+MSE_C)-\tfrac14\overline{(\hat y_R-\hat y_C)^2}.$$','',
  'Chứng minh: thay eB = (eR+eC)/2, khai triển bình phương rồi lấy trung bình. Từ đó MSE của trung bình không lớn hơn trung bình hai MSE. Muốn tốt hơn riêng RF cần 2*mean(eR*eC) < 3*MSE_R − MSE_C. Tương quan thấp hơn 1, tự nó, chưa bảo đảm thắng thành phần tốt nhất.','',
  r'$$MAE_B=\tfrac12(MAE_R+MAE_C)-\overline{\min(|e_R|,|e_C|)\,\mathbf{1}_{e_Re_C<0}}.$$','',
  'Chứng minh MAE: hai sai số cùng dấu thì trị tuyệt đối cộng tuyến tính; trái dấu thì phần bị triệt tiêu bằng trị tuyệt đối nhỏ hơn. Đây là đẳng thức kiểm tra được trên từng mẫu và trên bảng dự đoán thực.','',
  '**Phản ví dụ:** thực tế 10, RF dự báo 0, Chronos dự báo đúng 10; trung bình là 5, kém Chronos. Vì vậy không tồn tại chứng minh rằng phép lấy trung bình luôn tốt hơn cả hai mô hình trên mọi dữ liệu.','',
  '## 2. Backtest và số liệu','',
  'RF của mỗi fold được fit lại trên prefix trước tháng đánh giá, gồm toàn bộ tiền xử lý. Chronos không fine-tune, chỉ nhận 672 giờ trước origin. Lịch sử đầu tháng 1 được dùng để đủ 28 ngày cho tháng 2; không lấy quan sát của giờ cần dự báo. Tháng 3 có 743 giờ vì DST.','',
  '**Giới hạn thiết kế:** đây là backtest hồi cứu của công thức đã chọn qua các vòng trước; hyperparameter RF và context Chronos từng được lựa chọn có sử dụng May. Do đó không gọi các tháng này là holdout chưa từng ảnh hưởng đến lựa chọn mô hình. May/June được tái sử dụng từ các bảng đã kiểm chứng.','',
  '| Dataset | Tháng | RF MAE | Chronos MAE | 50/50 MAE | Giảm so RF (%) | Giảm so Chronos (%) |','|---|---:|---:|---:|---:|---:|---:|']
 for x in cases:lines.append(f'| {x["service"]} | {x["month"]} | {x["RF"]:.6f} | {x["Chronos"]:.6f} | {x["ensemble"]:.6f} | {x["gain_RF"]:.3f} | {x["gain_C"]:.3f} |')
 lines+=['','**Cấu hình dùng chung:** tỷ lệ 50/50, Chronos 672 giờ/joint10 zones chung cho Yellow và Green. RF thành phần giữ checkpoint/hyperparameter riêng đã có của mỗi dịch vụ. Không gọi toàn bộ RF hyperparameter là giống nhau. Backtest còn fit thêm RF cấu hình Yellow trên Green làm đối chứng chung; xem `backtest_metrics.csv`, cột RF_common_parameters/ensemble_common_RF.','',
  '## 3. Vì sao có cải thiện?','',
  'Bảng sau dùng June. MSE/MAE được tính trên toàn bộ mẫu, không giả định sai số không chệch. Phần triệt tiêu là lượng MAE giảm so với trung bình MAE của hai thành phần, không phải phần trăm giảm so với RF.','',
  '| Dataset | Tương quan sai số | Tỷ lệ sai số trái dấu | MAE triệt tiêu | Bias RF | Bias Chronos | Bias 50/50 |','|---|---:|---:|---:|---:|---:|---:|']
 for x in decomp[decomp.month==6].to_dict('records'):
  lines.append(f'| {x["service"]} | {x["error_correlation"]:.4f} | {100*x["opposite_error_fraction"]:.2f}% | {x["MAE_cancellation"]:.6f} | {x["RF_bias"]:.4f} | {x["Chronos_bias"]:.4f} | {x["ensemble_bias"]:.4f} |')
 lines+=['','## 4. Kiểm tra mọi ngày, vùng và tuần','',
  '| Dataset | Nhóm June | Số nhóm tốt hơn cả hai | Tổng số nhóm | Nhóm kém nhất so RF (%) |','|---|---|---:|---:|']
 for x in g[(g.month==6)&g.dimension.isin(['day','zone','week_in_month','hour_block','weekend'])].to_dict('records'):
  lines.append(f'| {x["service"]} | {x["dimension"]} | {x["groups_beating_both"]} | {x["groups"]} | {x["worst_RF_gain_pct"]:.3f} |')
 lines+=['','Số âm biểu thị kém đi. Nhóm tuần được chia ngày 1–7,8–14,15–21,22–28,29–30; nhóm cuối là tuần không đầy đủ. Không thay trọng số theo vùng/giờ để làm đẹp bảng. `grouped_metrics.csv` có toàn bộ nhóm và RMSE.','',
  '## 5. Độ bất định thống kê','',
  'Bootstrap ghép cặp theo block ngày, giữ nguyên toàn bộ 10 vùng và 24 giờ trong mỗi ngày. Dùng cùng các chỉ số ngày cho hai dịch vụ, 5.000 lần, block1/3/7 ngày đã định trước. Đây là phân tích tham dò trên tháng đã được xem; không phải chứng nhận dự báo tương lai.','',
  '| Dataset | Đối chứng | Block ngày | Giảm MAE (%) | Khoảng percentile 95% (%) |','|---|---|---:|---:|']
 for x in intervals[intervals.block_days==7].to_dict('records'):
  lines.append(f'| {x["service"]} | {x["reference"]} | 7 | {x["observed_MAE_reduction_pct"]:.3f} | [{x["interval95_low"]:.3f}; {x["interval95_high"]:.3f}] |')
 lines+=['','CSV còn có khoảng98,75% kiểu Bonferroni cho bốn đối chiếu để xem độ nhạy đa so sánh. Đây là khoảng xấp xỉ, chưa hiệu chỉnh toàn bộ quá trình chọn nhiều mô hình trước đây. Khoảng bootstrap của chênh lệch MAE không phải khoảng dự báo số lượt taxi của một giờ. Không lấy trung bình phân vị Chronos với điểm RF rồi gọi là khoảng dự báo đã hiệu chuẩn của ensemble.','',
  '## 6. Trọng số học từ dữ liệu, không chọn theo June','',
  f'Giữ trọng số chính 0,5. Hai đối chứng có chung một trọng số Chronos cho cả hai dịch vụ: học OOF tháng2–4 = **{locked["OOF_weight"]:.6f}**; học May = **{locked["May_weight"]:.6f}**. Cả hai được lưu trước khi script mở bảng June để chấm những biến thể này. June đã được xem từ các vòng khác, nên không gọi đây là thử nghiệm mù độc lập.','',
  r'Với $d_i=C_i-R_i$, $|R_i+w d_i-y_i|=|d_i|\,|w-(y_i-R_i)/d_i|$ nếu $d_i\ne0$. Do đó trọng số tối thiểu MAE trên tập calibration là weighted median của các nghiệm $(y_i-R_i)/d_i$, với trọng số $|d_i|/(n_s MAE_{lag168,s})$, rồi chặn về [0,1]. Đây là tối ưu thực nghiệm của hàm mục tiêu đã định, không phải tối ưu trên mọi dữ liệu tương lai.','',
  '| Dataset | Tháng | Đối chứng trọng số | Trọng số Chronos | MAE | RMSE |','|---|---:|---|---:|---:|---:|']
 for x in calibration.to_dict('records'):lines.append(f'| {x["service"]} | {x["month"]} | {x["model"]} | {x["chronos_weight"]:.6f} | {x["MAE"]:.6f} | {x["RMSE"]:.6f} |')
 lines+=['','Có thêm kiểm tra chuyển trọng số: dùng dự đoán OOF tháng2 để học trọng số cho tháng3; dùng tháng2–3 cho tháng4. Xem `past_only_weight_transfer.csv`. Các đường nhạy trọng số được công bố cả khi kém; không sửa bản50/50 theo điểm June.','',
  '## 7. Khả năng áp dụng đã kiểm tra','',
  'Adapter nhận bảng lịch sử từ January1 đến đúng một giờ trước origin, tái tạo chín cột F1, nạp checkpoint RF và Chronos, dự báo 10 vùng, rồi tính trung bình. Không có cột nhãn giờ hiện tại trong đầu vào mô hình. Đây là dự báo rolling một giờ, không phải dự báo cả tháng chỉ từ ngày đầu.','',
  f'Đã phát lại 24 giờ liên tục từ May1 và 12 origin June cho mỗi dịch vụ: **{replay["fresh_forecast_requests"]} yêu cầu / {replay["forecast_rows"]} dự đoán mới**. So với bảng đã lưu, sai khác tuyệt đối lớn nhất = **{timing.max_abs_difference_saved.max():.8f}** lượt. Đã kiểm tra yêu cầu lặp lại, nạp lại RF, nạp lại toàn bộ Chronos, từ chối nhãn hiện tại/tương lai, RF không phụ thuộc phần tương lai và Chronos không chia sẻ dữ liệu giữa origin.','',
  '| Dataset | API warm p50 (s) | API warm p95 (s) | Max (s) |','|---|---:|---:|---:|']
 for s in ['yellow','green']:
  t=timing[timing.service==s].total_seconds
  lines.append(f'| {s} | {t.median():.4f} | {t.quantile(.95):.4f} | {t.max():.4f} |')
 lines+=['',f'Nạp Chronos lần đầu trong tiến trình: {replay["Chronos_load_seconds"]:.3f}s. RSS tiến trình sau chạy: {replay["steady_RSS_MiB"]:.1f}MiB; đây là số đo tiến trình kiểm tra, không phải cam kết tổng RAM của máy. Không dùng GPU. Thời gian API gồm kiểm tra lịch sử, tạo đặc trưng và cả hai suy luận; chưa gồm đọc file, cold loading hoặc độ trễ mạng. Chưa kiểm tra tải nhiều người dùng đồng thời.','',
  'CLI đã được chạy thật với snapshot lịch sử và xuất `replay/cli_prediction_yellow.parquet`. Recipe lưu đường dẫn tương đối, checksum hai RF, trọng số và cấu hình Chronos. File pretrained không đưa vào Git; máy khác cần cài dependency và tải đúng weights theo hướng dẫn.','',
  '## 8. Giới hạn không thể xóa bằng cách chạy lại test','',
  '- Tài liệu Chronos công bố training cutoff2025-01-15 và có NYC TLC/Taxi trong nguồn. Chưa xác minh trùng chính xác dữ liệu2023 của nhóm. Không chứng nhận kết quả là zero-shot trên dữ liệu chắc chắn chưa học. Decontamination một benchmark công bố không tự chứng minh bộ dữ liệu tự tổng hợp này đã được loại bỏ.',
  '- June và May đã dùng ở các vòng phát triển trước; backtest mới kiểm tra ổn định hồi cứu, không phục hồi được một holdout chưa nhìn thấy. Cần dữ liệu độc lập có nguồn/range được xác minh để kết luận khái quát mạnh hơn.',
  '- Repo là snapshot dữ liệu lịch sử; chưa có luồng pickup theo giờ đang cập nhật. Demo/app lịch sử chạy được, nhưng vận hành thực tế cần nguồn quan sát mới liên tục. Chưa chứng minh độ chính xác trên dữ liệu hiện tại ngoài2023.',
  '- Chưa bảo đảm thắng mọi vùng/ngày/giờ; không gọi phép trung bình là kiến trúc ML mới hoặc bảo đảm toán học về độ chính xác tương lai.','',
  '## Kết luận có giới hạn','',
  'Công thức hợp lệ, đồng nhất thức sai số được kiểm chứng, và luồng dự báo từ lịch sử chạy thật được trên CPU. Bằng chứng về cải thiện chỉ áp dụng cho các bảng và điều kiện đã công bố; tính đúng đại số/phần mềm không đồng nghĩa bảo đảm thắng mô hình thành phần ở mọi dữ liệu tương lai. Phương án chính vẫn là bản50/50 đã giữ; các trọng số học thêm là đối chứng nghiên cứu.','',
  '## Tệp bằng chứng','',
  '`verification.json`, `protocol.json`, `runtime.json`, `predictions/`, `models/`, `replay/`, `analysis/` (bảng tháng/nhóm, đồng nhất thức, trọng số, bootstrap và biểu đồ). Không fit lại mô hình khi chạy finalize.','',
  'Nguồn: https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md ; https://otexts.com/fpp3/combinations.html ; Künsch1989, DOI10.1214/aos/1176347265.','']
 (OUT/'BAO_CAO_KIEM_CHUNG.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
 with threadpool_limits(limits=4):main()

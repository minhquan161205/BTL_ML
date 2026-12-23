"""Recompute final tables, plots and the compact results-only web payload."""
from common import *
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'RF_F1':'RF direct 6h','CatBoost_own':'CatBoost own history','CatBoost_spatial':'CatBoost cross-zone','TCN_no_graph':'TCN without graph','TCN_fixed_graph':'TCN fixed graph','TCN_adaptive_graph':'TCN adaptive graph','Chronos_direct6':'Chronos-3 Mini direct 6h','RF_Chronos50_direct6':'Direct RF–Chronos 50/50'}
FINAL=OUT/'final';FIG=FINAL/'figures'

def bootstrap_days(table,a,b):
 f=table.copy();f['diff']=np.abs(f[a]-f.y_true)-np.abs(f[b]-f.y_true)
 daily=f.groupby(f.target_hour.dt.date)['diff'].mean().to_numpy();rng=np.random.default_rng(42);rows=[]
 for block in [1,3,7]:
  starts=rng.integers(0,len(daily),size=(5000,int(np.ceil(len(daily)/block))))
  ix=(starts[:,:,None]+np.arange(block))%len(daily);means=daily[ix.reshape(5000,-1)[:,:len(daily)]].mean(1)
  rows.append(dict(block_days=block,mean_MAE_difference=float(daily.mean()),CI95_lower=float(np.quantile(means,.025)),CI95_upper=float(np.quantile(means,.975)),negative_favors_candidate=True))
 return rows

def savefig(name,title):
 plt.suptitle(title,fontsize=13);plt.tight_layout();plt.savefig(FIG/name,dpi=170,bbox_inches='tight');plt.close()

def main():
 for file in ['stacking/status.json','multihorizon/status.json','multihorizon/foundation_status.json','intervals/status.json']:
  assert json.loads((OUT/file).read_text(encoding='utf8'))['status']=='completed',file
 FINAL.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
 original=json.loads((ROOT/'web/static/comparison-data.js').read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'))
 one=pd.DataFrame(original['results']);one['name']=one.model.map({'linear':'Linear','ridge':'Ridge','tree':'Decision Tree','forest':'Random Forest','chronos':'Chronos-3 Mini','bonus':'RF–Chronos 50/50','baseline':'Lag168 baseline'})
 one.to_csv(FINAL/'one_hour_all_models.csv',index=False)
 pd.DataFrame(original['basic']).to_csv(FINAL/'original_F1_May.csv',index=False)
 stack=pd.read_csv(OUT/'stacking/test_metrics.csv');selected_stack=stack.candidate.iloc[0]
 multi=pd.concat([pd.read_csv(OUT/'multihorizon/validation_metrics.csv'),pd.read_csv(OUT/'multihorizon/test_metrics.csv'),pd.read_csv(OUT/'multihorizon/foundation_metrics.csv')],ignore_index=True)
 multi.to_csv(FINAL/'multi_horizon_all_models.csv',index=False)
 selection=json.loads((OUT/'multihorizon/overall_selection.json').read_text(encoding='utf8'));chosen=selection['selected']
 interval=pd.read_csv(OUT/'intervals/metrics.csv');window=json.loads((OUT/'intervals/selection.json').read_text(encoding='utf8'))['window_hours']
 active_intervals=interval.loc[interval.window.eq(window)];active_intervals.to_csv(FINAL/'intervals_selected.csv',index=False)
 validation=pd.read_csv(OUT/'stacking/validation_metrics.csv');validation.to_csv(FINAL/'stacking_May.csv',index=False);stack.to_csv(FINAL/'stacking_June_locked.csv',index=False)
 valbest=validation.loc[validation.candidate.eq(selected_stack)]
 adopt=bool((valbest.gain_vs_50_50_pct>0).all() and (stack.gain_vs_50_50_pct>0).all())
 point='learned_stack' if adopt else 'RF_Chronos50_original'
 assert not adopt,'If a new point model is adopted, explicitly add its verified full monthly predictions to the comparison UI.'
 champion=multi.loc[multi.candidate.eq(chosen)&multi.seed.eq(42)].copy();champion['gain_vs_week_pct']=100*(1-champion.MAE/champion.baseline_MAE);champion.to_csv(FINAL/'selected_multi_horizon.csv',index=False)
 comparisons=[]
 for service in ['yellow','green']:
  tab=pd.read_parquet(OUT/f'stacking/predictions/{selected_stack}_test.parquet').loc[lambda f:f.service.eq(service)]
  ref=old_predictions(service,'test')[['target_hour','zone_id','y_pred']].rename(columns={'y_pred':'incumbent'})
  aligned=tab.merge(ref,on=['target_hour','zone_id'],validate='one_to_one')
  for row in bootstrap_days(aligned,'y_pred','incumbent'):comparisons.append(dict(service=service,comparison='locked stacking minus fixed50',**row))
 pd.DataFrame(comparisons).to_csv(FINAL/'paired_day_block_bootstrap.csv',index=False)
 # Figure 1: full-month June, original core plus frozen one-hour champion.
 fig,axes=plt.subplots(1,2,figsize=(12,4.7))
 ids=['linear','ridge','tree','forest','bonus']
 for ax,service in zip(axes,['yellow','green']):
  f=one.loc[one.service.eq(service)&one.split.eq('test')&one.model.isin(ids)].sort_values('MAE',ascending=False)
  ax.barh(f.name,f.MAE,color=['#087c72' if m=='bonus' else '#d4a334' for m in f.model]);ax.set_title(service.title());ax.set_xlabel('MAE · lower is better')
  for i,v in enumerate(f.MAE):ax.text(v,i,f' {v:.3f}',va='center',fontsize=9)
  ax.set_xlim(0,max(f.MAE)*1.22);ax.grid(axis='x',alpha=.2)
 savefig('01_one_hour_comparison.png','June2023 · four core models and retained 50/50 ensemble')
 fig,axes=plt.subplots(1,2,figsize=(12,5))
 for ax,service in zip(axes,['yellow','green']):
  f=validation.loc[validation.service.eq(service)].sort_values('gain_vs_50_50_pct')
  ax.barh(f.candidate,f.gain_vs_50_50_pct,color=['#087c72' if x>0 else '#df8872' for x in f.gain_vs_50_50_pct]);ax.axvline(0,color='#333');ax.set_title(service.title());ax.set_xlabel('May MAE reduction vs fixed50 (%)')
 savefig('02_stacking_ablation.png','Learned combinations · May selection results (not June tuning)')
 fig,axes=plt.subplots(1,2,figsize=(13,5))
 for ax,service in zip(axes,['yellow','green']):
  f=multi.loc[multi.service.eq(service)&multi.split.eq('test')&multi.seed.eq(42)]
  for name,g in f.groupby('candidate'):
   g=g.sort_values('horizon');ax.plot(g.horizon,g.MAE,'o-',label=LABELS[name],linewidth=2.5 if name==chosen else 1,alpha=1 if name==chosen else .65)
  g=champion.loc[champion.service.eq(service)&champion.split.eq('test')].sort_values('horizon');ax.plot(g.horizon,g.baseline_MAE,'k--',label='Lag168 baseline');ax.set_title(service.title());ax.set_xticks([1,3,6]);ax.set_xlabel('Forecast horizon (hours)');ax.set_ylabel('MAE');ax.grid(alpha=.2)
 axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1));savefig('03_multihorizon.png','June · same 715 forecast origins × 10 zones for every horizon and model')
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 for ax,service in zip(axes,['yellow','green']):
  f=multi.loc[multi.service.eq(service)&multi.split.eq('test')&multi.candidate.str.startswith('TCN_')]
  for name,g in f.groupby('candidate'):
   agg=g.groupby('horizon').MAE.agg(['mean','min','max']);ax.plot(agg.index,agg['mean'],'o-',label=LABELS[name]);ax.fill_between(agg.index,agg['min'],agg['max'],alpha=.15)
  ax.set_title(service.title());ax.set_xticks([1,3,6]);ax.set_xlabel('Forecast horizon');ax.set_ylabel('MAE');ax.legend(fontsize=7);ax.grid(alpha=.2)
 savefig('04_graph_seed_ablation.png','Temporal/graph ablation · mean and range across seeds42/73')
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,service in zip(axes,['yellow','green']):
  f=active_intervals.loc[active_intervals.service.eq(service)&active_intervals.split.eq('test')].sort_values('nominal');ax.plot([75,95],[75,95],'k--',label='Nominal');ax.plot(f.nominal*100,f.coverage*100,'o-',color='#087c72',label='Observed');ax.set_title(service.title());ax.set_xlabel('Nominal coverage (%)');ax.set_ylabel('Observed coverage (%)');ax.set_xlim(75,95);ax.set_ylim(75,95);ax.grid(alpha=.2);ax.legend()
 savefig('05_interval_coverage.png','One-hour ensemble · empirical coverage in June; past-only336h calibration')
 panels={};names={7:'Astoria',41:'Central Harlem',43:'Central Park',74:'East Harlem North',75:'East Harlem South',82:'Elmhurst',95:'Forest Hills',97:'Fort Greene',132:'JFK Airport',138:'LaGuardia Airport',142:'Lincoln Square East',161:'Midtown Center',162:'Midtown East',166:'Morningside Heights',170:'Murray Hill',186:'Penn Station/Madison Sq West',230:'Times Sq/Theatre District',236:'Upper East Side North',237:'Upper East Side South',244:'Washington Heights South'}
 for service in ['yellow','green']:
  panels[service]={}
  for part in ['validation','test']:
   f=pd.read_parquet(OUT/f'intervals/predictions/{service}_{part}_90.parquet').sort_values(['target_hour','zone_id'])
   original_panel=original['panels'][service][part]
   assert len(f)==len(original_panel['y']);np.testing.assert_array_equal(f.y_true,np.asarray(original_panel['y']))
   panels[service][part]=dict(hours=[t.isoformat() for t in f.target_hour.drop_duplicates()],zones=sorted(map(int,f.zone_id.unique())),actual=f.y_true.tolist(),point=f.y_pred.round(6).tolist(),lower90=f.lower.round(6).tolist(),upper90=f.upper.round(6).tolist())
  f=pd.read_parquet(OUT/f'intervals/predictions/{service}_test_90.parquet');z=sorted(f.zone_id.unique())[0];f=f.loc[f.zone_id.eq(z)].iloc[:72]
  plt.figure(figsize=(12,4));plt.fill_between(np.arange(len(f)),f.lower,f.upper,color='#087c72',alpha=.18,label='90% interval');plt.plot(f.y_true.to_numpy(),color='#24344c',label='Actual');plt.plot(f.y_pred.to_numpy(),color='#087c72',label='Forecast');plt.xlabel('Hours since June1 00:00 (NY)');plt.ylabel('Pickups');plt.legend();savefig(f'06_interval_example_{service}.png',f'{service.title()} · zone {z} · RF–Chronos50/50 one-hour forecast')
 protected=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))['protected_sha256'];after=protect();assert protected==after,'Original model or frozen50 artifact changed'
 decision=dict(point_model=point,point_candidate=selected_stack,point_candidate_adopted=adopt,multi_horizon_model=chosen,multi_horizon_seed=42,interval_window_hours=window,interval_coverages=[.8,.9],title='Dự báo nhu cầu đón taxi đa bước theo khu vực bằng mô hình kết hợp và khoảng dự báo hiệu chỉnh theo thời gian',original_models_unchanged=True,protected_files=len(after),June_is_retrospective=True,map_started=(ROOT/'web/static/map.js').is_file())
 write(FINAL/'adoption.json',decision)
 figures=[dict(file=p.name,title={'01':'So sánh mô hình một giờ','02':'Ensemble có học','03':'Dự báo nhiều giờ','04':'Ảnh hưởng đồ thị và seed','05':'Độ phủ khoảng dự báo'}.get(p.name[:2],'Ví dụ khoảng dự báo')) for p in sorted(FIG.glob('*.png'))]
 payload=dict(selected_multi=chosen,labels=LABELS,interval_window=window,multi=json.loads(multi.to_json(orient='records')),intervals=json.loads(interval.to_json(orient='records')),panels=panels,zone_names=names,figures=figures,decision=decision)
 web=ROOT/'web/static';dest=web/'advanced-figures';dest.mkdir(exist_ok=True)
 for p in FIG.glob('*.png'):shutil.copy2(p,dest/p.name)
 (web/'upgrades-data.js').write_text('window.TAXI_UPGRADES='+json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n',encoding='utf8')
 summary=[f'# Kết quả nâng cấp hệ thống\n\n{decision["title"]}', '\n## Chốt phương án\n\n- Giữ RF–Chronos50/50 cho dự báo một giờ: stacking chọn trên May chưa cải thiện June ở cả hai dịch vụ.\n- Bổ sung dự báo trực tiếp sáu giờ với một cấu hình chung: '+LABELS[chosen]+'.\n- Bổ sung khoảng dự báo80%/90% bằng lỗi đã quan sát trong336 giờ trước đó.\n- Giữ nguyên bốn thuật toán của các thành viên và toàn bộ kết quả đối chứng. Trạng thái ứng dụng map xem web/README.md.', '\n## So sánh một giờ, tháng6\n\n| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |\n|---|---:|---:|---:|---:|']
 for mid in ['linear','ridge','tree','forest','bonus']:
  values=[]
  for s in ['yellow','green']:
   r=one.loc[one.service.eq(s)&one.split.eq('test')&one.model.eq(mid)].iloc[0];values.extend([r.MAE,r.RMSE])
  summary.append('| '+one.loc[one.model.eq(mid),'name'].iloc[0]+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
 summary.append('\n## Đa bước, tháng6\n\nCùng715 thời điểm xuất phát ×10 vùng =7.150 mẫu mỗi đích; 5 giờ cuối tháng bị loại ở mọi mô hình để sáu đích không vượt tháng. Không so điểm này trực tiếp với7.200 mẫu bảng một giờ.\n\n| Dataset | Giờ đích | MAE | RMSE | Giảm MAE so lag168 |\n|---|---:|---:|---:|---:|')
 for _,r in champion.loc[champion.split.eq('test')].sort_values(['service','horizon']).iterrows():summary.append(f'| {r.service} | {r.horizon} | {r.MAE:.4f} | {r.RMSE:.4f} | {r.gain_vs_week_pct:.2f}% |')
 summary.append('\n## Khoảng dự báo tháng6\n\n| Dataset | Danh nghĩa | Độ phủ đo được | Độ rộng TB |\n|---|---:|---:|---:|')
 for _,r in active_intervals.loc[active_intervals.split.eq('test')].iterrows():summary.append(f'| {r.service} | {r.nominal:.0%} | {r.coverage:.2%} | {r.mean_width:.4f} |')
 subgroup=pd.read_csv(OUT/'intervals/subgroup_coverage.csv')
 for service in ['yellow','green']:
  f=subgroup.loc[subgroup.service.eq(service)&subgroup.split.eq('test')&subgroup.dimension.eq('zone_id')&subgroup.nominal.eq(.9)]
  summary.append(f'\nĐộ phủ90% theo từng vùng {service}: từ{f.coverage.min():.2%} tới{f.coverage.max():.2%}; không đồng nhất tuyệt đối giữa các vùng. Chi tiết theo vùng và giờ: intervals/subgroup_coverage.csv.')
 summary.append('\n## Thiết kế và giới hạn\n\nJan–Apr huấn luyện; OOF mở rộng theo thời gian Feb–Apr cho meta; May chọn cấu hình chung theo MAE chuẩn hóa bằng lag168; June đánh giá sau khi khóa. Tất cả dữ liệu đích chỉ nằm trong6 tháng đầu2023. Đầu vào đa vùng chỉ lấy giờ trước thời điểm xuất phát; đồ thị tương quan chỉ học trên train. Các mạng TCN cố định/thích nghi là triển khai nhỏ lấy ý tưởng từ mô hình đồ thị–thời gian, không tự nhận là bản Graph WaveNet chính thức. Mạng có hai seed42/73, không chọn seed theo June.\n\nTháng6 đã được xem nhiều lần trong phát triển trước đó: đây là so sánh hồi cứu, chưa chứng minh tổng quát hóa sang thời gian mới. Chưa loại trừ dữ liệu NYC TLC trùng nguồn pretraining Chronos. Khoảng dự báo báo cáo độ phủ thực nghiệm, không có cam kết độ phủ có điều kiện cho từng giờ. Việc không thắng của một cấu hình không chứng minh cả họ thuật toán kém.\n\nBảng một giờ hiện được xác minh từ predictions, bao gồm Linear mới. Chạy lại checkpoint Linear vẫn cần sklearn1.7.0 riêng; môi trường web sklearn1.8.0 đọc kết quả không cần nạp checkpoint Linear.\n\n## Đối chiếu yêu cầu môn học\n\nHai dataset Yellow/Green, bốn thuật toán đã học, baseline, chia theo thời gian, đánh giá MAE/RMSE và phân tích sai số vẫn được giữ. Điểm cộng có mô hình pretrained, kết hợp dự báo, đa bước và khoảng dự báo. Ứng dụng map demo lịch sử xem web/README.md; chưa có dữ liệu trực tiếp.\n\n## File bàn giao\n\nCSV tổng hợp, biểu đồ PNG, quyết định adoption.json và các bootstrap trong thư mục final. Các checkpoint, dự báo từng vùng–giờ, lựa chọn May, CV và giao thức nằm ở các thư mục cùng cấp. Web tích hợp mục thu gọn “Dự báo nhiều giờ và khoảng dự báo” trong tab So sánh; không thêm menu quy trình/nghiên cứu.\n')
 (FINAL/'KET_QUA_TONG_HOP.md').write_text('\n'.join(summary),encoding='utf8')
 with (FINAL/'KET_QUA_TONG_HOP.md').open('a',encoding='utf8') as file:
  file.write('\n## Bổ sung sau rà soát toàn hệ thống\n\nLinear/Ridge F2 dùng thời tiết giờ đích với giả định có nowcast/forecast; chưa có hồ sơ issue_time chứng minh đầu vào này đã có tại origin. Bảng tối ưu không bảo đảm cùng tập thông tin khả dụng; bảng cơ bản F1 là đối chiếu cùng đầu vào lịch sử. Hai CSV nguồn F2 hiện còn thiếu nên chưa tái tạo được từ nguồn, dù parquet và dự báo đã đầy đủ. Môi trường Linear1.7 chưa được nghiệm thu replay. Chi tiết tại RA_SOAT_HE_THONG.md ở gốc repo.\n')
 write(FINAL/'manifest.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
 print('FINALIZED',decision,flush=True)

if __name__=='__main__':main()

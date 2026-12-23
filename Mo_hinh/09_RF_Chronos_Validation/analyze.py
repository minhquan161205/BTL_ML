"""Descriptive robustness, error algebra, locked calibration, paired block CIs."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from ensemble import *
from run_replay import references,OUT,HERE
from weight_learning import fit_common_weight,objective
sys.path.insert(0,str(ROOT/'Mo_hinh/07_Strong_Models'))
from run_strong_benchmark import load,ev

def score(y,p):return ev.regression_metrics(y,p)
def main():
 protocol=read(OUT/'protocol.json');assert protocol['status']=='completed'
 out=OUT/'analysis';out.mkdir(exist_ok=False)
 tables={};allmetrics=[];decomp=[];groups=[];weights=[]
 for s in ['yellow','green']:
  cv=[]
  for fold,month in [(1,2),(2,3),(3,4)]:
   t=pd.read_parquet(OUT/'predictions'/f'{s}_fold{fold}.parquet');tables[s,month]=t;cv.append(t)
  t=references(s,('validation',)).copy().reset_index(drop=True)
  t['lag_168']=load(s,'validation')[0].lag_168.to_numpy();tables[s,5]=t
 # Learned variants are frozen before this script opens any June tables.
 oof={s:pd.concat([tables[s,m] for m in [2,3,4]],ignore_index=True) for s in ['yellow','green']}
 may={s:tables[s,5] for s in ['yellow','green']}
 woof=fit_common_weight(oof);wmay=fit_common_weight(may)
 locked=dict(OOF_weight=woof,May_weight=wmay,primary_weight=.5,common_both_services=True,
  fitted_on={'OOF':'Feb-Apr temporal out-of-fold predictions','May':'May only'},
  objective='service-balanced MAE normalized by lag168 MAE',June_labels_used_to_fit=False,
  note='Exact empirical weighted-median optima, conditional on fixed components; no guarantee for future observations. Primary50/50 unchanged.')
 write(out/'locked_weights.json',locked)
 for s in ['yellow','green']:
  t=references(s,('test',)).copy().reset_index(drop=True)
  t['lag_168']=load(s,'test')[0].lag_168.to_numpy();tables[s,6]=t
 for (s,month),t in tables.items():
  d=identities(t.y_true,t.RF,t.Chronos);decomp.append(dict(service=s,month=month,**d))
  for name,col in [('RF','RF'),('Chronos','Chronos'),('fixed50_50','ensemble')]:
   allmetrics.append(dict(service=s,month=month,model=name,**score(t.y_true,t[col])))
  local=t.target_hour.dt.tz_convert(TZ)
  dimensions={'zone':t.zone_id.astype(str),'day':local.dt.strftime('%Y-%m-%d'),
   'week_in_month':((local.dt.day-1)//7+1).astype(str),
   'hour_block':pd.cut(local.dt.hour,[-1,5,11,17,23],labels=['00-05','06-11','12-17','18-23']).astype(str),
   'weekend':(local.dt.dayofweek>=5).map({True:'weekend',False:'weekday'})}
  for dim,labels in dimensions.items():
   for label,idx in labels.groupby(labels).groups.items():
    f=t.loc[idx];row=dict(service=s,month=month,dimension=dim,group=str(label),n=len(f))
    for name,col in [('RF','RF'),('Chronos','Chronos'),('ensemble','ensemble')]:
     met=score(f.y_true,f[col]);row[name+'_MAE']=met['MAE'];row[name+'_RMSE']=met['RMSE']
    row['MAE_reduction_vs_RF_pct']=100*(1-row['ensemble_MAE']/row['RF_MAE']) if row['RF_MAE'] else np.nan
    row['MAE_reduction_vs_Chronos_pct']=100*(1-row['ensemble_MAE']/row['Chronos_MAE']) if row['Chronos_MAE'] else np.nan
    row['beats_both_MAE']=row['ensemble_MAE']<min(row['RF_MAE'],row['Chronos_MAE'])
    groups.append(row)
  for w in protocol['weight_sensitivity']:
   weights.append(dict(service=s,month=month,chronos_weight=w,**score(t.y_true,average(t.RF,t.Chronos,w))))
 pd.DataFrame(allmetrics).to_csv(out/'metrics_by_month.csv',index=False)
 pd.DataFrame(decomp).to_csv(out/'error_decomposition.csv',index=False)
 grouped=pd.DataFrame(groups);grouped.to_csv(out/'grouped_metrics.csv',index=False)
 pd.DataFrame(weights).to_csv(out/'weight_sensitivity.csv',index=False)
 summary=grouped.groupby(['service','month','dimension']).agg(groups=('group','count'),groups_beating_both=('beats_both_MAE','sum'),worst_RF_gain_pct=('MAE_reduction_vs_RF_pct','min'),worst_Chronos_gain_pct=('MAE_reduction_vs_Chronos_pct','min')).reset_index()
 summary.to_csv(out/'subgroup_summary.csv',index=False)
 # Calibrate only on past out-of-fold predictions or on May, never on June.
 weighted=[];forward=[]
 for month in [3,4]:
  prior={s:pd.concat([tables[s,m] for m in range(2,month)],ignore_index=True) for s in ['yellow','green']}
  w=fit_common_weight(prior)
  for s in ['yellow','green']:
   t=tables[s,month];forward.append(dict(service=s,month=month,trained_on_months=list(range(2,month)),chronos_weight=w,**score(t.y_true,average(t.RF,t.Chronos,w))))
 for label,w in [('OOF_calibrated',woof),('May_calibrated',wmay)]:
  for s in ['yellow','green']:
   for month in [5,6]:
    t=tables[s,month];weighted.append(dict(service=s,month=month,model=label,chronos_weight=w,**score(t.y_true,average(t.RF,t.Chronos,w))))
 pd.DataFrame(weighted).to_csv(out/'calibrated_weight_metrics.csv',index=False)
 pd.DataFrame(forward).to_csv(out/'past_only_weight_transfer.csv',index=False)
 checks=dict(status='passed',fixed_weight=.5,empirical_MAE_optimum_checked=True,
  OOF_objective_at_half=objective(oof,.5),OOF_objective_at_fitted=objective(oof,woof),
  May_objective_at_half=objective(may,.5),May_objective_at_fitted=objective(may,wmay))
 write(out/'weight_optimum_check.json',checks)
 bootstrap(tables,out)
 figures(tables,grouped,out)
 print('ANALYSIS DONE. Locked common weights:',locked,flush=True)
 print(summary[(summary.month==6)&summary.dimension.isin(['day','zone','week_in_month'])].to_string(index=False),flush=True)

def bootstrap(tables,out):
 rows=[];rng=np.random.default_rng(20261222);n=30;reps=5000
 for block in [1,3,7]:
  starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
  idx=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
  for s in ['yellow','green']:
   t=tables[s,6];f=pd.DataFrame(dict(day=t.target_hour.dt.tz_convert(TZ).dt.date))
   for name in ['RF','Chronos','ensemble']:
    f[name]=np.abs(t[name].to_numpy()-t.y_true.to_numpy())
   assert f.groupby('day').size().eq(240).all()
   daily=f.groupby('day')[['RF','Chronos','ensemble']].mean()
   for reference in ['RF','Chronos']:
    gains=100*(1-daily.ensemble.to_numpy()[idx].mean(1)/daily[reference].to_numpy()[idx].mean(1))
    low,high=np.quantile(gains,[.025,.975]);blo,bhi=np.quantile(gains,[.00625,.99375])
    rows.append(dict(service=s,reference=reference,block_days=block,resamples=reps,
     observed_MAE_reduction_pct=100*(1-daily.ensemble.mean()/daily[reference].mean()),
     interval95_low=float(low),interval95_high=float(high),
     four_contrast_Bonferroni_style_interval98_75_low=float(blo),four_contrast_Bonferroni_style_interval98_75_high=float(bhi),
     interpretation='Exploratory paired circular day-block percentile intervals, preserving zones and shared day draws across services.98.75% is a Bonferroni-style four-comparison sensitivity, not a finite-sample confidence guarantee or correction for repeated model selection.'))
 pd.DataFrame(rows).to_csv(out/'paired_block_intervals.csv',index=False)

def figures(tables,grouped,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 for ax,s in zip(axes,['yellow','green']):
  months=np.arange(5)
  for j,(label,col,color) in enumerate([('RF','RF','#c88c1c'),('Chronos','Chronos','#657db3'),('50/50','ensemble','#0c938b')]):
   values=[score(tables[s,m].y_true,tables[s,m][col])['MAE'] for m in [2,3,4,5,6]]
   ax.bar(months+(j-1)*.24,values,width=.24,label=label,color=color)
  ax.set_xticks(months,['Feb','Mar','Apr','May','Jun']);ax.axvline(2.5,color='#aaa',linestyle='--')
  ax.set_title(s.title());ax.set_ylabel('MAE (lower is better)');ax.legend()
 fig.suptitle('Fixed50/50 recipe: retrospective expanding RF backtests then existing May/June')
 for ext in ['png','svg']:fig.savefig(out/f'monthly_comparison.{ext}',dpi=180)
 plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 grid=np.linspace(0,1,101)
 for ax,s in zip(axes,['yellow','green']):
  for month,label in [(5,'May (calibration)'),(6,'June (already examined)')]:
   t=tables[s,month];ax.plot(grid,[score(t.y_true,average(t.RF,t.Chronos,float(w)))['MAE'] for w in grid],label=label)
  ax.axvline(.5,color='#777',linestyle='--',label='Preserved50/50');ax.set_title(s.title());ax.set_xlabel('Chronos weight');ax.set_ylabel('MAE');ax.legend()
 for ext in ['png','svg']:fig.savefig(out/f'weight_sensitivity.{ext}',dpi=180)
 plt.close(fig)
 # All zones, including the ones where the combination loses.
 fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
 for ax,s in zip(axes,['yellow','green']):
  r=grouped[(grouped.service==s)&(grouped.month==6)&(grouped.dimension=='zone')].sort_values('group')
  ax.barh(r['group'],r.MAE_reduction_vs_RF_pct,color=['#0c938b' if v>=0 else '#c65b58' for v in r.MAE_reduction_vs_RF_pct])
  ax.axvline(0,color='#555');ax.set_title(s.title()+' - all10 zones');ax.set_xlabel('June MAE reduction vs RF (%)')
 for ext in ['png','svg']:fig.savefig(out/f'zone_gains.{ext}',dpi=180)
 plt.close(fig)

if __name__=='__main__':main()

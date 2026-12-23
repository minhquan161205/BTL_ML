"""Predeclared two-model blends: choose on May only, then evaluate June once.

No fitting. Uses already locked per-family candidates. Does not alter models.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from verify_and_summarize import ROOT,OLD,STRONG,CHRONOS,load,ev,read,write

OUT=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222'


def table(service,name,part,families):
    if name=='Random Forest V2':
        base=ROOT/'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua'
        if part=='validation':
            files=list((base/service.capitalize()).glob('*/validation_predictions.parquet'));assert len(files)==1
            path=files[0]
        else:path=base/'Test_thang_6'/f'{service}_test.parquet'
    elif name=='Chronos-3 Mini':
        if part=='validation':
            choice=read(CHRONOS/'selected_configuration.json')
            path=CHRONOS/f'{service}_validation_{choice["context"]}_{choice["grouping"]}.parquet'
        else:path=CHRONOS/f'{service}_test.parquet'
    elif name=='Custom_BatchEnsemble':
        path=OLD/'predictions'/f'{service}_Seasonal_BatchEnsemble_MLP_{part}.parquet'
    else:path=STRONG/'predictions'/f'{service}_{families[name]}_{part}.parquet'
    t=pd.read_parquet(path).sort_values(['target_hour','zone_id']).reset_index(drop=True)
    _,y,k=load(service,part)
    pd.testing.assert_frame_equal(t[['target_hour','zone_id']],k[['target_hour','zone_id']],check_dtype=False)
    np.testing.assert_array_equal(t.y_true,y.to_numpy())
    # Blend exactly the point forecasts that were scored, not rounded values.
    return t


def main():
    assert read(STRONG/'manifest.json')['status']=='completed'
    assert read(CHRONOS/'manifest.json')['status']=='completed'
    OUT.mkdir(parents=True,exist_ok=False);(OUT/'predictions').mkdir()
    families=read(STRONG/'family_winners.json')['models']
    members=list(families)+['Chronos-3 Mini','Custom_BatchEnsemble']
    protocol=dict(candidates=18,alternatives=members,alternative_weights=[.25,.5,.75],
        fixed_member='Random Forest V2',selection_split='May only',same_weights_both_services=True,
        no_new_fit=True,selection_metric='mean normalized MAE across both services',
        not_a_new_2026_architecture=True,production_replaced=False)
    write(OUT/'protocol.json',protocol)
    may={s:{n:table(s,n,'validation',families) for n in ['Random Forest V2',*members]} for s in ['yellow','green']}
    rows=[]
    for alternative in members:
        for weight in protocol['alternative_weights']:
            for service in ['yellow','green']:
                _,y,k=load(service,'validation');X,_,_=load(service,'validation')
                a,b=may[service]['Random Forest V2'],may[service][alternative]
                pred=(1-weight)*a.y_pred.to_numpy()+weight*b.y_pred.to_numpy()
                stats=ev.regression_metrics(y,pred)
                rows.append(dict(service=service,alternative=alternative,weight=weight,
                    candidate=f'RF_plus_{alternative}_w{weight}',split='validation',
                    normalized_MAE=stats['MAE']/ev.count_mae(y,X.lag_168),**stats))
    search=pd.DataFrame(rows);search.to_csv(OUT/'validation_search.csv',index=False)
    ranking=search.groupby(['candidate','alternative','weight']).normalized_MAE.mean().reset_index().sort_values(['normalized_MAE','candidate'])
    chosen=ranking.iloc[0]
    selection=dict(candidate=chosen.candidate,alternative=chosen.alternative,
        alternative_weight=float(chosen.weight),forest_weight=float(1-chosen.weight),
        selected_on='May only',normalized_MAE=float(chosen.normalized_MAE))
    write(OUT/'selected_configuration.json',selection)  # No June inputs read above this line.
    result=[]
    for service in ['yellow','green']:
        for part in ['validation','test']:
            a=table(service,'Random Forest V2',part,families)
            b=table(service,chosen.alternative,part,families)
            pred=(1-chosen.weight)*a.y_pred.to_numpy()+chosen.weight*b.y_pred.to_numpy()
            _,y,k=load(service,part)
            t=ev.make_prediction_table(k,y,pred,chosen.candidate,part,'blend_locked_on_May')
            t.to_parquet(OUT/'predictions'/f'{service}_{part}.parquet',index=False)
            result.append(dict(service=service,split=part,model=chosen.candidate,verification='reproduced_from_saved_locked_members',**ev.regression_metrics(y,pred)))
    pd.DataFrame(result).to_csv(OUT/'comparison.csv',index=False)
    write(OUT/'manifest.json',dict(status='completed',protocol=protocol,selection=selection,
        note='June has been viewed in previous research rounds; do not claim a pristine holdout. No weights selected using June.'))
    print('BLEND LOCKED ON MAY:',selection)
    print(pd.DataFrame(result)[['service','split','MAE','RMSE']].to_string(index=False))


if __name__=='__main__':main()

"""Replay every saved May checkpoint and the locked June winner; zero fits."""
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_benchmark import load,ev,ROOT


def main(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='completed'
    for name,sha in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    scores=pd.read_csv(folder/'validation_results.csv')
    cv=pd.read_csv(folder/'cv_results.csv')
    assert len(scores)==18 and len(cv)==54
    selected=json.loads((folder/'selected_configuration.json').read_text(encoding='utf-8'))
    rank=scores.groupby('candidate')[['normalized_MAE','cv_MAE']].mean().reset_index().sort_values(['normalized_MAE','cv_MAE','candidate'])
    assert rank.iloc[0].candidate==selected['candidate']
    results=[]
    for r in scores.to_dict('records'):
        X,y,k=load(r['service'],'validation')
        model=joblib.load(folder/r['model_file']);pred=model.predict(X)
        table=pd.read_parquet(folder/'predictions'/f'{r["service"]}_{r["candidate"]}_validation.parquet')
        np.testing.assert_array_equal(pred,table.y_pred)
        actual=ev.score_prediction_table(table,reference_keys=k.assign(pickup_count=y))
        for key in ['MAE','RMSE']:np.testing.assert_allclose(actual[key],r[key],rtol=1e-12)
        results.append(dict(service=r['service'],candidate=r['candidate'],split='validation',**actual))
    comparison=pd.read_csv(folder/'comparison.csv')
    for service in ['yellow','green']:
        V,_,_=load(service,'validation');T,y,k=load(service,'test')
        name=selected['candidate'];model=joblib.load(folder/'models'/f'{service}_{name}.joblib')
        pred=model.predict(pd.concat([V,T],ignore_index=True))[len(V):]
        table=pd.read_parquet(folder/'predictions'/f'{service}_{name}_test.parquet')
        np.testing.assert_array_equal(pred,table.y_pred)
        actual=ev.score_prediction_table(table,reference_keys=k.assign(pickup_count=y))
        expected=comparison[(comparison.service==service)&(comparison.split=='test')&(comparison.model==name)].iloc[0]
        for key in ['MAE','RMSE']:np.testing.assert_allclose(actual[key],expected[key],rtol=1e-12)
        results.append(dict(service=service,candidate=name,split='test',**actual))
    hashes={f.relative_to(folder).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob('*') if f.is_file() and f.name!='verification.json'}
    receipt=dict(status='passed',models_checked=18,prediction_tables_checked=20,cv_rows=54,fit_calls=0,
                 shared_May_selection_verified=True,artifact_sha256=hashes,results=results)
    (folder/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: 18 May checkpoints, 2 June prediction tables, 54 CV rows, shared selection; zero fits.')


if __name__=='__main__':
    import argparse,torch
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'Ket_qua_20261222')
    args=p.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):main(args.results)

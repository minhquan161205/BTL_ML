"""Reviewable local inference CLI; loads the frozen recipe and verified weights."""
from pathlib import Path
import argparse,json
import pandas as pd
from ensemble import ROOT,read,sha,rf_path,RFChronosForecaster
from threadpoolctl import threadpool_limits

def verify_recipe():
 recipe=read(Path(__file__).resolve().parent/'recipe.json')
 if recipe['chronos_weight']!=.5 or recipe['context_hours']!=672:raise ValueError('Recipe differs from validated50/50 model')
 for s,digest in recipe['rf_sha256'].items():
  if sha(rf_path(s))!=digest:raise ValueError('RF checkpoint differs from validated recipe')
 return recipe

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--service',choices=['yellow','green'],required=True)
 p.add_argument('--history',type=Path,required=True,help='Observed history only, January1 through forecast time minus1h')
 p.add_argument('--origin',required=True,help='Timezone-aware ISO timestamp')
 p.add_argument('--output',type=Path,required=True)
 args=p.parse_args()
 if args.output.exists():p.error('Output already exists')
 verify_recipe()
 with threadpool_limits(limits=4):
  predictor=RFChronosForecaster(args.service)
  result,timing=predictor.forecast(pd.read_parquet(args.history),args.origin)
 args.output.parent.mkdir(parents=True,exist_ok=True)
 result.to_parquet(args.output,index=False)
 print(result.to_string(index=False));print(json.dumps(timing,indent=2))

if __name__=='__main__':main()

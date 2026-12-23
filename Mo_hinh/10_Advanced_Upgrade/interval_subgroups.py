"""Do not hide weak subgroups behind aggregate calibrated coverage."""
from common import *
from run_intervals import summarize

def main():
 rows=[]
 for service in ['yellow','green']:
  for part in ['validation','test']:
   for coverage in [.8,.9]:
    f=pd.read_parquet(OUT/f'intervals/predictions/{service}_{part}_{int(coverage*100)}.parquet')
    f['hour']=f.target_hour.dt.hour
    for dimension in ['zone_id','hour']:
     for value,g in f.groupby(dimension):rows.append(dict(service=service,split=part,dimension=dimension,value=int(value),**summarize(g,coverage)))
 pd.DataFrame(rows).to_csv(OUT/'intervals/subgroup_coverage.csv',index=False)
 print('Saved zone/hour interval subgroups',len(rows))

if __name__=='__main__':main()

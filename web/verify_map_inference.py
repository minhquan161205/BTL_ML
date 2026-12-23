"""Opt-in real CPU inference through HTTP, unchanged frozen policy, no fitting."""
import json,sys,threading,time
from pathlib import Path
from urllib.request import Request,urlopen
sys.path.insert(0,str(Path(__file__).parent))
import map_api
from map_protocol import ROOT,saved_forecast
from server import Handler,ThreadingHTTPServer

def main():
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}';checks=[]
 def get(path):
  with urlopen(base+path,timeout=15) as response:return json.load(response)
 def post(service,refresh=False):
  data=json.dumps(dict(service=service,origin='2023-06-02T18:00:00-04:00',refresh=refresh)).encode()
  with urlopen(Request(base+'/map/forecast',data=data,headers={'Content-Type':'application/json','Origin':base}),timeout=15) as response:return json.load(response)
 try:
  for service in ['yellow','green']:
   started=time.perf_counter();job=post(service,True);tick=time.perf_counter();assert get('/map/meta')['live_data'] is False;latency=time.perf_counter()-tick
   while job['status'] not in ['done','error']:
    if time.perf_counter()-started>140:raise TimeoutError('Map HTTP forecast did not finish')
    time.sleep(.4);job=get('/map/jobs/'+job['id'])
   assert job['status']=='done',job
   result=job['result'];assert result['cached'] is False,'Fresh inference was replaced by a cache hit';saved=saved_forecast(service,result['origin']);expected={(r['horizon'],r['zone_id']):r for r in saved['rows']}
   errors={h:max(abs(r['y_pred']-expected[h,r['zone_id']]['y_pred']) for r in result['rows'] if r['horizon']==h) for h in [1,3,6]}
   assert all(v<.01 for v in errors.values()),errors
   assert all(not any(k in r for k in ['actual','y_true','pickup_count']) for r in result['rows'])
   assert all(r['target_hour']<result['origin'] for r in result['history'])
   again=post(service);assert again['status']=='done' and again['result']['cached'] is True
   assert again['result']['rows']==result['rows']
   record=dict(service=service,rows=len(result['rows']),horizons=[1,3,6],seconds=time.perf_counter()-started,concurrent_metadata_seconds=latency,max_absolute_difference_vs_stored=errors,repeat_cache_identical=True,no_target_labels_returned=True,last_observation=result['last_observation'])
   checks.append(record);print(json.dumps(record),flush=True)
  report=dict(status='PASS',origin='2023-06-02T18:00:00-04:00',real_cpu_inference=True,browser_tested=False,new_model_fit_calls=0,checks=checks)
  (ROOT/'web/map_resources/inference_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 finally:server.shutdown();server.server_close();thread.join();map_api.shutdown()

if __name__=='__main__':main()

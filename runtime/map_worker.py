"""Single CPU model worker; JSON-lines protocol, shared Chronos weights, no fitting."""
from pathlib import Path
import contextlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'web'),str(ROOT/'Mo_hinh/10_Advanced_Upgrade')]
OUTPUT=sys.stdout

def main():
 engines={};pipe=None
 for line in sys.stdin:
  try:
   request=json.loads(line);started=time.perf_counter()
   with contextlib.redirect_stdout(sys.stderr):
    from map_protocol import request as parse,history,recent_history,model_version,validate_result,sha
    from forecaster import TaxiForecastSystem,limits
    service,origin=parse(request['service'],request['origin']);limits()
    if service not in engines:
     # Check RF against the frozen trusted snapshot before first model inference.
     from ensemble import rf_path
     expected={'yellow':'bb95d8716ae9e07416cd376ba2123f439adde458de7625c67fda779ba8a5fcf3','green':'b77213e3ec95620a252875931b473f5e6a58e9a4cbc64ab0ac4ffa7aba9f34b8'}
     if sha(rf_path(service))!=expected[service]:raise ValueError('RF checkpoint differs from the frozen model')
     engines[service]=TaxiForecastSystem(service,chronos=pipe);pipe=engines[service].multi.pipe
    prefix=history(service,origin)
    result=engines[service].forecast(prefix,origin)
    if (prefix.target_hour>=origin).any():raise ValueError('Future observation passed to model')
    rows=json.loads(result.drop(columns=['service','origin'],errors='ignore').to_json(orient='records',date_format='iso',double_precision=15))
    # pandas serializes datetimes in UTC: use the canonical local target hour.
    from datetime import timedelta
    for row in rows:row['target_hour']=(origin+timedelta(hours=int(row['horizon'])-1)).isoformat()
    import hashlib
    digest=hashlib.sha256(prefix.to_csv(index=False).encode('utf8')).hexdigest()
    data=dict(service=service,origin=origin.isoformat(),mode='inference',source='model_inference',model_version=model_version(),rows=rows,history=recent_history(service,origin),history_prefix_sha256=digest,last_observation=prefix.target_hour.max().isoformat(),inference_seconds=time.perf_counter()-started,cached=False)
    validate_result(data,service,origin,'inference')
   response=dict(id=request['id'],ok=True,result=data)
  except Exception as error:
   traceback.print_exc(file=sys.stderr);response=dict(id=locals().get('request',{}).get('id'),ok=False,error=str(error))
  OUTPUT.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+'\n');OUTPUT.flush()

if __name__=='__main__':main()

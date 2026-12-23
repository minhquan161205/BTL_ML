"""Nonblocking map jobs and a lazily launched, shared CPU inference worker."""
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import atexit,copy,json,os,queue,subprocess,sys,threading,time,uuid
from map_protocol import ROOT,MapError,request,cache_key,model_version,validate_result,saved_forecast,zones

CACHE=ROOT/'outputs/map_cache';LOG=ROOT/'outputs/map_runtime'

class Worker:
 def __init__(self):self.process=None;self.messages=None;self.log=None
 def start(self):
  if self.process is not None and self.process.poll() is None:return
  LOG.mkdir(parents=True,exist_ok=True);self.log=(LOG/'worker.log').open('a',encoding='utf8')
  python=os.environ.get('TAXI_INFERENCE_PYTHON') or getattr(sys,'_base_executable',sys.executable)
  options=dict(cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf8',bufsize=1)
  if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
  self.process=subprocess.Popen([str(python),'-B','-u','-X','utf8',str(ROOT/'runtime/map_worker.py')],**options)
  self.messages=queue.Queue();process=self.process;messages=self.messages
  def read():
   try:
    for line in process.stdout:
     try:messages.put(json.loads(line))
     except json.JSONDecodeError:self.log.write(line);self.log.flush()
   finally:messages.put(dict(ok=False,error='Inference worker stopped'))
  threading.Thread(target=read,daemon=True).start()
 def forecast(self,service,origin):
  self.start();token=uuid.uuid4().hex
  self.process.stdin.write(json.dumps(dict(id=token,service=service,origin=origin.isoformat()))+'\n');self.process.stdin.flush()
  end=time.monotonic()+120
  while time.monotonic()<end:
   try:message=self.messages.get(timeout=max(.1,end-time.monotonic()))
   except queue.Empty:break
   if message.get('id') not in [token,None]:continue
   if not message.get('ok'):raise MapError('Chưa chạy được mô hình. Kiểm tra runtime Python/Torch/Chronos và outputs/map_runtime/worker.log. '+str(message.get('error',''))[:180])
   return message['result']
  self.close();raise MapError('Lần chạy vượt120 giây. Có thể thử lại hoặc chọn kết quả đã lưu.')
 def close(self):
  if self.process is not None and self.process.poll() is None:
   self.process.terminate()
   try:self.process.wait(timeout=4)
   except subprocess.TimeoutExpired:self.process.kill()
  if self.log is not None:self.log.close();self.log=None
  self.process=None

class Jobs:
 def __init__(self,worker=None,cache_dir=CACHE):
  self.worker=worker or Worker();self.directory=Path(cache_dir);self.lock=threading.RLock();self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='taxi-map');self.jobs=OrderedDict();self.pending={}
 def cached(self,key,service,origin):
  file=self.directory/(key+'.json')
  if not file.is_file():return None
  try:
   d=json.loads(file.read_text(encoding='utf8'))
   if d.get('model_version')!=model_version():return None
   validate_result(d,service,origin,'inference');d['cached']=True;return d
  except (OSError,ValueError,TypeError,KeyError):return None
 def start(self,service,origin,refresh=False):
  service,origin=request(service,origin);key=cache_key(service,origin)
  with self.lock:
   if key in self.pending:return self.get(self.pending[key])
   cached=None if refresh else self.cached(key,service,origin)
   if cached is None and sum(j['status'] in ['queued','running'] for j in self.jobs.values())>=6:raise MapError('Đã có nhiều yêu cầu đang chờ. Vui lòng đợi rồi thử lại.')
   token=uuid.uuid4().hex;job=dict(id=token,status='done' if cached else 'queued',service=service,origin=origin.isoformat(),created_at=time.time())
   if cached is not None:job['result']=cached
   self.jobs[token]=job
   while len(self.jobs)>128:
    old=next((k for k,v in self.jobs.items() if v['status'] in ['done','error'] and k!=token),None)
    if old is None:break
    del self.jobs[old]
   if cached is None:
    self.pending[key]=token;self.executor.submit(self.compute,token,key,service,origin)
   return self.get(token)
 def compute(self,token,key,service,origin):
  with self.lock:self.jobs[token]['status']='running'
  try:
   result=self.worker.forecast(service,origin);validate_result(result,service,origin,'inference')
   if result.get('model_version')!=model_version():raise MapError('Phiên bản mô hình thay đổi trong lúc chạy; hãy khởi động lại web.')
   result['cached']=False;result['computed_at']=time.time()
   self.directory.mkdir(parents=True,exist_ok=True);file=self.directory/(key+'.json');temp=file.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8');temp.replace(file)
   with self.lock:self.jobs[token].update(status='done',result=result)
  except Exception as error:
   with self.lock:self.jobs[token].update(status='error',error=str(error))
  finally:
   with self.lock:self.pending.pop(key,None)
 def get(self,token):
  with self.lock:
   if token not in self.jobs:raise KeyError(token)
   return copy.deepcopy(self.jobs[token])
 def close(self):self.worker.close();self.executor.shutdown(wait=False,cancel_futures=True)

_jobs=Jobs()
def start(body):
 if not isinstance(body,dict) or set(body)-{'service','origin','refresh'}:raise MapError('Nội dung yêu cầu không hợp lệ.')
 if not isinstance(body.get('refresh',False),bool):raise MapError('Tham số refresh không hợp lệ.')
 return _jobs.start(body.get('service'),body.get('origin'),body.get('refresh',False))
def status(token):return _jobs.get(token)
def shutdown():_jobs.close()
def metadata():
 return dict(services={s:list(zones(s)) for s in ['yellow','green']},date_min='2023-05-01',date_max='2023-06-30',timezone='America/New_York',horizons=[1,3,6],last_day_max_hour=18,forecast_unit='pickup_count_per_zone_per_target_hour',live_data=False,geometry='/map/geometry',inference='CPU RF–Chronos50/50 for h1; Chronos direct6 for h2–h6',geometry_provenance='Converted TLC GeoJSON mirror candidate; source details in map_resources/manifest.json')
atexit.register(shutdown)

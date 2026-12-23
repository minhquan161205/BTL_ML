"""Map scope, geometry, no-future contract, job cache and local HTTP checks."""
import copy,json,sys,tempfile,threading,time,unittest
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).parent))
import map_protocol as p
import map_api
from server import Handler,ThreadingHTTPServer

class Contract(unittest.TestCase):
 def test_saved_all_scopes_and_boundaries(self):
  for service in ['yellow','green']:
   for t in ['2023-05-01T00:00:00-04:00','2023-05-31T18:00:00-04:00','2023-06-02T18:00:00-04:00','2023-06-30T18:00:00-04:00']:
    d=p.saved_forecast(service,t);self.assertEqual(len(d['rows']),60)
    for r in d['rows']:
     self.assertTrue(r['actual']>=0)
     self.assertEqual(r['lower90'] is not None,r['horizon']==1)
    prefix=p.history(service,p.request(service,t)[1]);self.assertTrue((prefix.target_hour<p.request(service,t)[1]).all())
 def test_invalid_requests(self):
  for service,t in [('blue','2023-06-02T18:00:00-04:00'),('yellow','2023-07-01T00:00:00-04:00'),('green','2023-06-30T19:00:00-04:00'),('yellow','2023-06-01T18:30:00-04:00'),('yellow','2023-06-01T18:00:00')]:
   with self.assertRaises(p.MapError):p.request(service,t)
  self.assertEqual(p.request('yellow','2023-06-02T22:00:00Z')[1].hour,18)
 def test_geometry_coverage(self):
  geo=json.loads((p.ROOT/'web/map_resources/city_zones.geojson').read_text())
  self.assertEqual(len(geo['features']),263)
  ids=[f['properties']['zone_id'] for f in geo['features']]
  for service in ['yellow','green']:
   for z in p.zones(service):self.assertEqual(ids.count(z),1)
  self.assertTrue(all(f['geometry']['type'] in ['Polygon','MultiPolygon'] for f in geo['features']))
 def test_daily_chart_uses_real_target_hours(self):
  for service in ['yellow','green']:
   reference=p.saved_forecast(service,'2023-06-15T17:00:00-04:00')
   for h in [1,3,6]:
    day=p.saved_day(service,'2023-06-15',h)
    self.assertEqual(len(day['rows']),240)
    lookup={(r['target_hour'],r['zone_id']):r for r in day['rows']}
    for r in reference['rows']:
     if r['horizon']==h:
      chart=lookup[r['target_hour'],r['zone_id']]
      self.assertEqual(chart['actual'],r['actual']);self.assertAlmostEqual(chart['y_pred'],r['y_pred'])
   first=p.saved_day(service,'2023-05-01',6)
   self.assertTrue(all(r['y_pred'] is None for r in first['rows'][:50]))
  for day,h in [('2023-07-01',1),('2023-06-99',1),('2023-06-15',2)]:
   with self.assertRaises(p.MapError):p.saved_day('yellow',day,h)
 def test_reject_future_actual_and_duplicate_history(self):
  service,t=p.request('yellow','2023-06-02T18:00:00-04:00');d=p.saved_forecast(service,t.isoformat());d['mode']='inference'
  with self.assertRaises(p.MapError):p.validate_result(d,service,t,'inference')
  for r in d['rows']:del r['actual']
  p.validate_result(d,service,t,'inference')
  for mutate in [lambda x:x['history'].__setitem__(0,x['history'][1]),lambda x:x['history'][0].update(target_hour=t.isoformat()),lambda x:x['rows'][10].update(lower90=0,upper90=10000),lambda x:x['rows'][0].update(y_pred=float('nan'))]:
   bad=copy.deepcopy(d);mutate(bad)
   with self.assertRaises(p.MapError):p.validate_result(bad,service,t,'inference')
 def test_job_dedup_and_disk_cache(self):
  class Fake:
   calls=0
   def forecast(self,service,origin):
    self.calls+=1;time.sleep(.1);d=p.saved_forecast(service,origin.isoformat());d.update(mode='inference',source='model_inference')
    for r in d['rows']:del r['actual']
    return d
   def close(self):pass
  with tempfile.TemporaryDirectory() as folder:
   fake=Fake();jobs=map_api.Jobs(fake,folder)
   try:
    a=jobs.start('green','2023-06-02T18:00:00-04:00');b=jobs.start('green','2023-06-02T18:00:00-04:00');self.assertEqual(a['id'],b['id'])
    end=time.monotonic()+5
    while jobs.get(a['id'])['status'] not in ['done','error'] and time.monotonic()<end:time.sleep(.02)
    result=jobs.get(a['id']);self.assertEqual(result['status'],'done',result)
    cached=jobs.start('green','2023-06-02T18:00:00-04:00');self.assertTrue(cached['result']['cached']);self.assertEqual(fake.calls,1)
    other=jobs.start('green','2023-06-02T19:00:00-04:00');self.assertNotEqual(other['id'],a['id'])
    while jobs.get(other['id'])['status'] not in ['done','error']:time.sleep(.02)
   finally:jobs.close()

class HTTP(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start();cls.base=f'http://127.0.0.1:{cls.server.server_port}'
 @classmethod
 def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
 def test_assets_and_saved_routes(self):
  for path in ['/','/map.js','/map.css','/map/meta','/map/geometry']:
   with urlopen(self.base+path) as r:self.assertEqual(r.status,200);self.assertGreater(len(r.read()),50)
  from urllib.parse import urlencode
  for s in ['yellow','green']:
   q=urlencode(dict(service=s,origin='2023-06-02T18:00:00-04:00'))
   with urlopen(self.base+'/map/saved?'+q) as r:self.assertEqual(len(json.load(r)['rows']),60)
   with urlopen(self.base+f'/map/day?service={s}&date=2023-06-15&horizon=3') as r:
    self.assertIn('https://tile.openstreetmap.org',r.headers['Content-Security-Policy']);self.assertEqual(len(json.load(r)['rows']),240)
 def test_invalid_http(self):
  for path,code in [('/map/jobs/missing',404),('/map/saved?service=yellow&origin=oops',422),('/map/none',404)]:
   with self.assertRaises(HTTPError) as error:urlopen(self.base+path)
   self.assertEqual(error.exception.code,code)
   error.exception.close()
  for headers,body,code in [({'Content-Type':'application/json'},b'{}',403),({'Content-Type':'text/csv','Origin':self.base},b'{}',400),({'Content-Type':'application/json','Origin':self.base},b'{"service":"blue","origin":"bad"}',422)]:
   with self.assertRaises(HTTPError) as error:urlopen(Request(self.base+'/map/forecast',data=body,headers=headers))
   self.assertEqual(error.exception.code,code)
   error.exception.close()

if __name__=='__main__':unittest.main()

"""Serve the real dashboard on an ephemeral local port and inspect supported assets."""
from pathlib import Path
import json,threading,urllib.request
import urllib.error
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from server import Handler

def main():
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
 base=f'http://127.0.0.1:{server.server_port}';results=[]
 try:
  assets=['/','/upgrades.js','/upgrades.css','/upgrades-data.js','/comparison.js','/comparison-data.js']
  assets.extend('/advanced-figures/'+p.name for p in (Path(__file__).parent/'static/advanced-figures').glob('*.png'))
  for url in assets:
   with urllib.request.urlopen(base+url,timeout=15) as response:
    data=response.read();assert response.status==200 and len(data)>100;results.append(dict(asset=url,bytes=len(data),content_type=response.headers['Content-Type']))
  for service in ['yellow','green']:
   for month in [5,6]:
    with urllib.request.urlopen(base+f'/api/{service}/{month}',timeout=30) as response:assert len(json.load(response)['actual'])==(7440 if month==5 else 7200)
  # Missing bundled assets must return a usable error, not break the connection.
  with patch('server.STATIC',Path(__file__).parent/'__missing_static_audit_only__'):
   try:urllib.request.urlopen(base+'/style.css',timeout=10)
   except urllib.error.HTTPError as error:assert error.code==404 and 'error' in json.load(error)
   else:raise AssertionError('Missing asset did not return404')
 finally:server.shutdown();server.server_close()
 out=Path(__file__).resolve().parents[1]/'Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223/final/http_verification.json'
 out.write_text(json.dumps(dict(status='PASS',assets=results,legacy_RF_api_scopes=4,missing_asset_returns404=True,browser_tested=False),indent=2),encoding='utf8')
 print('HTTP PASS',len(results),'assets and4 legacy RF API scopes')

if __name__=='__main__':main()

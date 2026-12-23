"""Attach only completed, verified-result payloads to the existing TaxiScope form."""
from common import *

def main():
 web=ROOT/'web';static=web/'static'
 assert (static/'upgrades-data.js').exists() and (OUT/'final/adoption.json').exists()
 index=static/'index.html';text=index.read_text(encoding='utf8')
 if '/upgrades.css' not in text:text=text.replace('  <script src="/comparison-data.js','  <link rel="stylesheet" href="/upgrades.css?v=advanced-results-v1">\n  <script src="/comparison-data.js',1)
 if '/upgrades-data.js' not in text:text=text.replace('  <script src="/comparison.js','  <script src="/upgrades-data.js?v=advanced-results-v1" defer></script>\n  <script src="/upgrades.js?v=advanced-results-v1" defer></script>\n  <script src="/comparison.js',1)
 text=text.replace('overview-all-v1','advanced-results-v1');index.write_text(text,encoding='utf8')
 comparison=static/'comparison.js';text=comparison.read_text(encoding='utf8')
 if 'function coreHtml(state)' not in text:
  assert text.count('function html(state)')==1
  text=text.replace('function html(state)','function coreHtml(state)',1)
  text=text.replace('  function figuresFor(id)',"  function html(state){return coreHtml(state)+(state.compareVariant!=='basic'&&window.TaxiUpgrades?window.TaxiUpgrades.html(state):'');}\n  function figuresFor(id)",1)
 comparison.write_text(text,encoding='utf8')
 server=web/'server.py';text=server.read_text(encoding='utf8')
 if '("upgrades.js", "text/javascript")' not in text:
  text=text.replace('("comparison.js", "text/javascript"),','("upgrades.js", "text/javascript"), ("upgrades-data.js", "text/javascript"),\n                   ("upgrades.css", "text/css"), ("comparison.js", "text/javascript"),',1)
 if "STATIC / 'advanced-figures'" not in text:
  text=text.replace('SCOPES =',"for asset in (STATIC / 'advanced-figures').glob('*.png'):\n    if asset.is_file():\n        ASSETS['/advanced-figures/' + asset.name] = ('advanced-figures/' + asset.name, 'image/png')\nSCOPES =",1)
 server.write_text(text,encoding='utf8')
 print('Integrated completed multi-horizon and calibrated-interval results into existing comparison tab')

if __name__=='__main__':main()

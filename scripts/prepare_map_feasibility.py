"""Inspect actual candidate taxi-zone geometry; no map UI or new model evaluation."""
from pathlib import Path
import hashlib,json,math
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'web/map_resources'

def main():
 data=json.loads((OUT/'selected_zones_candidate.geojson').read_text(encoding='utf8'));meta=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
 features=data['features'];ids=[f['properties']['zone_id'] for f in features];assert len(ids)==len(set(ids))==20
 coordinates=[]
 for feature in features:
  geom=feature['geometry'];assert geom['type'] in ['Polygon','MultiPolygon']
  polys=[geom['coordinates']] if geom['type']=='Polygon' else geom['coordinates']
  for polygon in polys:
   for ring in polygon:
    a=np.asarray(ring,float);assert len(a)>=4 and np.isfinite(a).all() and np.allclose(a[0],a[-1]);coordinates.extend(a.tolist())
 xy=np.array(coordinates);assert ((xy[:,0]>-75)&(xy[:,0]<-73)&(xy[:,1]>40)&(xy[:,1]<42)).all()
 coverage={}
 for service in ['yellow','green']:
  selected=sorted(map(int,pd.read_csv(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_zones.csv').zone_id))
  assert selected==meta['services'][service] and set(selected).issubset(ids)
  coverage[service]=dict(requested=10,matched=10,missing=[],ids=selected)
 report=dict(status='feasible_for_historical_demo',geometry_source_status='Converted TLC mirror candidate; original official ZIP download is pending network availability',coverage=coverage,total_selected_unique_zones=20,coordinates='WGS84 longitude/latitude; numeric range and closed rings checked, not a full geometry/topology audit',bounds=xy.min(0).tolist()+xy.max(0).tolist(),geometry_sha256=hashlib.sha256((OUT/'selected_zones_candidate.geojson').read_bytes()).hexdigest(),ui_built=False,live_data=False,full_verification_deferred=True)
 (OUT/'feasibility.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 fig,axes=plt.subplots(1,2,figsize=(12,6))
 for ax,service,color in zip(axes,['yellow','green'],['#d49b2d','#087c72']):
  wanted=set(meta['services'][service]);selected=[]
  for f in features:
   geom=f['geometry'];polys=[geom['coordinates']] if geom['type']=='Polygon' else geom['coordinates']
   for polygon in polys:
    a=np.asarray(polygon[0]);ax.add_patch(Polygon(a,facecolor=color if f['properties']['zone_id'] in wanted else '#e5e7eb',edgecolor='#5f6b7a',linewidth=.45,alpha=.8))
    if f['properties']['zone_id'] in wanted:selected.extend(a.tolist())
   if f['properties']['zone_id'] in wanted:
    a=np.concatenate([np.asarray(p[0]) for p in polys]);ax.text(*a.mean(0),str(f['properties']['zone_id']),fontsize=8,ha='center',va='center',color='#152033',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=.5))
  a=np.array(selected);pad=.035;ax.set_xlim(a[:,0].min()-pad,a[:,0].max()+pad);ax.set_ylim(a[:,1].min()-pad,a[:,1].max()+pad);ax.set_aspect(1/math.cos(math.radians(40.75)));ax.set_title(service.title()+' Taxi:10/10 zone IDs matched');ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');ax.grid(alpha=.12)
 fig.suptitle('Actual taxi-zone polygons for the project · feasibility preview, not forecasts');fig.text(.5,.01,'Converted TLC boundary candidate; labels are zone IDs. No map application has been built.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.025,1,.96]);fig.savefig(OUT/'zone_coverage_preview.png',dpi=150,bbox_inches='tight');plt.close(fig)
 print('Map candidate coverage: Yellow10/10, Green10/10; preview saved; no map UI built')

if __name__=='__main__':main()

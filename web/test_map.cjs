// UI components and real geographic coordinates; no claim of browser rendering.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const base=path.join(__dirname,'static'),geo=JSON.parse(fs.readFileSync(path.join(__dirname,'map_resources/city_zones.geojson'),'utf8'));
let checks=0;function check(fn){fn();checks++;}
const make=()=>({innerHTML:'',textContent:'',dataset:{},style:{},disabled:false,classList:{toggle(){}},parentElement:{dataset:{}},setAttribute(k,v){this[k]=v;},removeAttribute(){},addEventListener(){},append(){},remove(){},click(){},showModal(){},close(){},focus(){}});
const store=new Map(),get=id=>{if(!store.has(id))store.set(id,make());return store.get(id);};
const zs={yellow:[132,138,142,161,162,170,186,230,236,237],green:[7,41,43,74,75,82,95,97,166,244]};
const shift=(origin,h)=>new Date(new Date(origin).getTime()+(h-4)*3600000).toISOString().slice(0,19)+'-04:00';
function fixture(service,origin,mode){return {service,origin,mode,rows:[1,2,3,4,5,6].flatMap(h=>zs[service].map((z,i)=>({zone_id:z,horizon:h,target_hour:shift(origin,h-1),y_pred:i*10+Number(shift(origin,h-1).slice(11,13))+1,...(mode==='saved'?{actual:i*10+Number(shift(origin,h-1).slice(11,13))}:{}),model:h===1?'RF_Chronos50_original':'Chronos_direct6',lower90:h===1?0:null,upper90:h===1?500:null}))),history:Array.from({length:24},(_,i)=>zs[service].map((z,j)=>({zone_id:z,target_hour:shift(origin,i-24),pickup_count:j*10+i}))).flat()};}
let requested=[],lastBlob,failForecast=false;
const c={Intl,Date,Math,Map,Set,Blob,URLSearchParams,URL:{createObjectURL(b){lastBlob=b;return 'blob:test';},revokeObjectURL(){}},setTimeout:(fn,ms)=>setTimeout(fn,Math.min(ms,100)),clearTimeout,document:{getElementById:get,querySelector:get,querySelectorAll:()=>[],activeElement:{id:''},body:make(),createElement:make,addEventListener(){}},location:{search:'?view=map&mapMode=saved&mapDate=2023-06-30&mapHour=23&service=yellow'},history:{replaceState(){},pushState(){}},fetch:async(url,options)=>{
 requested.push(url);let d;
 if(url==='/map/geometry')d=geo;
 else if(url==='/map/meta')d={services:zs};
 else if(url.startsWith('/map/saved?')){const q=new URLSearchParams(url.split('?')[1]);d=fixture(q.get('service'),q.get('origin'),'saved');}
 else if(url.startsWith('/map/day?')){const q=new URLSearchParams(url.split('?')[1]);d={rows:Array.from({length:24},(_,h)=>zs[q.get('service')].map((z,i)=>({zone_id:z,target_hour:q.get('date')+`T${String(h).padStart(2,'0')}:00:00-04:00`,actual:i*10+h,y_pred:i*10+h+1}))).flat()};}
 else if(url==='/map/forecast'){const b=JSON.parse(options.body);d=failForecast?{id:'test',status:'error',error:'runtime unavailable'}:{id:'test',status:'done',result:{...fixture(b.service,b.origin,'inference'),inference_seconds:2}};}
 else throw Error('Unexpected request '+url);
 return {ok:true,json:async()=>d};
}};c.window=c;vm.createContext(c);
const settle=()=>new Promise(r=>setTimeout(r,40));
async function main(){
 for(const file of ['comparison-data.js','comparison-core.js','upgrades-data.js','upgrades.js','comparison.js','map.js','app.js'])await vm.runInContext(fs.readFileSync(path.join(base,file),'utf8'),c);
 await settle();
 check(()=>{assert.equal(vm.runInContext('s.mapHour',c),18);assert(get('filters').innerHTML.includes('data-map-service'));assert(get('content').innerHTML.includes('tm-sidebar'));assert.equal(requested.filter(x=>x.startsWith('/api/')).length,0);assert.equal(get('export').disabled,false);});
 check(()=>{for(const f of geo.features){assert(!/NaN|Infinity|undefined/.test(c.TaxiMap.featurePath(f.geometry)));const p=c.TaxiMap.centroid(f.geometry);assert(p.every(Number.isFinite));}const b=c.TaxiMap.bounds(geo.features);assert(b.every(Number.isFinite));assert(b[2]/b[3]>.5&&b[2]/b[3]<2);});
 check(()=>{assert(c.TaxiMap.interval('2023-06-02T18:00:00-04:00',3).startsWith('20:00–21:00'));assert(c.TaxiMap.interval('2023-06-02T18:00:00-04:00',6).startsWith('23:00–00:00'));assert.notEqual(c.TaxiMap.color(null,'yellow'),c.TaxiMap.color(0,'yellow'));assert.equal(c.TaxiMap.color(500,'yellow'),'#f57c0b');});
 check(()=>{const b=c.TaxiMap.bounds(geo.features),tiles=c.TaxiMap.tileSpecs(b,1100);assert(tiles.length>0&&tiles.length<=36);assert(tiles.every(t=>t.url.startsWith('https://tile.openstreetmap.org/')&&t.size>0));const r=c.TaxiMap.project([-73.9,40.75]);assert(tiles.some(t=>r[0]>=t.x&&r[0]<=t.x+t.size&&r[1]>=t.y&&r[1]<=t.y+t.size));});
 for(const service of ['yellow','green'])for(const h of [1,3,6]){
  await vm.runInContext(`change({service:'${service}',mapHorizon:${h}})`,c);await settle();
  check(()=>{assert.equal(get('export').disabled,false);assert(get('tm-map').innerHTML.includes('Tổng dự kiến'));assert(get('tm-detail').innerHTML.includes('Thực tế trong tập đánh giá'));assert(!/NaN|undefined|Infinity/.test(get('tm-map').innerHTML));assert.equal((get('tm-map').innerHTML.match(/data-map-zone=/g)||[]).length,10);assert.equal(get('tm-detail').innerHTML.includes('Khoảng dự báo 90%'),h===1);assert(get('tm-chart').innerHTML.includes('<polyline'));assert(!get('tm-chart').innerHTML.includes('Không tải'));assert(get('tm-map').innerHTML.includes('OpenStreetMap'));});
  c.TaxiMap.exportCSV();const csv=await lastBlob.text();check(()=>{assert.equal(csv.split('\r\n').length,11);assert(csv.includes('"actual"'));assert(csv.includes('"'+service+'"'));});
 }
 const before=requested.filter(u=>u.startsWith('/map/day')).length;
 await vm.runInContext("change({mapMode:'inference'})",c);await settle();check(()=>assert.equal(get('export').disabled,true));await get('map-run').onclick();await settle();
 check(()=>{assert.equal(get('export').disabled,false);assert(get('tm-detail').innerHTML.includes('Chưa quan sát giờ đích'));assert(get('tm-status').textContent.includes('Đã chạy mô hình'));assert(get('tm-chart').innerHTML.includes('không dùng thực tế tương lai'));assert.equal(requested.filter(u=>u.startsWith('/map/day')).length,before);});
 c.TaxiMap.exportCSV();const csv=await lastBlob.text();check(()=>assert(!csv.includes('"actual"')));
 failForecast=true;await get('map-run').onclick();check(()=>{assert.equal(get('export').disabled,true);assert(get('tm-status').textContent.includes('runtime unavailable'));assert.equal(vm.runInContext('s.mapMode',c),'inference');});
 await vm.runInContext("change({view:'compare'})",c);check(()=>assert(get('content').innerHTML.includes('advanced-results')));
 console.log(JSON.stringify({status:'PASS',checks,browser_tested:false,scope:'Reference layout components, real geometry, viewport tiles, archive daily chart, inference no-future chart, services/horizons, CSV and tab navigation'}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});

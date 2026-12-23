// Result integrity and UI behavior with real saved upgrade data; not a browser/layout test.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const base=path.join(__dirname,'static'),nodes=new Map(),events={},blobs=[];
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,{innerHTML:''});return nodes.get(id);},createElement(){return {click(){}};},addEventListener(type,fn){(events[type]??=[]).push(fn);}};
const c={document,Blob,URL:{createObjectURL(b){blobs.push(b);return 'blob:test';},revokeObjectURL(){}},setTimeout(){}};c.window=c;
for(const name of ['comparison-data.js','comparison-core.js','upgrades-data.js','upgrades.js'])vm.runInNewContext(fs.readFileSync(path.join(base,name),'utf8'),c);
let checks=0;function check(fn){fn();checks++;}
async function main(){
 const D=c.TAXI_UPGRADES;
 check(()=>{assert.equal(D.decision.point_model,'RF_Chronos50_original');assert.equal(D.decision.map_started,true);assert.equal(D.selected_multi,D.decision.multi_horizon_model);});
 for(const service of ['yellow','green'])for(const month of [5,6]){
  const split=month===5?'validation':'test',p=D.panels[service][split],ref=c.TAXI_DATA.panels[service][split],html=c.TaxiUpgrades.html({service,month});
  check(()=>{assert(!/NaN|undefined|Infinity/.test(html));assert(html.includes('Giờ thứ 1'));assert(html.includes('Giờ thứ 3'));assert(html.includes('Giờ thứ 6'));assert(html.includes('Khoảng 90%'));assert(html.includes(month===5?'7.390':'7.150'));});
  check(()=>{assert.equal(p.hours.length,month===5?744:720);assert.equal(p.actual.length,p.hours.length*10);assert.equal(JSON.stringify(p.actual),JSON.stringify(ref.y));for(let i=0;i<p.actual.length;i++){assert(Math.abs(p.point[i]-ref.series.bonus[i])<1e-6);assert(Number.isFinite(p.lower90[i])&&p.lower90[i]>=0);assert(p.lower90[i]<=p.point[i]+1e-6&&p.upper90[i]>=p.point[i]-1e-6);}});
  check(()=>{for(const h of [1,3,6]){const row=D.multi.find(r=>r.service===service&&r.split===split&&r.candidate===D.selected_multi&&r.seed===42&&r.horizon===h);assert(row);assert.equal(row.n,month===5?7390:7150);assert(row.MAE>0&&row.baseline_MAE>0);}});
  for(const fn of events.change)fn({target:{id:'up-zone',value:'2'}});
  for(const fn of events.change)fn({target:{id:'up-day',value:'29'}});
  check(()=>{const detail=document.getElementById('up-content').innerHTML;assert(detail.includes('value="2" selected'));assert(detail.includes('value="29" selected'));assert(detail.includes('<polygon'));assert(!/NaN|undefined|Infinity/.test(detail));});
  for(const fn of events.click)fn({target:{closest(){return {hasAttribute(name){return name==='data-up-export';}};}}});
  const csv=await blobs.at(-1).text();check(()=>{assert.equal(csv.split('\r\n').length,25);assert(csv.includes('lower90'));assert(csv.includes(String(p.zones[2])));assert(csv.includes(`2023-${String(month).padStart(2,'0')}-29`));});
 }
 for(const fig of D.figures)check(()=>assert(fs.statSync(path.join(base,'advanced-figures',fig.file)).size>1000));
 for(const service of ['yellow','green'])for(const month of [5,6]){
  const store=new Map(),make=()=>({innerHTML:'',textContent:'',dataset:{},append(){},remove(){},click(){},setAttribute(){},removeAttribute(){},showModal(){},close(){},parentElement:{dataset:{}}});
  const get=id=>{if(!store.has(id))store.set(id,make());return store.get(id);};
  const doc={getElementById:get,querySelector:get,querySelectorAll:()=>[],activeElement:{id:''},createElement:make,body:make(),addEventListener(){}};
  const app={document:doc,Blob,URL:c.URL,URLSearchParams,setTimeout(){},location:{search:`?view=compare&service=${service}&month=${month}`},history:{replaceState(){},pushState(){}},fetch(){throw Error('Results route must use frozen results, not RF-only API');}};app.window=app;vm.createContext(app);
  for(const file of ['comparison-data.js','comparison-core.js','upgrades-data.js','upgrades.js','comparison.js','app.js'])await vm.runInContext(fs.readFileSync(path.join(base,file),'utf8'),app);
  check(()=>{const html=get('content').innerHTML;assert(html.includes('advanced-results'));assert(html.includes('Khoảng 90%'));assert(!/NaN|undefined|Infinity/.test(html));assert.equal(get('export').disabled,false);});
 }
 console.log(JSON.stringify({status:'PASS',checks,browser_tested:false,scope:'All services/months, multi-step metrics, point/interval alignment, zone/day controls, CSV and figures'}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});

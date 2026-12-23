// Node-only component/data tests; no browser or layout validation.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const base=path.join(__dirname,'static'),nodes=new Map(),events={},blobs=[];
function node(){return {innerHTML:'',textContent:'',dataset:{},append(){},remove(){},click(){},showModal(){this.open=true;},close(){this.open=false;}};}
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);},createElement:node,body:node(),addEventListener(type,fn){(events[type]??=[]).push(fn);}};
const context={document,Blob,URL:{createObjectURL(b){blobs.push(b);return 'blob:test';},revokeObjectURL(){}},setTimeout:()=>0};context.window=context;
for(const name of ['comparison-data.js','comparison-core.js','comparison.js'])vm.runInNewContext(fs.readFileSync(path.join(base,name),'utf8'),context);
let state,checks=0;const check=fn=>{fn();checks++;};
context.TaxiComparison.init({getState:()=>state,change:diff=>{state={...state,...diff};},zoneName:z=>'Zone '+z});
const invoke=dataset=>{for(const fn of events.click)fn({target:{closest(){return {dataset,hasAttribute(){return false;}};}}});};
async function main(){
 for(const service of ['yellow','green'])for(const month of [5,6])for(const variant of ['basic','optimized'])for(const measure of ['MAE','RMSE']){
  state={service,month:variant==='basic'?5:month,compareVariant:variant,compareMetric:measure};
  const html=context.TaxiComparison.html(state);
  check(()=>{assert.equal((html.match(/<tr class=/g)||[]).length,variant==='basic'?5:6);assert(!/NaN|undefined|Infinity/.test(html));assert(html.includes('data-mc-model="linear"'));assert.equal(html.includes('data-mc-model="bonus"'),variant!=='basic');});
  context.TaxiComparison.exportCSV(state);
  const csv=await blobs.at(-1).text();check(()=>assert.equal(csv.split('\r\n').length,variant==='basic'?6:7));
  for(const model of variant==='basic'?['linear','ridge','tree','forest']:['linear','ridge','tree','forest','bonus']){
   invoke({mcModel:model});const detail=document.getElementById('mc-body').innerHTML;
   check(()=>{assert(!/undefined|NaN|Infinity/.test(detail));assert(document.getElementById('mc-dialog').open);assert(detail.includes('Biểu đồ cùng kỳ'));assert(!detail.includes('Refit'));assert(detail.includes('class="line-chart"'));});
  }
 }
 state={service:'yellow',month:6,compareVariant:'optimized',compareMetric:'MAE'};
 context.TaxiComparison.html(state);invoke({mcVariant:'basic'});check(()=>{assert.equal(state.month,5);assert.equal(state.compareVariant,'basic');});
 const d=context.TAXI_DATA;
 check(()=>{assert(Math.abs(d.results.find(r=>r.service==='yellow'&&r.split==='test'&&r.model==='linear').MAE-21.08402745620465)<1e-10);assert(Math.abs(d.results.find(r=>r.service==='green'&&r.split==='test'&&r.model==='linear').MAE-1.8003401732449678)<1e-10);assert(Math.abs(d.results.find(r=>r.service==='green'&&r.split==='test'&&r.model==='bonus').MAE-1.703480169980479)<1e-10);});
 for(const service of ['yellow','green'])for(const split of ['validation','test'])check(()=>{const p=d.panels[service][split],r=d.results.find(r=>r.service===service&&r.split===split&&r.model==='linear');assert.equal(p.series.linear.length,p.y.length);const errors=p.series.linear.map((v,i)=>v-p.y[i]);assert(Math.abs(errors.reduce((s,e)=>s+Math.abs(e),0)/errors.length-r.MAE)<6e-7);assert(Math.abs(Math.sqrt(errors.reduce((s,e)=>s+e*e,0)/errors.length)-r.RMSE)<6e-7);});
 // Exercise TaxiScope's actual compare route, including toolbar and event wiring.
 for(const service of ['yellow','green'])for(const variant of ['basic','optimized']){
  const localNodes=new Map();const get=id=>{if(!localNodes.has(id)){const el=node();el.setAttribute=()=>{};el.removeAttribute=()=>{};el.parentElement={dataset:{}};localNodes.set(id,el);}return localNodes.get(id);};
  const doc={getElementById:get,querySelector:get,querySelectorAll:()=>[],activeElement:{id:''},createElement:node,body:node(),addEventListener(){}};
  const c={document:doc,URLSearchParams,location:{search:`?view=compare&service=${service}&month=6&compareVariant=${variant}`},history:{replaceState(){},pushState(){}},Blob,URL:context.URL,setTimeout:()=>0,fetch(){throw new Error('Comparison must not fetch RF-only API');}};c.window=c;
  vm.createContext(c);
  for(const name of ['comparison-data.js','comparison-core.js','comparison.js','app.js'])await vm.runInContext(fs.readFileSync(path.join(base,name),'utf8'),c);
  check(()=>{const html=get('content').innerHTML;assert(html.includes('model-comparison'));assert.equal((html.match(/<tr class=/g)||[]).length,variant==='basic'?5:6);assert(!get('filters').innerHTML.includes('id="mc-period"'));assert(!get('filters').innerHTML.includes('id="mc-zones"'));assert(get('filters').innerHTML.includes('Cả tháng · 10 vùng'));assert.equal(get('month').disabled,variant==='basic');assert.equal(get('export').disabled,false);});
 }
 // Each overview selection must feed its own prediction series into plots/heatmap/export.
 for(const service of ['yellow','green'])for(const month of [5,6])for(const model of ['linear','ridge','tree','forest','bonus']){
  const localNodes=new Map();const get=id=>{if(!localNodes.has(id)){const el=node();el.setAttribute=()=>{};el.removeAttribute=()=>{};el.parentElement={dataset:{}};localNodes.set(id,el);}return localNodes.get(id);};
  const doc={getElementById:get,querySelector:get,querySelectorAll:()=>[],activeElement:{id:''},createElement:node,body:node(),addEventListener(){}};
  const c={document:doc,URLSearchParams,location:{search:`?view=overview&service=${service}&month=${month}&day=0&overviewModel=${model}`},history:{replaceState(){},pushState(){}},Blob,URL:context.URL,setTimeout:()=>0,fetch(){throw new Error('Overview must use the selected model snapshot');}};c.window=c;
  vm.createContext(c);for(const name of ['comparison-data.js','comparison-core.js','comparison.js','app.js'])await vm.runInContext(fs.readFileSync(path.join(base,name),'utf8'),c);
  check(()=>{const html=get('content').innerHTML;assert.equal((html.match(/data-mc-overview=/g)||[]).length,5);assert(!/NaN|undefined|Infinity/.test(html));assert.equal(vm.runInContext('filtered.length',c),month===5?7440:7200);const expected=d.results.find(r=>r.service===service&&r.split===(month===5?'validation':'test')&&r.model===model);assert(Math.abs(vm.runInContext('stats(filtered).mae',c)-expected.MAE)<6e-7);assert.equal(vm.runInContext('modelName',c),context.TaxiComparison.label(model));
    assert.equal(vm.runInContext('series.length',c),month===5?31:30);
    assert.equal(vm.runInContext('ranks.length',c),10);
    assert(vm.runInContext('chartTop>4 && series.some(r=>r.actual>0)',c));
    assert(Math.abs(vm.runInContext('series.reduce((sum,r)=>sum+r.actual,0)-stats(filtered).actual',c))<1e-6);
    assert.equal((html.match(/id="rank-5-/g)||[]).length,5);
    assert(vm.runInContext('series.every(r=>Number.isFinite(r.pred)&&Number.isFinite(r.mae))',c));
    });
 }
 check(()=>{const html=fs.readFileSync(path.join(base,'index.html'),'utf8');assert(!html.includes('id="records"'));assert.equal((html.match(/href="\?view=/g)||[]).length,4);assert.equal(d.gallery.length,28);assert(d.gallery.every(g=>g.generated_result&&g.service&&g.month&&g.variant));});
 console.log(JSON.stringify({status:'PASS',checks,browser_tested:false,scope:'All comparison contexts, model details, basic May lock, CSV and published values'}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});

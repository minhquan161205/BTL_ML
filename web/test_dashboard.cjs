// Actual dashboard scripts with a small form fixture; browser layout is deliberately not claimed.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const base=path.join(__dirname,'static'),nodes=new Map(),blobs=[];let checks=0;const check=fn=>{fn();checks++;};
function node(id=''){const n={id,dataset:{},style:{},value:'',files:[],disabled:false,validity:{valid:true},parentElement:{dataset:{}},classList:{toggle(){},add(){},remove(){}},attrs:{},setAttribute(k,v){this.attrs[k]=String(v);},getAttribute(k){return this.attrs[k];},removeAttribute(k){delete this.attrs[k];},append(){},remove(){},click(){},focus(){},showModal(){this.open=true;},close(){this.open=false;},replaceChildren(){this.innerHTML='';},addEventListener(){}};let html='';Object.defineProperty(n,'innerHTML',{get:()=>html,set:s=>{html=s;for(const m of s.matchAll(/<input\b[^>]*\bid="([^"]+)"[^>]*>/g)){const el=get(m[1]);el.isInput=true;el.value=m[0].match(/\bvalue="([^"]*)"/)?.[1]||'';}}});return n;}
function get(id){if(!nodes.has(id))nodes.set(id,node(id));return nodes.get(id);}
const document={getElementById:get,querySelector:get,querySelectorAll:q=>q==='.planner input'?[...nodes.values()].filter(n=>n.isInput&&/^(available|capacity|share|buffer|cars-\d+)$/.test(n.id)):[],activeElement:{id:''},body:node(),createElement:()=>node(),addEventListener(){}};
const c={document,URLSearchParams,Blob,URL:{createObjectURL(b){blobs.push(b);return 'blob:test';},revokeObjectURL(){}},localStorage:{getItem(){return null;},setItem(){},removeItem(){}},location:{search:'?view=overview&overviewModel=linear'},history:{replaceState(){},pushState(){}},setTimeout:()=>0,fetch:async url=>{const [, ,service,month]=url.split('/'),p=c.TAXI_DATA.panels[service][month==='5'?'validation':'test'];return {ok:true,json:async()=>({actual:p.y,zones:p.zones,days:month==='5'?31:30,predictions:{rf:p.series.forest},baseline:p.series.baseline,sources:{rf:['fixture from published snapshot']}})};}};c.window=c;vm.createContext(c);
const nav=async diff=>{vm.runInContext('change('+JSON.stringify(diff)+')',c);await new Promise(r=>setImmediate(r));};
async function main(){
 for(const file of ['comparison-data.js','comparison-core.js','upgrades-data.js','upgrades.js','comparison.js','dispatch.js','app.js'])await vm.runInContext(fs.readFileSync(path.join(base,file),'utf8'),c);
 for(const service of ['yellow','green'])for(const month of [5,6]){
  for(const model of ['linear','ridge','tree','forest','bonus']){
   await nav({view:'overview',service,month,day:0,zone:0,overviewModel:model,chart:'demand',rank:'actual'});
   check(()=>{assert.equal(vm.runInContext('series.length',c),month===5?31:30);assert(vm.runInContext('chartTop>4&&ranks.length===10',c));assert(!/NaN|Infinity|undefined/.test(get('content').innerHTML));});
   const zone=c.TAXI_DATA.panels[service][month===5?'validation':'test'].zones[0];await nav({day:15,zone,chart:'mae',rank:'wape',base:1});
   check(()=>{assert.equal(vm.runInContext('series.length',c),24);assert.equal(vm.runInContext('filtered.length',c),24);assert(vm.runInContext('ranks.every((r,i,a)=>!i||(r.wape??Infinity)>=(a[i-1].wape??Infinity))',c));assert(get('content').innerHTML.includes('class="baseline"'));});
   get('plot').onkeydown({key:'End',preventDefault(){}});check(()=>assert.equal(get('plot').getAttribute('aria-valuenow'),'23'));
   get('export').onclick();const csv=await blobs.at(-1).text();check(()=>assert.equal(csv.split('\r\n').length,25));
  }
  await nav({view:'plan',mode:'archive',service,month,day:15,hour:18,zone:0});
  check(()=>{assert.equal(vm.runInContext('dispatchRows.length',c),10);assert(vm.runInContext('planResult.zones.reduce((sum,z)=>sum+z.cars,0)===planResult.used',c));assert.equal((get('shiftBars').innerHTML.match(/class="hourBar/g)||[]).length,24);assert(!/NaN|undefined|Infinity/.test(get('summaryPlan').innerHTML));});
  get('available').value='0';vm.runInContext('updatePlan()',c);check(()=>{assert.equal(get('export').disabled,false);assert.equal(vm.runInContext('planResult.used',c),0);});
  get('available').validity.valid=false;vm.runInContext('updatePlan()',c);check(()=>{assert.equal(get('export').disabled,true);assert.equal(vm.runInContext('planResult',c),null);});get('available').validity.valid=true;
  await nav({view:'plan',mode:'upload'});check(()=>{assert(get('content').innerHTML.includes('historyFile'));assert.equal(get('export').disabled,true);});
  await nav({view:'compare'});check(()=>{assert(get('content').innerHTML.includes('model-comparison'));assert.equal(get('export').disabled,false);});
 }
 console.log(JSON.stringify({status:'PASS',checks,browser_tested:false,scope:'Overview daily/hourly aggregation, five models, filters, keyboard plot, CSV, dispatch allocation/invalid form/CSV route and comparison navigation'}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});

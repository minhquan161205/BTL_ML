"use strict";
const $ = id => document.getElementById(id);
const paths = {
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  bars:"M4 20V10h4v10zM11 20V4h4v16zM18 20v-7h3v7z",
  table:"M3 4h18v16H3zM3 9h18M3 14h18M10 9v11",
  database:"M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
  clock:"M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M12 7v5l3 2",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  upload:"M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5",
  close:"M6 6l12 12M6 18 18 6", down:"m6 9 6 6 6-6", left:"m15 6-6 6 6 6", right:"m9 6 6 6-6 6",
  taxi:"M9 3h6v2H9zM5 12l2-5h10l2 5M3 12h18v7H3zM5 19v2m14-2v2M6 15h1m10 0h1",
  calendar:"M3 5h18v16H3zM7 3v4m10-4v4M3 10h18M7 14h2m3 0h2m-7 3h2",
  pin:"M20 10q0 5-8 12Q4 15 4 10a8 8 0 1 1 16 0M9 10a3 3 0 1 1 6 0 3 3 0 1 1-6 0",
  model:"m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  reset:"M4 10a8.5 8.5 0 1 1 1 7M4 4v6h6",
  info:"M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M12 11v5m0-9v.2",
  copy:"M9 9h11v11H9zM5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1",
  print:"M6 9V4h12v5M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2M6 14h12v7H6z",
  swap:"M7 7h11l-3-3m3 3-3 3M17 17H6l3-3m-3 3 3 3",
};
const icon = key => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach(el => el.replaceWith(
  document.createRange().createContextualFragment(icon(el.dataset.icon))));
const names = {
  7:"Astoria",41:"Central Harlem",43:"Central Park",74:"East Harlem North",75:"East Harlem South",
  82:"Elmhurst",95:"Forest Hills",97:"Fort Greene",132:"JFK Airport",138:"LaGuardia Airport",
  142:"Lincoln Square East",161:"Midtown Center",162:"Midtown East",166:"Morningside Heights",
  170:"Murray Hill",186:"Penn Station/Madison Sq West",230:"Times Sq/Theatre District",
  236:"Upper East Side North",237:"Upper East Side South",244:"Washington Heights South"
};
const modelName = "Random Forest V2 – F1";
const views = {overview:"Dự báo nhu cầu taxi",plan:"Điều phối taxi",compare:"So sánh",records:"Bảng dữ liệu"};
const services = {yellow:"Yellow Taxi",green:"Green Taxi"};
const periods = {5:"Tháng 5/2023 (Validation)",6:"Tháng 6/2023 (Test)"};
const rankMeasures = {actual:"Thực tế",pred:"Dự báo",mae:"MAE",wape:"WAPE (%)"};
const heatMeasures = {actual:"Thực tế",pred:"Dự báo",mae:"MAE",bias:"Thừa / Thiếu"};
const recFilters = {all:"Mọi mẫu",under:"Dự báo thiếu",over:"Dự báo thừa",zero:"Thực tế bằng 0"};
const defaults = {service:"yellow",month:6,day:2,zone:0,view:"overview",chart:"demand",base:0,
  rank:"actual",heat:"actual",sort:"time",recFilter:"all",page:1,hour:18,mode:"archive"};
const num = new Intl.NumberFormat("vi-VN", {maximumFractionDigits:2});
const fixed = new Intl.NumberFormat("vi-VN", {minimumFractionDigits:2,maximumFractionDigits:2});
const fmt = n => num.format(n);
const signed = (n, fn=fixed.format) => (n > 0 ? "+" : n < 0 ? "−" : "") + fn(Math.abs(n));
const pad = n => String(n).padStart(2,"0");
const date = d => `${pad(d)}/${pad(s.month)}/2023`;
const range = n => Array.from({length:n},(_,i)=>i);
const safe = str => String(str).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const zoneName = z => names[z] || `Vùng ${z}`;
let s, data, scope, serial=0, rows=[], filtered=[], series=[], ranks=[], chartTop=4, highlightZone=0;
function fromURL() {
  const p = new URLSearchParams(location.search);
  const next = {...defaults};
  const choices = {service:services,month:periods,view:views,rank:rankMeasures,heat:heatMeasures,
    chart:{demand:1,mae:1},sort:{time:1,high:1,error:1},recFilter:recFilters,mode:{archive:1,upload:1}};
  for (const [key,options] of Object.entries(choices)) {
    if (Object.hasOwn(options,p.get(key))) next[key] = key==="month" ? Number(p.get(key)) : p.get(key);
  }
  for (const key of ["day","zone","page","hour","base"]) {
    if (/^\d{1,6}$/.test(p.get(key))) next[key]=Number(p.get(key));
  }
  if(next.hour>23)next.hour=18;
  next.base=next.base?1:0;
  return next;
}
const url = state => "?" + new URLSearchParams(state);
function change(diff) {
  s = {...s,page:1,...diff};
  history.pushState(null,"",url(s));
  render();
}
function select(id,label,options,value,ico="") {
  return `<label class="field ${id}">${ico?icon(ico):""}<span class="sr">${label}</span>
    <select id="${id}" name="${id}" autocomplete="off">${Object.entries(options).map(([k,v])=>
    `<option value="${k}" ${String(value)===k?"selected":""}>${v}</option>`).join("")}</select>${icon("down")}</label>`;
}
function button(id,content,label="",attrs="") {
  return `<button type="button" id="${id}" ${label?`aria-label="${label}" title="${label}"`:""} ${attrs}>${content}</button>`;
}
function trueModelLabel(){
  return `<span class="modelLabel">${icon("model")}${modelName}</span>`;
}
function toolbar() {
  const planning=s.view==="plan";
  const upload=planning && s.mode==="upload";
  $("filters").className=planning?s.mode:"";
  document.querySelector(".subtitle span:first-of-type").textContent=upload?"Giờ New York":"Giờ New York (UTC−4)";
  document.querySelector(".subtitle span:last-child").textContent=planning?
    (upload?"Dự báo một giờ từ CSV bằng Random Forest V2 – F1":"Mô phỏng điều phối một giờ theo dự báo đã lưu"):
    "Dự báo trước 1 giờ trên dữ liệu lịch sử";
  document.querySelector("footer").textContent=upload?
    "Dữ liệu đầu vào do người dùng cung cấp. Mô hình học trên NYC TLC tháng 1–4/2023. Không có dữ liệu trực tiếp.":
    "NYC TLC Trip Record Data / BTL_ML / Kết quả lưu sẵn, không cập nhật trực tiếp";
  document.querySelector("h1").textContent=views[s.view];
  $("export").title=planning?"Xuất phương án điều phối":s.view==="compare"?"Xuất bảng đối chiếu theo vùng hoặc giờ":"Xuất tất cả mẫu theo bộ lọc";
  document.title=views[s.view]+" | TaxiScope";
  for(const key of Object.keys(views)){
    $(key).href=url({...s,view:key,page:1});
    if(key===s.view) $(key).setAttribute("aria-current","page");
    else $(key).removeAttribute("aria-current");
  }
  const days = {0:"Cả tháng"};
  for (let i=1;i<=(s.month===5?31:30);i++) days[i]=date(i);
  if(planning)delete days[0];
  const zones={0:"Tất cả vùng"};
  data?.zones.forEach(z=>zones[z]=`${zoneName(z)} (${z})`);
  const hours=Object.fromEntries(range(24).map(h=>[h,pad(h)+":00"]));
  $("filters").innerHTML=(planning?dispatchMode():"")+select("service","Dịch vụ",services,s.service,"taxi")+
    (upload?"":select("month","Tập dữ liệu",periods,s.month,"calendar")+
    select("day","Ngày",days,s.day,"clock")+
    (planning?select("hour","Giờ cần xe",hours,s.hour,"clock"):select("zone","Vùng đón",zones,s.zone,"pin"))+
    trueModelLabel())+
    button("reset",icon("reset"),"Đặt lại bộ lọc");
  if(!planning)$("zone").disabled=!data;
  $("service").parentElement.dataset.service=s.service;
}
function prepare() {
  // The server verifies and orders the complete hour × zone grid.
  const n=data.zones.length, pred=data.predictions.rf, base=data.baseline;
  rows=[];
  const start=s.day?(s.day-1)*24*n:0, end=s.day?start+24*n:data.actual.length;
  for(let i=start;i<end;i++){
    const t=Math.floor(i/n);
    rows.push({i,day:Math.floor(t/24)+1,hour:t%24,zone:data.zones[i%n],
      a:data.actual[i],p:pred[i],b:base?base[i]:data.actual[i]});
  }
  filtered=rows.filter(r=>!s.zone || r.zone===s.zone);
}
function stats(list) {
  const n=list.length;
  if(!n)return {actual:0,pred:0,base:0,mae:0,rmse:0,baseMae:0,baseRmse:0,bias:0,wape:null,gain:null,r2:null,zeros:0};
  let actual=0,pred=0,base=0,abs=0,sq=0,bAbs=0,bSq=0,zeros=0;
  for(const r of list){
    const err=r.p-r.a, bErr=r.b-r.a;
    actual+=r.a; pred+=r.p; base+=r.b;
    abs+=Math.abs(err); sq+=err*err;
    bAbs+=Math.abs(bErr); bSq+=bErr*bErr;
    if(r.a===0)zeros++;
  }
  const meanA=actual/n;
  let ssTot=0;
  for(const r of list){ const d=r.a-meanA; ssTot+=d*d; }
  const mae=abs/n, baseMae=bAbs/n;
  return {
    actual,pred,base,mae,rmse:Math.sqrt(sq/n),baseMae,baseRmse:Math.sqrt(bSq/n),
    bias:(pred-actual)/n,wape:actual>0?100*abs/actual:null,
    gain:baseMae>0?100*(1-mae/baseMae):null,r2:ssTot>0?1-sq/ssTot:null,zeros
  };
}
const scopeText = () => `${services[s.service]}, ${s.day?date(s.day):periods[s.month]}, ${s.zone?zoneName(s.zone):"10 vùng"}, ${modelName}`;
function note() {
  const zero=filtered.filter(r=>r.a===0).length;
  return `<p class="footnote">${fmt(filtered.length)} mẫu vùng–giờ, gồm ${fmt(zero)} mẫu gán 0 theo giả định nguồn đầy đủ. Mốc đối chiếu là số lượt cùng giờ tuần trước (lag_168).</p>`;
}
function empty(msg) {
  return `<section class="panel empty" role="alert"><h2>Chưa có dữ liệu phù hợp</h2>
    <p>${safe(msg)}</p>${button("retry","Đọc lại dữ liệu")} ${button("clear","Đặt lại bộ lọc")}</section>`;
}
async function render(){
  const ticket=++serial, key=`${s.service}/${s.month}`;
  const focus=document.activeElement.id;
  $("export").disabled=true;
  if(s.view==="plan"){
    if(!s.day || s.day>(s.month===6?30:31))s.day=1;
    if(s.mode==="upload"){
      history.replaceState(null,"",url(s));
      toolbar();
      renderUpload();
      $(focus)?.focus({preventScroll:true});
      return;
    }
  }
  if(scope!==key || !data){
    data=null;
    toolbar();
    $("content").innerHTML='<div class="loading panel">Đang đối chiếu dữ liệu…</div>';
    $("live").textContent="Đang đọc dữ liệu…";
    try {
      const response=await fetch("/api/"+key);
      const result=await response.json();
      if(ticket!==serial)return;
      if(!response.ok) throw new Error(result.error);
      if(!result.actual?.length || result.zones?.length!==10 || result.predictions?.rf?.length!==result.actual.length || !result.sources)
        throw new Error("Tập đã chọn không có đủ bản ghi.");
      data=result; scope=key;
    }catch(e){
      if(ticket!==serial)return;
      $("content").innerHTML=empty(e instanceof TypeError || e instanceof SyntaxError?
        "Không đọc được dữ liệu. Kiểm tra máy chủ Python rồi thử lại.":e.message);
      $("live").textContent="Lỗi đọc dữ liệu";
      $("retry").focus();
      return;
    }
  }
  if(s.day>data.days)s.day=0;
  if(!data.zones.includes(s.zone))s.zone=0;
  prepare();
  const visibleCount = s.view==="records" ? recordRows().length : filtered.length;
  s.page=Math.max(1,Math.min(s.page,Math.max(1,Math.ceil(visibleCount/size))));
  history.replaceState(null,"",url(s));
  toolbar();
  $("content").innerHTML=s.view==="plan"?dispatchPanel():{overview,compare,records}[s.view]()+note();
  $("export").disabled=s.view==="records" && !visibleCount;
  $("live").textContent=scopeText()+", "+fmt(visibleCount)+" mẫu."+(s.view==="records"?" Trang "+s.page:"");
  for(const scroller of document.querySelectorAll(".report .scroll")){
    scroller.tabIndex=0;
    scroller.setAttribute("role","region");
    scroller.setAttribute("aria-label",views[s.view]);
  }
  if(s.view==="overview")bindChart();
  if(s.view==="plan")startPlan();
  if(focus && document.activeElement===document.body){
    const target=$(focus);
    const fallback=focus==="next"?$("prev"):focus==="prev"?$("next"):$("service");
    (target && !target.disabled ? target : fallback)?.focus({preventScroll:true});
  }
}
function points(values,w,h,min=0,max=Math.max(...values)){
  return values.map((v,i)=>[i*w/(values.length-1),h-(v-min)*h/(max-min||1)]);
}
const coords=ps=>ps.map(pair=>pair.join(",")).join(" ");
function spark(key){
  const vals=series.map(r=>r[key]);
  const line=coords(points(vals,94,30,Math.min(...vals)));
  return `<svg class="spark ${key}" aria-hidden="true" viewBox="-2 -3 98 36">
    <polygon points="0,30 ${line} 94,30" fill="currentColor" opacity=".09"/>
    <polyline points="${line}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>`;
}
function overview(){
  const totals=stats(filtered);
  series=range(s.day?24:data.days).map(i=>stats(filtered.filter(r=>s.day?r.hour===i:r.day===i+1)));
  const zoneStats=data.zones.map(z=>({z,...stats(rows.filter(r=>r.zone===z))}));
  ranks=[...zoneStats].sort((a,b)=>(b[s.rank]??-1)-(a[s.rank]??-1));
  const definedR2=zoneStats.filter(r=>r.r2!==null);
  const r2ZoneMean=definedR2.length?definedR2.reduce((acc,r)=>acc+r.r2,0)/definedR2.length:null;
  const labels={actual:"Lượt đón thực tế",pred:"Lượt đón dự báo",mae:"Sai số MAE",rmse:"Sai số RMSE"};
  const meta={
    actual:`${fmt(filtered.length)} mẫu (${fixed.format(100*totals.zeros/filtered.length)}% bằng 0)`+
      (s.day?` ${button("fullMonth","Xem cả tháng","","class=\"inlineLink\"")}`:""),
    pred:`Lệch TB ${signed(totals.bias)}`+(totals.r2!==null?` / R² ${fixed.format(totals.r2)}`:""),
    mae:(totals.gain!==null?`<span class="${totals.gain>=0?"good":"bad"}">${totals.gain>=0?"Giảm":"Tăng"} ${fixed.format(Math.abs(totals.gain))}% vs tuần trước</span>`:"")+
      (totals.wape!==null?` / WAPE ${fixed.format(totals.wape)}%`:""),
    rmse:`Tuần trước ${fixed.format(totals.baseRmse)}`+
      (!s.zone && r2ZoneMean!==null?` / R² TB vùng ${fixed.format(r2ZoneMean)}`:""),
  };
  const summary=Object.entries(labels).map(([k,v])=>`<div class="stat">
    <div>${v}${["mae","rmse"].includes(k)?button("info-"+k,icon("info"),"Cách tính "+k.toUpperCase()):""}</div>
    <div class="row"><strong>${k==="actual"?fmt(totals[k]):fixed.format(totals[k])}</strong>${spark(k)}</div>
    <div class="meta">${meta[k]}</div>
    </div>`).join("");
  return `<section class="panel summary" aria-label="Tổng hợp">${summary}</section>
    <div class="split"><section class="panel chart">${chart()}</section>
    <section class="panel ranking"><div class="row"><h2>Xếp hạng vùng</h2>
      ${select("rank","Xếp theo",rankMeasures,s.rank)}</div>
      <p>${s.rank==="wape"?"Tỷ lệ sai số trên tổng lượt":s.rank==="mae"?"Sai số MAE theo vùng":"Lượt đón"} tại 10 vùng của ${services[s.service]}</p>
      ${rankList(5)}${button("all","Xem cả 10 vùng"+icon("right"))}</section></div>
    ${heatmap()}`;
}
function rankList(count){
  const topVal=ranks[0]?.[s.rank] || 1;
  return `<ol>${ranks.slice(0,count).map((r,i)=>{
    const val=r[s.rank];
    const display=val===null?"—":s.rank==="wape"?fixed.format(val)+"%":fmt(val);
    const tip=`${zoneName(r.z)} (${r.z}): MAE ${fixed.format(r.mae)}`+
      (r.wape!==null?`, WAPE ${fixed.format(r.wape)}%`:"")+
      (r.r2!==null?`, R² ${fixed.format(r.r2)}`:"");
    return `<li><button type="button" data-zone="${r.z}" id="rank-${count}-${r.z}" aria-pressed="${r.z===s.zone}" title="${tip}">
      <span>${i+1}</span><span>${zoneName(r.z)}<i><b style="width:${val!==null?100*Math.max(0,val)/topVal:0}%"></b></i></span>
      <strong>${display}</strong></button></li>`;
  }).join("")}</ol>`;
}
function chart(){
  const demand=s.chart==="demand", showBase=Boolean(s.base), n=series.length;
  const max=Math.max(...series.map(r=>{
    const vals=demand?[r.actual,r.pred]:[r.mae];
    if(showBase)vals.push(demand?r.base:r.baseMae);
    return Math.max(...vals);
  }));
  const unit=10**Math.floor(Math.log10((max||1)/4));
  chartTop=Math.ceil(max/4/unit)*unit*4||4;
  const line=k=>coords(points(series.map(r=>r[k]),800,240,0,chartTop));
  const time=i=>s.day?pad(i)+"h":pad(i+1)+"/"+pad(s.month);
  return `<div class="row chartTitle"><h2>${demand?"Nhu cầu":"Sai số"} theo ${s.day?"giờ":"ngày"}</h2>
    <div class="chartActions">
      ${button("toggleBase","So tuần trước","",`class="toggleBtn" aria-pressed="${showBase}"`)}
      <div class="switch">${button("demand","Lượt đón","",`aria-pressed="${demand}"`)}
      ${button("mae","MAE","",`aria-pressed="${!demand}"`)}</div>
    </div></div>
    <div class="legend">${demand?'<span>Thực tế</span><span>Dự báo RF</span>':'<span>MAE RF (lượt/vùng–giờ)</span>'}${showBase?`<span class="baseLegend">${demand?"Tuần trước (lag_168)":"MAE tuần trước"}</span>`:""}</div>
    <div id="plot" role="slider" tabindex="0" aria-label="Xem từng mốc trên biểu đồ" aria-valuemin="0" aria-valuemax="${n-1}" aria-valuenow="0">
    ${range(5).map(i=>`<div class="gridline" style="top:${i*25}%"><span>${fmt(chartTop*(1-i/4))}</span></div>`).join("")}
    <svg class="graph" aria-hidden="true" viewBox="0 0 800 240" preserveAspectRatio="none">
      <polygon points="0,240 ${line(demand?"actual":"mae")} 800,240"/>
      ${showBase?`<polyline class="baseline" points="${line(demand?"base":"baseMae")}"/>`:""}
      <polyline points="${line(demand?"actual":"mae")}"/>
      ${demand?`<polyline class="forecast" points="${line("pred")}"/>`:""}
    </svg>
    ${range(n).map(i=>(i% (s.day?2:4)===0 && i<n-3)||i===n-1?
      `<span class="tick" style="left:${100*i/(n-1)}%">${time(i)}</span>`:"").join("")}
    <div id="cursor" hidden><i></i><span id="dotMain" class="dot"></span><span id="dotSub" class="dot forecastDot" hidden></span><div id="tip"></div></div></div>`;
}
function bindChart(){
  const plot=$("plot"),cursor=$("cursor"),dotMain=$("dotMain"),dotSub=$("dotSub");
  const demand=s.chart==="demand";
  let current=0;
  function show(i){
    current=Math.max(0,Math.min(series.length-1,i));
    const r=series[current], fraction=current/(series.length-1);
    const label=s.day?pad(current)+":00":date(current+1);
    const diff=r.pred-r.actual;
    const body=`<strong>${label}</strong><br>Thực tế&nbsp; ${fmt(r.actual)}<br>Dự báo RF&nbsp; ${fmt(r.pred)}<br>Chênh lệch&nbsp; ${signed(diff, fmt)}<br>MAE RF&nbsp; ${fixed.format(r.mae)}`+
      (s.base?`<br>${demand?"Tuần trước":"MAE tuần trước"}&nbsp; ${demand?fmt(r.base):fixed.format(r.baseMae)}`:"");
    plot.setAttribute("aria-valuenow",current);
    plot.setAttribute("aria-valuetext",body.replaceAll("<br>",", ").replaceAll("&nbsp;"," ").replace(/<[^>]+>/g,""));
    cursor.hidden=false;
    cursor.style.left=fraction*100+"%";
    const yMain=Math.max(0,Math.min(100,100*(1-(demand?r.actual:r.mae)/chartTop)));
    dotMain.style.top=yMain+"%";
    dotSub.hidden=!demand;
    if(demand)dotSub.style.top=Math.max(0,Math.min(100,100*(1-r.pred/chartTop)))+"%";
    $("tip").classList.toggle("flip",fraction>.5);
    $("tip").innerHTML=body;
  }
  plot.onpointermove=e=>{
    const rect=plot.getBoundingClientRect();
    show(Math.round((e.clientX-rect.left)/rect.width*(series.length-1)));
  };
  plot.onfocus=()=>show(current);
  plot.onpointerdown=plot.onpointermove;
  plot.onpointerleave=plot.onblur=()=>cursor.hidden=true;
  plot.onkeydown=e=>{
    if(e.key==="Escape")cursor.hidden=true;
    const keys={ArrowLeft:current-1,ArrowRight:current+1,ArrowUp:current+1,ArrowDown:current-1,Home:0,End:series.length-1};
    if(Object.hasOwn(keys,e.key)){e.preventDefault();show(keys[e.key]);}
  };
}

function heatmap(){
  const zones=s.zone?[s.zone]:data.zones;
  const grouped=new Map();
  for(const r of filtered){
    const key=r.zone*24+r.hour;
    if(!grouped.has(key)) grouped.set(key,[]);
    grouped.get(key).push(r);
  }
  const isBias=s.heat==="bias";
  const values=zones.map(z=>range(24).map(h=>{
    const list=grouped.get(z*24+h);
    const st=stats(list);
    return isBias?st.bias:st[s.heat]/(s.heat==="mae"?1:list.length);
  }));
  const flat=values.flat();
  const max=isBias?Math.max(...flat.map(Math.abs),1e-6):Math.max(...flat);
  const cellClass=v=>isBias?"d"+Math.max(0,Math.min(6,Math.round(3+3*v/max))):"c"+Math.round(6*v/(max||1));
  const subtitle=isBias?"Độ lệch trung bình (dự báo trừ thực tế; âm là thiếu, dương là thừa)":
    s.heat==="mae"?"Sai số tuyệt đối trung bình":s.day?"Lượt đón từng giờ":"Lượt đón trung bình theo giờ";
  const scaleHtml=isBias?
    `<div class="scale">Thiếu −${fmt(max)} ${range(7).map(i=>`<i class="d${i}"></i>`).join("")} +${fmt(max)} Thừa</div>`:
    `<div class="scale">0 ${range(7).map(i=>`<i class="c${i}"></i>`).join("")} ${fmt(max)}</div>`;
  return `<section class="panel heat"><div class="row"><h2>Phân bố theo vùng và giờ</h2>
    ${select("heat","Đại lượng trên bản đồ nhiệt",heatMeasures,s.heat)}</div>
    <div class="row"><p>${subtitle} trong ${s.day?"ngày "+date(s.day):"tháng "+s.month+"/2023"}. Chọn ô để mở điều phối đúng giờ đó.</p>
    ${scaleHtml}</div>
    <div class="scroll" tabindex="0" role="region" aria-label="Giá trị của 24 giờ theo vùng">
    <table class="matrix"><thead><tr><th scope="col">Vùng đón</th>${range(24).map(h=>`<th scope="col">${pad(h)}h</th>`).join("")}</tr></thead>
    <tbody>${zones.map((z,i)=>`<tr><th scope="row">${button("zone-"+z,zoneName(z),"Lọc vùng "+zoneName(z),`data-zone="${z}"`)}</th>
      ${values[i].map((v,h)=>{
        const txt=isBias?signed(v,fmt):fmt(v);
        const label=`Mở điều phối ${zoneName(z)} lúc ${pad(h)}h (${txt})`;
        return `<td class="${cellClass(v)}"><button type="button" class="cellBtn" data-cell-zone="${z}" data-cell-hour="${h}" aria-label="${label}" title="${zoneName(z)}, ${pad(h)}h: ${txt} — bấm để điều phối">${txt}</button></td>`;
      }).join("")}</tr>`).join("")}</tbody></table>
    </div></section>`;
}
function compareGroups(){
  if(s.zone){
    return range(24).map(h=>({
      scope:"hour",zone_id:s.zone,zone:zoneName(s.zone),hour_ny:h,label:pad(h)+":00",
      ...stats(filtered.filter(r=>r.hour===h))
    }));
  }
  return data.zones.map(z=>({
    scope:"zone",zone_id:z,zone:zoneName(z),hour_ny:"",label:`${zoneName(z)} (${z})`,
    ...stats(filtered.filter(r=>r.zone===z))
  }));
}
function compare(){
  const overall=stats(filtered);
  const groups=compareGroups();
  const maxBias=Math.max(...groups.map(g=>Math.abs(g.bias)),1e-6);
  const biasBar=v=>{
    const pct=Math.min(50,50*Math.abs(v)/maxBias);
    const side=v<0?"neg":"pos";
    return `<span class="biasCell"><span class="biasTrack"><i class="${side}" style="width:${pct}%"></i></span><span class="biasVal">${signed(v)}</span></span>`;
  };
  return `<section class="panel scores report">
      <div class="row"><h2>Đối chiếu dự báo và thực tế trên ${fmt(filtered.length)} mẫu</h2>
      ${button("info-score",icon("info")+"Cách tính WAPE và R²")}</div>
      <p>Đánh giá trực tiếp ${modelName} trên phạm vi đang lọc. Thanh lệch sang trái là dự báo thiếu, sang phải là dự báo thừa.</p>
      <div class="scroll"><table><thead><tr><th>Mô hình</th><th>Số mẫu</th><th>Thực tế</th><th>Dự báo</th><th>MAE</th><th>RMSE</th><th>Độ lệch TB</th><th>WAPE (%)</th><th>R²</th><th>Giảm MAE vs tuần trước</th></tr></thead>
      <tbody><tr><th scope="row">${modelName}</th><td>${fmt(filtered.length)}</td><td>${fmt(overall.actual)}</td><td>${fixed.format(overall.pred)}</td>
        <td>${fixed.format(overall.mae)}</td><td>${fixed.format(overall.rmse)}</td><td>${signed(overall.bias)}</td>
        <td>${overall.wape===null?"—":fixed.format(overall.wape)+"%"}</td><td>${overall.r2===null?"—":fixed.format(overall.r2)}</td>
        <td>${overall.gain===null?"—":(overall.gain>=0?"−":"+")+fixed.format(Math.abs(overall.gain))+"%"}</td></tr></tbody></table></div>
    </section>
    <section class="panel breakdown report">
      <div class="row"><h2>${s.zone?`Chi tiết 24 khung giờ của ${zoneName(s.zone)} (${s.zone})`:"Chi tiết 10 vùng"}</h2>
      ${s.zone?button("back-zones",icon("left")+"Quay lại 10 vùng"):""}</div>
      <p>${s.zone?"Mỗi dòng gộp các mẫu cùng giờ của vùng đang chọn. Mẫu chỉ có 1 quan sát sẽ để trống R².":"Chọn tên vùng để chuyển sang xem chi tiết 24 khung giờ của vùng đó."}</p>
      <div class="scroll"><table><thead><tr><th>${s.zone?"Giờ New York":"Vùng đón"}</th><th>Thực tế</th><th>Dự báo</th><th>MAE</th><th>RMSE</th><th>Độ lệch TB</th><th>WAPE (%)</th><th>R²</th></tr></thead>
      <tbody>${groups.map(g=>`<tr><th scope="row">${s.zone?g.label:button("drill-"+g.zone_id,g.label,"Xem 24 giờ của "+g.zone,`data-drill="${g.zone_id}"`)}</th>
        <td>${fmt(g.actual)}</td><td>${fixed.format(g.pred)}</td><td>${fixed.format(g.mae)}</td><td>${fixed.format(g.rmse)}</td>
        <td>${biasBar(g.bias)}</td><td>${g.wape===null?"—":fixed.format(g.wape)+"%"}</td><td>${g.r2===null?"—":fixed.format(g.r2)}</td></tr>`).join("")}</tbody></table></div>
    </section>`;
}
function comparisonCSV(){
  const prefix=[s.service,2023,s.month,s.month===5?"validation":"test",s.day||"all"];
  const overall=stats(filtered);
  const groups=compareGroups();
  const rowOf=(scopeName,zid,zname,hr,n,st)=>[
    ...prefix,scopeName,modelName,zid,zname,hr,n,st.actual,st.pred,st.mae,st.rmse,st.bias,
    st.wape===null?"":st.wape,st.r2===null?"":st.r2,st.baseMae,st.gain===null?"":st.gain
  ];
  const table=[
    ["service","year","month","split","day","scope","model","zone_id","zone","hour_ny","samples","actual","predicted","MAE","RMSE","bias","WAPE_pct","R2","baseline_MAE","MAE_reduction_pct"],
    rowOf("overall",s.zone||"",s.zone?zoneName(s.zone):"all","",filtered.length,overall),
    ...groups.map(g=>rowOf(g.scope,g.zone_id,g.zone,g.hour_ny,s.zone?filtered.filter(r=>r.hour===g.hour_ny).length:filtered.filter(r=>r.zone===g.zone_id).length,g))
  ];
  const blob=new Blob(["\uFEFF",table.map(r=>r.join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
  saveBlob(blob,[...prefix,s.zone||"all","compare","rf_v2_f1"].join("_")+".csv");
}
const size=24;
function recordRows(){
  let list=filtered;
  if(s.recFilter==="under")list=list.filter(r=>r.p<r.a);
  else if(s.recFilter==="over")list=list.filter(r=>r.p>r.a);
  else if(s.recFilter==="zero")list=list.filter(r=>r.a===0);
  if(s.sort==="time")return list;
  return [...list].sort(s.sort==="high"?(a,b)=>b.a-a.a:(a,b)=>Math.abs(b.p-b.a)-Math.abs(a.p-a.a));
}
function records(){
  const list=recordRows(), total=list.length, start=(s.page-1)*size;
  return `<section class="panel report"><div class="row"><h2>${fmt(total)} mẫu vùng–giờ</h2>
    <div class="recordControls">
      ${select("recFilter","Lọc theo trạng thái",recFilters,s.recFilter)}
      ${select("sort","Sắp xếp",{time:"Theo thời gian",high:"Thực tế cao nhất",error:"Sai số lớn nhất"},s.sort)}
    </div></div>
    <p>Chênh lệch bằng dự báo trừ thực tế. Bảng làm tròn đến hai chữ số thập phân, CSV giữ giá trị gốc.</p>
    ${total?`<div class="pager">${button("prev",icon("left"),"Trang trước",start?"":"disabled")}
    Trang ${s.page} / ${Math.ceil(total/size)} ${button("next",icon("right"),"Trang sau",start+size>=total?"disabled":"")}</div>
    <div class="scroll"><table class="records"><thead><tr><th>Giờ New York</th><th>Vùng đón</th><th>Thực tế</th><th>Dự báo</th><th>Tuần trước</th><th>Chênh lệch</th><th>Sai số tuyệt đối</th></tr></thead>
    <tbody>${list.slice(start,start+size).map(r=>`<tr><th scope="row">${date(r.day)}&nbsp; ${pad(r.hour)}:00</th>
      <td>${r.zone} / ${zoneName(r.zone)}</td><td>${r.a||"0 (gán)"}</td><td>${fixed.format(r.p)}</td>
      <td>${fmt(r.b)}</td><td>${signed(r.p-r.a)}</td><td>${fixed.format(Math.abs(r.p-r.a))}</td></tr>`).join("")}</tbody></table></div>`:
    '<p class="warning">Không có mẫu nào khớp trạng thái lọc hiện tại.</p>'}</section>`;
}
function exportCSV(){
  if(s.view==="plan")return exportPlan();
  if(s.view==="compare")return comparisonCSV();
  const prefix=[s.service,2023,s.month,s.month===5?"validation":"test",s.day||"all",s.zone||"all"];
  const source=s.view==="records"?recordRows():filtered;
  const table=
    [["service","split","model","target_hour","zone_id","zone","actual","quality_flag","prediction","lag_168","error","absolute_error"],
      ...source.map(r=>[s.service,prefix[3],modelName,
        `2023-${pad(s.month)}-${pad(r.day)}T${pad(r.hour)}:00:00-04:00`,r.zone,zoneName(r.zone),r.a,
        r.a?"observed_pickups":"assumed_zero_source_complete",r.p,r.b,r.p-r.a,Math.abs(r.p-r.a)])];
  const blob=new Blob(["\uFEFF",table.map(r=>r.join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
  saveBlob(blob,[...prefix,"rf_v2_f1"].join("_")+".csv");
}
function saveBlob(blob,filename){
  const link=document.createElement("a");
  link.href=URL.createObjectURL(blob);
  link.download=filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),10000);
}
function modal(title,html){
  $("modalTitle").textContent=title;
  $("details").innerHTML=html;
  $("modal").showModal();
  $("modal").scrollTop=0;
}
function sources(){
  if(s.view==="plan" && s.mode==="upload")return uploadSources();
  modal("Nguồn và phạm vi dữ liệu",`<p>NYC TLC Trip Record Data từ tháng 1 đến tháng 6/2023. Mỗi dịch vụ có 10 vùng chọn theo tháng 1, không đại diện toàn thành phố. Tên vùng tra theo Taxi Zone Lookup.</p>
    <p>Huấn luyện tháng 1–4, đánh giá tháng 5, kiểm thử tháng 6. Mỗi kết quả đã lưu dự báo trước một giờ bằng lịch sử đã quan sát.</p>
    <p>Mỗi mẫu là một vùng trong một giờ. Dự án gán 0 khi không ghi nhận lượt đón và giả định nguồn đầy đủ. Mẫu thiếu hoặc không khớp làm vô hiệu cả bộ kết quả liên quan.</p>
    <p>MAE là trung bình sai số tuyệt đối. RMSE là căn bậc hai của trung bình bình phương sai số. WAPE bằng tổng sai số tuyệt đối chia tổng lượt thực tế. R² đo tỷ lệ phương sai giải thích được. Tất cả tính trước khi cộng gộp, không làm tròn đầu vào.</p>
    ${data?`<h3>${services[s.service]}, ${periods[s.month]}</h3>
      ${Object.entries(data.sources).map(([k,files])=>`<h4>${k==="rf"?modelName:"Thực tế và lag_168"}</h4>
        ${data.runs?.[k]?`<p>Mã lượt chạy <code>${safe(data.runs[k])}</code></p>`:""}
        ${files.map(f=>`<code>${safe(f)}</code>`).join("")}`).join("")}`:"Chưa đọc được tệp cho phạm vi này."}`);
}
$("export").onclick=exportCSV;
$("source").onclick=sources;
$("close").onclick=()=>$("modal").close();
document.addEventListener("change",e=>{
  const {id,value}=e.target;
  if(!Object.hasOwn(defaults,id))return;
  const diff={[id]:typeof defaults[id]==="number"?Number(value):value};
  if(id==="service")diff.zone=0;
  if(id==="month" && s.day===31)diff.day=0;
  change(diff);
});
document.addEventListener("click",e=>{
  const el=e.target.closest("button");
  if(!el)return;
  const id=el.id;
  if(el.dataset.cellZone){
    highlightZone=Number(el.dataset.cellZone);
    change({view:"plan",mode:"archive",day:s.day||1,hour:Number(el.dataset.cellHour)});
    return;
  }
  if(el.dataset.drill){
    change({zone:Number(el.dataset.drill)});
    return;
  }
  if(id==="back-zones"){
    change({zone:0});
    return;
  }
  if(el.dataset.zone){
    if($("modal").open)$("modal").close();
    const z=Number(el.dataset.zone);
    change({zone:s.zone===z?0:z});
    $("zone").focus();
  }else if(id==="fullMonth"){
    change({day:0});
    $("day").focus();
  }else if(id==="toggleBase"){
    change({base:s.base?0:1});
  }else if(id==="reset"||id==="clear"){
    highlightZone=0;
    if(s.view==="plan")resetFleet();
    change({...defaults,view:s.view});
  }
  else if(id==="retry"){scope=null;render();}
  else if(id==="all")modal("Xếp hạng 10 vùng",`<p>${rankMeasures[s.rank]} của ${services[s.service]}. Chọn một vùng để lọc.</p>`+rankList(10));
  else if(id.startsWith("info-"))sources();
  else if(["demand","mae"].includes(id))change({chart:id});
  else if(id==="prev"||id==="next")change({page:s.page+(id==="next"?1:-1)});
});
window.onpopstate=()=>{ $("modal").close(); s=fromURL(); render(); };
s=fromURL();
render();

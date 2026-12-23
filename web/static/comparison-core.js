(function (root) {
  'use strict';
  const palette = { actual:'#24344c',baseline:'#a1a9b6',linear:'#6a78c7',ridge:'#9c6bb0',tree:'#df8872',forest:'#d49b2d',chronos:'#4d91a8',bonus:'#087c72' };
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num = (value, digits=2) => value == null || !Number.isFinite(Number(value)) ? '—' : new Intl.NumberFormat('vi-VN',{maximumFractionDigits:digits,minimumFractionDigits:digits}).format(Number(value));
  const integer = value => new Intl.NumberFormat('vi-VN',{maximumFractionDigits:0}).format(value);
  const modelName = (data,id) => id==='baseline'?'Cùng giờ tuần trước':data.models.find(m=>m.id===id)?.short || id;
  function rows(data, service, split, mode='optimized', includeExtras=true) {
    const set = mode==='basic' ? data.basic : data.results;
    return set.filter(r=>r.service===service && r.split===split && (includeExtras || ['linear','ridge','tree','forest'].includes(r.model)));
  }
  function sortedRows(data, service, split, mode, metric='MAE', extras=true) {
    return [...rows(data,service,split,mode,extras)].sort((a,b)=>(a[metric]??Infinity)-(b[metric]??Infinity));
  }
  function gain(value, baseline) { return Number.isFinite(value)&&baseline>0 ? 100*(1-value/baseline):null; }
  function panel(data, service, split) { return data.panels[service][split]; }
  function series(data, service, split, id, zone=null, start=0, count=null) {
    const p=panel(data,service,split);const values=id==='actual'?p.y:p.series[id];
    if (!values) return [];
    const zi=zone==null?-1:p.zones.indexOf(Number(zone));
    if (zone!=null && zi<0) return [];
    const end=Math.min(p.hours.length,start+(count??p.hours.length));
    return p.hours.slice(start,end).map((hour,offset)=>{
      const i=start+offset;
      const value=zi<0 ? p.zones.reduce((sum,_,z)=>sum+values[i*10+z],0) : values[i*10+zi];
      return {hour,value};
    });
  }
  function dateLabel(iso, detail=false) {
    return new Intl.DateTimeFormat('vi-VN',{timeZone:'America/New_York',day:'2-digit',month:'2-digit',...(detail?{hour:'2-digit',minute:'2-digit',hourCycle:'h23'}:{})}).format(new Date(iso));
  }
  function sliceStart(p,date,count) {
    let i=p.hours.findIndex(t=>t.startsWith(date));if(i<0)i=0;
    return Math.max(0,Math.min(i,Math.max(0,p.hours.length-count)));
  }
  function csv(records) {
    if(!records.length)return '';
    const keys=Object.keys(records[0]);const field=x=>'"'+String(x??'').replace(/"/g,'""')+'"';
    return '\uFEFF'+keys.map(field).join(',')+'\r\n'+records.map(r=>keys.map(k=>field(r[k])).join(',')).join('\r\n');
  }
  function heatmap(data,service,split,kind='demand') {
    const p=panel(data,service,split);const sums=Array.from({length:7},()=>Array(24).fill(0));const counts=sums.map(r=>r.slice());
    const weekday=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',weekday:'short'});
    p.hours.forEach((iso,i)=>{
      const d=new Date(iso);const day=weekday.format(d);
      const dow=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'].indexOf(day);const h=Number(iso.slice(11,13));
      p.zones.forEach((_,z)=>{
        const k=i*10+z;const v=kind==='error'?Math.abs(p.series.bonus[k]-p.y[k]):p.y[k];
        sums[dow][h]+=v;counts[dow][h]++;
      });
    });
    return sums.map((r,d)=>r.map((v,h)=>counts[d][h]?v/counts[d][h]:0));
  }
  function barChart(data, entries, metric='MAE', options={}) {
    const finite=entries.filter(r=>Number.isFinite(r[metric]));const maximum=Math.max(...finite.map(r=>r[metric]),1e-9);
    return `<div class="bar-chart" role="img" aria-label="${escape(options.label||'So sánh sai số; càng thấp càng tốt')}">${entries.map(r=>{
      const id=r.model;const value=r[metric];const missing=!Number.isFinite(value);
      return `<div class="bar-row ${id==='bonus'?'bar-highlight':''}"><span class="bar-name">${escape(modelName(data,id))}${id==='bonus'?'<small>ĐIỂM CỘNG</small>':''}</span><div class="bar-track">${missing?'<span class="missing-inline">Chưa có bảng số liệu</span>':`<div class="bar-fill" style="width:${Math.max(1,value/maximum*100)}%;background:${palette[id]||'#4d91a8'}"></div>`}</div><strong>${num(value,4)}</strong></div>`;
    }).join('')}<p class="chart-foot">${escape(metric)} · số lượt đón · thấp hơn tốt hơn</p></div>`;
  }
  function lineChart(lines, options={}) {
    const W=900,H=options.height||280,L=62,R=22,T=22,B=44;
    const n=Math.max(...lines.map(l=>l.points.length),0);
    if(!n)return '<div class="empty-state">Chưa có chuỗi dự đoán để hiển thị.</div>';
    const max=Math.max(...lines.flatMap(l=>l.points.map(p=>p.value)),1)*1.08;
    const x=i=>L+(W-L-R)*i/Math.max(n-1,1),y=v=>H-B-(H-T-B)*v/max;
    const grid=Array.from({length:5},(_,i)=>{const v=max*i/4;return `<line x1="${L}" y1="${y(v)}" x2="${W-R}" y2="${y(v)}" class="grid-line"/><text x="${L-12}" y="${y(v)+5}" text-anchor="end">${num(v,0)}</text>`;}).join('');
    const tick=Array.from(new Set([0,Math.floor((n-1)/4),Math.floor((n-1)/2),Math.floor((n-1)*3/4),n-1])).map(i=>`<text x="${x(i)}" y="${H-12}" text-anchor="${i===0?'start':i===n-1?'end':'middle'}">${escape(dateLabel(lines[0].points[i]?.hour,options.hourLabels))}</text>`).join('');
    const paths=lines.map(l=>`<polyline fill="none" stroke="${l.color}" stroke-width="${l.id==='bonus'?2.7:1.8}" ${l.dashed?'stroke-dasharray="6 4"':''} points="${l.points.map((p,i)=>`${x(i).toFixed(2)},${y(p.value).toFixed(2)}`).join(' ')}"/>`).join('');
    return `<div class="line-scroll"><svg class="line-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escape(options.label||'Chuỗi thực tế và dự báo theo thời gian')}"><title>${escape(options.label||'Chuỗi thời gian')}</title>${grid}${paths}${tick}<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" class="chart-hit" fill="transparent" data-chart-hit="true"/></svg></div>`;
  }
  function curve(data,service,split,ids,zone,start,count) {
    return ids.map(id=>({id,label:id==='actual'?'Thực tế':modelName(data,id.replace('_basic','')),color:palette[id.replace('_basic','')]||palette.actual,dashed:id==='actual',points:series(data,service,split,id,zone,start,count)})).filter(l=>l.points.length);
  }
  function metricFor(data,service,split,id) { return rows(data,service,split).find(r=>r.model===id); }
  function newState(state,event,data) {
    const next={...state};
    if(event.type==='service' && ['yellow','green'].includes(event.value))next.service=event.value;
    if(event.type==='split' && ['validation','test'].includes(event.value))next.split=event.value;
    if(event.type==='mode' && ['basic','optimized'].includes(event.value)){
      next.mode=event.value;if(next.mode==='basic')next.split='validation';
    }
    if(event.type==='metric' && ['MAE','RMSE'].includes(event.value))next.metric=event.value;
    if(event.type==='view')next.view=event.value;
    if(next.mode==='basic'&&['comparison','models'].includes(next.view))next.split='validation';
    const p=data.panels[next.service][next.split];
    if(!p.zones.includes(Number(next.zone)))next.zone=p.zones[0];
    if(!p.hours.some(t=>t.startsWith(next.date)))next.date=p.hours[0].slice(0,10);
    return next;
  }
  const api={palette,escape,num,integer,modelName,rows,sortedRows,gain,panel,series,dateLabel,sliceStart,csv,heatmap,barChart,lineChart,curve,metricFor,newState};
  root.TaxiCore=api;if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof window!=='undefined'?window:globalThis);

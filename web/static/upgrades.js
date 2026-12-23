/* Frozen experiment results. One-hour intervals are never reused for six-hour forecasts. */
(function(){
 'use strict';
 const D=window.TAXI_UPGRADES,C=window.TaxiCore;
 if(!D)return;
 let ctx,zoneIndex=0,day=1;
 const E=C.escape,N=C.num;
 function scope(){return D.panels[ctx.service][ctx.month===5?'validation':'test'];}
 function intervalChart(p){
  const indices=p.hours.map((h,i)=>({h,i})).filter(v=>Number(v.h.slice(8,10))===day);
  const points=indices.map(({h,i})=>({hour:h,actual:p.actual[i*10+zoneIndex],pred:p.point[i*10+zoneIndex],lo:p.lower90[i*10+zoneIndex],hi:p.upper90[i*10+zoneIndex]}));
  if(!points.length)return '';
  const W=900,H=270,L=62,R=22,T=18,B=42,max=Math.max(1,...points.map(r=>r.hi),...points.map(r=>r.actual))*1.05;
  const x=i=>L+(W-L-R)*i/Math.max(1,points.length-1),y=v=>H-B-(H-T-B)*v/max;
  const polygon=points.map((r,i)=>`${x(i)},${y(r.hi)}`).concat(points.map((r,i)=>`${x(i)},${y(r.lo)}`).reverse()).join(' ');
  const grid=Array.from({length:5},(_,i)=>`<line class="grid-line" x1="${L}" x2="${W-R}" y1="${y(max*i/4)}" y2="${y(max*i/4)}"/><text x="${L-10}" y="${y(max*i/4)+4}" text-anchor="end">${N(max*i/4,0)}</text>`).join('');
  const lines=['actual','pred'].map(k=>`<polyline fill="none" stroke="${k==='actual'?'#24344c':'#087c72'}" stroke-width="2" points="${points.map((r,i)=>`${x(i)},${y(r[k])}`).join(' ')}"/>`).join('');
  const ticks=[0,6,12,18,23].filter(i=>i<points.length).map(i=>`<text x="${x(i)}" y="${H-12}" text-anchor="middle">${points[i].hour.slice(11,16)}</text>`).join('');
  return `<div class="line-scroll"><svg class="line-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Dự báo một giờ và khoảng dự báo 90%, vùng ${p.zones[zoneIndex]}"><title>Khoảng dự báo 90% theo vùng và giờ</title>${grid}<polygon points="${polygon}" fill="#087c72" fill-opacity="0.16"/>${lines}${ticks}</svg></div>`;
 }
 function content(){
  const part=ctx.month===5?'validation':'test',p=scope();zoneIndex=Math.min(zoneIndex,p.zones.length-1);day=Math.min(day,ctx.month===5?31:30);
  const selected=D.selected_multi,rows=D.multi.filter(r=>r.service===ctx.service&&r.split===part&&r.candidate===selected&&r.seed===42);
  const intervals=D.intervals.filter(r=>r.service===ctx.service&&r.split===part&&r.window===D.interval_window);
  return `<div class="up-summary"><div><h3>Dự báo 1–6 giờ</h3><p class="mc-muted">${E(D.labels[selected]||selected)} · một cấu hình chung cho hai dịch vụ.</p><div class="scroll"><table><thead><tr><th>Đích dự báo</th><th>MAE</th><th>RMSE</th><th>Giảm MAE so tuần trước</th></tr></thead><tbody>${rows.map(r=>`<tr><th>Giờ thứ ${r.horizon}</th><td>${N(r.MAE)}</td><td>${N(r.RMSE)}</td><td>${N(100*(1-r.MAE/r.baseline_MAE))}%</td></tr>`).join('')}</tbody></table></div><p class="mc-muted">${ctx.month===5?'7.390':'7.150'} mẫu mỗi đích · cùng thời điểm bắt đầu · cả sáu giờ đích nằm trong tháng. Giờ thứ 1 là giờ ngay sau quan sát cuối.</p></div><div><h3>Khoảng dự báo một giờ</h3><p class="mc-muted">RF–Chronos 50/50 · hiệu chỉnh bằng ${D.interval_window} giờ lỗi đã quan sát trước đó.</p><div class="scroll"><table><thead><tr><th>Mức danh nghĩa</th><th>Tỷ lệ chứa thực tế</th><th>Độ rộng TB</th></tr></thead><tbody>${intervals.map(r=>`<tr><th>${N(r.nominal*100,0)}%</th><td>${N(r.coverage*100)}%</td><td>${N(r.mean_width)}</td></tr>`).join('')}</tbody></table></div><p class="mc-muted">Độ phủ được đo trên toàn tháng, không phải cam kết xác suất cho từng vùng hoặc giờ.</p></div></div><div class="mc-detail-controls"><label>Khu vực<select id="up-zone">${p.zones.map((z,i)=>`<option value="${i}" ${i===zoneIndex?'selected':''}>${E(D.zone_names[z]||'Vùng')} (${z})</option>`).join('')}</select></label><label>Ngày<select id="up-day">${Array.from({length:ctx.month===5?31:30},(_,i)=>`<option value="${i+1}" ${day===i+1?'selected':''}>${String(i+1).padStart(2,'0')}/${ctx.month}/2023</option>`).join('')}</select></label><button type="button" data-up-export>Xuất CSV khoảng dự báo</button></div><div class="mc-legend"><span><i style="background:#24344c"></i>Thực tế</span><span><i style="background:#087c72"></i>Dự báo RF–Chronos</span><span><i style="background:#b2d8d2"></i>Khoảng 90%</span></div>${intervalChart(p)}<details><summary>Kết quả các hướng nâng cấp đã thử</summary><p class="mc-muted">Chọn cấu hình bằng tháng 5, kiểm tra lại ở tháng 6. Ensemble có học chưa cải thiện nhất quán trên cả hai bộ dữ liệu nên giữ bản 50/50. Kết quả chỉ áp dụng cho dữ liệu lịch sử năm 2023.</p><div class="up-figures">${D.figures.map(f=>`<a href="/advanced-figures/${E(f.file)}" target="_blank" rel="noopener"><img loading="lazy" src="/advanced-figures/${E(f.file)}" alt="${E(f.title)}"><span>${E(f.title)}</span></a>`).join('')}</div></details>`;
 }
 function html(state){ctx={...state};return `<details class="panel advanced-results"><summary>Dự báo nhiều giờ và khoảng dự báo</summary><div id="up-content">${content()}</div></details>`;}
 document.addEventListener('change',event=>{if(event.target.id==='up-zone')zoneIndex=Number(event.target.value);else if(event.target.id==='up-day')day=Number(event.target.value);else return;document.getElementById('up-content').innerHTML=content();});
 document.addEventListener('click',event=>{const b=event.target.closest('button');if(!b?.hasAttribute('data-up-export'))return;const p=scope(),records=[];p.hours.forEach((h,i)=>{if(Number(h.slice(8,10))!==day)return;const k=i*10+zoneIndex;records.push({service:ctx.service,target_hour:h,zone_id:p.zones[zoneIndex],actual:p.actual[k],prediction:p.point[k],lower90:p.lower90[k],upper90:p.upper90[k]});});const u=URL.createObjectURL(new Blob([C.csv(records)],{type:'text/csv;charset=utf-8'})),a=document.createElement('a');a.href=u;a.download=`khoang90_${ctx.service}_${ctx.month}_${day}_zone${p.zones[zoneIndex]}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);});
 window.TaxiUpgrades={html};
})();

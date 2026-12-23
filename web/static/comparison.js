/* Overview/comparison share verified model snapshots; dispatch remains RF V2 only. */
(function(){
  'use strict';
  const D=window.TAXI_DATA,C=window.TaxiCore,E=C.escape,N=C.num;
  let hooks,ctx,detail=null,zone=null,date='',windowHours=168;
  const q=id=>document.getElementById(id);
  const split=()=>ctx.month===5?'validation':'test';
  const basic=()=>ctx.compareVariant==='basic';
  const modelName=id=>id==='baseline'?'Baseline — cùng giờ tuần trước':id==='bonus'?'RF–Chronos 50/50':C.modelName(D,id);
  const overviewModels=['linear','ridge','tree','forest','bonus'];
  const asset=path=>'/comparison-figures/'+path.split('/').at(-1);
  function rows(){
    let result=C.rows(D,ctx.service,split(),basic()?'basic':'optimized').filter(r=>r.model!=='chronos');
    if(basic())result=[...result,C.metricFor(D,ctx.service,split(),'baseline')];
    return [...result].filter(r=>r.model!=='baseline').sort((a,b)=>(a[ctx.compareMetric]??Infinity)-(b[ctx.compareMetric]??Infinity)).concat(result.filter(r=>r.model==='baseline'));
  }
  function baseline(){return C.metricFor(D,ctx.service,split(),'baseline');}
  function save(name,records){
    const uri=URL.createObjectURL(new Blob([C.csv(records)],{type:'text/csv;charset=utf-8'}));
    const a=document.createElement('a');a.href=uri;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(uri),1000);
  }
  function coreHtml(state){
    ctx={...state};
    const list=rows(),measure=ctx.compareMetric||'MAE',maximum=Math.max(...list.map(r=>r[measure]??0),1);
    const bars=list.map(r=>`<div class="mc-bar ${r.model==='baseline'?'mc-baseline':''}"><span>${E(modelName(r.model))}</span><div class="mc-track">${r[measure]==null?'<small>Chưa có số liệu</small>':`<i style="width:${r[measure]/maximum*100}%;background:${C.palette[r.model]}"></i>`}</div><strong>${N(r[measure],2)}</strong></div>`).join('');
    const table=list.map(r=>`<tr class="${r.model==='baseline'?'mc-baseline-row':r.model===list.find(x=>x[measure]!=null)?.model?'mc-best':''}"><th scope="row">${r.model==='baseline'?'<span>Baseline</span><small class="mc-note">Cùng giờ tuần trước</small>':`<button type="button" class="mc-model" data-mc-model="${r.model}"><i style="background:${C.palette[r.model]}"></i>${E(modelName(r.model))}</button>`}${r.MAE==null?'<small class="mc-note">Có ảnh, chưa có bảng số liệu</small>':''}</th><td>${N(r.MAE,2)}</td><td>${N(r.RMSE,2)}</td><td>${r.MAE==null?'—':N(C.gain(r.MAE,baseline().MAE),2)+'%'}</td></tr>`).join('');
    return `<div class="model-comparison"><div class="mc-controls"><div class="mc-switch" role="group" aria-label="Bản mô hình"><button type="button" data-mc-variant="optimized" aria-pressed="${!basic()}">Bản tối ưu</button><button type="button" data-mc-variant="basic" aria-pressed="${basic()}">Bản cơ bản · F1</button></div><div class="mc-switch" role="group" aria-label="Độ đo so sánh"><button type="button" data-mc-metric="MAE" aria-pressed="${measure==='MAE'}">MAE</button><button type="button" data-mc-metric="RMSE" aria-pressed="${measure==='RMSE'}">RMSE</button></div></div><div class="mc-layout"><section class="panel"><div class="row"><h2>So sánh ${measure}</h2></div><p class="mc-muted">${ctx.service==='yellow'?'Yellow':'Green'} Taxi · tháng ${ctx.month}/2023 · thấp hơn tốt hơn</p><div class="mc-bars" role="img" aria-label="So sánh sai số giữa các mô hình">${bars}</div></section><section class="panel report"><div class="row"><h2>Kết quả các mô hình</h2></div><p class="mc-muted">Bấm tên mô hình để xem đồ thị và kết quả chi tiết.</p><div class="scroll"><table><thead><tr><th>Mô hình</th><th>MAE</th><th>RMSE</th><th>Giảm MAE<br>so baseline</th></tr></thead><tbody>${table}</tbody></table></div></section></div><p class="footnote">${basic()?'Cùng 9 cột F1, đánh giá tháng 5; có chọn tham số bằng CV.':'Các bản tối ưu có cách mở rộng riêng; RF–Chronos 50/50 là phần điểm cộng.'} ${ctx.month===5?'7.440':'7.200'} mẫu mỗi dataset · cả tháng, 10 vùng · baseline: cùng giờ tuần trước.</p></div>`;
  }
  function html(state){return coreHtml(state)+(state.compareVariant!=='basic'?'<p class="footnote">Linear/Ridge F2 sử dụng thời tiết và lượng mưa lịch sử đã tổng hợp của giờ đích. Đây là đánh giá hồi cứu có sử dụng thời tiết thực tế, không phải đầu vào dự báo thời tiết. So sánh cùng đầu vào lịch sử taxi: chọn Bản cơ bản · F1.</p>':'')+(state.compareVariant!=='basic'&&window.TaxiUpgrades?window.TaxiUpgrades.html(state):'');}
  function figuresFor(id){return D.gallery.filter(g=>g.generated_result===true&&g.model===id&&g.service===ctx.service&&g.month===ctx.month&&g.variant===(basic()?'basic':'optimized'));}
  function overviewData(state){
    const part=state.month===5?'validation':'test',p=C.panel(D,state.service,part),id=overviewModels.includes(state.overviewModel)?state.overviewModel:'bonus';
    return {zones:p.zones,days:state.month===5?31:30,actual:p.y,baseline:p.series.baseline,predictions:{selected:p.series[id]},sources:{actual:['comparison-data.js'],selected:[modelName(id)]},runs:{selected:'saved_results'}};
  }
  function overviewCards(state){
    const part=state.month===5?'validation':'test',p=C.panel(D,state.service,part),indices=[];
    for(let i=0;i<p.y.length;i++)if((!state.day||Number(p.hours[Math.floor(i/p.zones.length)].slice(8,10))===state.day)&&(!state.zone||p.zones[i%p.zones.length]===state.zone))indices.push(i);
    const baseMae=indices.reduce((a,i)=>a+Math.abs(p.series.baseline[i]-p.y[i]),0)/indices.length;
    const cards=overviewModels.map(id=>{
      const values=p.series[id];let mae=null,rmse=null;
      if(values){
        if(!state.day&&!state.zone){const r=C.metricFor(D,state.service,part,id);mae=r.MAE;rmse=r.RMSE;}
        else{mae=indices.reduce((a,i)=>a+Math.abs(values[i]-p.y[i]),0)/indices.length;rmse=Math.sqrt(indices.reduce((a,i)=>a+(values[i]-p.y[i])**2,0)/indices.length);}
      }
      return `<button type="button" class="ov-card" data-mc-overview="${id}" aria-pressed="${state.overviewModel===id}" ${values?'':'disabled'}><span class="ov-card-name"><i style="background:${C.palette[id]}"></i>${E(modelName(id))}</span><span class="ov-card-score"><small>MAE</small><strong title="${N(mae,4)}">${N(mae,2)}</strong></span><span class="ov-card-secondary">RMSE ${N(rmse,2)} · giảm MAE ${N(C.gain(mae,baseMae),2)}%</span><span class="ov-card-action">${state.overviewModel===id?'Đang xem đồ thị':'Xem đồ thị'}</span></button>`;
    }).join('');
    return `<section class="ov-results" aria-label="Kết quả đầy đủ các mô hình"><div class="row"><h2>Kết quả 4 mô hình và phần điểm cộng</h2><span class="mc-muted">Bản tối ưu · ${state.day?`${String(state.day).padStart(2,'0')}/${String(state.month).padStart(2,'0')}/2023`:'cả tháng'} · ${state.zone?E(hooks.zoneName(state.zone)):'10 vùng'}</span></div><p class="mc-muted">Chọn mô hình để xem nhu cầu, sai số và kết quả theo khu vực. Mức giảm MAE so với baseline cùng giờ tuần trước.</p><div class="ov-models">${cards}</div></section>`;
  }
  function renderDetail(){
    const r=rows().find(x=>x.model===detail);if(!r)return;
    const p=C.panel(D,ctx.service,split()),source=basic()?detail+'_basic':detail;
    if(!p.zones.includes(Number(zone)))zone=p.zones[0];
    if(!p.hours.some(h=>h.startsWith(date)))date=p.hours[0].slice(0,10);
    const start=C.sliceStart(p,date,windowHours),count=Math.min(windowHours,p.hours.length-start),lines=C.curve(D,ctx.service,split(),['actual',source],zone,start,count);
    const files=figuresFor(detail);
    q('mc-title').textContent=modelName(detail);
    const scores=`<div class="mc-scores"><div><span>MAE</span><strong>${N(r.MAE,2)}</strong></div><div><span>RMSE</span><strong>${N(r.RMSE,2)}</strong></div><div><span>Giảm MAE so baseline</span><strong>${r.MAE==null?'—':N(C.gain(r.MAE,baseline().MAE),2)+'%'}</strong></div></div>`;
    const controls=`<div class="mc-detail-controls"><label>Khu vực<select id="mc-zone">${p.zones.map(z=>`<option value="${z}" ${z===Number(zone)?'selected':''}>${E(hooks.zoneName(z))} (${z})</option>`).join('')}</select></label><label>Ngày bắt đầu<input id="mc-date" type="date" min="${p.hours[0].slice(0,10)}" max="${p.hours.at(-1).slice(0,10)}" value="${p.hours[start].slice(0,10)}"></label><label>Khoảng xem<select id="mc-window">${[[24,'24 giờ'],[168,'7 ngày'],[744,'Cả tháng']].map(([n,label])=>`<option value="${n}" ${windowHours===n?'selected':''}>${label}</option>`).join('')}</select></label></div>`;
    const chart=lines.length===2?`${controls}<div class="mc-legend">${lines.map(l=>`<span><i style="background:${l.color}"></i>${E(l.id==='actual'?'Thực tế':modelName(detail))}</span>`).join('')}</div>${C.lineChart(lines,{height:300,hourLabels:count<=24,label:`${modelName(detail)}: thực tế và dự báo theo giờ`})}<button type="button" data-mc-export-series>Xuất chuỗi CSV</button>`:'<p class="mc-alert">Chưa có bảng dự đoán từng giờ của Linear V2 trong repo. Các biểu đồ gốc do thành viên cung cấp được giữ bên dưới.</p>';
    q('mc-body').innerHTML=`<p class="mc-muted">${ctx.service==='yellow'?'Yellow':'Green'} Taxi · tháng ${ctx.month}/2023 · ${basic()?'bản cơ bản':'bản tối ưu'}</p>${scores}${detail==='bonus'?'<p class="mc-muted">50% RF V2 + 50% Chronos-3 Mini, cùng trọng số cho Yellow và Green.</p>':''}${chart}<details class="mc-originals"><summary>Biểu đồ cùng kỳ đánh giá (${files.length})</summary><div class="mc-figures">${files.map(g=>`<article><button type="button" data-mc-figure="${g.id}" aria-label="Xem ${E(g.title)}"><img loading="lazy" src="${E(asset(g.image))}" alt="${E(g.title)}"><span>${E(g.title)}</span></button><div><a href="${E(asset(g.image))}" download>PNG</a>${g.svg?`<a href="${E(asset(g.svg))}" download>SVG</a>`:''}</div></article>`).join('')}</div></details>`;
  }
  function exportCSV(state){ctx={...state};save(`so_sanh_${ctx.service}_2023_${ctx.month}_${ctx.compareVariant}.csv`,rows().map(r=>({service:ctx.service,month:ctx.month,variant:ctx.compareVariant,model:modelName(r.model),MAE:r.MAE,RMSE:r.RMSE,MAE_reduction_pct:C.gain(r.MAE,baseline().MAE),source:r.provenance})));}
  function sources(){
    q('mc-title').textContent='Nguồn kết quả so sánh';
    q('mc-body').innerHTML='<p>Bốn mô hình: Linear, Ridge, Decision Tree và Random Forest; RF–Chronos 50/50 là phần điểm cộng.</p><p>Chế độ cơ bản dùng cùng F1 trên tháng 5. Chế độ tối ưu dùng cách mở rộng riêng từng mô hình. Linear May/June đã được cập nhật từ bảng dự đoán run 20261223T053030Z_bb00e2ab, đối chiếu cùng nhãn và khóa vùng–giờ. Dùng bản học T1–T4, không trộn bản refit T1–T5.</p><p>Web đọc kết quả đã lưu, không cần nạp checkpoint Linear để hiển thị. Checkpoint Linear gốc cần1.7; bản xuất runtime/linear_1_8 đã chạy được cùng môi trường1.8 và khớp29.280 dự báo, không fit lại.</p><p>Độ đo toàn tháng dùng số đầy đủ; chuỗi đồ thị làm tròn sáu chữ số. June đã được xem lại khi nghiên cứu. Nguồn pretraining Chronos có NYC TLC; chưa xác minh trùng chính xác dữ liệu 2023. Đây là kết quả lịch sử, không bảo đảm hiệu quả tương lai.</p>';
    q('mc-dialog').showModal();
  }
  function init(callbacks){
    hooks=callbacks;
    const host=document.createElement('div');
    host.innerHTML='<dialog id="mc-dialog" aria-labelledby="mc-title"><div class="row"><h2 id="mc-title"></h2><button type="button" data-mc-close aria-label="Đóng chi tiết">×</button></div><div id="mc-body"></div></dialog><dialog id="mc-figure-dialog" aria-label="Biểu đồ kết quả"><button type="button" data-mc-close-figure aria-label="Đóng biểu đồ">Đóng</button><img id="mc-figure-image" alt=""></dialog>';
    document.body.append(host);
    document.addEventListener('click',event=>{
      const b=event.target.closest('button');if(!b)return;
      if(b.hasAttribute('data-mc-close')){q('mc-dialog').close();return;}
      if(b.hasAttribute('data-mc-close-figure')){q('mc-figure-dialog').close();return;}
      if(b.dataset.mcOverview){hooks.change({view:'overview',overviewModel:b.dataset.mcOverview});return;}
      if(b.dataset.mcVariant){hooks.change({compareVariant:b.dataset.mcVariant,...(b.dataset.mcVariant==='basic'?{month:5}:{})});return;}
      if(b.dataset.mcMetric){hooks.change({compareMetric:b.dataset.mcMetric});return;}
      if(b.dataset.mcModel){ctx={...hooks.getState()};detail=b.dataset.mcModel;renderDetail();q('mc-dialog').showModal();return;}
      if(b.dataset.mcFigure){const g=D.gallery.find(g=>String(g.id)===b.dataset.mcFigure);if(g){q('mc-figure-image').src=asset(g.image);q('mc-figure-image').alt=g.title;q('mc-figure-dialog').showModal();}return;}
      if(b.hasAttribute('data-mc-export-series')){const p=C.panel(D,ctx.service,split()),start=C.sliceStart(p,date,windowHours),id=basic()?detail+'_basic':detail;const actual=C.series(D,ctx.service,split(),'actual',zone,start,windowHours),pred=C.series(D,ctx.service,split(),id,zone,start,windowHours);save(`du_doan_${ctx.service}_${id}_zone${zone}.csv`,actual.map((r,i)=>({service:ctx.service,model:id,zone_id:zone,target_hour:r.hour,actual:r.value,prediction:pred[i].value})));}
    });
    document.addEventListener('change',event=>{const el=event.target;if(el.id==='mc-zone')zone=Number(el.value);else if(el.id==='mc-date')date=el.value;else if(el.id==='mc-window')windowHours=Number(el.value);else return;renderDetail();});
  }
  window.TaxiComparison={init,html,exportCSV,sources,overviewData,overviewCards,label:modelName,color:id=>C.palette[id]};
})();

"""Generate scoped result illustrations from the website prediction snapshot, without fitting."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'web/static/comparison-data.js'
COLORS={'linear':'#6a78c7','ridge':'#9c6bb0','tree':'#df8872','forest':'#d49b2d','bonus':'#087c72'}
NAMES={'linear':'Linear Regression','ridge':'Ridge Regression','tree':'Decision Tree','forest':'Random Forest','bonus':'RF–Chronos 50/50'}


def main():
    data=json.loads(DATA.read_text(encoding='utf8').split('=',1)[1].strip().removesuffix(';'))
    figures=ROOT/'web/static/comparison-figures'
    figures.mkdir(exist_ok=True)
    gallery=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for service in ['yellow','green']:
        for part,month in [('validation',5),('test',6)]:
            p=data['panels'][service][part];actual=np.asarray(p['y'],dtype=float)
            hours=np.repeat([int(h[11:13]) for h in p['hours']],len(p['zones']))
            for variant in ['optimized','basic']:
                if variant=='basic' and month!=5:continue
                ids=list(NAMES) if variant=='optimized' else ['linear','ridge','tree','forest']
                for model in ids:
                    key=model if variant=='optimized' else model+'_basic'
                    pred=np.asarray(p['series'][key],dtype=float)
                    row=next(r for r in data['results' if variant=='optimized' else 'basic'] if r['service']==service and r['split']==part and r['model']==model)
                    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1),layout='constrained')
                    color=COLORS[model];maximum=float(max(actual.max(),pred.max(),1))
                    axes[0].scatter(actual,pred,s=5,alpha=.18,color=color,rasterized=True)
                    axes[0].plot([0,maximum],[0,maximum],color='#526072',ls='--',lw=1,label='Dự báo = thực tế')
                    axes[0].set(xlabel='Lượt đón thực tế',ylabel='Lượt đón dự báo',title=f'MAE {row["MAE"]:.2f} · RMSE {row["RMSE"]:.2f}')
                    axes[0].legend(frameon=False,fontsize=8,loc='upper left')
                    mae=[float(np.abs(pred[hours==h]-actual[hours==h]).mean()) for h in range(24)]
                    axes[1].bar(range(24),mae,color=color,width=.75)
                    axes[1].set(xlabel='Giờ New York',ylabel='MAE (lượt/vùng–giờ)',title='Sai số theo giờ')
                    axes[1].set_xticks(range(0,24,3));axes[1].grid(axis='y',alpha=.15)
                    label='Bản tối ưu' if variant=='optimized' else 'Bản cơ bản F1'
                    fig.suptitle(f'{NAMES[model]} · {service.title()} Taxi · Tháng {month}/2023 · {label}',fontsize=12,fontweight='bold')
                    name=f'result-{model}-{service}-{month:02d}-{variant}.png'
                    fig.savefig(figures/name,dpi=160,facecolor='white');plt.close(fig)
                    gallery.append({'id':len(gallery),'model':model,'category':model,'service':service,'month':month,'variant':variant,
                                    'generated_result':True,'title':f'{NAMES[model]} · {service.title()} · T{month} · {label}',
                                    'image':'assets/figures/'+name,'svg':None,'source':'web/static/comparison-data.js',
                                    'phase':'June' if month==6 else 'May','note':'Cùng mẫu, dataset và phiên bản với bảng điểm; hình dùng chuỗi dự đoán làm tròn sáu chữ số.'})
    data['gallery']=gallery
    DATA.write_text('window.TAXI_DATA='+json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n',encoding='utf8')
    output=ROOT/'outputs/scoped_comparison_figures';output.mkdir(parents=True,exist_ok=True)
    (output/'manifest.json').write_text(json.dumps({'status':'PASS','figures':len(gallery),'model_training':False,
        'data_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'scope':'Each figure matches model, dataset, month and variant; no Jan-May refit results included'},indent=2),encoding='utf8')
    print(f'PASS: generated {len(gallery)} scoped figures from saved predictions; no model fitting.')


if __name__=='__main__':main()

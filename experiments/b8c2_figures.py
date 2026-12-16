"""Plot measured component latencies and comparison with clean B8-C1."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.b8c2_analysis import P

plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b7c5cf','text.color':'#19314a','axes.titleweight':'bold'})
colors=['#23476a','#03806f','#cc6121']
lat=list(csv.DictReader((P/'latencies.csv').open()))
cost=list(csv.DictReader((P/'costs.csv').open()))


def finish(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(P/(name+'.'+ext),dpi=170,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


fig,axes=plt.subplots(1,3,figsize=(11,3.45),layout='constrained')
for j,phase in enumerate(['prefill','step']):
    ax=axes[j]
    for i,m in enumerate(['T','M0','M3']):
        for joint in (False,True):
            res=('T+M0' if m=='T' else 'T+'+m) if joint else m
            rows=[r for r in lat if r['level']=='prompt' and r['model']==m and r['residency']==res
                  and r['phase']==phase]
            ax.scatter([int(r['min_context']) for r in rows],[float(r['wall_p50_ms']) for r in rows],
                       s=22 if joint else 43,edgecolor=colors[i],facecolor=colors[i] if joint else 'none',
                       label=(['Target','M0','M3'][i] if joint else None))
    ax.set(title=['Prefill','Cached single-token forward'][j],xlabel='Prompt tokens',ylabel='Median wall time (ms)')
    ax.set_xticks([0,2048,4096,6144,8192])
    ax.grid(alpha=.17)
axes[0].legend(frameon=False)
ax=axes[2]
for i,m in enumerate(['M0','M3']):
    rows=sorted([r for r in lat if r['level']=='all' and r['model']==m and r['phase']=='target_verify'
                 and r['width']=='all'],key=lambda r:int(r['k']))
    v=np.array([float(r['wall_p50_ms']) for r in rows])
    high=np.array([float(r['wall_p95_ms']) for r in rows])
    ax.bar(np.arange(3)+.36*(i-.5),v,.34,color=colors[i+1],label=m,yerr=[v*0,high-v],capsize=3)
ax.set(xticks=range(3),xticklabels=['1','4','8'],xlabel='Draft length k',title='Target verification',ylabel='Median and P95 wall time (ms)')
ax.legend(frameon=False,ncol=2,loc='upper center')
ax.set_ylim(0,ax.get_ylim()[1]*1.18)
fig.text(.02,-.06,'Open circles show solo residency. Filled circles show the pair on one GPU (target plotted with M0). Verification uses actual V0 blocks.')
finish(fig,'components')

fig,axes=plt.subplots(1,2,figsize=(9.8,3.8),layout='constrained')
rows=sorted([r for r in cost if r['level']=='all'],key=lambda r:(int(r['k']),r['model']))
x=np.arange(len(rows))
val=lambda field: np.array([float(r[field]) for r in rows])
ax=axes[0]
ax.bar(x,val('verification_ms')/1000,color=colors[0],label='Target verification')
ax.bar(x,val('proxy_ms')/1000,bottom=val('verification_ms')/1000,color=colors[1],label='Draft estimate')
ax.scatter(x,val('clean_decode_ms')/1000,color='#17191e',marker='D',s=25,label='B8-C1 clean')
ax.set(title='Predicted and observed decode time',ylabel='Seconds across 17 prompts')
ax.legend(fontsize=8,frameon=False)
ax.set_ylim(0,ax.get_ylim()[1]*1.28)
ax=axes[1]
ax.scatter(x,100*val('acceptance'),color=colors[1],s=42,label='Observed')
for i,r in enumerate(rows):
    if r['ideal_break_even']=='unreachable':
        ax.text(i,100,'×',ha='center',va='center',fontsize=14,color=colors[2])
    else:
        ax.scatter(i,100*float(r['ideal_break_even']),marker='D',color=colors[2],s=30)
ax.scatter([],[],marker='D',color=colors[2],label='Ideal break-even')
ax.set(title='Acceptance and ideal break-even',ylabel='Percent',ylim=(0,108))
ax.legend(loc='lower left',frameon=False,ncol=2,fontsize=8)
for ax in axes:
    ax.set_xticks(x,[r['model']+'\nk='+r['k'] for r in rows])
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.19)
fig.text(.02,-.07,'Break-even assumes independent acceptance, full blocks and a bonus token. × indicates no feasible rate. Prefill is excluded.')
finish(fig,'cost-model')

"""Aggregate paired batch-one draft experiments with a hard output check."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path('runs/b8c2b')
E=Path('runs/b8c2b_exact')
names=['M0','M3']
keys=[1,4,8]


def read(root,pattern):
    return [json.loads(line) for i in range(2) for line in (root/pattern.format(i)).read_text().splitlines()]


def write(name,rows):
    with (E/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


old={(r['sample'],r['method'],r['k']):r for i in range(2)
     for r in json.load(open(f'runs/b8c1/timing{i}.json'))['rows'] if r['method'] in names+['AR']}
samples=[s for s,m,k in old if m=='AR']
assert len(samples)==17
blocks=read(E,'blocks{}.jsonl')
assert len({(x['s'],x['model'],x['k']) for x in blocks})==len(blocks)==102
print('blocks',sum(len(x['blocks']) for x in blocks),sum(not x['exact'] for x in blocks))
assert all(x['exact'] and x['rounds'] for x in blocks)
original=[json.loads(l) for i in range(2) for l in open(f'runs/b8c2/raw{i}.jsonl')]
steps=[]
gens=[]
for root,version in [(P,'padded'),(E,'segmented')]:
    data=read(root,'{}.jsonl')
    gen={(x['s'],x['name'],x['k'],x['rep']):x for x in data if x['phase']=='generation'}
    assert len(gen)==17*2*4*4
    for (s,m,k,i),r in gen.items():
        assert r['ids']==old[s,'AR',0]['ids']
        if k and version=='segmented':
            for f,g in [('accepted','accepted'),('proposed','proposed'),('verify','rounds')]:
                assert r[f]==old[s,m,k][g]
    print(version,'setup',[round(r['seconds'],3) for r in data if r['phase']=='setup'],
          'peak GiB',max(x['peak'] for x in gen.values())/2**30)
    for m in names:
        history={(r['s'],r['phase']):r['trials'] for r in data if r['name']==m and 'trials' in r}
        for label,ss in [('all',samples)]+[(d,[s for s in samples if old[s,'AR',0]['dataset']==d])
                        for d in ['pg19','retrieval','ultrachat']]+[(s,[s]) for s in samples]:
            ref=[r for r in original if r['sample'] in ss and r['res']=='T+'+m and not r['k'] and r['model']==m]
            wall=[x[5] for r in ref for x in r['trace'] if x[0]=='step']
            row=dict(subset=label,model=m,variant=version,baseline_ms=np.median(wall),
                     baseline_p95_ms=np.percentile(wall,95))
            for phase in ['dynamic','graph']+(['static'] if root==P else []):
                for field in ['wall','event']:
                    v=[t for s in ss for z in history[s,phase] for t in z[field]]
                    row[phase+'_'+field]=np.median(v)
                    row[phase+'_'+field+'_p95']=np.percentile(v,95)
            if root==E:
                row.update(static_wall='',static_wall_p95='',static_event='',static_event_p95='')
            row['differences']=sum(a!=b for s in ss for a,b in zip(history[s,'dynamic'][0]['pred'],
                                  history[s,'graph'][0]['pred'],strict=True))
            row['step_speedup']=row['baseline_ms']/row['graph_wall']
            steps.append(row)
            for k in keys:
                def sec(j,field):
                    return sum(np.median([gen[s,m,j,r][field] for r in (1,2,3)]) for s in ss)
                def hist(j,field):
                    return sum(old[s,m if j else 'AR',j][field] for s in ss)
                gens.append(dict(subset=label,model=m,variant=version,k=k,
                      baseline_decode=hist(k,'decode'),baseline_total=hist(k,'total'),
                      decode=sec(k,'decode'),total=sec(k,'total'),AR_decode=sec(0,'decode'),AR_total=sec(0,'total'),
                      decode_speedup=sec(0,'decode')/sec(k,'decode'),total_speedup=sec(0,'total')/sec(k,'total'),
                      vs_original=hist(k,'total')/sec(k,'total'),
                      tps=sum(len(old[s,'AR',0]['ids']) for s in ss)/sec(k,'decode'),
                      accepted=sum(gen[s,m,k,1]['accepted'] for s in ss),
                      proposed=sum(gen[s,m,k,1]['proposed'] for s in ss)))
write('steps.csv',steps)
write('generation.csv',gens)
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
for i,m in enumerate(names):
    a,b=[r for r in steps if r['subset']=='all' and r['model']==m]
    ax.barh(np.arange(4)+i*.34,[a['baseline_ms'],a['static_wall'],a['graph_wall'],b['graph_wall']],
            height=.32,color=['#204766','#01836b'][i],label=m)
ax.set(yticks=np.arange(4)+.17,yticklabels=['B8-C2-A','Fixed cache','Fixed + graph','Segmented graph'],
       xlabel='Median cached forward (ms)',title='Draft cost on frozen histories')
ax.invert_yaxis()
ax.legend(frameon=False)
rows=[x for x in gens if x['subset']=='all' and x['variant']=='segmented']
for i,(field,label) in enumerate([('baseline_total','Original V0'),('total','Segmented V0'),('AR_total','Target only')]):
    bx.bar(np.arange(6)+i*.26,[x[field] for x in rows],width=.25,color=['#97aebe','#01836b','#204766'][i],label=label)
bx.set(xticks=np.arange(6)+.26,xticklabels=[r['model']+'\nk='+str(r['k']) for r in rows],
       ylabel='Total wall seconds across 17 prompts',title='End-to-end generation',ylim=(0,94))
bx.legend(ncol=3,frameon=False,fontsize=8)
for ext in ['pdf','png']:
    fig.savefig(E/('comparison.'+ext),dpi=180,bbox_inches='tight')

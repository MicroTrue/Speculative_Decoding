"""Reconstruct forward costs and compare with the archived clean B8-C1 runs."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,json
import numpy as np

P=Path('runs/b8c2')
C=Path('runs/b8c1')


def save(name,rows):
    with (P/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def threshold(cost,k):
    if cost>=k+1:
        return 'unreachable'
    if cost<=1:
        return 0.
    lo,hi=0.,1.
    for _ in range(50):
        a=(lo+hi)/2
        if sum(a**i for i in range(k+1))<cost:
            lo=a
        else:
            hi=a
    return hi


def main():
    clean={}
    raw=defaultdict(list)
    for part in range(2):
        run=json.loads((C/f'timing{part}.json').read_text())
        assert run['complete']
        for x in run['rows']:
            assert x['exact']
            clean[x['sample'],x['method'],x['k']]=x
        for line in (P/f'raw{part}.jsonl').read_text().splitlines():
            r=json.loads(line)
            raw[r['sample'],r['res'],r['model'],r['k']].append(r)
    assert len(raw)==17*13
    lat=defaultdict(list)
    summary=defaultdict(list)
    prompts={}
    for (s,res,m,k),reps in raw.items():
        ar=clean[s,'AR',0]
        d=ar['dataset']
        c=reps[0]['context']
        bucket=(('128-512' if c<=512 else '513-1024' if c<=1024 else '1025-2048')
                if d=='ultrachat' else str(min([1024,2048,4096,8192],key=lambda a:abs(a-c))))
        levels=[('all','all'),('workload',d),('context',d+'/'+bucket),('prompt',s)]
        prompts[s]=levels
        assert [r['rep'] for r in reps]==[0,1,2]
        for r in reps:
            assert r['tokens']==len(ar['ids'])
            assert r['rounds']==reps[0]['rounds']
            assert [e[:4]+e[6:] for e in r['trace']]==[e[:4]+e[6:] for e in reps[0]['trace']]
            if k:
                b=clean[s,m,k]
                assert b['ids']==ar['ids']
                blocks=[e for e in r['trace'] if e[0]=='target_verify']
                assert len(blocks)==b['rounds']==len(r['rounds'])
                assert sum(t['accepted'] for t in r['rounds'])==b['accepted']
                assert sum(t['proposed'] for t in r['rounds'])==b['proposed']
                for j,(e,t) in enumerate(zip(blocks,r['rounds'])):
                    off=t['output_offset']
                    assert e[1]==c+off-int(j>0)
                    assert e[2]==e[3]==len(e[6])==t['proposed']+int(j>0)
                    if j:
                        assert e[6][0]==ar['ids'][off-1]
                    assert e[6][int(j>0):][:t['accepted']]==ar['ids'][off:off+t['accepted']]
            else:
                assert len(r['trace'])==r['tokens']
                assert [e[1] for e in r['trace'][1:]]==list(range(c,c+r['tokens']-1))
            for phase,past,width,count,event,wall,block in r['trace']:
                for level,label in levels:
                    for shape in (['all',str(width)] if phase in ['target_verify','draft_decode'] else ['all']):
                        lat[level,label,res,m,k,phase,shape].append((event,wall,width,r['peak'],r['reserved'],c))
    rows=[]
    for (level,label,res,m,k,phase,shape),vals in lat.items():
        a=np.array(vals)
        row=dict(level=level,label=label,residency=res,model=m,k=k,phase=phase,width=shape,
                 min_context=int(a[:,5].min()),max_context=int(a[:,5].max()),calls=len(a),
                 peak_allocated=int(a[:,3].max()),peak_reserved=int(a[:,4].max()))
        for j,kind in enumerate(['cuda','wall']):
            for q in (50,95):
                row[f'{kind}_p{q}_ms']=np.percentile(a[:,j],q)
            row[kind+'_mean_ms']=a[:,j].mean()
            row[kind+'_input_tps']=1000*a[:,2].sum()/a[:,j].sum()
        rows.append(row)
    save('latencies.csv',rows)
    for s,levels in prompts.items():
        for m in ['M0','M3']:
            res='T+'+m
            for k in [1,4,8]:
                b=clean[s,m,k]
                def values(model,length,phase):
                    return np.array([e[5] for r in raw[s,res,model,length] for e in r['trace'] if e[0]==phase])
                t=values('T',0,'step')
                draft=values(m,0,'step')
                v=values(m,k,'target_verify')
                actual=values(m,k,'draft_decode')
                assert len(actual)==3*(b['proposed']-1)
                pre=sum(values(n,0,'prefill').mean() for n in ['T',m])
                for level,label in levels:
                    summary[level,label,m,k].append(dict(target_sum=t.sum()/3,steps=len(t)/3,
                         draft_sum=draft.sum()/3,verification_ms=v.sum()/3,calls=len(v)/3,
                         draft_ms=actual.sum()/3,proxy_ms=draft.mean()*len(actual)/3,
                         prefill_ms=pre,clean_decode_ms=b['decode']*1000,clean_total_ms=b['total']*1000,
                         committed=b['committed'],accepted=b['accepted'],proposed=b['proposed']))
    rows=[]
    for (level,label,m,k),items in summary.items():
        r={key:sum(x[key] for x in items) for key in items[0]}
        t=r['target_sum']/r['steps']
        d=r['draft_sum']/r['steps']
        v=r['verification_ms']/r['calls']
        pred=r['proxy_ms']+r['verification_ms']
        row=dict(level=level,label=label,model=m,k=k,prompts=len(items),**r,
                 target_step_ms=t,draft_step_ms=d,verify_mean_ms=v,d_over_t=d/t,v_over_t=v/t,
                 ideal_break_even=threshold((k*d+v)/t,k),acceptance=r['accepted']/r['proposed'],
                 predicted_decode_ms=pred,predicted_total_ms=pred+r['prefill_ms'],
                 decode_error_pct=100*(pred/r['clean_decode_ms']-1),
                 total_error_pct=100*((pred+r['prefill_ms'])/r['clean_total_ms']-1),
                 measured_forward_ms=r['draft_ms']+r['verification_ms'],
                 clean_decode_tps=1000*r['committed']/r['clean_decode_ms'])
        rows.append(row)
    save('costs.csv',rows)
    kernels=[]
    for f in sorted(P.glob('kernels-*.json')):
        for phase,r in json.loads(f.read_text()).items():
            totals=Counter()
            for name,us in r['kernels_us']:
                totals[name]+=us
            for name,us in totals.most_common():
                kernels.append(dict(pair=f.stem,phase=phase,past=r['past'],width=r['width'],
                                    kernel=name,microseconds=us,share=us/sum(totals.values())))
    if kernels:
        save('kernel_summary.csv',kernels)


if __name__=='__main__':
    main()

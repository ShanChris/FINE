"""Normal-VAL conditional duration visualization, selected without TEST labels."""
import csv,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import necm_execution as core
from ablations.jointbag import load_compact, vocabulary_for_checkpoint
from ablations.without_child import restore_no_child
from reproduce_main import restore_export


def run(cohort_root, full_root, no_child_root, output, ds='TrainTicket', seed=2027, device='cuda'):
    registry, sets = load_compact(cohort_root, ds, ('cal_A',))
    relative = Path(f'seed_{seed}') / ds / 'necm_model.pt'
    full, prior, saved = restore_export(full_root / relative, device)
    no, _, no_saved = restore_no_child(no_child_root / relative, device)
    vocab = vocabulary_for_checkpoint(saved, registry)
    if saved['vocab'] != no_saved['vocab'] or saved['entries'] != no_saved['entries']:
        raise ValueError('Checkpoint vocabulary mismatch')
    groups=defaultdict(lambda:defaultdict(list))
    with torch.no_grad():
        for i in range(0,len(sets['cal_A']),32):
            part=sets['cal_A'][i:i+32];b=core.make_batch(part,vocab,prior,device)
            a=full(b);c=no(b)
            mu1,sc1=a[3].cpu().numpy(),a[4].cpu().numpy()
            mu0,sc0=c[3].cpu().numpy(),c[4].cpu().numpy()
            observed=b.durations.cpu().numpy();count=b.counts.cpu().numpy()
            labels=b.labels.cpu().numpy()
            for tr,(start,end) in zip(part,b.trace_slices):
                for j in range(start,end):
                    if not math.isfinite(float(observed[j])):continue
                    bag=tuple((vocab.id_to_token[k],int(n)) for k,n in enumerate(count[j]) if n)
                    key=(tr.entry,vocab.id_to_token[int(labels[j])],bag)
                    groups[key]['x'].append(float(observed[j]))
                    for name,mu,sc in [('Full',mu1,sc1),('No child',mu0,sc0)]:
                        groups[key][name+'_mu'].append(float(mu[j]));groups[key][name+'_scale'].append(float(sc[j]))
    by_op=defaultdict(list)
    for k,v in groups.items():
        if len(v['x'])>=100:by_op[k[:2]].append(k)
    candidates=[]
    for op,keys in by_op.items():
        if len(keys)<2:continue
        keys=sorted(keys,key=lambda k:(-len(groups[k]['x']),str(k[2])))[:8]
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                gap=abs(float(np.median(groups[a]['x']))-float(np.median(groups[b]['x'])))
                candidates.append((gap,min(len(groups[a]['x']),len(groups[b]['x'])),op,a,b))
    if not candidates:raise RuntimeError('No same-entry/operation pair with >=100 normal VAL spans per condition')
    _,_,op,a,b=max(candidates,key=lambda z:(z[0],z[1],str(z[2]),str(z[3]),str(z[4])))
    selected=[a,b]
    fig,axes=plt.subplots(1,2,figsize=(10,5),facecolor='white',sharey=False)
    rows=[]
    for ax,key in zip(axes,selected):
        v=groups[key];raw=np.expm1(v['x']);high=float(np.quantile(raw,.995));grid=np.linspace(0,max(high,1.),300)
        ax.hist(raw,bins=35,density=True,color='#d7dde5',edgecolor='white',linewidth=.3,label='Observed VAL')
        for name,color in [('Full','#1769aa'),('No child','#d05b37')]:
            mu=np.array(v[name+'_mu']);sc=np.array(v[name+'_scale'])
            density=np.mean(student_t.pdf((np.log1p(grid[:,None])-mu[None,:])/sc[None,:],df=4)/
                (sc[None,:]*(1+grid[:,None])),axis=1)
            ax.plot(grid,density,color=color,lw=1.25,label=name)
            z=(np.array(v['x'])-mu)/sc
            nll=float(np.mean(-student_t.logpdf(z,df=4)+np.log(sc)))
            rows.append(dict(dataset=ds,seed=seed,split='normal_VAL',entry=key[0],parent_operation=key[1],
                direct_child_bag=str(key[2]),n_spans=len(raw),model=name,observed_p10=float(np.quantile(raw,.1)),
                observed_median=float(np.median(raw)),observed_p90=float(np.quantile(raw,.9)),
                predicted_mu_log_mean=float(mu.mean()),predicted_scale_log_mean=float(sc.mean()),
                normal_val_nll_log_duration=nll))
        ax.set_xlim(0,high);ax.set_xlabel('Span duration (native units)');ax.set_ylabel('Density')
        ax.set_title(f'Condition {len(rows)//2}: n={len(raw)}',fontsize=10)
        ax.tick_params(labelsize=8);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle(f'{ds}: same entry and operation, different child calls',fontsize=10)
    fig.tight_layout();out=output/'figures';out.mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(out/f'duration_conditions.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    with (output/'DURATION_DISTRIBUTION_RESULTS.csv').open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('DURATION FIGURE PASS',op,len(groups[a]['x']),len(groups[b]['x']),flush=True)

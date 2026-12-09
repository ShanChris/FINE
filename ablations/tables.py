"""Summarize frozen FINE and JointBag scores; no fitting or TEST selection."""
import csv,gzip,json,math,statistics
from collections import Counter,defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve
DS=('GAIA','TrainTicket','AIOps2020','AIOps2022');SEEDS=(2027,2028,2029)
def read(p):
    if p.suffix == '.gz':
        with gzip.open(p,'rt',encoding='utf8',newline='') as f:return list(csv.DictReader(f))
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:raise AssertionError('No rows '+str(p))
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def best_f1(y,v):
    p,r,_=precision_recall_curve(y,v)
    return float(np.max(2*p*r/np.maximum(p+r,1e-30)))
def thresholds(rows,key):
    by=defaultdict(list)
    for r in rows:by[r['entry']].append(float(r[key]))
    return {e:float(np.quantile(x,.95,method='higher')) for e,x in by.items()}
def score_rows(meta,test,val,key):
    t={r['trace_id']:r for r in test};v={r['trace_id']:r for r in val}
    assert set(t)==set(meta) and not(set(t)&set(v))
    th=thresholds(val,key);out=[]
    for tid,m in meta.items():
        r=t[tid];assert r['entry']==m['entry'] and int(r['y_type'])==int(m['y_type'])
        x=float(r[key]);assert math.isfinite(x)
        out.append(dict(**m,score=x,threshold=th[m['entry']],alert=int(x>th[m['entry']])))
    return out
def overall(ds,seed,method,branch,rows):
    y=np.array([int(r['y_type'])!=0 for r in rows]);v=np.array([r['score'] for r in rows]);a=np.array([r['alert'] for r in rows]);types=np.array([int(r['y_type']) for r in rows])
    return dict(dataset=ds,seed=seed,method=method,branch=branch,test_n=len(rows),normal_n=int((~y).sum()),anomaly_n=int(y.sum()),
        pure_structure_n=int((types==2).sum()),structure_any_n=int(np.isin(types,[2,3]).sum()),
        auroc=roc_auc_score(y,v),auprc=average_precision_score(y,v),best_f1=best_f1(y,v),
        val95_fpr=float(a[~y].mean()),pure_structure_tpr=float(a[types==2].mean()) if (types==2).any() else '',
        structure_any_tpr=float(a[np.isin(types,[2,3])].mean()) if np.isin(types,[2,3]).any() else '')
def summary(output, frequency_root, score_paths, datasets=DS, seeds=SEEDS):
    comparisons=[];groups=[];historical=[]
    for ds in datasets:
        freq=read(frequency_root/f'frequency_{ds}.csv');meta={r['trace_id']:r for r in freq}
        hist=read(frequency_root/f'combination_{ds}.csv')
        for h in hist:
            historical.append(dict(**h,unseen_with_all_factors_seen=int(int(h['fit_combination_count'])==0 and int(h['min_factor_support'])>0),
                unseen_with_all_factors_ge5=int(int(h['fit_combination_count'])==0 and int(h['min_factor_support'])>=5),
                unseen_with_all_factors_ge30=int(int(h['fit_combination_count'])==0 and int(h['min_factor_support'])>=30),
                unseen_with_all_factors_ge100=int(int(h['fit_combination_count'])==0 and int(h['min_factor_support'])>=100)))
        for seed in seeds:
            methods=[(name, *map(read, score_paths(name, ds, seed))) for name in ('FINE','JointBag')]
            for method,test,val in methods:
                for branch,key in (('Call','call_event'),('Full','joint_extent_event')):
                    rows=score_rows(meta,test,val,key)
                    comparisons.append(overall(ds,seed,method,branch,rows))
                    by=defaultdict(list)
                    for r in rows:by[(r['bag_band'],int(r['y_type'])==0)].append(r)
                    for band in ('0','1-4','5-29','30+'):
                        for population in ('normal','pure_structure','structure_any'):
                            rr=[r for r in rows if r['bag_band']==band and ((int(r['y_type'])==0) if population=='normal' else (int(r['y_type'])==2 if population=='pure_structure' else int(r['y_type']) in (2,3)))]
                            groups.append(dict(dataset=ds,seed=seed,method=method,branch=branch,bag_band=band,population=population,
                                n=len(rr),alert_n=sum(r['alert'] for r in rr),rate=sum(r['alert'] for r in rr)/len(rr) if rr else '',
                                median_nodes=statistics.median(int(r['n_nodes']) for r in rr) if rr else '',
                                median_min_factor_support=statistics.median(int(r['min_factor_support']) for r in rr) if rr else '',
                                unseen_bag_all_factors_ge30_n=sum(int(r['min_bag_fit_count'])==0 and int(r['min_factor_support'])>=30 for r in rr)))
                    for population in ('normal','pure_structure','structure_any'):
                        rr=[r for r in rows if int(r['min_bag_fit_count'])==0 and int(r['min_factor_support'])>=30 and
                            ((int(r['y_type'])==0) if population=='normal' else (int(r['y_type'])==2 if population=='pure_structure' else int(r['y_type']) in (2,3)))]
                        groups.append(dict(dataset=ds,seed=seed,method=method,branch=branch,bag_band='0_factors_ge30',population=population,
                            n=len(rr),alert_n=sum(r['alert'] for r in rr),rate=sum(r['alert'] for r in rr)/len(rr) if rr else '',
                            median_nodes=statistics.median(int(r['n_nodes']) for r in rr) if rr else '',
                            median_min_factor_support=statistics.median(int(r['min_factor_support']) for r in rr) if rr else '',
                            unseen_bag_all_factors_ge30_n=len(rr)))
    write(output/'HISTORICAL_SUPPORT.csv',historical)
    write(output/'FREQUENCY_GROUP_RESULTS.csv',groups)
    write(output/'JOINT_MODEL_COMPARISON.csv',comparisons)

BRANCHES={'Direct-child calls':'call_event','Descendant count':'subtree_event','Structural score':'call_extent_event',
          'Conditional duration':'duration_event','Full model':'joint_extent_event'}

def structural(output, score_paths, datasets=DS, seeds=SEEDS):
    out=[]
    for ds in datasets:
        for seed in seeds:
            test,val=map(read,score_paths('FINE',ds,seed))
            assert len({r['trace_id'] for r in test})==len(test) and not({r['trace_id'] for r in test}&{r['trace_id'] for r in val})
            for name,key in BRANCHES.items():
                refs=defaultdict(list)
                for r in val:
                    v=float(r[key]);
                    if math.isfinite(v):refs[r['entry']].append(v)
                th={e:float(np.quantile(v,.95,method='higher')) for e,v in refs.items()}
                x=np.array([float(r[key]) for r in test]);y=np.array([int(r['y_type']) for r in test]);valid=np.isfinite(x)
                pred=np.array([float(r[key])>th[r['entry']] if math.isfinite(float(r[key])) else False for r in test])
                for typ,mask in [('overall',y!=0),('pure_structure',y==2),('pure_latency',y==1),('both',y==3)]:
                    use=valid & ((y==0)|mask);positive=use & mask;normal=use & (y==0)
                    out.append(dict(dataset=ds,seed=seed,branch=name,anomaly_type=typ,test_n=int(use.sum()),normal_n=int(normal.sum()),
                        anomaly_n=int(positive.sum()),auroc=float(roc_auc_score(mask[use],x[use])) if positive.any() else '',
                        auprc=float(average_precision_score(mask[use],x[use])) if positive.any() else '',
                        val95_fpr=float(pred[normal].mean()) if normal.any() else '',
                        val95_tpr=float(pred[positive].mean()) if positive.any() else ''))
    write(output/'STRUCTURAL_SCORE_RESULTS.csv',out)
    print('BRANCH SCORES',len(out),flush=True)


def records(cohort, split):
    with (cohort/(split+'.jsonl')).open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line);yield r['trace_id'],r['entry'],int(r['n_spans']),int(r['y_type'])
def gaia_length(cohort, output):
    hist=defaultdict(Counter)
    for _,entry,n,_ in records(cohort, 'train'):hist[entry][n]+=1
    def score(entry,n):
        c=hist[entry];total=sum(c.values());lo=sum(v for k,v in c.items() if k<=n);hi=sum(v for k,v in c.items() if k>=n)
        return -math.log(min(1.,2*min((lo+1)/(total+1),(hi+1)/(total+1))))
    refs=defaultdict(list)
    for _,entry,n,_ in records(cohort, 'cal_A'):refs[entry].append(score(entry,n))
    th={e:np.quantile(v,.95,method='higher') for e,v in refs.items()}
    test=[dict(trace_id=tid,entry=e,y_type=y,n_nodes=n,score=score(e,n),alert=int(score(e,n)>th[e])) for tid,e,n,y in records(cohort, 'test')]
    out=[];y=np.array([r['y_type'] for r in test]);x=np.array([r['score'] for r in test]);pred=np.array([r['alert'] for r in test])
    for name,mask in [('overall',y!=0),('pure_structure',y==2),('pure_latency',y==1),('both',y==3)]:
        use=(y==0)|mask;positive=use&mask;normal=use&(y==0)
        out.append(dict(dataset='GAIA',seed='fit_only_shared',branch='Trace length baseline',anomaly_type=name,
            test_n=int(use.sum()),normal_n=int(normal.sum()),anomaly_n=int(positive.sum()),
            auroc=float(roc_auc_score(mask[use],x[use])) if positive.any() else '',
            auprc=float(average_precision_score(mask[use],x[use])) if positive.any() else '',
            val95_fpr=float(pred[normal].mean()),val95_tpr=float(pred[positive].mean()) if positive.any() else ''))
    with (output/'GAIA_LENGTH_RESULTS.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
    print('GAIA LENGTH PASS',len(test),flush=True)

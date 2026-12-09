"""Fit-normal-only E1/E3 tree, direct-bag and factor support audit."""
from __future__ import annotations
import csv,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
from ablations.jointbag import jl

def write_csv(path,rows):
    if not rows:raise AssertionError('No rows')
    with Path(path).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def tree_features(r):
    spans=r['spans'];ids={str(s['span_id']):i for i,s in enumerate(spans)}
    if len(ids)!=len(spans):raise AssertionError('Duplicate span')
    children=[[] for _ in spans];root=[]
    for i,s in enumerate(spans):
        p=s.get('parent_span_id')
        if p is None:root.append(i)
        elif str(p) in ids:children[ids[str(p)]].append(i)
        else:raise AssertionError('Unmatched parent')
    if len(root)!=1:raise AssertionError('Multiple roots')
    order=[];q=[root[0]]
    for i in q:order.append(i);q.extend(children[i])
    if len(order)!=len(spans) or len(set(order))!=len(spans):raise AssertionError('Broken tree')
    labels=[str(s['operation_label']) for s in spans]
    bags=[tuple(sorted(Counter(labels[j] for j in cs).items())) for cs in children]
    sig={}
    for i in reversed(order):sig[i]=(labels[i],tuple(sorted(sig[j] for j in children[i])))
    return sig[root[0]],labels,bags

def band(n):
    return '0' if n==0 else '1-4' if n<=4 else '5-29' if n<=29 else '30+'

def build(ds, cohort_root, output):
    trees=Counter();bags=Counter();factors=Counter();vocab=set();nfit=0;nspan=0
    # First pass fixes candidate operation vocabulary using fit normal only.
    for r in jl(cohort_root/ds/'train.jsonl'):
        if int(r['y_type'])!=0:raise AssertionError('Train contains anomalies')
        nfit+=1
        vocab.update(str(s['operation_label']) for s in r['spans'])
    if nfit==0:raise AssertionError('Empty fit')
    vocab=sorted(vocab);vocab_set=set(vocab)
    for r in jl(cohort_root/ds/'train.jsonl'):
        sig,labels,bb=tree_features(r);trees[(r['entry'],sig)]+=1
        for label,bag in zip(labels,bb):
            bags[(r['entry'],label,bag)]+=1;nspan+=1
            c=dict(bag)
            for child in vocab:
                factors[(r['entry'],label,child,c.get(child,0))]+=1
    rows=[];ids=set();combo_test=Counter();combo_info={}
    for r in jl(cohort_root/ds/'test.jsonl'):
        tid=r['trace_id']
        if tid in ids:raise AssertionError('Duplicate TEST ID')
        ids.add(tid)
        sig,labels,bb=tree_features(r)
        bagcounts=[bags[(r['entry'],label,bag)] for label,bag in zip(labels,bb)]
        fs=[]
        for label,bag in zip(labels,bb):
            c=dict(bag)
            local=[factors[(r['entry'],label,child,c.get(child,0))] for child in vocab]
            local.extend(0 for child in c if child not in vocab_set)
            fs.extend(local)
            key=(r['entry'],label,bag)
            combo_test[key]+=1
            if key not in combo_info:
                combo_info[key]=(bags[key],min(local),sum(local)/len(local),sum(x==0 for x in local),len(local))
        rows.append(dict(dataset=ds,trace_id=tid,entry=r['entry'],y_type=int(r['y_type']),n_nodes=len(labels),
            tree_fit_count=trees[(r['entry'],sig)],tree_band=band(trees[(r['entry'],sig)]),
            min_bag_fit_count=min(bagcounts),bag_band=band(min(bagcounts)),
            mean_bag_fit_count=sum(bagcounts)/len(bagcounts),
            unseen_bag_fraction=sum(x==0 for x in bagcounts)/len(bagcounts),
            min_factor_support=min(fs),mean_factor_support=sum(fs)/len(fs),
            rare_bag_supported=int(min(bagcounts)<=4 and min(fs)>=30),
            unseen_tree_supported=int(trees[(r['entry'],sig)]==0 and min(fs)>=30)))
    expected=json.loads((cohort_root/ds/'cohort_manifest.json').read_text(encoding='utf8'))['counts']
    if nfit!=expected['train'] or len(rows)!=expected['test']:raise AssertionError('Cohort count mismatch')
    write_csv(output/f'frequency_{ds}.csv',rows)
    combo_rows=[]
    for key,count in sorted(combo_test.items(),key=lambda z:(z[0][0],z[0][1],z[0][2])):
        entry,parent,bag=key;fit_count,min_support,mean_support,unseen_factors,factor_n=combo_info[key]
        combo_rows.append(dict(dataset=ds,entry=entry,parent_operation=parent,
            direct_child_bag=json.dumps(bag,ensure_ascii=False,separators=(',',':')),
            fit_combination_count=fit_count,test_span_occurrences=count,
            min_factor_support=min_support,mean_factor_support=mean_support,
            unseen_factor_events=unseen_factors,factor_events=factor_n))
    write_csv(output/f'combination_{ds}.csv',combo_rows)
    (output/f'frequency_{ds}.json').write_text(json.dumps(dict(dataset=ds,fit_trace_n=nfit,fit_span_n=nspan,
        fit_operation_vocab=len(vocab),fit_tree_categories=len(trees),fit_bag_categories=len(bags),
        test_n=len(rows),test_pure_structure_n=sum(x['y_type']==2 for x in rows)),indent=2),encoding='utf8')
    print(ds,nfit,nspan,len(rows),len(trees),len(bags),flush=True)

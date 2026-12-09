"""Train and score the complete-combination invocation ablation."""
from __future__ import annotations
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import necm_execution as core
import run_necm_converged as runner
from frozen_protocol import verify_test_cohort
from reproduce_main import restore_export
from tadexp.schema import SpanRecord, TraceRecord

SCORES=('call_event','call_native_event','subtree_event','call_extent_event','joint_extent_event')


def vocabulary_for_checkpoint(saved, registry):
    vocab = core.FitVocabulary.__new__(core.FitVocabulary)
    vocab.id_to_token = list(saved['vocab'])
    vocab.entries = list(saved['entries'])
    vocab.size = len(vocab.id_to_token)
    vocab.token_to_id = {token: i for i, token in enumerate(vocab.id_to_token)}
    vocab.raw_to_fit = {i: vocab.token_to_id.get(token, 1) for i, token in enumerate(registry.tokens)}
    vocab.entry_to_id = {entry: i for i, entry in enumerate(vocab.entries)}
    return vocab


def load_full(dataset, seed, registry, device, full_root):
    path = full_root / f'seed_{seed}' / dataset
    _, prior, saved = restore_export(path/'necm_model.pt', 'cpu')
    vocab = vocabulary_for_checkpoint(saved, registry)
    return saved['state_dict'], saved['args'], vocab, prior, saved['extent_cap'], path


def create_model(state, params, extent_cap, mapping, other_id, device):
    return JointBagNet(
        state['count_prior'].shape[1],
        len(state['continue_prior']) // state['count_prior'].shape[1],
        state['count_prior'], state['continue_prior'],
        hidden=params['hidden'], emb_dim=params['embedding'], df=params['df'],
        extent_prior=state['extent_prior'], extent_cap=extent_cap,
        bag_mapping=mapping, other_id=other_id,
    ).to(device)


def jl(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    os.replace(tmp,path)

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Empty CSV '+str(path))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def as_trace(obj):
    spans=[]
    for s in obj['spans']:
        spans.append(SpanRecord(trace_id=obj['trace_id'],span_id=str(s['span_id']),parent_span_id=s.get('parent_span_id'),
            start_time=float(s['start_time']) if s.get('start_time') not in (None,'') else None,
            duration=float(s['duration']),service_name=str(s.get('service_name') or '<unknown-service>'),
            status_code=str(s['status_code']) if s.get('status_code') is not None else None,
            operation_name=s.get('operation_name') or None))
    return TraceRecord(obj['trace_id'],tuple(spans),anomaly_type=int(obj['y_type']))

def load_compact(cohort_root,ds,splits):
    registry=core.IdentityRegistry();out={}
    for split in splits:
        items=[];ids=set()
        file_split = 'cal_A' if split == 'cal_B' else split
        if split == 'cal_B' and 'cal_A' in out:
            out[split] = out['cal_A']
            continue
        for obj in jl(cohort_root/ds/(file_split+'.jsonl')):
            if obj['trace_id'] in ids:raise AssertionError('Duplicate '+split+' ID')
            ids.add(obj['trace_id'])
            if split!='test' and int(obj['y_type'])!=0:raise AssertionError('Non-normal history')
            t=core.compact_raw_trace(as_trace(obj),ds,registry)
            if t is None:raise AssertionError('Malformed frozen cohort')
            items.append(t)
        out[split]=items
    sets={k:{x.trace_id for x in v} for k,v in out.items()}
    assert not (sets.get('train',set()) & sets.get('cal_A',set()) or
                sets.get('train',set()) & sets.get('test',set()) or
                sets.get('cal_A',set()) & sets.get('test',set()))
    if 'cal_B' in sets:assert sets['cal_B']==sets['cal_A']
    counts=json.loads((cohort_root/ds/'cohort_manifest.json').read_text(encoding='utf8'))['counts']
    if any(len(rows)!=counts[split] for split,rows in out.items()):
        raise ValueError(f'{ds}: inconsistent cohort counts')
    if 'test' in out:
        verify_test_cohort(ds,out['test'])
    return registry,out

def bag_key(counts):
    return tuple((i,int(v)) for i,v in enumerate(counts) if v)

def build_bags(train,vocab):
    freq=Counter();node_n=0
    for t in train:
        counts=core.counts_for_labels(vocab.map_labels(t.labels),t.parents,vocab.size)
        freq.update(bag_key(row) for row in counts);node_n+=len(counts)
    keep=[k for k,n in sorted(freq.items(),key=lambda kv:(-kv[1],kv[0])) if n>=5][:512]
    if len(keep)==len(freq):keep=keep[:-1]
    other=node_n-sum(freq[k] for k in keep)
    if other<=0:raise AssertionError('OTHER has no fit training examples')
    mapping={k:i for i,k in enumerate(keep)}
    return keep,mapping,len(keep),dict(total_fit_nodes=node_n,unique_fit_bags=len(freq),retained=len(keep),
                                      other_fit_nodes=other,other_fit_rate=other/node_n)

class JointBagNet(core.ExecutionContinuationNet):
    def __init__(self,*args,bag_mapping,other_id,**kwargs):
        super().__init__(*args,**kwargs)
        self.bag_mapping=bag_mapping;self.other_id=other_id
        self.bag_head=nn.Linear(self.cell.hidden_size,other_id+1)
        nn.init.zeros_(self.bag_head.weight);nn.init.zeros_(self.bag_head.bias)
        self._context=None
        self.norm.register_forward_hook(lambda _module,_inp,out:setattr(self,'_context',out))

    def targets(self,b):
        arr=b.counts.detach().cpu().numpy()
        y=[self.bag_mapping.get(bag_key(x),self.other_id) for x in arr]
        return torch.as_tensor(y,device=b.labels.device,dtype=torch.long)

    def forward(self,b,return_extent=False):
        base=super().forward(b,return_extent=return_extent)
        return (*base,self.bag_head(self._context))

def loss_parts(model,b,mode):
    logits,tail,cont,mu,scale,ext_logits,ext_tail,bag_logits=model(b,return_extent=True)
    call=F.cross_entropy(bag_logits,model.targets(b))
    valid=torch.isfinite(b.durations)
    duration=(core.duration_nll(b.durations[valid],mu[valid],scale[valid],model.df).mean()
              if valid.any() else call.new_zeros(()))
    enll=core.extent_nll(ext_logits,ext_tail,b.descendants)
    roots=b.parents<0;nr=~roots
    extent=.5*enll[roots].mean()+(.5*enll[nr].mean() if nr.any() else .5*enll[roots].mean())
    total=call+duration+.5*extent
    return total,dict(call=float(call.detach()),duration=float(duration.detach()),extent=float(extent.detach()),
                      total=float((call+duration+.5*extent).detach()))

def batches(rows,size=32):
    for i in range(0,len(rows),size):yield rows[i:i+size]

@torch.no_grad()
def validate(model,rows,vocab,duration,device,mode):
    model.eval();s=defaultdict(float);n=0
    for part in batches(rows):
        b=core.make_batch(part,vocab,duration,device)
        _,v=loss_parts(model,b,mode)
        for k,x in v.items():s[k]+=x*len(part)
        n+=len(part)
    return {k:x/n for k,x in s.items()}

def save_training(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)

def train_one(ds,seed,registry,cohorts,device,full_root,output,budget):
    mode='EndToEnd'
    target=output/'EndToEnd'/str(seed)/ds;target.mkdir(parents=True,exist_ok=True)
    complete=target/'TRAINING_COMPLETE.json'
    if complete.exists():return
    state,params,vocab,duration,cap,full_path=load_full(ds,seed,registry,device,full_root)
    keep,mapping,other,bag_info=build_bags(cohorts['train'],vocab)
    rng_seed=seed;torch.manual_seed(rng_seed);np.random.seed(rng_seed);random.seed(rng_seed)
    if device=='cuda':torch.cuda.manual_seed_all(rng_seed)
    model=create_model(state,params,cap,mapping,other,device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=params['lr'],weight_decay=params['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=5,min_lr=2e-5)
    latest=target/'trainer_latest.pt'
    if latest.exists():
        saved=runner.trusted_load(latest)
        if saved['dataset']!=ds or saved['seed']!=seed or saved['mode']!=mode or saved['budget']!=budget or saved['device']!=device:
            raise AssertionError('Resume config mismatch')
        model.load_state_dict(saved['state']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);runner.unpack_rng(saved['rng'])
        hist=saved['hist'];best=saved['best'];best_epoch=saved['best_epoch'];best_state=saved['best_state'];bad=saved['bad'];start=saved['epoch']+1
    else:
        hist=[];best=float('inf');best_epoch=0;best_state=None;bad=0;start=1
    for epoch in range(start,budget+1):
        model.train();order=np.random.permutation(len(cohorts['train']));s=defaultdict(float)
        for idx in batches(order):
            part=[cohorts['train'][int(i)] for i in idx]
            b=core.make_batch(part,vocab,duration,device)
            loss,stats=loss_parts(model,b,mode)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
            optimizer.step()
            for k,v in stats.items():s[k]+=v*len(part)
        val=validate(model,cohorts['cal_A'],vocab,duration,device,mode)
        selected=val['total']
        line=dict(epoch=epoch,lr=optimizer.param_groups[0]['lr'],fit_call=s['call']/len(cohorts['train']),
                  fit_duration=s['duration']/len(cohorts['train']),fit_extent=s['extent']/len(cohorts['train']),
                  val_call=val['call'],val_duration=val['duration'],val_extent=val['extent'],val_total=val['total'],selected=selected)
        hist.append(line)
        if selected<best-1e-5:
            best=selected;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
        else:bad+=1
        scheduler.step(selected)
        save_training(latest,dict(dataset=ds,seed=seed,mode=mode,budget=budget,device=device,epoch=epoch,
            state={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),rng=runner.pack_rng(),hist=hist,best=best,
            best_epoch=best_epoch,best_state=best_state,bad=bad,bag_vocab=keep,bag_info=bag_info))
        write_csv(target/'training.csv',hist)
        print(f'{mode} {ds} {seed} epoch {epoch}/{budget} cal_A call {val["call"]:.4f} total {val["total"]:.4f}',flush=True)
        if epoch>=15 and bad>=15:break
    save_json(complete,dict(dataset=ds,seed=seed,mode=mode,budget=budget,epochs_ran=hist[-1]['epoch'],
        best_epoch=best_epoch,best_cal_A=best,selection='val_total',
        stop_reason='patience' if bad>=15 else 'matched_full_budget',bag_info=bag_info,
        full_checkpoint=str(full_path/'necm_model.pt'),total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    print(f'TRAIN COMPLETE {mode} {ds} {seed}',flush=True)

@torch.no_grad()
def predict(model,rows,vocab,duration,device):
    model.eval();out=[]
    for part in batches(rows):
        b=core.make_batch(part,vocab,duration,device)
        logits,tail,cont,mu,scale,ext_logits,ext_tail,bag_logits=model(b,return_extent=True)
        original=core._score_arrays(model,b,logits,tail,cont,mu,scale,ext_logits,ext_tail)
        probs=F.softmax(bag_logits.double(),dim=-1)
        targets=model.targets(b)
        observed=probs.gather(1,targets[:,None])
        tails=(probs*(probs<=observed+1e-12)).sum(1).clamp(min=1e-300,max=1).cpu().numpy()
        other=targets.eq(model.other_id).cpu().numpy()
        for r,(a,c) in zip(original,b.trace_slices):
            native=core._correct_family(float(tails[a:c].min()),c-a)
            matched=core.joint_event_family_surprise(native,0.)
            for obsolete in ('continue_event','child_count_event','joint_event','joint_family_event',
                             'min_continue_tail','min_call_tail','stop_trigger_local_index',
                             'stop_trigger_label_id','stop_trigger_has_child','stop_trigger_depth'):
                r.pop(obsolete,None)
            r['call_native_event']=native;r['call_event']=matched
            r['call_extent_event']=core.joint_event_family_surprise(matched,r['subtree_event'])
            r['joint_extent_event']=core.joint_event_family_surprise(r['call_extent_event'],r['duration_event'])
            r['dominant']='call' if math.isnan(r['duration_event']) or matched>=r['duration_event'] else 'duration'
            r['other_span_count']=int(other[a:c].sum());r['span_count']=c-a
        out.extend(original)
    return out

def metrics(rows,scores,thresholds,key):
    y=np.array([r.y!=0 for r in rows]);yt=np.array([r.y for r in rows]);v=np.array([float(s[key]) for s in scores])
    pred=np.array([x>thresholds[r.entry][key] for r,x in zip(rows,v)])
    tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum())
    return dict(n=len(rows),normal_n=int((~y).sum()),anomaly_n=int(y.sum()),structure_n=int((yt==2).sum()),
        auroc=float(roc_auc_score(y,v)),auprc=float(average_precision_score(y,v)),
        fpr=float(pred[~y].mean()),tpr=float(pred[y].mean()),f1=2*tp/max(1,2*tp+fp+fn),
        structure_tpr=float(pred[yt==2].mean()) if (yt==2).any() else math.nan,
        lowfreq_normal_fpr=math.nan,call_zero_fraction=float((v==0).mean()))

@torch.no_grad()
def normal_nll_audit(model,full,rows,vocab,duration,device):
    model.eval();full.eval();s=defaultdict(float);n=0;retained=0
    for part in batches(rows):
        b=core.make_batch(part,vocab,duration,device)
        *_,bag_logits=model(b,return_extent=True)
        labels=model.targets(b)
        bag_nll=F.cross_entropy(bag_logits,labels,reduction='none')
        fl,ft,fc,_,_=full(b)
        fac_nll=core.hurdle_count_nll(fl,ft,fc,b.counts)
        mask=labels.ne(model.other_id)
        s['joint_all']+=float(bag_nll.sum());s['factorized_all']+=float(fac_nll.sum())
        s['joint_retained']+=float(bag_nll[mask].sum());s['factorized_retained']+=float(fac_nll[mask].sum())
        n+=len(labels);retained+=int(mask.sum())
    return dict(cal_A_spans=n,retained_spans=retained,other_spans=n-retained,
        jointbag_all_nll=s['joint_all']/n,factorized_all_nll=s['factorized_all']/n,
        jointbag_retained_nll=s['joint_retained']/retained if retained else math.nan,
        factorized_retained_nll=s['factorized_retained']/retained if retained else math.nan,
        warning='OTHER pools multiple exact outcomes; all-category NLL values have different sample spaces')

def evaluate_one(ds,seed,registry,cohorts,device,full_root,output):
    mode='EndToEnd'
    target=output/'EndToEnd'/str(seed)/ds
    if (target/'EVALUATION_COMPLETE.json').exists():return
    if not (target/'TRAINING_COMPLETE.json').exists():raise AssertionError('Training not complete')
    if (target/'test_scores.csv').exists() or (target/'cal_B_scores.csv').exists():
        raise RuntimeError('Partial final evaluation; inspect before retry')
    state,params,vocab,duration,cap,full_path=load_full(ds,seed,registry,device,full_root)
    saved=runner.trusted_load(target/'trainer_latest.pt')
    keep=saved['bag_vocab'];mapping={tuple(tuple(z) for z in k):i for i,k in enumerate(keep)}
    model=create_model(state,params,cap,mapping,len(keep),device)
    model.load_state_dict(saved['best_state'])
    full=core.ExecutionContinuationNet(vocab.size,len(vocab.entries),state['count_prior'],state['continue_prior'],
        hidden=params['hidden'],emb_dim=params['embedding'],df=params['df'],extent_prior=state['extent_prior'],extent_cap=cap).to(device)
    full.load_state_dict(state)
    nll=normal_nll_audit(model,full,cohorts['cal_A'],vocab,duration,device)
    save_json(target/'NLL_AUDIT.json',nll)
    cal=predict(model,cohorts['cal_B'],vocab,duration,device)
    refs=defaultdict(lambda:defaultdict(list))
    for r,s in zip(cohorts['cal_B'],cal):
        for k in SCORES:refs[r.entry][k].append(float(s[k]))
    th={e:{k:float(np.quantile(v,.95,method='higher')) for k,v in ss.items()} for e,ss in refs.items()}
    test=predict(model,cohorts['test'],vocab,duration,device)
    calrows=[dict(trace_id=r.trace_id,entry=r.entry,**s) for r,s in zip(cohorts['cal_B'],cal)]
    testrows=[dict(trace_id=r.trace_id,entry=r.entry,y_type=r.y,n_nodes=len(r.labels),**s) for r,s in zip(cohorts['test'],test)]
    write_csv(target/'cal_B_scores.csv',calrows)
    write_csv(target/'test_scores.csv',testrows)
    write_csv(target/'thresholds.csv',[dict(entry=e,score=k,threshold=v) for e,ss in sorted(th.items()) for k,v in sorted(ss.items())])
    vals=[dict(dataset=ds,seed=seed,mode=mode,score=k,**metrics(cohorts['test'],test,th,k)) for k in SCORES]
    write_csv(target/'metrics.csv',vals)
    save_json(target/'EVALUATION_COMPLETE.json',dict(dataset=ds,seed=seed,mode=mode,cal_B=len(cal),test=len(test),
        source_checkpoint=str(target/'trainer_latest.pt'),selected_epoch=saved['best_epoch']))
    print(f'EVAL COMPLETE {mode} {ds} {seed}',flush=True)

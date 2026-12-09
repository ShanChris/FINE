"""Training, checkpoint management, and evaluation for FINE."""
from __future__ import annotations
import argparse
import csv
import copy
import os
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve

from fine_protocol import build_partition, percentile_higher, DurationEB, split_calibration
from frozen_protocol import verify_frozen_splits
from tadexp.io import iter_dataset_traces,dataset_selection_manifest
from tadexp.paths import resolve_data_root
from necm_execution import (IdentityRegistry,FitVocabulary,compact_raw_trace,
    fit_count_priors,fit_continuation_priors,fit_extent_priors,make_batch,ExecutionContinuationNet,training_loss,score_batch,
    score_batch_component_audit)

DATASETS=('AIOps2020','GAIA','TrainTicket','AIOps2022')
SCORES=('continue_event','child_count_event','call_event','duration_event','joint_event','joint_family_event',
        'root_extent_event','subtree_event','call_extent_event','joint_extent_event')

def log(s):print(f'[NECM {time.strftime("%H:%M:%S")}] {s}',flush=True)

def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def fit_duration_prior(train,vocab,registry,shrink=20.,floor=.15,df=4.):
    """Fit hierarchical empirical Bayes latency priors from training traces."""
    prior=DurationEB(shrink=shrink,floor_log=floor,df=df)
    for t in train:
        labs=[registry.tokens[int(x)] for x in t.labels]
        for i,x in enumerate(t.durations):
            if not math.isfinite(float(x)):
                continue
            parent='<ROOT>' if t.parents[i]<0 else labs[int(t.parents[i])]
            node=labs[i]
            for k in (('G',),('E',t.entry),('N',t.entry,node),('P',t.entry,parent,node)):
                prior.stats[k].add(float(x))
            prior.nspans+=1
    if prior.nspans==0:raise ValueError('No valid fit durations')
    return prior

def cap_fit_history(fit, cap):
    by=defaultdict(list)
    for row in fit:by[row.entry].append(row)
    chosen=[]
    for e,part in by.items():
        chosen.extend(sorted(part,key=lambda r:(r.time,r.trace_id))[-cap:])
    return chosen

def batches(items,bs):
    for i in range(0,len(items),bs):
        yield items[i:i+bs]

@torch.no_grad()
def predict(rows, model, vocab, duration, device, batch_size, step_name='score'):
    model.eval();out=[]
    for batch in batches(rows,batch_size):
        b=make_batch(batch,vocab,duration,device)
        out.extend(score_batch(model,b))
    return out


def calibrate(cal_B, scores, fpr):
    refs=defaultdict(lambda:defaultdict(list))
    for row,s in zip(cal_B,scores):
        for k in SCORES:
            x=float(s[k])
            if not math.isfinite(x):
                if k=='duration_event':continue
                raise ValueError('Non-finite calibration score '+k)
            refs[row.entry][k].append(x)
    return {e:{k:percentile_higher(v,1-fpr) for k,v in ss.items()}
            for e,ss in refs.items()}


def performance(ds, rows, scores, thresholds):
    yy=np.asarray([t.y!=0 for t in rows],dtype=bool)
    kinds=np.asarray([t.y for t in rows],dtype=int)
    if yy.sum()==0 or (~yy).sum()==0:raise ValueError('Must contain normals and anomalies')
    result=[]
    for key in SCORES:
        values=np.asarray([s[key] for s in scores],dtype=float)
        finite=np.isfinite(values)
        if key!='duration_event' and not finite.all():raise ValueError('Missing score '+key)
        if not finite.any() or not yy[finite].any() or not (~yy[finite]).any():continue
        testy=yy[finite];vals=values[finite]
        preds=np.asarray([values[i]>thresholds[rows[i].entry][key]
                          for i in np.flatnonzero(finite)],dtype=bool)
        # Report the frozen test calibration metrics and a separate oracle diagnostic.
        # The oracle is never used for model or threshold selection.
        tp=int(preds[testy].sum());fp=int(preds[~testy].sum())
        fn=int((~preds[testy]).sum())
        precision=tp/max(tp+fp,1)
        recall=tp/max(tp+fn,1)
        f1=2*precision*recall/max(precision+recall,1e-15)
        pp,rr,_=precision_recall_curve(testy,vals)
        best_f1=float(np.max(2*pp*rr/np.maximum(pp+rr,1e-15)))
        line={'dataset':ds,'score':key,'n':int(finite.sum()),
              'normal_n':int((~testy).sum()),'anomaly_n':int(testy.sum()),
              'auroc':float(roc_auc_score(testy,vals)),
              'auprc':float(average_precision_score(testy,vals)),
              'oracle_best_f1':best_f1,'cal_f1':float(f1),
              'cal_precision':float(precision),'cal_recall':float(recall),
              'fpr':float(preds[~testy].mean()),'tpr':float(preds[testy].mean()),
              'fp':int(preds[~testy].sum()),'tp':int(preds[testy].sum())}
        for k,name in ((1,'latency'),(2,'structure'),(3,'both')):
            mask=kinds[finite]==k
            line[f'n_{name}']=int(mask.sum())
            line[f'recall_{name}']=float(preds[mask].mean()) if mask.any() else None
        result.append(line)
    return result


def state_cpu(model):
    """Deterministic CPU snapshot of all parameters and buffers."""
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def save_atomic(path, obj):
    """Write temporary checkpoint in same directory, replace on success."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    try:
        torch.save(obj,temp)
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def trusted_load(path, device='cpu'):
    """For checkpoints generated by this script on this trusted local machine only."""
    # Optimizer/RNG dictionaries require pickle. Do not load untrusted weights.
    return torch.load(path,map_location=device,weights_only=False)


def pack_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def unpack_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def assert_same_resume_config(saved, current, dataset, vocab, extent_cap):
    if saved['dataset']!=dataset:raise ValueError('Resume dataset mismatch')
    if saved['vocab']!=vocab.id_to_token or saved['entries']!=vocab.entries:
        raise ValueError('Resume fit-only vocabulary mismatch')
    if saved['extent_cap']!=extent_cap:raise ValueError('Resume extent cap mismatch')
    keys=('history_fraction','cal_fraction','min_entry_normal','max_history_per_entry',
          'batch_size','hidden','embedding','lr','weight_decay','time_weight',
          'extent_weight','df','seed','scheduler','select_by','fpr',
          'min_epochs','patience','min_delta')
    for key in keys:
        if saved['params'][key]!=current[key]:
            raise ValueError(f'Resume config mismatch in {key}: {saved["params"][key]!r} vs {current[key]!r}')


def normal_validate(model, rows, vocab, prior, device, batch_size, tw, ew):
    """Same batch/trace weighting as the v0.3 historical total validation."""
    accum=defaultdict(float);n=0;model.eval()
    with torch.no_grad():
        for sub in batches(rows,batch_size):
            pack=make_batch(sub,vocab,prior,device)
            loss,parts=training_loss(model,pack,tw,ew)
            if not torch.isfinite(loss):raise ValueError('Nonfinite normal validation loss')
            w=len(sub);n+=w
            accum['total']+=float(loss)*w
            for k,v in parts.items():accum[k]+=v*w
    if n==0:raise ValueError('Empty normal validation')
    return {k:v/n for k,v in accum.items()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=['TrainTicket'])
    p.add_argument('--data-root',default=None)
    p.add_argument('--output-dir',default='results/necm_convergence_v02')
    p.add_argument('--verify-frozen-test',action='store_true',
                   help='Check the released TRAIN/VAL/TEST sizes and exact TEST cohort')
    p.add_argument('--history-fraction',type=float,default=.7)
    p.add_argument('--cal-fraction',type=float,default=.2)
    p.add_argument('--min-entry-normal',type=int,default=30)
    p.add_argument('--max-history-per-entry',type=int,default=10000)
    p.add_argument('--epochs',type=int,default=80,help='Maximum training epochs; early-stop on normal cal_A only')
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--min-epochs',type=int,default=15)
    p.add_argument('--min-delta',type=float,default=1e-5,help='Absolute validation improvement threshold')
    p.add_argument('--select-by',choices=['val_total','val_duration'],default='val_total',
                   help='Choose checkpoint BEFORE seeing test labels')
    p.add_argument('--scheduler',choices=['none','plateau'],default='plateau')
    p.add_argument('--train-only',action='store_true',help='Never score cal_B or test; leave saved best checkpoint')
    p.add_argument('--evaluate-only',action='store_true',help='Score a preselected model from finalized trainer checkpoint')
    p.add_argument('--resume',action='store_true',help='Resume exact optimizer/RNG state from latest trainer checkpoint')
    p.add_argument('--checkpoint-every',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--hidden',type=int,default=48)
    p.add_argument('--embedding',type=int,default=24)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--weight-decay',type=float,default=0.001)
    p.add_argument('--time-weight',type=float,default=1.)
    p.add_argument('--extent-weight',type=float,default=.5,help='Weight for neural descendant-count likelihood')
    p.add_argument('--df',type=float,default=4.)
    p.add_argument('--fpr',type=float,default=.05)
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--log-every',type=int,default=20000)
    p.add_argument('--save-checkpoint',action='store_true',help='Also save selected model state and priors after final evaluation')
    p.add_argument('--component-audit',action='store_true',
                   help='Score four predeclared statistical-prior/neural 2x2 variants under SAME train and calibration; one extra CSV')
    args=p.parse_args(argv)
    if not(0<args.history_fraction<1 and 0<args.cal_fraction<.5 and 0<args.fpr<.5):p.error('Invalid protocol fractions')
    if args.epochs<1 or args.patience<1 or args.min_epochs<1 or args.min_epochs>args.epochs or args.checkpoint_every<1 or args.batch_size<1 or args.max_history_per_entry<1 or args.hidden<2 or args.df<=2 or args.time_weight<0 or args.extent_weight<0:p.error('Invalid model/training arguments')
    if args.min_delta<0:p.error('--min-delta must be nonnegative')
    if sum((args.train_only,args.evaluate_only))>1:p.error('--train-only and --evaluate-only are mutually exclusive')
    if args.evaluate_only and args.resume:p.error('evaluate-only cannot resume training')
    frozen={'necm_extent_v03','necm_extent_v03_remaining'}
    if any(part.casefold() in frozen for part in Path(args.output_dir).parts):
        p.error('Refusing output beneath a frozen NECM v0.3 results directory')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA requested but unavailable; use --device cpu or install CUDA torch')
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    if device=='cuda':torch.cuda.manual_seed_all(args.seed)
    # The evaluation mode always loads the *saved* training hyperparameters.
    # This prevents a common failure: scoring a 120-epoch model with the default
    # 80-epoch CLI settings, or rebuilding an incompatible vocabulary/architecture.
    cli_args=args
    all_metrics=[]
    for ds in cli_args.datasets:
        if cli_args.evaluate_only:
            preflight_ckpt=Path(cli_args.output_dir)/ds/'necm_trainer_latest.pt'
            if not preflight_ckpt.is_file():
                raise FileNotFoundError(f'Missing finalized checkpoint: {preflight_ckpt}')
            preflight_state=trusted_load(preflight_ckpt)
            if not preflight_state.get('finished',False):
                raise ValueError(f'{ds}: training unfinished, cannot evaluate')
            args=argparse.Namespace(**preflight_state['params'])
            args.datasets=[ds]
            args.data_root=cli_args.data_root or args.data_root
            args.output_dir=cli_args.output_dir
            args.verify_frozen_test=cli_args.verify_frozen_test or getattr(args,'verify_frozen_test',False)
            args.device=(preflight_state['training_device'] if cli_args.device=='auto'
                         else cli_args.device)
            args.evaluate_only=True;args.train_only=False;args.resume=False
            args.component_audit=cli_args.component_audit
            args.log_every=cli_args.log_every
            args.save_checkpoint=cli_args.save_checkpoint
            log(f'{ds}: evaluation restores frozen training hyperparameters from checkpoint')
        else:
            args=cli_args
        if args.device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError(f'{ds}: checkpoint/config requests CUDA, but CUDA is unavailable')
        device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
        # Separate datasets do not share stochastic state in the runner.
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        if device=='cuda':torch.cuda.manual_seed_all(args.seed)
        root=resolve_data_root(args.data_root)
        start=time.perf_counter()
        log(f'{ds} reading TADBench; initial pickle deserialization is not streaming; fit cap does NOT shorten load')
        registry=IdentityRegistry();rows=[];dropped=0;invalid_durations=0
        for trace in iter_dataset_traces(root,ds,progress=log,progress_every=args.log_every):
            ob=compact_raw_trace(trace,ds,registry)
            if ob is None:dropped+=1;continue
            invalid_durations+=int((~np.isfinite(ob.durations)).sum())
            rows.append(ob)
        if dropped:raise ValueError(f'{ds}: {dropped} malformed traces; the released data cannot be reconstructed')
        fit,cal,future,meta=build_partition(rows,args.history_fraction,args.cal_fraction,args.min_entry_normal)
        rows.clear()
        cal_A,cal_B,cal_info=split_calibration(cal)
        train=cap_fit_history(fit,args.max_history_per_entry)
        if args.verify_frozen_test:
            verify_frozen_splits(ds,train,cal_A,future)
            log(f'{ds}: verified released TEST identities, entries and labels ({len(future):,} traces)')
        fit.clear();cal.clear()
        log(f'{ds}: train={len(train):,} cal_A={len(cal_A):,} cal_B={len(cal_B):,} test={len(future):,}; {len(registry.tokens)} raw node identities')
        vocab=FitVocabulary(train,registry)
        log(f'{ds}: fit-only vocab={vocab.size}, entries={len(vocab.entries)}')
        prior=fit_duration_prior(train,vocab,registry,df=args.df)
        count_prior=fit_count_priors(train,vocab)
        continue_prior=fit_continuation_priors(train,vocab)
        extent_prior,extent_cap=fit_extent_priors(train,vocab)
        model=ExecutionContinuationNet(vocab.size,len(vocab.entries),count_prior,continue_prior,hidden=args.hidden,emb_dim=args.embedding,df=args.df,
            extent_prior=extent_prior,extent_cap=extent_cap).to(device)
        log(f'{ds}: subtree descendant cap={extent_cap} (fit-only), root extent targets included')
        outdir=Path(args.output_dir)/ds
        outdir.mkdir(parents=True,exist_ok=True)
        latest_path=outdir/'necm_trainer_latest.pt'
        if (outdir/'necm_trace_scores.csv').exists():
            raise ValueError(f'{ds}: existing test score file found; refusing to overwrite: {outdir}')
        if args.evaluate_only:
            if not latest_path.is_file():raise FileNotFoundError(f'No trained checkpoint: {latest_path}')
            saved=trusted_load(latest_path)
            assert_same_resume_config(saved,vars(args),ds,vocab,extent_cap)
            if not saved.get('finished',False):
                raise ValueError('Trainer not finalized; resume or wait for early stopping')
            model.load_state_dict(saved['best_state'])
            best_val=float(saved['best_val']);hist=saved['hist']
            best_epoch=int(saved['best_epoch']);best_state=state_cpu(model)
            log(f'{ds}: evaluate-only selected epoch {saved["best_epoch"]} by {args.select_by}; best={best_val:.6f}')
        else:
            if latest_path.is_file() and not args.resume:
                raise ValueError(f'{ds}: previous training checkpoint exists; pass --resume or select a new output-dir')
            optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
            scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim,mode='min',factor=0.5,patience=5,min_lr=2e-5)
                if args.scheduler=='plateau' else None)
            best_val=math.inf;best_epoch=0;best_state=None;bad_epochs=0;hist=[]
            first_epoch=1
            if args.resume:
                if not latest_path.is_file():raise FileNotFoundError(f'No trainer checkpoint: {latest_path}')
                saved=trusted_load(latest_path)
                assert_same_resume_config(saved,vars(args),ds,vocab,extent_cap)
                if saved.get('training_device')!=device:
                    raise ValueError('Resume device mismatch; exact resume requires the same device')
                if saved.get('finished',False) and saved.get('stop_reason')!='budget':
                    raise ValueError('Training already early-stopped: use --evaluate-only or a new output-dir')
                if saved.get('finished',False) and int(saved['epoch'])>=args.epochs:
                    raise ValueError('Training already reached the requested epoch budget')
                model.load_state_dict(saved['model_state'])
                optim.load_state_dict(saved['optimizer_state'])
                if scheduler is not None:scheduler.load_state_dict(saved['scheduler_state'])
                best_val=float(saved['best_val']);best_epoch=int(saved['best_epoch'])
                best_state=saved['best_state'];bad_epochs=int(saved['bad_epochs']);hist=saved['hist']
                first_epoch=int(saved['epoch'])+1
                unpack_rng(saved['rng'])
                log(f'{ds}: exact resume after epoch {first_epoch-1}; best epoch {best_epoch}')
            for epoch in range(first_epoch,args.epochs+1):
                model.train();order=np.random.permutation(len(train));tot=0.;n=0;stats=defaultdict(float)
                for id_batch in batches(order,args.batch_size):
                    pack=make_batch([train[int(i)] for i in id_batch],vocab,prior,device)
                    loss,parts=training_loss(model,pack,args.time_weight,args.extent_weight)
                    if not torch.isfinite(loss):raise ValueError(f'{ds} epoch {epoch}: Nonfinite training loss')
                    optim.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.)
                    optim.step()
                    tot+=float(loss.detach())*len(id_batch);n+=len(id_batch)
                    for k,v in parts.items():stats[k]+=v*len(id_batch)
                validation=normal_validate(model,cal_A,vocab,prior,device,
                                           args.batch_size,args.time_weight,args.extent_weight)
                selection=validation['total'] if args.select_by=='val_total' else validation['time']
                line={'epoch':epoch,'fit_total':tot/n,'fit_count':stats['count']/n,
                      'fit_duration':stats['time']/n,'fit_extent':stats['extent']/n,
                      'normal_val_total':validation['total'],
                      'normal_val_count':validation['count'],
                      'normal_val_duration':validation['time'],
                      'normal_val_extent':validation['extent'],
                      'normal_val_selection':selection,'lr':optim.param_groups[0]['lr']}
                hist.append(line)
                # Persist normal-only component curves even if training is interrupted.
                curve_tmp=outdir/'necm_training.csv.tmp'
                write_csv(curve_tmp,hist)
                os.replace(curve_tmp,outdir/'necm_training.csv')
                log(f'{ds}: epoch {epoch}/{args.epochs} train={tot/n:.4f} '
                    f'[call {line["fit_count"]:.3f}, time {line["fit_duration"]:.3f}, '
                    f'extent {line["fit_extent"]:.3f}]; '
                    f'cal_A total={validation["total"]:.4f} '
                    f'call={validation["count"]:.4f} time={validation["time"]:.4f} '
                    f'extent={validation["extent"]:.4f}; lr={line["lr"]:.2g}')
                if selection<best_val-args.min_delta:
                    best_val=selection;best_epoch=epoch;bad_epochs=0
                    best_state=state_cpu(model)
                else:bad_epochs+=1
                if scheduler is not None:scheduler.step(selection)
                stopped=epoch>=args.min_epochs and bad_epochs>=args.patience
                finished=stopped or epoch==args.epochs
                if finished or epoch%args.checkpoint_every==0:
                    state={'dataset':ds,'params':vars(args),'vocab':list(vocab.id_to_token),
                           'entries':list(vocab.entries),'extent_cap':extent_cap,
                           'epoch':epoch,'finished':finished,'training_device':device,
                           'stop_reason':('patience' if stopped else 'budget' if finished else None),
                           'best_epoch':best_epoch,
                           'best_val':best_val,'bad_epochs':bad_epochs,'hist':hist,
                           'model_state':state_cpu(model),'optimizer_state':optim.state_dict(),
                           'scheduler_state':scheduler.state_dict() if scheduler is not None else None,
                           'best_state':best_state,'rng':pack_rng()}
                    save_atomic(latest_path,state)
                if stopped:
                    log(f'{ds}: early stopped at epoch {epoch}; selected epoch {best_epoch}')
                    break
            if best_state is None:raise ValueError('No finite validation checkpoint selected')
            model.load_state_dict(best_state)
            write_csv(outdir/'necm_training.csv',hist)
            (outdir/'TRAINING_SUMMARY.json').write_text(json.dumps({
                'dataset':ds,'best_epoch':best_epoch,'epochs_ran':hist[-1]['epoch'],
                'stop_reason':('patience' if stopped else 'budget'),
                'training_device':device,'elapsed_seconds_this_invocation':time.perf_counter()-start,
                'resumed_from_epoch':first_epoch-1,'lr_history':[r['lr'] for r in hist],
                'select_by':args.select_by,'best_cal_A_selection':best_val,
                'best_cal_A_components':{
                   'total':hist[best_epoch-1]['normal_val_total'],
                   'count':hist[best_epoch-1]['normal_val_count'],
                   'duration':hist[best_epoch-1]['normal_val_duration'],
                   'extent':hist[best_epoch-1]['normal_val_extent']},
                'training_only':args.train_only,'params':vars(args)},
                indent=2,ensure_ascii=False),encoding='utf8')
            log(f'{ds}: selected checkpoint epoch {best_epoch}; best cal_A {args.select_by}={best_val:.6f}')
            if args.train_only:
                log(f'{ds}: train-only done. No cal_B/test scoring performed.')
                continue
        log(f'{ds}: scoring independent normal calibration B')
        b_scores=predict(cal_B,model,vocab,prior,device,args.batch_size)
        thresholds=calibrate(cal_B,b_scores,args.fpr)
        write_csv(outdir/'necm_calB_scores.csv',[
            {'trace_id':r.trace_id,'entry':r.entry,'time':r.time,**sc}
            for r,sc in zip(cal_B,b_scores)])
        log(f'{ds}: scoring future traces (no model updates)')
        out_scores=[]
        for i in range(0,len(future),args.batch_size):
            out_scores.extend(predict(future[i:i+args.batch_size],model,vocab,prior,device,args.batch_size))
            if args.log_every and i+args.batch_size>=args.log_every and (i+args.batch_size)%args.log_every<args.batch_size:
                log(f'{ds}: future {min(i+args.batch_size,len(future)):,}/{len(future):,}')
        metrics=performance(ds,future,out_scores,thresholds)
        component_metrics=[]
        if args.component_audit:
            # Same finalized weights, fitted priors and strict normal cal_B.
            # The original main scores remain untouched and remain the default.
            def audit_predict(items):
                out={key:[] for key in ('pp','np','pn','nn')}
                for ib in batches(items,args.batch_size):
                    b=make_batch(ib,vocab,prior,device)
                    part=score_batch_component_audit(model,b)
                    for key in out:out[key].extend(part[key])
                return out
            log(f'{ds}: paired 2x2 component audit on normal cal B and SAME future cohort')
            pcal=audit_predict(cal_B)
            ptest=audit_predict(future)
            for variant in ('pp','np','pn','nn'):
                t=calibrate(cal_B,pcal[variant],args.fpr)
                for r in performance(ds,future,ptest[variant],t):
                    r['variant']=variant
                    r['count_head']='neural_hurdle' if variant[0]=='n' else 'fixed_fit_priors'
                    r['duration_head']='neural' if variant[1]=='n' else 'fixed_e7_prior'
                    component_metrics.append(r)
            # Audited neural-neural must match main branch numerically.
            for a,b in zip(out_scores,ptest['nn']):
                for key in SCORES:
                    x,y=a[key],b[key]
                    if math.isnan(x) and math.isnan(y):continue
                    if not math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-6):
                        raise ValueError(f'Component audit changed original NECM {key} score')
            log(f'{ds}: 2x2 audit summary (neural-neural is original NECM)')
            for variant in ('pp','np','pn','nn'):
                r=next(r for r in component_metrics if r['variant']==variant and r['score']=='joint_family_event')
                log(f'  {variant}: family joint AUROC={r["auroc"]:.4f}, AUPRC={r["auprc"]:.4f}, FPR={r["fpr"]:.4f}, TPR={r["tpr"]:.4f}')
        outdir=Path(args.output_dir)/ds;outdir.mkdir(parents=True,exist_ok=True)
        recs=[]
        for r,s in zip(future,out_scores):
            recs.append({'trace_id':r.trace_id,'entry':r.entry,'time':r.time,'y_type':r.y,'n_nodes':len(r.labels),**s})
        write_csv(outdir/'necm_trace_scores.csv',recs)
        write_csv(outdir/'necm_metrics.csv',metrics)
        if args.component_audit:
            write_csv(outdir/'necm_component_audit.csv',component_metrics)
        write_csv(outdir/'necm_training.csv',hist)
        write_csv(outdir/'necm_calibration.csv',[
            {'entry':e,'score':score,'threshold':v,'cal_B_n':sum(r.entry==e for r in cal_B)}
            for e,ss in sorted(thresholds.items()) for score,v in sorted(ss.items())])
        training_params=saved['params'] if args.evaluate_only else vars(args)
        manifest={'dataset':ds,'protocol':'E5 normal70 time fit/cal; E8 chronological calA/B; strict no-test-fit',
                  'params':training_params,'evaluation_params':vars(args),'n_loaded':len(train)+len(cal_A)+len(cal_B)+len(future),
                  'fit_before_cap':'see entry_split',
                  'counts':{'train_capped':len(train),'cal_A':len(cal_A),'cal_B':len(cal_B),'future':len(future),
                            'skipped_malformed':dropped,'invalid_duration_spans':invalid_durations},
                  'entry_split':meta,'cal_split':cal_info,
                  'fit_only_vocab':vocab.id_to_token,'best_val_normal_loss':best_val,
                  'train_history':hist,'loader':dataset_selection_manifest(root,ds),
                  'model_version':'NECM-v0.3-neural-subtree-extent-convergence-runner-v2',
                  'train_selection':{'selection':args.select_by, 'best_epoch':best_epoch,
                                     'best_normal_val_selected':best_val, 'training_epochs_ran':int(hist[-1]['epoch'])},
                  'extent_cap_fit_only':extent_cap,
                  'extent_definition':'exact number of descendants of each observed node, computed from observed parent links after prediction',
                  'probability_model':'P(N=0)=1-p_expand; P(N!=0)=p_expand * product child q_j(n_j) / (1-product child q_j(0))',
                  'score_variants':{'continue_event':'one stop/expand observation per span, within-family correction',
                                    'child_count_event':'per-child hurdle marginal tail, within-family correction',
                                    'call_event':'two call event families corrected and combined',
                                    'joint_event':'legacy v0.1 all-event-size penalty for diagnostic continuity only',
                                    'joint_family_event':'v0.2 call and duration score; retained for matched diagnostic',
                                    'root_extent_event':'one root descendant-count tail, no per-span multiplicity penalty',
                                    'subtree_event':'all observed node descendant-count tails, per-Trace Bonferroni correction',
                                    'call_extent_event':'v0.2 call evidence combined with subtree extent',
                                    'joint_extent_event':'three event families call, extent and duration; primary v0.3 score'},
                  'component_audit':{'enabled':bool(args.component_audit),
                      'variants':{'pp':'fixed continuation/count priors + fixed duration',
                                  'np':'neural continuation/count + fixed duration',
                                  'pn':'fixed continuation/count priors + neural duration',
                                  'nn':'neural continuation/count + neural duration'} if args.component_audit else {}},
                  'limits':['NECM v0.2 architecture differs from v0.1; scores/checkpoints not directly comparable without rerun.',
                           'The labels select an offline clean history and historical cutoff, but never enter prediction.',
                           'The counted events are direct children, and subtree extent is observed descendant count, not arbitrary cross-branch combinations.',
                           'Subtree size scores cannot identify a missing invocation that leaves each observed subtree size unchanged.',
                           'The fitted subtrees can be short due to missing instrumentation, not necessarily true service failures.',
                           'Hurdle-child tails are exact marginals; discrete two-sided tails with Bonferroni are conservative, not uniform p-values.',
                           'Fit-only continuation and count priors do not use anomaly labels.',
                           'No proven online deployment or version-change generalization.',
                           'Unknown test-only operation identities map to a single UNK token.'],
                  'elapsed_seconds':time.perf_counter()-start}
        (outdir/'necm_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        if args.save_checkpoint:
            torch.save({'state_dict':best_state,'vocab':vocab.id_to_token,'entries':vocab.entries,
                        'args':training_params,'extent_cap':extent_cap,
                        'duration_eb':{'df':prior.df,'shrink':prior.shrink,'floor':prior.floor,
                          'moments':[(list(key),m.n,m.s,m.q) for key,m in prior.stats.items()]}},
                       outdir/'necm_model.pt')
        all_metrics.extend(metrics)
        log(f'{ds}: done '+', '.join(f'{m["score"]} AUC={m["auroc"]:.4f} FPR={m["fpr"]:.3f}' for m in metrics))
    if all_metrics:
        write_csv(Path(args.output_dir)/'necm_all_metrics.csv',all_metrics)
    log('All requested datasets completed')

if __name__=='__main__':main()

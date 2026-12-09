"""Frozen FINE split rules and duration prior, extracted from the original implementation."""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np


def percentile_higher(values, quantile=.95):
    if not values:
        raise ValueError('Empty independent normal calibration cohort')
    a=np.asarray(values,dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError('Invalid calibration scores')
    return float(np.quantile(a,quantile,method='higher'))


def build_partition(rows,train_normal_fraction=.7,cal_fraction=.2,min_entry_normal=30):
    """Partition each eligible entry's traces at a cutoff from its normal timeline.

    Split the normal traces before the cutoff chronologically into fitting and
    calibration sets. Assign traces at or after the cutoff to the test set.
    """
    groups=defaultdict(list)
    for r in rows:groups[r.entry].append(r)
    fit=[];cal=[];future=[];meta=[]
    for entry,xs in sorted(groups.items()):
        normals=sorted((x for x in xs if x.y==0),key=lambda x:(x.time,x.trace_id))
        if len(normals)<min_entry_normal:
            meta.append({'entry':entry,'status':'insufficient_normals','normals':len(normals),'excluded':len(xs)})
            continue
        idx=int(train_normal_fraction*len(normals))
        if idx<10 or idx>=len(normals):
            raise ValueError(f'Invalid split size for {entry}')
        cutoff=normals[idx].time
        historical=[x for x in normals if x.time<cutoff]
        # strict test time and disjoint cohort; tie at boundary goes to future.
        cut_cal=int((1-cal_fraction)*len(historical))
        if cut_cal<5 or cut_cal>=len(historical):
            raise ValueError(f'Insufficient fit/cal at entry {entry}')
        first=historical[:cut_cal]
        second=historical[cut_cal:]
        cal_cut=second[0].time
        # never fit and calibrate same timestamp
        first=[x for x in historical if x.time<cal_cut]
        second=[x for x in historical if cal_cut<=x.time<cutoff]
        if not first or not second:
            raise ValueError(f'Historical identical timestamps prevent split for {entry}')
        post=[x for x in xs if x.time>=cutoff]
        fit.extend(first);cal.extend(second);future.extend(post)
        meta.append({'entry':entry,'status':'ok','normal_total':len(normals),
                     'cutoff':cutoff,'fit':len(first),'cal':len(second),'future':len(post),
                     'future_normals':sum(r.y==0 for r in post),
                     'future_anomalies':sum(r.y!=0 for r in post),
                     'pre_cut_anomalies_excluded':sum(r.y!=0 and r.time<cutoff for r in xs)})
    if not fit or not cal or not future:raise ValueError('Empty fit/cal/future partition')
    assert not (({r.trace_id for r in fit}&{r.trace_id for r in cal}) or
                ({r.trace_id for r in fit}&{r.trace_id for r in future}) or
                ({r.trace_id for r in cal}&{r.trace_id for r in future}))
    return fit,cal,sorted(future,key=lambda x:(x.time,x.trace_id)),meta


def split_calibration(cal):
    """First chronological half for event-tail reference A, second half for final B."""
    groups=defaultdict(list)
    for row in cal:groups[row.entry].append(row)
    ref=[];final=[];sizes=[]
    for e,rows in sorted(groups.items()):
        rows.sort(key=lambda r:(r.time,r.trace_id))
        cut=rows[len(rows)//2].time
        a=[r for r in rows if r.time<cut]
        b=[r for r in rows if r.time>=cut]
        if len(a)<15 or len(b)<15:raise ValueError(f'Too few independent calibration traces for {e}: {len(a)}, {len(b)}')
        assert max(r.time for r in a)<min(r.time for r in b)
        ref+=a;final+=b;sizes.append({'entry':e,'event_cal_A':len(a),'decision_cal_B':len(b),'cutoff_B':cut})
    return ref,final,sizes


class Moments:
    __slots__=('n','s','q')
    def __init__(self):self.n=0;self.s=0.;self.q=0.
    def add(self,x):self.n+=1;self.s+=x;self.q+=x*x
    def estimate(self):
        if not self.n:return (0,0.,0.)
        mu=self.s/self.n
        return (self.n,mu,max(0.,self.q/self.n-mu*mu))


class DurationEB:
    """Hierarchical empirical Bayes prior for log1p-transformed span latency.

    Estimate first and second moments from normal training traces. The
    hierarchy starts at the global level, then uses entry, (entry, node),
    and (entry, parent, node). Shrink each estimate toward the preceding level.
    """
    def __init__(self,shrink=20.,floor_log=.15,df=4.):
        self.shrink=float(shrink);self.floor=float(floor_log);self.df=float(df)
        if self.shrink<=0 or self.floor<=0 or self.df<=2:raise ValueError('Invalid duration hyperparameters')
        self.stats=defaultdict(Moments)
        self.cache={}
        self.nspans=0
    def _moments(self,key,prior):
        m=self.stats.get(key)
        if m is None or m.n==0:return prior
        n,mu,var=m.estimate()
        a=self.shrink
        m0,v0=prior
        out_mu=(n*mu+a*m0)/(n+a)
        second=(n*(var+mu*mu)+a*(v0+m0*m0))/(n+a)
        return (out_mu,max(self.floor**2,second-out_mu*out_mu))
    def params(self,level,entry,parent,node):
        key=(level,entry,parent,node)
        if key in self.cache:return self.cache[key]
        _,mu,var=self.stats[('G',)].estimate()
        prior=(mu,max(var,self.floor**2))
        prior=self._moments(('E',entry),prior)
        if level in ('node','edge'):
            prior=self._moments(('N',entry,node),prior)
        if level=='edge':
            prior=self._moments(('P',entry,parent,node),prior)
        if level not in ('entry','node','edge'):raise ValueError(level)
        ans=(prior[0],math.sqrt(prior[1]*(self.df-2.0)/self.df))  # Student-t variance = scale^2*df/(df-2)
        self.cache[key]=ans
        return ans

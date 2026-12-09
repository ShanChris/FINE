"""Core implementation of FINE: factorized invocation modeling,
conditional latency prediction, and trace-level anomaly scoring.
"""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.special import stdtr
import torch
from torch import nn
from torch.nn import functional as F

BUCKETS = 4               # 0, 1, 2, >=3
EXTENT_MIN_CAP = 16        # exact descendants 0..cap-1; >=cap geometric tail
EXTENT_MAX_CAP = 256
ROOT_LABEL = '<ROOT>'
UNK_LABEL = '<UNK>'

@dataclass(slots=True)
class CompactTrace:
    trace_id: str
    entry: str
    time: float
    y: int
    labels: np.ndarray            # raw integer IDs, topological ordering
    parents: np.ndarray           # -1 for root, parent index < child index
    durations: np.ndarray         # log1p(milliseconds or native duration unit); NaN if invalid
    depths: np.ndarray


def compact_raw_trace(trace, ds, identity_registry):
    """Use the project's repaired TADBench metadata and its native op_label.

    Returns None on duplicate span IDs, detached/multiple roots, or cycles;
    never invents missing parents and never drops individual child events.
    """
    from tadexp.joint_protocol import metainfo
    from tadexp.schema import normalize_parent
    m = metainfo(trace, ds)
    if m is None or not trace.spans:
        return None
    byid = {}
    for s in trace.spans:
        if s.span_id in byid:
            return None
        byid[s.span_id] = s
    children = defaultdict(list)
    roots = []
    for s in trace.spans:
        pid = normalize_parent(s.parent_span_id)
        if pid is None or pid not in byid:
            roots.append(s.span_id)
        elif pid == s.span_id:
            return None
        else:
            children[pid].append(s.span_id)
    if len(roots) != 1:
        return None
    # Explicit topological traversal; independent of the loader's span order.
    pending = deque([roots[0]])
    order = []
    while pending:
        sid = pending.popleft()
        order.append(sid)
        pending.extend(children.get(sid, ()))
        if len(order) > len(byid):
            return None
    if len(order) != len(byid):
        return None
    ix = {sid:i for i,sid in enumerate(order)}
    lab = np.empty(len(order), dtype=np.int32)
    par = np.empty(len(order), dtype=np.int32)
    dur = np.full(len(order), np.nan, dtype=np.float64)
    depth = np.empty(len(order), dtype=np.int16)
    for i,sid in enumerate(order):
        s = byid[sid]
        lab[i] = identity_registry.get_id(s.op_label)
        pid = normalize_parent(s.parent_span_id)
        j = ix.get(pid, -1)
        par[i] = j
        depth[i] = 0 if j == -1 else depth[j] + 1
        d = float(s.duration)
        if math.isfinite(d) and d >= 0:
            dur[i] = np.log1p(d)
    if len(order) > 32767 or np.any(depth < 0):
        raise ValueError('Trace exceeds int16 depth; unsupported; do not silently truncate')
    return CompactTrace(m.trace_id, m.entry, m.time, m.y_type, lab, par, dur, depth)


class IdentityRegistry:
    """Compact raw strings during ingestion. Fitted neural vocabulary is separate."""
    def __init__(self):
        self.tokens = []
        self.lookup = {}
    def get_id(self, name):
        name = str(name)
        if name not in self.lookup:
            self.lookup[name] = len(self.tokens)
            self.tokens.append(name)
        return self.lookup[name]


class FitVocabulary:
    """Fit-only vocabulary. Test-only identities map to UNK, not new output heads."""
    def __init__(self, train, registry):
        counts = Counter(int(l) for t in train for l in t.labels)
        fit_raw = sorted(counts, key=lambda i: registry.tokens[i])
        self.id_to_token = [ROOT_LABEL, UNK_LABEL] + [registry.tokens[i] for i in fit_raw]
        self.raw_to_fit = {i:k+2 for k,i in enumerate(fit_raw)}
        self.token_to_id = {t:i for i,t in enumerate(self.id_to_token)}
        self.entries = sorted({t.entry for t in train})
        self.entry_to_id = {e:i for i,e in enumerate(self.entries)}
        self.size = len(self.id_to_token)
    def map_labels(self, labels):
        return np.asarray([self.raw_to_fit.get(int(x),1) for x in labels], dtype=np.int32)
    def entry_id(self, e):
        if e not in self.entry_to_id:
            raise KeyError('Test entry not in fit history: '+e)
        return self.entry_to_id[e]


def counts_for_labels(labels: np.ndarray, parents: np.ndarray, vocab_size: int):
    """Targets per *observed parent*; each exact direct child counted once."""
    n = len(labels)
    out = np.zeros((n,vocab_size), dtype=np.int16)
    for i,p in enumerate(parents):
        if p >= 0:
            c = int(labels[i])
            if out[p,c] == np.iinfo(np.int16).max:
                raise ValueError('Too many repeats for int16 count')
            out[p,c] += 1
    return out



def descendant_counts(parents):
    """Number of observed descendants beneath each node, not just direct children.

    parents must be a topologically ordered tree (root=-1 and each parent < child),
    with exactly one root. Targets are derived ONLY from observed nodes; they are
    NEVER fed into structural prediction. Linear time, no recursive tree walk.
    """
    par=np.asarray(parents,dtype=np.int64)
    n=len(par)
    if n==0 or int(np.sum(par==-1))!=1 or par[0]!=-1 or np.any(par[1:]<0):
        raise ValueError('Expected a single rooted tree')
    if np.any(par[1:]>=np.arange(1,n)):
        raise ValueError('Parent indices must precede their children')
    size=np.ones(n,dtype=np.int64)
    for i in range(n-1,0,-1):
        size[int(par[i])]+=size[i]
    if int(size[0])!=n:
        raise ValueError('Disconnected tree')
    return size-1


def fit_extent_priors(train,vocab,smoothing=12.):
    """Empirical normal descendant counts; fit-only hierarchical shrinkage.

    A learned residual makes this a neural predictive law, not a hard rule.
    Dynamic cap is determined only by fitting history, never cal/test.
    """
    if not train:raise ValueError('Cannot fit an extent model without normal history')
    observed_max=max(len(t.labels)-1 for t in train)
    cap=min(EXTENT_MAX_CAP,max(EXTENT_MIN_CAP,observed_max+1))
    K=cap+1
    E,V=len(vocab.entries),vocab.size
    g=np.zeros(K,dtype=np.float64)
    par=np.zeros((V,K),dtype=np.float64)
    pair=np.zeros((E,V,K),dtype=np.float64)
    for t in train:
        descendants=descendant_counts(t.parents)
        labs=vocab.map_labels(t.labels)
        ep=vocab.entry_id(t.entry)
        cats=np.minimum(descendants,cap).astype(np.int64)
        np.add.at(g,cats,1)
        np.add.at(par,(labs,cats),1)
        np.add.at(pair,(np.full(len(labs),ep),labs,cats),1)
    global_pr=(g+.02)/(g.sum()+.02*K)
    parent_pr=(par+smoothing*global_pr[None,:])/(par.sum(-1,keepdims=True)+smoothing)
    pair_pr=(pair+smoothing*parent_pr[None,:,:])/(pair.sum(-1,keepdims=True)+smoothing)
    if not np.allclose(pair_pr.sum(-1),1.,atol=1e-9):
        raise ValueError('Extent priors failed normalization')
    return np.log(pair_pr.reshape(E*V,K)).astype(np.float32),cap


def extent_nll(logits,tail_logit,descendants):
    """Return the negative log likelihood of each observed descendant count.

    The first logits assign mass to counts from 0 through cap - 1.
    The last logit assigns mass to counts at or above cap, with a geometric
    distribution within that tail.
    """
    cap=logits.shape[-1]-1
    if cap<1:raise ValueError('Extent support must be at least one')
    if torch.any(descendants<0):raise ValueError('Negative subtree size')
    x=descendants.long()
    logmass=F.log_softmax(logits,dim=-1).gather(-1,x.clamp(max=cap).unsqueeze(-1)).squeeze(-1)
    geom=F.logsigmoid(tail_logit)+(x-cap).clamp(min=0)*F.logsigmoid(-tail_logit)
    return -(logmass+torch.where(x>=cap,geom,torch.zeros_like(geom)))


def extent_two_sided_tails(logits,tail_logit,descendants):
    """Conservative 2*min(CDF(x), survival(x)) for the exact extent law."""
    cap=logits.shape[-1]-1
    p=F.softmax(logits.double(),dim=-1)
    q=torch.sigmoid(tail_logit.double())
    x=descendants.long()
    lower_prefix=torch.cumsum(p,dim=-1)
    upper_prefix=torch.flip(torch.cumsum(torch.flip(p,[-1]),dim=-1),[-1])
    lower_exact=lower_prefix.gather(-1,x.clamp(max=cap).unsqueeze(-1)).squeeze(-1)
    upper_exact=upper_prefix.gather(-1,x.clamp(max=cap).unsqueeze(-1)).squeeze(-1)
    tail_mass=p[:,-1]
    # No catastrophic cancellation for x<cap; for x>=cap use exact geometric tail.
    lower=torch.where(x>=cap,
        1-tail_mass*(1-q).pow((x-cap+1).clamp(min=0)),lower_exact)
    upper=torch.where(x>=cap,
        tail_mass*(1-q).pow((x-cap).clamp(min=0)),upper_exact)
    return (2*torch.minimum(lower,upper)).clamp(min=1e-300,max=1.)

def fit_count_priors(train, vocab, smoothing=12.0):
    """Fit-only empirical child-count prior with parent/entry shrinkage.

    No co-occurrence or cross-parent constraints. Exact categories 0,1,2,>=3.
    Provides a *fixed offset* for learnable neural corrections, not the main model.
    """
    E,V = len(vocab.entries),vocab.size
    global_freq = np.zeros((V,BUCKETS),dtype=np.float64)
    per_parent = np.zeros((V,V,BUCKETS),dtype=np.float64)
    per_pair = np.zeros((E,V,V,BUCKETS),dtype=np.float64)
    for t in train:
        lab=vocab.map_labels(t.labels)
        c=counts_for_labels(lab,t.parents,V)
        cats=np.minimum(c,BUCKETS-1)
        e=vocab.entry_id(t.entry)
        r=np.broadcast_to(np.arange(V,dtype=np.int64)[None,:],cats.shape)
        pl=np.broadcast_to(lab[:,None],cats.shape)
        ep=np.broadcast_to(np.int64(e),cats.shape)
        np.add.at(global_freq,(r,cats),1)
        np.add.at(per_parent,(pl,r,cats),1)
        np.add.at(per_pair,(ep,pl,r,cats),1)
    # Apply strictly positive symmetric prior to avoid -inf at never-seen counts.
    g=(global_freq+0.02)/(global_freq.sum(-1,keepdims=True)+0.02*BUCKETS)
    pn=per_parent.sum(-1,keepdims=True)
    pp=(per_parent + smoothing*g[None,:,:])/(pn+smoothing)
    en=per_pair.sum(-1,keepdims=True)
    prior=(per_pair+smoothing*pp[None,:,:,:])/(en+smoothing)
    assert np.isfinite(prior).all() and np.allclose(prior.sum(-1),1)
    # flatten entry,current parent identity -> child identity -> count category
    return np.log(prior.reshape(E*V,V,BUCKETS)).astype(np.float32)


def fit_continuation_priors(train, vocab, smoothing=12.0):
    """Fit-only hierarchically smoothed P(at least one direct child | entry,parent).

    One Bernoulli observation per actual span. Unobserved contexts shrink to
    their parent identity, then to the global continuation rate. No future or
    anomaly labels are used. This is an initialization offset, not a detector.
    """
    E,V=len(vocab.entries),vocab.size
    global_stop_go=np.zeros(2,dtype=np.float64)
    parent_stop_go=np.zeros((V,2),dtype=np.float64)
    pair_stop_go=np.zeros((E,V,2),dtype=np.float64)
    for t in train:
        labels=vocab.map_labels(t.labels)
        has_child=np.zeros(len(labels),dtype=np.int64)
        for parent in t.parents:
            if parent>=0:
                has_child[parent]=1
        e=vocab.entry_id(t.entry)
        for node,child_present in zip(labels,has_child):
            j=int(child_present);node=int(node)
            global_stop_go[j]+=1
            parent_stop_go[node,j]+=1
            pair_stop_go[e,node,j]+=1
    # Global Jeffreys estimate and staged shrinkage protect rare contexts.
    g=(global_stop_go[1]+.5)/(global_stop_go.sum()+1.)
    par_n=parent_stop_go.sum(-1)
    par=(parent_stop_go[:,1]+smoothing*g)/(par_n+smoothing)
    pair_n=pair_stop_go.sum(-1)
    pair=(pair_stop_go[...,1]+smoothing*par[None,:])/(pair_n+smoothing)
    pair=np.clip(pair,1e-6,1.-1e-6)
    return np.log(pair/(1.-pair)).reshape(E*V).astype(np.float32)


@dataclass(slots=True)
class Batch:
    entries: torch.Tensor
    labels: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor
    counts: torch.Tensor
    durations: torch.Tensor
    mu_prior: torch.Tensor
    scale_prior: torch.Tensor
    trace_slices: list[tuple[int,int]]
    descendants: torch.Tensor | None = None


def make_batch(items, vocab, duration_prior, device='cpu'):
    """Pack trees; `duration_prior` comes from fit history exclusively."""
    E=[];L=[];P=[];D=[];C=[];X=[];M=[];S=[];EX=[];slices=[];off=0
    for t in items:
        lab=vocab.map_labels(t.labels)
        cnt=counts_for_labels(lab,t.parents,vocab.size)
        ext=descendant_counts(t.parents)
        e=vocab.entry_id(t.entry)
        cur_mu=[];cur_sc=[]
        for i,label in enumerate(lab):
            raw_name = vocab.id_to_token[int(label)]
            parent = ROOT_LABEL if t.parents[i]<0 else vocab.id_to_token[int(lab[t.parents[i]])]
            mu,sc=duration_prior.params('edge',t.entry,parent,raw_name)
            cur_mu.append(mu);cur_sc.append(sc)
        n=len(lab)
        E.append(np.full(n,e,dtype=np.int64));L.append(lab.astype(np.int64))
        P.append(np.where(t.parents<0,-1,t.parents+off).astype(np.int64))
        D.append(t.depths.astype(np.int64));C.append(cnt.astype(np.int64));EX.append(ext)
        X.append(t.durations.astype(np.float32));M.append(np.array(cur_mu,dtype=np.float32))
        S.append(np.array(cur_sc,dtype=np.float32));slices.append((off,off+n));off+=n
    def tensor(values,typ):
        return torch.as_tensor(np.concatenate(values,axis=0),dtype=typ,device=device)
    return Batch(tensor(E,torch.long),tensor(L,torch.long),tensor(P,torch.long),
                 tensor(D,torch.long),tensor(C,torch.long),tensor(X,torch.float32),
                 tensor(M,torch.float32),tensor(S,torch.float32),slices,tensor(EX,torch.long))


class ExecutionContinuationNet(nn.Module):
    """Ancestor-only path encoder + neural child-count generator + conditional timing."""
    def __init__(self, vocab_size, n_entries, prior_logits, continuation_prior, hidden=48, emb_dim=24,
                 df=4., dropout=0., extent_prior=None, extent_cap=EXTENT_MIN_CAP):
        super().__init__()
        self.V = int(vocab_size)
        self.df = float(df)
        self.emb = nn.Embedding(self.V,emb_dim)
        self.entry_emb = nn.Embedding(n_entries,emb_dim)
        self.cell = nn.GRUCell(emb_dim*2,hidden)
        self.norm = nn.LayerNorm(hidden)
        self.continue_head = nn.Linear(hidden,1)
        self.extent_cap=int(extent_cap)
        self.extent_head=nn.Linear(hidden,self.extent_cap+1)
        self.extent_tail_head=nn.Linear(hidden,1)
        self.count_head = nn.Linear(hidden,self.V*BUCKETS)
        self.tail_head = nn.Linear(hidden,self.V)
        self.child_proj = nn.Linear(emb_dim+1,hidden)
        self.time_head = nn.Sequential(nn.Linear(hidden*2,hidden),nn.SiLU(),nn.Linear(hidden,2))
        self.register_buffer('count_prior',torch.as_tensor(prior_logits,dtype=torch.float32))
        continuation_prior=torch.as_tensor(continuation_prior,dtype=torch.float32)
        if continuation_prior.shape != (n_entries*self.V,):
            raise ValueError('Continuation prior must have shape [n_entries * vocab_size]')
        self.register_buffer('continue_prior',continuation_prior)
        if extent_prior is None:
            extent_prior=np.full((n_entries*self.V,self.extent_cap+1),
                                 -math.log(self.extent_cap+1),dtype=np.float32)
        extent_prior=torch.as_tensor(extent_prior,dtype=torch.float32)
        if extent_prior.shape != (n_entries*self.V,self.extent_cap+1):
            raise ValueError('Extent prior shape must equal [entries*vocab, cap+1]')
        self.register_buffer('extent_prior',extent_prior)
        self.dropout=float(dropout)
        # Statistically initialized, but the whole residual/path net is trained.
        nn.init.zeros_(self.extent_head.weight)
        nn.init.zeros_(self.extent_head.bias)
        nn.init.zeros_(self.extent_tail_head.weight)
        nn.init.zeros_(self.extent_tail_head.bias)
        nn.init.zeros_(self.continue_head.weight)
        nn.init.zeros_(self.continue_head.bias)
        nn.init.zeros_(self.count_head.weight)
        nn.init.zeros_(self.count_head.bias)
        nn.init.zeros_(self.time_head[-1].weight)
        nn.init.zeros_(self.time_head[-1].bias)
        nn.init.zeros_(self.tail_head.weight)
        nn.init.zeros_(self.tail_head.bias)

    def forward(self,b:Batch,return_extent=False):
        n=len(b.labels)
        h=torch.zeros((n,self.cell.hidden_size),device=b.labels.device,dtype=self.emb.weight.dtype)
        inp=torch.cat((self.emb(b.labels),self.entry_emb(b.entries)),dim=-1)
        # Node states receive only ancestors and this node's identity. The target
        # child set/counts do NOT enter this structural prediction path.
        for d in range(int(b.depths.max().item())+1):
            idx=torch.nonzero(b.depths==d,as_tuple=True)[0]
            p=b.parents[idx]
            hp=torch.zeros((len(idx),self.cell.hidden_size),device=h.device,dtype=h.dtype)
            has=p>=0
            if has.any():hp[has]=h[p[has]]
            updated=self.cell(inp[idx],hp)
            h=h.index_copy(0,idx,updated)
        h=self.norm(h)
        if self.training and self.dropout>0:h=F.dropout(h,p=self.dropout)
        priorkey=b.entries*self.V+b.labels
        continue_logit=self.continue_prior[priorkey]+self.continue_head(h).squeeze(-1)
        logits=self.count_prior[priorkey]+self.count_head(h).view(n,self.V,BUCKETS)
        tail=self.tail_head(h)
        # Timing is tested post-execution: direct child counts are OBSERVED, but
        # descendants' timings and the current target duration are never inputs.
        child_agg=b.counts.to(h.dtype)@self.emb.weight
        child_total=b.counts.sum(-1,keepdim=True).to(h.dtype)
        child_agg=child_agg/child_total.clamp(min=1)
        child_repr=self.child_proj(torch.cat([child_agg,torch.log1p(child_total)],dim=-1))
        dt=self.time_head(torch.cat([h,child_repr],dim=-1))
        mu=b.mu_prior+3.*torch.tanh(dt[:,0]/3.)
        scale=b.scale_prior*torch.exp(1.5*torch.tanh(dt[:,1]/1.5))
        if return_extent:
            extent_logits=self.extent_prior[priorkey]+self.extent_head(h)
            extent_tail=self.extent_tail_head(h).squeeze(-1)
            return logits,tail,continue_logit,mu,scale,extent_logits,extent_tail
        return logits,tail,continue_logit,mu,scale


def count_nll(logits,tail_logits,counts):
    """Exact normalized count law: P(0),P(1),P(2),P(N>=3)*Geom(N-3)."""
    cls=counts.clamp(max=BUCKETS-1)
    logmass=F.log_softmax(logits,-1).gather(-1,cls.unsqueeze(-1)).squeeze(-1)
    q_log=F.logsigmoid(tail_logits)
    inv_log=F.logsigmoid(-tail_logits)
    extra=(q_log+(counts-3).clamp(min=0)*inv_log)
    logmass=logmass+torch.where(counts>=3,extra,torch.zeros_like(extra))
    return -logmass


def _nonempty_normalizer(logits):
    """log P_base(any child appears) without cancellation near all-zero.

    The normalizer conditions a product of independent child-count
    distributions on a nonempty count vector. Gradients pass through it.
    """
    # Float64 makes expm1 stable when many child identities are unlikely.
    scores=logits.double()
    # -softplus(logsumexp(nonzero logits - zero logit)) preserves tiny
    # nonzero probabilities even when ordinary softmax would round q0 to 1.
    log_other_odds=torch.logsumexp(scores[...,1:]-scores[...,0:1],dim=-1)
    logq0=-F.softplus(log_other_odds)
    log_all_zero=logq0.sum(-1)
    log_z=torch.log(-torch.expm1(log_all_zero))
    if not torch.isfinite(log_z).all():
        raise ValueError('Non-finite nonempty-count normalizer')
    return log_z


def hurdle_count_nll(logits,tail_logits,continue_logit,counts):
    """Proper -log P(N_vector|context), one value per observed parent node.

    P(N=0)=1-pi; P(N=n!=0)=pi * product_j q_j(n_j) / Z,
    Z=1-product_j q_j(0), pi=sigmoid(continue_logit).
    q_j has an exact 0/1/2/geometric-tail probability distribution.
    """
    active=counts.sum(-1)>0
    stop_nll=F.softplus(continue_logit)  # -log(1-pi)
    base_nll=count_nll(logits.double(),tail_logits.double(),counts).sum(-1)
    # -log(pi) - sum log q + log(Z)
    expand_nll=F.softplus(-continue_logit).double()+base_nll+_nonempty_normalizer(logits)
    return torch.where(active,expand_nll,stop_nll.double()).to(logits.dtype)


def duration_nll(x,mu,scale,nu=4.):
    """NLL of x=log1p(duration) in transformed space, not density on d."""
    z=(x-mu)/scale
    const=math.lgamma((nu+1)/2)-math.lgamma(nu/2)-0.5*math.log(nu*math.pi)
    return -const+torch.log(scale)+0.5*(nu+1)*torch.log1p((z*z)/nu)


def training_loss(model,b,time_weight=1.0,extent_weight=0.5):
    logits,tail,continue_logit,mu,scale,extent_logits,extent_tail=model(b,return_extent=True)
    count_loss=hurdle_count_nll(logits,tail,continue_logit,b.counts).mean()
    valid=torch.isfinite(b.durations)
    if valid.any():time_loss=duration_nll(b.durations[valid],mu[valid],scale[valid],model.df).mean()
    else:time_loss=torch.zeros((),device=logits.device)
    if b.descendants is not None and extent_weight>0:
        enll=extent_nll(extent_logits,extent_tail,b.descendants)
        roots=b.parents<0
        nonroots=~roots
        extent_loss=.5*enll[roots].mean()+(.5*enll[nonroots].mean() if nonroots.any() else .5*enll[roots].mean())
    else:
        extent_loss=count_loss.new_zeros(())
    return count_loss+float(time_weight)*time_loss+float(extent_weight)*extent_loss, {
        'count':float(count_loss.detach()),'time':float(time_loss.detach()),
        'extent':float(extent_loss.detach())}


def continuation_two_sided_tails(continue_logit,counts):
    """Observed stop/expand is one Bernoulli event per actual parent node."""
    active=counts.sum(-1)>0
    p=torch.sigmoid(continue_logit.double())
    prob=torch.where(active,p,1-p)
    return (2*prob).clamp(min=1e-300,max=1.)


def hurdle_child_two_sided_tails(logits,tail_logits,continue_logit,counts):
    """Exact marginal discrete two-sided tails under the normalized hurdle law.

    Never multiply across observed siblings for scoring. P(N_j>=k>=1) =
    pi * P_base(N_j>=k)/Z; child zeros include the all-stopped mass.
    """
    p=F.softmax(logits.double(),dim=-1)
    q=torch.sigmoid(tail_logits.double())
    n=counts
    p0,p1,p2,p3=(p[...,i] for i in range(BUCKETS))
    scores=logits.double()
    odds=torch.logsumexp(scores[...,1:]-scores[...,0:1],dim=-1)
    stable_nonzero=-torch.expm1(-F.softplus(odds))
    log_z=_nonempty_normalizer(logits)
    multiplier=(torch.sigmoid(continue_logit.double())/torch.exp(log_z)).unsqueeze(-1)
    # Survival in the BASE categorical + geometric-tail distribution.
    def survival(k):
        return torch.where(k<=0,torch.ones_like(p0),
                torch.where(k==1,stable_nonzero,
                torch.where(k==2,p2+p3,
                p3*(1-q).pow((k-3).clamp(min=0).to(q.dtype)))))
    upper=torch.where(n==0,torch.ones_like(p0),multiplier*survival(n))
    lower=1-multiplier*survival(n+1)
    return (2*torch.minimum(lower,upper)).clamp(min=1e-300,max=1.)


def count_two_sided_tails(logits,tail_logits,counts):
    """Legacy independent per-child tails, retained for v0.1 compatibility/tests."""
    p=torch.softmax(logits,dim=-1)
    q=torch.sigmoid(tail_logits)
    n=counts
    p0,p1,p2,p3=(p[...,i] for i in range(BUCKETS))
    lower=torch.where(n==0,p0,
                      torch.where(n==1,p0+p1,
                                  torch.where(n==2,p0+p1+p2,
                                              1-p3*(1-q).pow((n-2).to(q.dtype)))))
    upper=torch.where(n==0,torch.ones_like(p0),
                      torch.where(n==1,1-p0,
                                  torch.where(n==2,p2+p3,
                                              p3*(1-q).pow((n-3).clamp(min=0).to(q.dtype)))))
    return (2*torch.minimum(lower,upper)).clamp(min=1e-30,max=1.)


def _correct_family(min_tail, n_events):
    return -math.log(max(min(1.,n_events*max(float(min_tail),1e-300)),1e-300))


def fold_hurdle_events(min_stop, min_child, duration, slices, V):
    """Separate one-per-node stop tests and V-per-node child-count tests.

    The stop family is not penalized by the output vocabulary dimension.
    Both call families are corrected before combining. Duration uses its
    own event family. There is no cross-branch legality score.
    """
    rows=[]
    for a,c in slices:
        n=c-a
        pstop=max(float(np.min(min_stop[a:c])),1e-300)
        pchild=max(float(np.min(min_child[a:c])),1e-300)
        stop_score=_correct_family(pstop,n)
        child_score=_correct_family(pchild,n*V)
        call_score=joint_event_family_surprise(stop_score,child_score)
        td=duration[a:c];td=td[np.isfinite(td)]
        if len(td):
            pd=max(float(np.min(td)),1e-300)
            time_score=_correct_family(pd,len(td))
            joint_family=joint_event_family_surprise(call_score,time_score)
            # Legacy field ONLY: old count-child vs duration all-event scaling.
            legacy_joint=_correct_family(min(pchild,pd),n*V+len(td))
            dom='call' if call_score>=time_score else 'duration'
        else:
            pd=float('nan');time_score=float('nan')
            joint_family=call_score;legacy_joint=child_score;dom='call'
        rows.append({'continue_event':stop_score,'child_count_event':child_score,
                     'call_event':call_score,'duration_event':time_score,
                     'joint_event':legacy_joint,'joint_family_event':joint_family,
                     'dominant':dom,'min_continue_tail':pstop,
                     'min_call_tail':pchild,'min_duration_tail':pd,
                     'n_span':n})
    return rows


def joint_event_family_surprise(call_surprise: float, duration_surprise: float) -> float:
    """Combine two already within-family-corrected scores.

    For finite duration, -log(min(1, 2*min(p_call_family,p_time_family)))
    equals max(0, max(S_call,S_time)-log(2)). This score-space formula
    avoids underflow and, crucially, does NOT multiply time evidence by
    the whole neural call-identity vocabulary size. If duration is absent,
    only the call family is available, so no two-family correction applies.
    """
    if not math.isfinite(call_surprise) or call_surprise < 0:
        raise ValueError('Invalid call family surprise')
    if math.isnan(duration_surprise):
        return call_surprise
    if not math.isfinite(duration_surprise) or duration_surprise < 0:
        raise ValueError('Invalid duration family surprise')
    return max(0.0, max(call_surprise, duration_surprise)-math.log(2.0))


@torch.no_grad()
def _score_arrays(model, b, logits, tail, continue_logit, mu, scale, extent_logits=None, extent_tail=None):
    stop=continuation_two_sided_tails(continue_logit,b.counts).cpu().numpy()
    child=hurdle_child_two_sided_tails(logits,tail,continue_logit,b.counts).min(-1).values.cpu().numpy()
    x=b.durations.cpu().numpy()
    valid=np.isfinite(x)
    duration=np.full(len(valid),np.nan,dtype=np.float64)
    if valid.any():
        zz=((b.durations[valid]-mu[valid])/scale[valid]).cpu().numpy()
        duration[valid]=np.clip(2*np.minimum(stdtr(model.df,zz),stdtr(model.df,-zz)),1e-300,1.)
    rows=fold_hurdle_events(stop,child,duration,b.trace_slices,model.V)
    if extent_logits is not None:
        if b.descendants is None:raise ValueError('Scoring requires descendant targets')
        extent=extent_two_sided_tails(extent_logits,extent_tail,b.descendants).cpu().numpy()
        for row,(a,c) in zip(rows,b.trace_slices):
            n=c-a
            ps=max(float(np.min(extent[a:c])),1e-300)
            root_id=a+int(torch.nonzero(b.parents[a:c]<0,as_tuple=True)[0].item())
            root_p=max(float(extent[root_id]),1e-300)
            row['min_subtree_tail']=ps
            row['root_subtree_tail']=root_p
            row['subtree_event']=_correct_family(ps,n)
            row['root_extent_event']=_correct_family(root_p,1)
            row['call_extent_event']=joint_event_family_surprise(row['call_event'],row['subtree_event'])
            row['joint_extent_event']=joint_event_family_surprise(row['call_extent_event'],row['duration_event'])
            idx=a+int(np.argmin(extent[a:c]))
            row['extent_trigger_local_index']=idx-a
            row['extent_trigger_label_id']=int(b.labels[idx].item())
            row['extent_trigger_descendants']=int(b.descendants[idx].item())
            row['root_observed_descendants']=int(b.descendants[root_id].item())
    for row,(a,c) in zip(rows,b.trace_slices):
        idx=a+int(np.argmin(stop[a:c]))
        row['stop_trigger_local_index']=int(idx-a)
        row['stop_trigger_label_id']=int(b.labels[idx].item())
        row['stop_trigger_has_child']=int(b.counts[idx].sum().item()>0)
        row['stop_trigger_depth']=int(b.depths[idx].item())
    return rows


@torch.no_grad()
def score_batch(model,b):
    model.eval()
    return _score_arrays(model,b,*model(b,return_extent=True))


@torch.no_grad()
def score_batch_component_audit(model: ExecutionContinuationNet, b: Batch):
    """Paired 2x2 inference toggles; same trained encoder, cal_B, test cohort.

    The p variant uses BOTH fixed child count and fixed continuation priors.
    This diagnoses output-head contributions, not causal training ablations.
    """
    model.eval()
    logits_n,tail_n,continue_n,mu_n,scale_n,extent_n,extent_tail_n=model(b,return_extent=True)
    idx=b.entries*model.V+b.labels
    logits_p=model.count_prior[idx]
    tail_p=torch.zeros_like(tail_n)
    continue_p=model.continue_prior[idx]
    mu_p,scale_p=b.mu_prior,b.scale_prior
    extent_p=model.extent_prior[idx]
    extent_tail_p=torch.zeros_like(extent_tail_n)
    return {
        'pp':_score_arrays(model,b,logits_p,tail_p,continue_p,mu_p,scale_p,extent_p,extent_tail_p),
        'np':_score_arrays(model,b,logits_n,tail_n,continue_n,mu_p,scale_p,extent_n,extent_tail_n),
        'pn':_score_arrays(model,b,logits_p,tail_p,continue_p,mu_n,scale_n,extent_p,extent_tail_p),
        'nn':_score_arrays(model,b,logits_n,tail_n,continue_n,mu_n,scale_n,extent_n,extent_tail_n)
    }

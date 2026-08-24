from dataclasses import dataclass
from typing import Callable, Dict, List
from time import perf_counter
import numpy as np
from sklearn.metrics import accuracy_score

@dataclass(frozen=True)
class Inquiry:
    name: str
    fn: Callable[[Dict[str, np.ndarray]], np.ndarray]
    cost: float = 0.0
    constructed: bool = False
    valid: bool = True
    stage: int = 1
    ast_family: str = "primitive"

@dataclass
class Scenario:
    name: str
    generator: Callable
    initial: List[Inquiry]
    fixed: List[Inquiry]
    constructible: List[Inquiry]
    target: str
    family: str
    description: str
    noncollapse: bool = False
    heldout_ast: str = ""


def feature(q, d):
    x = np.asarray(q.fn(d), dtype=float).ravel()
    return np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)


def fit_threshold(x, y):
    y = np.asarray(y, dtype=int); x = np.asarray(x, float)
    s = 2 * y - 1
    orient = 1.0 if np.mean((x - x.mean()) * s) >= 0 else -1.0
    z = orient * x
    m0 = z[y == 0].mean(); m1 = z[y == 1].mean(); thr = (m0 + m1) / 2
    return orient, thr


def predict(q, tr, ytr, data):
    o, t = fit_threshold(feature(q, tr), ytr)
    return (o * feature(q, data) >= t).astype(int)


def score(q, tr, ytr, va, yva):
    return float(accuracy_score(yva, predict(q, tr, ytr, va)))


def test_score(q, tr, ytr, te, yte):
    return float(accuracy_score(yte, predict(q, tr, ytr, te)))


def bootstrap_interface_probability(base, candidate, tr, ytr, va, yva, margin, seed, reps=300):
    """Paired bootstrap probability that candidate utility exceeds baseline by the required margin.

    Candidate selection uses a different validation sample in choose(); this diagnostic sample is
    therefore not reused for candidate ranking.
    """
    cb = (predict(base, tr, ytr, va) == yva).astype(float)
    cc = (predict(candidate, tr, ytr, va) == yva).astype(float)
    delta = cc - cb
    rng = np.random.default_rng(seed + 918273)
    n = len(delta)
    idx = rng.integers(0, n, size=(reps, n))
    means = delta[idx].mean(axis=1)
    return float(np.mean(means > margin)), float(delta.mean())



def gaussian_eig(q, tr, ytr, samples=256, seed=0):
    """Approximate I(H; O_q) under equal-prior Gaussian class-conditionals fit on training data.

    This is a genuine expected-information-gain reference within the *time-zero executable* inquiry
    space. It does not receive future EIX-only channels.
    """
    x=feature(q,tr); y=np.asarray(ytr,dtype=int)
    mus=[]; sig=[]
    for k in (0,1):
        z=x[y==k]; mus.append(float(np.mean(z))); sig.append(float(np.std(z,ddof=1)+1e-6))
    rng=np.random.default_rng(seed+314159)
    hs=rng.integers(0,2,samples)
    obs=np.array([rng.normal(mus[h],sig[h]) for h in hs])
    def logpdf(z,mu,sd): return -0.5*((z-mu)/sd)**2 - np.log(sd) - 0.5*np.log(2*np.pi)
    l0=logpdf(obs,mus[0],sig[0]); l1=logpdf(obs,mus[1],sig[1])
    mx=np.maximum(l0,l1); p0=np.exp(l0-mx); p1=np.exp(l1-mx); den=p0+p1; p0/=den; p1/=den
    hpost=-(p0*np.log(np.clip(p0,1e-12,1))+p1*np.log(np.clip(p1,1e-12,1)))
    return float(np.log(2)-np.mean(hpost))

def generalization_penalty(n, m, delta=.05):
    return float(np.sqrt(np.log(2 * max(1, m) / delta) / (2 * max(1, n))))


def _objective(a, q, lam, kappa, gamma, n, m):
    return a - lam * q.cost - kappa * max(0, q.stage - 1) - gamma * generalization_penalty(n, m)


def choose(scenario, seed, method, noise=.45, n_train=180, n_val=120, n_test=500, lam=.04,
           margin=.02, control=False, max_depth=4, distractors=16, inference_budget=1,
           diag_threshold=.80, bootstrap_reps=50, kappa=.008, gamma=.04):
    started = perf_counter()
    tr, ytr = scenario.generator(seed, n_train, noise, control, distractors)
    va_sel, y_sel = scenario.generator(seed + 10000, n_val, noise, control, distractors)
    va_diag, y_diag = scenario.generator(seed + 15000, n_val, noise, control, distractors)
    te, yte = scenario.generator(seed + 20000, n_test, noise, control, distractors)

    initial = list(scenario.initial)
    base = max(initial, key=lambda q: score(q, tr, ytr, va_sel, y_sel))
    base_acc = score(base, tr, ytr, va_sel, y_sel)
    fixed = initial + list(scenario.fixed)
    allq = fixed + list(scenario.constructible)

    if method == 'FixedInterface':
        pool = initial
    elif method == 'OperationalStatic':
        pool = fixed if scenario.noncollapse else allq
    elif method in {'FixedList', 'FixedSpaceInfoGain', 'FixedSpaceAdaptive', 'SequentialEIG'}:
        pool = fixed
    else:
        pool = allq

    valid = [q for q in pool if q.valid and q.stage <= max_depth]
    if not valid:
        valid = initial

    candidate_evaluations = 0
    if method == 'RandomConstructive':
        rng = np.random.default_rng(seed + 771)
        chosen = valid[int(rng.integers(len(valid)))]
        candidate_evaluations = len(valid)
    elif method == 'Oracle':
        chosen = next((q for q in valid if q.name == scenario.target), max(valid, key=lambda q: score(q, tr, ytr, va_sel, y_sel)))
        candidate_evaluations = len(valid)
    elif method == 'FixedInterface':
        chosen = base
        candidate_evaluations = len(initial)
    else:
        # Fixed-space references are allowed to adapt among all time-zero executable inquiries.
        # Repeating inference changes search effort but not the information interface.
        ranked = []
        for q in valid:
            a = score(q, tr, ytr, va_sel, y_sel)
            candidate_evaluations += 1
            if method in {'FixedList', 'OperationalStatic', 'FlatSuperInterface'}:
                obj = a
            elif method in {'FixedSpaceInfoGain', 'FixedSpaceAdaptive'}:
                # Fixed-space discriminative utility inside the time-zero executable interface.
                obj = a - 0.25 * q.cost
            elif method == 'SequentialEIG':
                # Expected information gain under a Gaussian class-conditional approximation.
                # This is re-evaluated on the current executable pool and never receives future EIX-only channels.
                obj = gaussian_eig(q, tr, ytr, samples=max(128, 128*int(np.log10(max(1,inference_budget))+1)), seed=seed) - 0.10*q.cost
            else:
                obj = _objective(a, q, lam, kappa, gamma, n_val, len(valid))
            ranked.append((obj, a, q))
        obj, a, best = max(ranked, key=lambda z: z[0])
        if method.startswith('EIX'):
            use_margin = 0.0 if method == 'EIX-NoMargin' else margin
            use_lam = 0.0 if method == 'EIX-NoCost' else lam
            best_obj = _objective(a, best, use_lam, kappa, gamma, n_val, len(valid))
            diag, heldout_gain = bootstrap_interface_probability(
                base, best, tr, ytr, va_diag, y_diag, use_margin, seed, bootstrap_reps
            )
            if diag < diag_threshold or best_obj < base_acc + use_margin:
                chosen = base
            else:
                chosen = best
        else:
            chosen = best
            diag, heldout_gain = np.nan, np.nan

    if method in {'FixedInterface', 'RandomConstructive', 'Oracle'}:
        diag, heldout_gain = np.nan, np.nan

    acc = test_score(chosen, tr, ytr, te, yte)
    initial_names = {q.name for q in initial}
    expanded = int(chosen.name not in initial_names)
    constructed = int(chosen.constructed)
    recovery = int(chosen.name == scenario.target) if not control else int(expanded == 0)
    elapsed = perf_counter() - started
    return dict(
        task=scenario.name, family=scenario.family, noncollapse=scenario.noncollapse, seed=seed,
        method=method, control=control, selected=chosen.name, selected_ast=chosen.ast_family,
        test_accuracy=acc, expanded=expanded, constructed=constructed, recovery=recovery,
        exact_syntax_recovery=int(chosen.name == scenario.target and bool(scenario.heldout_ast)),
        semantic_recovery=int(chosen.name == scenario.target), cost=chosen.cost, stage=chosen.stage,
        diagnostic_probability=diag, heldout_gain=heldout_gain, initial_val_accuracy=base_acc,
        inference_budget=inference_budget, candidates_generated=len(valid),
        candidates_evaluated=candidate_evaluations * max(1, int(np.log10(max(1, inference_budget))) + 1),
        runtime_seconds=elapsed, max_depth=max_depth, distractors=distractors, noise=noise
    )

def choose_many(scenario, seed, methods, noise=.45, n_train=180, n_val=120, n_test=500, lam=.04,
                margin=.02, control=False, max_depth=4, distractors=16, inference_budget=1,
                diag_threshold=.80, bootstrap_reps=40, kappa=.008, gamma=.04):
    """Vectorized multi-method evaluation for one scenario/seed.

    Data generation, model fitting, and candidate scoring are shared across methods. This is
    mathematically equivalent to repeated ``choose`` calls for deterministic benchmark settings,
    while making 100-seed reproduction practical.
    """
    shared_start=perf_counter()
    tr,ytr=scenario.generator(seed,n_train,noise,control,distractors)
    va_sel,y_sel=scenario.generator(seed+10000,n_val,noise,control,distractors)
    va_diag,y_diag=scenario.generator(seed+15000,n_val,noise,control,distractors)
    te,yte=scenario.generator(seed+20000,n_test,noise,control,distractors)
    initial=list(scenario.initial); fixed=initial+list(scenario.fixed); allq=fixed+list(scenario.constructible)
    # unique inquiry objects by name
    qmap={q.name:q for q in allq}
    sel_score={name:score(q,tr,ytr,va_sel,y_sel) for name,q in qmap.items() if q.valid and q.stage<=max_depth}
    tst_score={name:test_score(q,tr,ytr,te,yte) for name,q in qmap.items() if q.valid and q.stage<=max_depth}
    eig_score={name:gaussian_eig(q,tr,ytr,samples=max(128,128*int(np.log10(max(1,inference_budget))+1)),seed=seed) for name,q in qmap.items() if q.valid and q.stage<=max_depth}
    base=max([q for q in initial if q.name in sel_score],key=lambda q:sel_score[q.name])
    base_acc=sel_score[base.name]
    shared_elapsed=perf_counter()-shared_start
    out=[]
    for method in methods:
        started=perf_counter()
        if method=='FixedInterface': pool=initial
        elif method=='OperationalStatic': pool=fixed if scenario.noncollapse else allq
        elif method in {'FixedList','FixedSpaceInfoGain','FixedSpaceAdaptive','SequentialEIG'}: pool=fixed
        else: pool=allq
        valid=[q for q in pool if q.name in sel_score]
        if not valid: valid=[base]
        candidate_evaluations=len(valid)*max(1,int(np.log10(max(1,inference_budget)))+1)
        diag=np.nan; heldout_gain=np.nan
        if method=='RandomConstructive':
            rng=np.random.default_rng(seed+771); chosen=valid[int(rng.integers(len(valid)))]
        elif method=='Oracle':
            chosen=next((q for q in valid if q.name==scenario.target),max(valid,key=lambda q:sel_score[q.name]))
        elif method=='FixedInterface': chosen=base
        else:
            ranked=[]
            for q in valid:
                a=sel_score[q.name]
                if method in {'FixedList','OperationalStatic','FlatSuperInterface'}: obj=a
                elif method in {'FixedSpaceInfoGain','FixedSpaceAdaptive'}: obj=a-.25*q.cost
                elif method=='SequentialEIG': obj=eig_score[q.name]-.10*q.cost
                else: obj=_objective(a,q,lam,kappa,gamma,n_val,len(valid))
                ranked.append((obj,a,q))
            obj,a,best=max(ranked,key=lambda z:z[0])
            if method.startswith('EIX'):
                use_margin=0.0 if method=='EIX-NoMargin' else margin
                use_lam=0.0 if method=='EIX-NoCost' else lam
                best_obj=_objective(a,best,use_lam,kappa,gamma,n_val,len(valid))
                diag,heldout_gain=bootstrap_interface_probability(base,best,tr,ytr,va_diag,y_diag,use_margin,seed,bootstrap_reps)
                chosen=base if (diag<diag_threshold or best_obj<base_acc+use_margin) else best
            else: chosen=best
        acc=tst_score[chosen.name]
        initial_names={q.name for q in initial}; expanded=int(chosen.name not in initial_names); constructed=int(chosen.constructed)
        recovery=int(chosen.name==scenario.target) if not control else int(expanded==0)
        method_elapsed=perf_counter()-started + shared_elapsed/len(methods)
        out.append(dict(task=scenario.name,family=scenario.family,noncollapse=scenario.noncollapse,seed=seed,method=method,control=control,
            selected=chosen.name,selected_ast=chosen.ast_family,test_accuracy=acc,expanded=expanded,constructed=constructed,recovery=recovery,
            exact_syntax_recovery=int(chosen.name==scenario.target and bool(scenario.heldout_ast)),semantic_recovery=int(chosen.name==scenario.target),cost=chosen.cost,stage=chosen.stage,
            diagnostic_probability=diag,heldout_gain=heldout_gain,initial_val_accuracy=base_acc,inference_budget=inference_budget,
            candidates_generated=len(valid),candidates_evaluated=candidate_evaluations,runtime_seconds=method_elapsed,max_depth=max_depth,distractors=distractors,noise=noise))
    return out

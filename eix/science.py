import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from .grammar import physics_expressions


def _fit_threshold(x,y):
    s=2*y-1; orient=1.0 if np.mean((x-x.mean())*s)>=0 else -1.0; z=orient*x
    return orient,(z[y==0].mean()+z[y==1].mean())/2

def _acc(train_z, train_y, test_z, test_y):
    o,t=_fit_threshold(np.asarray(train_z),np.asarray(train_y)); return float(accuracy_score(test_y,o*np.asarray(test_z)>=t))

def _simulate(seed,n,noise):
    rng=np.random.default_rng(seed); h=rng.integers(0,2,n); dt=.035; steps=42
    x=rng.normal(0,1,n); v=rng.normal(0,.7,n); x0=x.copy(); v0=v.copy(); gamma=np.where(h==0,.30,-.30)
    for _ in range(steps):
        a=-x-gamma*v; v=v+dt*a; x=x+dt*v
    d={'x0':x0+rng.normal(0,noise,n),'v0':v0+rng.normal(0,noise,n),'x1':x+rng.normal(0,noise,n),'v1':v+rng.normal(0,noise,n)}
    return d,h

def run_science(seed=0,n_train=900,n_val=600,n_test=1800,noise=.08,max_depth=4):
    tr,ytr=_simulate(seed,n_train,noise); va,yva=_simulate(seed+10000,n_val,noise); te,yte=_simulate(seed+20000,n_test,noise)
    exprs=[e for e in physics_expressions() if e.depth<=max_depth]
    scored=[]
    for e in exprs:
        av=_acc(e.evaluate(tr),ytr,e.evaluate(va),yva)
        scored.append((av-.004*e.depth,av,e))
    _,_,best=max(scored,key=lambda z:z[0])
    fixed=_acc(tr['x0'],ytr,te['x0'],yte)
    listed=_acc(tr['v1'],ytr,te['v1'],yte)
    synthesized=_acc(best.evaluate(tr),ytr,best.evaluate(te),yte)
    target='delta_sum_of_squares'
    return {'FixedPosition':fixed,'ListedVelocity':listed,'EIX_Synthesized':synthesized,
            'selected_expression':best.name,'selected_ast':best.ast_family,
            'exact_expression_recovery':int(best.name==target),'candidate_count':len(exprs)}

def replicate(seeds=range(50),noise=.08,max_depth=4):
    rows=[]
    for s in seeds:
        r=run_science(s,noise=noise,max_depth=max_depth)
        meta={k:v for k,v in r.items() if k not in {'FixedPosition','ListedVelocity','EIX_Synthesized'}}
        for m in ['FixedPosition','ListedVelocity','EIX_Synthesized']:
            rows.append({'seed':s,'method':m,'accuracy':r[m],**meta})
    return pd.DataFrame(rows)

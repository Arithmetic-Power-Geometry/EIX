from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon
from .bench import scenarios
from .core import choose, choose_many
from .science import replicate

METHODS=['FixedInterface','FixedList','FixedSpaceInfoGain','FixedSpaceAdaptive','SequentialEIG','RandomConstructive','OperationalStatic','FlatSuperInterface','EIX-NoMargin','EIX-NoCost','EIX','Oracle']


def _bootstrap_ci(x, reps=3000, seed=20260824):
    x=np.asarray(x,float); m=float(x.mean())
    if len(x)<=1: return m,m,m
    rng=np.random.default_rng(seed+len(x))
    # chunk to keep memory bounded
    vals=[]; n=len(x); chunk=500
    for start in range(0,reps,chunk):
        r=min(chunk,reps-start); idx=rng.integers(0,n,size=(r,n)); vals.append(x[idx].mean(axis=1))
    b=np.concatenate(vals)
    lo,hi=np.quantile(b,[.025,.975])
    return m,float(lo),float(hi)


def _core_bundle(args):
    sc_name,control,seed,noise,lam,margin,distractors=args
    sc=next(x for x in scenarios() if x.name==sc_name)
    return choose_many(sc,seed,METHODS,noise=noise,lam=lam,margin=margin,control=control,distractors=distractors,max_depth=6,bootstrap_reps=40)

def run_core(seeds=range(100),noise=.50,lam=.04,margin=.03,distractors=16):
    jobs=[(sc.name,control,seed,noise,lam,margin,distractors) for sc in scenarios() for control in [False,True] for seed in seeds]
    workers=min(8, max(1, os.cpu_count() or 1))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for bundle in ex.map(_core_bundle,jobs,chunksize=8): rows.extend(bundle)
    return pd.DataFrame(rows)

def _scaling_bundle(args):
    noise,depth,dist,seed=args
    sc=next(x for x in scenarios() if x.name=='Q6_resource_acquisition')
    return choose_many(sc,seed,['FixedInterface','OperationalStatic','FlatSuperInterface','EIX'],noise=noise,max_depth=depth,distractors=dist,bootstrap_reps=40)

def run_scaling():
    jobs=[(noise,depth,dist,seed) for noise in [0.0,.25,.5,1.,2.,4.] for depth in [1,2,3,4,5,6] for dist in [0,16,64,256,1024] for seed in range(10)]
    workers=min(8,max(1,os.cpu_count() or 1)); rows=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for bundle in ex.map(_scaling_bundle,jobs,chunksize=8): rows.extend(bundle)
    return pd.DataFrame(rows)

def compute_vs_information():
    rows=[]; sc=[x for x in scenarios() if x.name=='Q9_resource_tree'][0]
    for b in [1,10,100,1000]:
      for s in range(20):
       for m in ['FixedInterface','FixedList','FixedSpaceAdaptive','SequentialEIG','EIX']:
        r=choose(sc,s,m,inference_budget=b,noise=.55,bootstrap_reps=40); r['budget']=b; rows.append(r)
    return pd.DataFrame(rows)

def adversarial_controls():
    rows=[]; sc=scenarios()[0]
    for dist in [0,16,64,256,1024]:
      for noise in [.2,.6,1.2,2.0]:
       for s in range(20):
        for m in ['RandomConstructive','FlatSuperInterface','EIX-NoMargin','EIX']:
         rows.append(choose(sc,s,m,control=True,noise=noise,distractors=dist,bootstrap_reps=40))
    return pd.DataFrame(rows)

def run_phase_transition():
    rows=[]; sc=[x for x in scenarios() if x.name=='Q6_resource_acquisition'][0]
    for noise in [.1,.25,.5,1.,1.5,2.,3.,4.]:
      for n in [50,100,200,400,800]:
       for s in range(30):
        r=choose(sc,s,'EIX',noise=noise,n_train=n,n_val=max(60,n//2),n_test=600,bootstrap_reps=40)
        r.update(sample_size=n); rows.append(r)
    return pd.DataFrame(rows)

def run_pareto():
    rows=[]
    for lam in [0,.02,.04,.08,.16,.32,.64]:
      for sc in scenarios()[2:]:
       for s in range(20):
        r=choose(sc,s,'EIX',noise=.55,lam=lam,bootstrap_reps=40,max_depth=6); r['lambda_cost']=lam; rows.append(r)
    return pd.DataFrame(rows)

def _latex_table(df, path, caption, label, cols=None):
    use=df if cols is None else df[cols]
    tex=use.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.3f}",caption=caption,label=label,position='H')
    tex=tex.replace('\\begin{tabular}', '\\centering\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}', 1)
    Path(path).write_text(tex)

def _dot_ci(df, outpath, title, xlim=(.45,1.01)):
    d=df.copy().sort_values('Accuracy')
    y=np.arange(len(d)); x=d['Accuracy'].to_numpy(); lo=x-d['CI low'].to_numpy(); hi=d['CI high'].to_numpy()-x
    fig,ax=plt.subplots(figsize=(7.0,max(3.7,.36*len(d)+1.3)))
    ax.errorbar(x,y,xerr=np.vstack([lo,hi]),fmt='o',capsize=3,elinewidth=1.1,markersize=5)
    ax.set_yticks(y,labels=d['Method']); ax.set_xlim(*xlim); ax.set_xlabel('Mean test accuracy (bootstrap 95% CI)'); ax.set_title(title)
    ax.grid(axis='x',alpha=.22); fig.tight_layout(); fig.savefig(outpath); plt.close(fig)

def build_reports_from_raw(outdir):
    out=Path(outdir); (out/'tables').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    core=pd.read_csv(out/'raw/core_trials.csv'); scale=pd.read_csv(out/'raw/scaling.csv'); comp=pd.read_csv(out/'raw/compute_vs_information.csv'); phase=pd.read_csv(out/'raw/phase_transition.csv'); pareto=pd.read_csv(out/'raw/pareto.csv'); sci=pd.read_csv(out/'raw/science_trials.csv')
    defect_rows=[]
    for m,g in core[~core.control].groupby('method'):
        mean,lo,hi=_bootstrap_ci(g.test_accuracy); defect_rows.append({'Method':m,'Accuracy':mean,'CI low':lo,'CI high':hi,'Recovery':g.recovery.mean(),'Constructed':g.constructed.mean(),'Acq. cost':g.cost.mean(),'Eval. count':g.candidates_evaluated.mean(),'Runtime ms':1000*g.runtime_seconds.mean()})
    defects=pd.DataFrame(defect_rows).sort_values('Accuracy',ascending=False)
    control_rows=[]
    for m,g in core[core.control].groupby('method'):
        mean,lo,hi=_bootstrap_ci(g.test_accuracy); control_rows.append({'Method':m,'Accuracy':mean,'CI low':lo,'CI high':hi,'False expansion':g.expanded.mean(),'Correct no expansion':g.recovery.mean()})
    controls=pd.DataFrame(control_rows)
    nc=core[(~core.control)&core.noncollapse]
    ncrows=[]
    for m,g in nc.groupby('method'):
        mean,lo,hi=_bootstrap_ci(g.test_accuracy); ncrows.append({'Method':m,'Accuracy':mean,'CI low':lo,'CI high':hi,'Recovery':g.recovery.mean(),'Acq. cost':g.cost.mean()})
    noncollapse=pd.DataFrame(ncrows).sort_values('Accuracy',ascending=False)
    science=sci.groupby('method').accuracy.agg(['mean','std']).reset_index().rename(columns={'mean':'Accuracy','std':'SD','method':'Method'})
    transfer_rows=[]
    for task,label in [('Q7_heldout_grammar','Q7 held-out log composition'),('Q10_structural_transfer','Q10 nested structural transfer')]:
        g=core[(~core.control)&(core.task==task)&(core.method=='EIX')]
        transfer_rows.append({'Task':label,'Exact syntax recovery':g.exact_syntax_recovery.mean(),'Semantic recovery':g.semantic_recovery.mean(),'Mean construction depth':g.stage.mean(),'Mean candidates evaluated':g.candidates_evaluated.mean()})
    transfer=pd.DataFrame(transfer_rows)
    runtime=defects[['Method','Accuracy','Acq. cost','Eval. count','Runtime ms']].copy()
    for name,df in [('table_defects',defects),('table_controls',controls),('table_noncollapse',noncollapse),('table_science',science),('table_transfer',transfer),('table_runtime',runtime)]: df.to_csv(out/'tables'/f'{name}.csv',index=False)
    piv=core[~core.control].pivot_table(index=['task','seed'],columns='method',values='test_accuracy')
    a=piv['EIX']; b=piv['OperationalStatic']; diff=(a-b).dropna(); st=ttest_rel(a,b); w=wilcoxon(a,b); md,lo,hi=_bootstrap_ci(diff,seed=777)
    stats=pd.DataFrame([{'Comparison':'EIX - OperationalStatic','Mean gain':md,'95% CI low':lo,'95% CI high':hi,'t':float(st.statistic),'p t':float(st.pvalue),'p Wilcoxon':float(w.pvalue)}]); stats.to_csv(out/'tables/table_statistics.csv',index=False)
    _latex_table(defects,out/'tables/table_defects.tex','Aggregate defective-interface performance over 100 deterministic seeds per level. Confidence intervals are nonparametric bootstrap 95\\% intervals over method-level trials.','tab:defects',['Method','Accuracy','CI low','CI high','Recovery','Acq. cost'])
    _latex_table(noncollapse[noncollapse.Method.isin(['EIX','OperationalStatic','FixedSpaceAdaptive','SequentialEIG','FixedInterface','FlatSuperInterface','Oracle'])],out/'tables/table_noncollapse.tex','Operational non-collapse tasks Q6--Q10. FlatSuperInterface is a hindsight ceiling and is not time-zero executable.','tab:noncollapse',['Method','Accuracy','CI low','CI high','Recovery','Acq. cost'])
    control_order=['EIX','EIX-NoCost','EIX-NoMargin','FixedInterface','FixedSpaceAdaptive','SequentialEIG','OperationalStatic','FlatSuperInterface','Oracle']
    control_show=controls[controls.Method.isin(control_order)].copy()
    control_show['__order']=control_show.Method.map({m:i for i,m in enumerate(control_order)})
    control_show=control_show.sort_values('__order').drop(columns='__order')
    _latex_table(control_show,out/'tables/table_controls.tex','Matched adequate-interface controls. False expansion is the fraction of well-specified trials on which a method unnecessarily expands the interface.','tab:controls',['Method','False expansion','Correct no expansion'])
    # Compact transfer table sized for the journal text block.
    transfer_tex = r'''\begin{table}[H]
\centering
\caption{Held-out compositional evaluations. Both targets are absent from the listed inquiry library; Q10 additionally uses a nested AST family withheld from the easier benchmark families.}
\label{tab:transfer}
\small
\begin{tabular}{lrrrr}
\toprule
Task & Exact & Semantic & Mean depth & Candidates \\
\midrule
'''
    for _,r in transfer.iterrows():
        transfer_tex += (f"{r['Task']} & {r['Exact syntax recovery']:.3f} & {r['Semantic recovery']:.3f} & {r['Mean construction depth']:.3f} & {r['Mean candidates evaluated']:.3f}" + r" \\" + "\n")
    transfer_tex += r'''\bottomrule
\end{tabular}
\end{table}
'''
    (out/'tables/table_transfer.tex').write_text(transfer_tex)
    _latex_table(science,out/'tables/table_science.tex','Physics-inspired mechanism-identification stress test over 100 seeds. EIX selects the best expression synthesized from a generic arithmetic grammar.','tab:science')
    _latex_table(runtime,out/'tables/table_runtime.tex','Accuracy, acquisition cost, search evaluations, and wall-clock reference runtime. Runtime is hardware-dependent and reported only as an implementation diagnostic.','tab:runtime')
    plt.rcParams.update({'font.size':10.5,'axes.titlesize':11.5,'axes.labelsize':10.5,'legend.fontsize':8.5,'figure.dpi':160})
    _dot_ci(defects,out/'figures/fig1_methods.pdf','EIXBench: defective-interface performance')
    _dot_ci(noncollapse[noncollapse.Method.isin(['EIX','OperationalStatic','FixedSpaceAdaptive','SequentialEIG','FixedInterface','FlatSuperInterface','Oracle'])],out/'figures/fig2_noncollapse.pdf','Operational non-collapse: resource, history, and compositional tasks',(.45,1.01))
    cp=comp.groupby(['budget','method']).test_accuracy.mean().unstack(); fig,ax=plt.subplots(figsize=(6.6,4.0))
    for c in cp.columns: ax.plot(cp.index,cp[c],marker='o',label=c)
    ax.set_xscale('log'); ax.set_ylim(.4,1.02); ax.set_xlabel('Inference/search budget multiplier'); ax.set_ylabel('Accuracy'); ax.set_title('Compute cannot substitute for missing evidence'); ax.legend(ncol=2); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(out/'figures/fig3_compute_information.pdf'); plt.close(fig)
    sp=sci.groupby('method').accuracy.agg(['mean','std']).sort_values('mean'); fig,ax=plt.subplots(figsize=(6.3,3.9)); y=np.arange(len(sp)); ax.errorbar(sp['mean'],y,xerr=sp['std'],fmt='o',capsize=3); ax.set_yticks(y,labels=sp.index); ax.set_xlim(.4,1.0); ax.set_xlabel('Identification accuracy (mean ± SD)'); ax.set_title('Physics benchmark: grammar-synthesized observable'); ax.grid(axis='x',alpha=.2); fig.tight_layout(); fig.savefig(out/'figures/fig4_science.pdf'); plt.close(fig)
    ss=scale[scale.method.isin(['FixedInterface','OperationalStatic','FlatSuperInterface','EIX'])].groupby(['noise','method']).test_accuracy.mean().unstack(); fig,ax=plt.subplots(figsize=(6.6,4.0))
    for c in ss.columns: ax.plot(ss.index,ss[c],marker='o',label=c)
    ax.set_xlabel('Observation noise'); ax.set_ylabel('Accuracy'); ax.set_ylim(.4,1.02); ax.set_title('Noise robustness and failure regime'); ax.legend(); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(out/'figures/fig5_noise.pdf'); plt.close(fig)
    ph=phase.groupby(['noise','sample_size']).test_accuracy.mean().reset_index(); fig,ax=plt.subplots(figsize=(6.6,4.0))
    for n,g in ph.groupby('sample_size'): ax.plot(g.noise,g.test_accuracy,marker='o',label=f'n={n}')
    ax.set_xlabel('Observation noise'); ax.set_ylabel('EIX accuracy'); ax.set_ylim(.4,1.02); ax.set_title('Identifiability phase transition'); ax.legend(ncol=2); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(out/'figures/fig6_phase_transition.pdf'); plt.close(fig)
    pa=pareto.groupby('lambda_cost').agg(accuracy=('test_accuracy','mean'),cost=('cost','mean'),evaluations=('candidates_evaluated','mean')).reset_index(); pa.to_csv(out/'tables/table_pareto.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.2,4.0)); ax.plot(pa.cost,pa.accuracy,marker='o');
    # Annotate only distinct operating points to avoid overlapping labels.
    distinct=pa.drop_duplicates(subset=['cost','accuracy']).reset_index(drop=True)
    for j,r in distinct.iterrows():
        dx,dy=(-34,7) if j==0 else ((7,-13) if j==1 else (7,7))
        ax.annotate(f"λ={r.lambda_cost:g}",(r.cost,r.accuracy),xytext=(dx,dy),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Mean acquisition cost'); ax.set_ylabel('Mean accuracy'); ax.set_ylim(.55,1.02); ax.set_title('Accuracy-cost Pareto trace'); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(out/'figures/fig7_pareto.pdf'); plt.close(fig)
    return defects, controls, noncollapse, science, stats, transfer

def write_all(outdir):
    out=Path(outdir); (out/'raw').mkdir(parents=True,exist_ok=True); (out/'tables').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    core=run_core(); scale=run_scaling(); comp=compute_vs_information(); adv=adversarial_controls(); phase=run_phase_transition(); pareto=run_pareto(); sci=replicate(range(100))
    for name,df in [('core_trials',core),('scaling',scale),('compute_vs_information',comp),('adversarial_controls',adv),('phase_transition',phase),('pareto',pareto),('science_trials',sci)]: df.to_csv(out/'raw'/f'{name}.csv',index=False)
    return build_reports_from_raw(out)

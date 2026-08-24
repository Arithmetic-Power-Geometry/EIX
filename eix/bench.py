import numpy as np
from .core import Inquiry, Scenario
from .grammar import heldout_logratio_expressions, structural_transfer_expressions

def base(seed, n):
    rng = np.random.default_rng(seed); h = rng.integers(0, 2, n); s = 2 * h - 1
    return rng, h, s

def q0(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); z=s+rng.normal(0,noise,n); return {'z':z},h

def q1(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); return {'weak':(s if control else .15*s)+rng.normal(0,noise,n),'good':s+rng.normal(0,noise,n),'bad':rng.normal(0,1,n)},h

def q2(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); x=rng.normal(0,1,n); y=s*np.sign(x+1e-6)*rng.uniform(.7,1.5,n)+rng.normal(0,.22*noise,n)
    out={'q0':s+rng.normal(0,noise,n) if control else x+rng.normal(0,1,n),'x':x,'y':y}
    for j in range(d): out[f'd{j}']=rng.normal(0,1,n)
    return out,h

def q3(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); y=rng.uniform(.6,2,n); x=s*y+rng.normal(0,.35*noise,n)
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'x':x,'y':y},h

def q4(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); return {'passive':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'plus':1.2*s+rng.normal(0,noise,n),'minus':-.45*s+rng.normal(0,noise,n)},h

def q5(seed,n,noise,control,d=0):
    # Fair fixed-space adaptive-selection control: gate and both branches are executable at time zero.
    rng,h,s=base(seed,n); gate=rng.integers(0,2,n)
    a=np.where(gate==0,1.2*s+rng.normal(0,noise,n),rng.normal(0,1,n))
    b=np.where(gate==1,1.2*s+rng.normal(0,noise,n),rng.normal(0,1,n))
    adaptive=np.where(gate==0,a,b)
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'gate':gate,'a':a,'b':b,'adaptive':adaptive},h

def q6(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); calibration=rng.integers(0,2,n); latent=(2*calibration-1)*s+rng.normal(0,.45*noise,n); acquired=(2*calibration-1)*latent
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'cal':calibration,'raw':latent,'acquired':acquired},h

def q7(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); b=np.exp(rng.normal(.2,1.0,n)); lr=np.where(h==0,.15,.85)+rng.normal(0,.22*noise,n); a=b*np.exp(lr)
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'a':a,'b':b},h

def q8(seed,n,noise,control,d=0):
    rng,h,s=base(seed,n); scale=rng.choice([.4,.7,1.3,2.2],n); offset=np.where(scale<.6,2.5,np.where(scale>1.8,-2.5,0.0)); raw=offset+scale*s+rng.normal(0,.3*noise,n); normalized=(raw-offset)/scale
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'scale':scale,'offset':offset,'raw':raw,'normalized':normalized},h

def q9(seed,n,noise,control,d=0):
    # History-dependent resource tree. The calibration result determines which unavailable sensor module must be installed.
    rng,h,s=base(seed,n); branch=rng.integers(0,2,n)
    raw_a=np.where(branch==0,1.1*s+rng.normal(0,noise,n),rng.normal(0,1,n))
    raw_b=np.where(branch==1,1.1*s+rng.normal(0,noise,n),rng.normal(0,1,n))
    enabled=np.where(branch==0,raw_a,raw_b)
    return {'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),'branch':branch,'raw_a':raw_a,'raw_b':raw_b,'enabled':enabled},h


def q10(seed,n,noise,control,d=0):
    # Structural composition transfer: each normalized time-slice has the same marginal distribution
    # under both hypotheses; only the cross-time relation is informative.
    rng,h,s=base(seed,n)
    z0=rng.uniform(.7,2.0,n); z1=rng.uniform(.7,2.0,n)
    nuisance=rng.integers(0,2,n)
    r0=np.where(nuisance==0,1.0,2.0) + rng.normal(0,.04*noise,n)
    r1=np.where(h==0,r0,3.0-r0) + rng.normal(0,.04*noise,n)
    a0=rng.uniform(0,2*np.pi,n); a1=rng.uniform(0,2*np.pi,n)
    rad0=np.sqrt(np.clip(r0*z0,.05,None)); rad1=np.sqrt(np.clip(r1*z1,.05,None))
    x0=rad0*np.cos(a0); y0=rad0*np.sin(a0)
    x1=rad1*np.cos(a1); y1=rad1*np.sin(a1)
    out={'q0':s+rng.normal(0,noise,n) if control else rng.normal(0,1,n),
         'x0':x0,'y0':y0,'z0':z0,'x1':x1,'y1':y1,'z1':z1}
    for j in range(d): out[f'd{j}']=rng.normal(0,1,n)
    return out,h

C=lambda name,key,cost=0,constructed=False,stage=1,valid=True,ast='primitive': Inquiry(name,lambda d,k=key:d[k],cost,constructed,valid,stage,ast)

def scenarios():
    q7_generated=[Inquiry(e.name,e.fn,.46,True,True,e.depth,e.ast_family) for e in heldout_logratio_expressions()]
    q10_generated=[Inquiry(e.name,e.fn,.58,True,True,e.depth,e.ast_family) for e in structural_transfer_expressions()]
    return [
      Scenario('Q0_adequate',q0,[C('existing','z')],[],[],'existing','control','Adequate interface; expansion unnecessary.'),
      Scenario('Q1_fixed_selection',q1,[C('weak','weak')],[C('listed_good','good',.12),C('listed_bad','bad',.12)],[],'listed_good','selection','Conventional fixed-list selection.'),
      Scenario('Q2_composite',q2,[C('initial','q0')],[],[Inquiry('product',lambda d:d['x']*d['y'],.28,True,True,2,'binary-mul'),Inquiry('sum',lambda d:d['x']+d['y'],.28,True,True,2,'binary-add')],'product','construction','Composite measurement absent from initial interface.'),
      Scenario('Q3_ratio',q3,[C('initial','q0')],[],[Inquiry('ratio',lambda d:d['x']/(d['y']+1e-8),.32,True,True,2,'binary-div'),Inquiry('product',lambda d:d['x']*d['y'],.32,True,True,2,'binary-mul')],'ratio','construction','Derived ratio observable.'),
      Scenario('Q4_intervention',q4,[C('passive','passive')],[],[C('intervene_plus','plus',.45,True,2,True,'intervention'),C('intervene_minus','minus',.45,True,2,True,'intervention')],'intervene_plus','intervention','Intervention creates discriminating evidence.'),
      Scenario('Q5_fixed_space_adaptive',q5,[C('initial','q0')],[C('branch_A','a',.22),C('branch_B','b',.22),C('fixed_adaptive_policy','adaptive',.42,False,2,True,'fixed-history-policy')],[],'fixed_adaptive_policy','adaptive-selection','A fixed executable history-dependent policy; EIX should not claim special status.',False),
      Scenario('Q6_resource_acquisition',q6,[C('initial','q0')],[C('uncalibrated_sensor','raw',.2)],[C('calibrate_then_acquire','acquired',.70,True,2,True,'resource-transform')],'calibrate_then_acquire','resource','Sensor becomes executable only after calibration resource acquisition.',True),
      Scenario('Q7_heldout_grammar',q7,[C('initial','q0')],[C('raw_a','a',.15),C('raw_b','b',.15)],q7_generated,'log_a_minus_log_b','transfer','Target AST is absent from the listed library and generated by primitive composition.',True,'log-difference'),
      Scenario('Q8_recursive_language',q8,[C('initial','q0')],[C('raw_measurement','raw',.18)],[C('learn_coordinate_then_normalize','normalized',.60,True,3,True,'history-defined-normalization')],'learn_coordinate_then_normalize','language-growth','Earlier evidence defines the coordinate required by the later inquiry.',True),
      Scenario('Q9_resource_tree',q9,[C('initial','q0')],[C('sensor_A_only','raw_a',.2),C('sensor_B_only','raw_b',.2)],[C('calibrate_install_branch_sensor','enabled',.76,True,3,True,'history-resource-tree')],'calibrate_install_branch_sensor','resource-tree','Observation-dependent resource acquisition chooses which sensor becomes executable.',True),
      Scenario('Q10_structural_transfer',q10,[C('initial','q0')],[C('x0','x0',.12),C('x1','x1',.12),C('z0','z0',.12),C('z1','z1',.12)],q10_generated,'squared_delta_normalized_sumsq','grammar-transfer','Nested normalized temporal composition is held out from the listed library while using the same primitive vocabulary.',True,'heldout-squared-temporal-normalized-sumsq'),
    ]

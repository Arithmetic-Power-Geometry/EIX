from eix.bench import scenarios
from eix.core import choose
from eix.science import run_science

def test_resource_expansion_beats_static():
    sc=scenarios()[6]
    e=choose(sc,0,'EIX',noise=.3); s=choose(sc,0,'OperationalStatic',noise=.3)
    assert e['test_accuracy'] > s['test_accuracy'] + .20

def test_eix_conservative_on_adequate_control():
    r=choose(scenarios()[0],0,'EIX',control=True,noise=.6)
    assert r['expanded']==0

def test_fixed_space_adaptive_control_is_not_claimed_as_eix_only():
    sc=scenarios()[5]
    r=choose(sc,1,'FixedSpaceAdaptive',noise=.35)
    assert r['test_accuracy']>.8

def test_heldout_grammar_recovers_target():
    r=choose(scenarios()[7],0,'EIX',noise=.35,max_depth=4)
    assert r['semantic_recovery']==1 and r['selected_ast']=='log-difference'

def test_physics_expression_is_synthesized():
    r=run_science(0,noise=.06,max_depth=4)
    assert r['EIX_Synthesized']>r['FixedPosition']+.20
    assert r['exact_expression_recovery']==1

def test_structural_transfer_requires_constructed_ast():
    sc=next(x for x in scenarios() if x.name=='Q10_structural_transfer')
    e=choose(sc,0,'EIX',noise=.35,max_depth=6,margin=.03)
    f=choose(sc,0,'SequentialEIG',noise=.35,max_depth=6)
    assert e['semantic_recovery']==1
    assert e['selected_ast']=='heldout-squared-temporal-normalized-sumsq'
    assert e['test_accuracy']>f['test_accuracy']+.30

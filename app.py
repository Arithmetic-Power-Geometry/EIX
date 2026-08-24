import gradio as gr
import pandas as pd
from eix.bench import scenarios
from eix.core import choose
from eix.science import run_science

METHODS=['FixedInterface','FixedList','FixedSpaceInfoGain','FixedSpaceAdaptive','SequentialEIG','RandomConstructive','OperationalStatic','FlatSuperInterface','EIX-NoMargin','EIX-NoCost','EIX','Oracle']
SC={s.name:s for s in scenarios()}

def run(task,method,seed,noise,lam,margin,control,depth,distractors,diag,bootstrap,budget):
    return pd.DataFrame([choose(SC[task],int(seed),method,float(noise),lam=float(lam),margin=float(margin),control=control,max_depth=int(depth),distractors=int(distractors),diag_threshold=float(diag),bootstrap_reps=int(bootstrap),inference_budget=int(budget))])

def sweep(task,seed,noise,lam,margin,control,depth,distractors,diag,bootstrap,budget):
    return pd.DataFrame([choose(SC[task],int(seed),m,float(noise),lam=float(lam),margin=float(margin),control=control,max_depth=int(depth),distractors=int(distractors),diag_threshold=float(diag),bootstrap_reps=int(bootstrap),inference_budget=int(budget)) for m in METHODS])

def science(seed,noise,depth): return pd.DataFrame([run_science(int(seed),noise=float(noise),max_depth=int(depth))])

with gr.Blocks(title='EIX Laboratory') as demo:
    gr.Markdown('# EIX Interactive Laboratory\nExplore interface failure, inquiry construction, resource acquisition, held-out grammar synthesis, controls, and cost/compute trade-offs.')
    with gr.Row():
        task=gr.Dropdown(list(SC),value='Q6_resource_acquisition',label='Task')
        method=gr.Dropdown(METHODS,value='EIX',label='Method')
        seed=gr.Number(0,label='Seed')
    with gr.Row():
        noise=gr.Slider(0,4,.5,.05,label='Observation noise')
        lam=gr.Slider(0,.8,.04,.01,label='Acquisition-cost weight')
        margin=gr.Slider(0,.2,.03,.005,label='Acceptance margin')
        diag=gr.Slider(0,1,.8,.02,label='Bootstrap interface-failure threshold')
    with gr.Row():
        control=gr.Checkbox(False,label='Well-specified control')
        depth=gr.Slider(1,6,4,1,label='Max construction depth')
        distract=gr.Slider(0,1024,16,16,label='Distractors')
        bootstrap=gr.Slider(20,1000,50,10,label='Bootstrap replications')
        budget=gr.Dropdown([1,10,100,1000],value=1,label='Inference/search budget')
    with gr.Tab('Single method'):
        out=gr.Dataframe(); gr.Button('Run').click(run,[task,method,seed,noise,lam,margin,control,depth,distract,diag,bootstrap,budget],out)
    with gr.Tab('Compare all methods'):
        out2=gr.Dataframe(); gr.Button('Compare').click(sweep,[task,seed,noise,lam,margin,control,depth,distract,diag,bootstrap,budget],out2)
    with gr.Tab('Physics grammar synthesis'):
        ss=gr.Number(0,label='Seed'); sn=gr.Slider(.01,1,.08,.01,label='Measurement noise'); sd=gr.Slider(1,6,4,1,label='Grammar depth'); so=gr.Dataframe(); gr.Button('Run synthesis').click(science,[ss,sn,sd],so)

demo.launch()

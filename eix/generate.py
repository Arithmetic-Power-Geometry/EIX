import sys
from pathlib import Path
from .reporting import run_core, run_scaling, compute_vs_information, adversarial_controls, run_phase_transition, run_pareto, build_reports_from_raw
from .science import replicate

def main(part, outdir):
    out=Path(outdir); (out/'raw').mkdir(parents=True,exist_ok=True)
    if part=='core': run_core().to_csv(out/'raw/core_trials.csv',index=False)
    elif part=='scaling': run_scaling().to_csv(out/'raw/scaling.csv',index=False)
    elif part=='compute': compute_vs_information().to_csv(out/'raw/compute_vs_information.csv',index=False)
    elif part=='adversarial': adversarial_controls().to_csv(out/'raw/adversarial_controls.csv',index=False)
    elif part=='phase': run_phase_transition().to_csv(out/'raw/phase_transition.csv',index=False)
    elif part=='pareto': run_pareto().to_csv(out/'raw/pareto.csv',index=False)
    elif part=='science': replicate(range(100)).to_csv(out/'raw/science_trials.csv',index=False)
    elif part=='finalize': build_reports_from_raw(out)
    else: raise SystemExit(f'unknown part {part}')
if __name__=='__main__': main(sys.argv[1],sys.argv[2])

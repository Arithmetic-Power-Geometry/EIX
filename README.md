# EIX - Endogenous Inquiry Expansion

Reference software for **Beyond Fixed Information: Endogenous Construction of Inquiry Interfaces**.

Repository target: https://github.com/Arithmetic-Power-Geometry/EIX

## One-click reproduction
Open **Actions -> Reproduce EIX -> Run workflow**. The workflow installs dependencies, runs all tests, regenerates raw results, tables, and figures, and uploads them as an artifact.

## Local reproduction
```bash
python -m pip install -r requirements.txt
pytest -q
python run_all.py
```
The GitHub workflow executes each experiment family in an isolated step and is the recommended one-click full reproduction path.

## Interactive app
```bash
python app.py
```
The Gradio laboratory exposes task, method, noise, acquisition-cost weight, acceptance margin, bootstrap diagnostic threshold, control status, construction depth, distractor count, bootstrap repetitions, and inference/search budget. It also includes the physics grammar-synthesis stress test.

## Included capabilities
- paired-bootstrap interface-failure diagnosis on a held-out diagnostic split;
- fair fixed-space adaptive controls, a Gaussian expected-information-gain reference, and explicit Step-DAD literature positioning;
- Q6-Q10 operational non-collapse tasks;
- held-out AST-family inquiry synthesis plus nested structural composition transfer;
- recursive resource acquisition;
- 100-seed core evaluation with confidence intervals;
- compute-vs-information, phase-transition, Pareto, runtime/search-cost, scaling, and adversarial-control analyses;
- physics observable synthesis from generic arithmetic primitives rather than a named EnergyDrift feature.

Apache-2.0 licensed. No proprietary dataset, API key, or external service is required for the reported experiments.

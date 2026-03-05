
# Skore – ML Experimentation Framework

Skore is a modular machine learning experimentation framework designed to simplify
data preprocessing, model training, evaluation, and benchmarking across datasets.

## Key Features
- Modular preprocessing pipelines
- Multi‑model benchmarking
- Experiment tracking and logging
- Automated evaluation metrics
- CI-ready repository structure

## Tech Stack
Python, Pandas, NumPy, Scikit-learn

## Example Usage
Run an experiment:

```bash
python examples/run_experiment.py
```

## Project Structure
skore/
  pipelines/      → preprocessing pipelines
  models/         → ML models and trainers
  evaluation/     → metrics and evaluation
  experiments/    → experiment runner
  utils/          → logging + helpers
examples/
tests/

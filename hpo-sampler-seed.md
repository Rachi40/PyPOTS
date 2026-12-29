## Summary

Before: `hpo.optimize(..., seed=7)` and `seed` in the config of `pypots-cli hpo` only reset the seed of each training. Optuna samplers have a random number generator of their own, which stayed unseeded, so two runs with the same seed tried different hyperparameters and could return different best parameters.

After: the seed also goes to the sampler (TPE, Random, CmaEs and Grid). A repeated search samples the same hyperparameters if the metrics are the same. The docstring says so.

```python
from pypots import hpo


class Model:
    def __init__(self, width):
        self.best_loss = abs(width - 20)

    def fit(self, train_set, val_set):
        pass


for _ in range(2):
    result = hpo.optimize(
        Model, task="imputation", train_set={}, val_set={}, n_trials=4, seed=7,
        search_space={"width": {"type": "int", "low": 1, "high": 1000}},
    )
    print([trial.params["width"] for trial in result.trials])  # two different lists on dev
```

## Validation

```
pytest tests/optim/hpo.py
```

23 passed, with the optional package `cmaes` installed. Without it, the CmaEs case is skipped. The new test runs each sampler twice with one seed and once with another. Without the fix it fails for TPE, Random and Grid.

Environment: Linux, CPU, Python 3.12. `ruff check .` and `ruff format . --check` pass with ruff 0.17.6.

## Compatibility and licensing

Searches without a seed do not change. Searches with a seed try other hyperparameters than before, but those differed in every run anyway. Two limits remain: `HyperbandPruner` assigns trials by the random name of the study, and a timeout can end a search at another trial. No new dependency and no reused code.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

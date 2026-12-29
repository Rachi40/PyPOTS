# fix(optim): step learning rate schedulers once per epoch

## Summary

Before: all seven schedulers in `pypots.optim.lr_scheduler` are documented in epochs (`StepLR` "decays the learning rate ... every step_size epochs"), but `Optimizer.step()` moved the schedule on after every batch. With 40 batches per epoch, `StepLR(step_size=30, gamma=0.1)` divided the learning rate by 10 before the first epoch was over, and the model soon stopped learning.

After: a schedule moves on once per epoch, as documented and as in the usual PyTorch training loop.

SAITS on random-walk data (1,280 training samples, batch size 32, 20 epochs, `Adam(lr=1e-3)`, one seed):

| scheduler | final learning rate | test MSE |
|---|---|---|
| none | 1e-3 | 0.0344 |
| `StepLR(30, 0.1)`, before | 1e-29 | 0.2908 |
| `StepLR(30, 0.1)`, after | 1e-3 | 0.0344 |

After the fix, 20 epochs do not reach the first decay at epoch 30, so the result equals the one without a scheduler.

`Optimizer.step()` now only updates the parameters. A new method `Optimizer.finish_epoch()` moves the schedule on, and every training loop calls it after the batches of an epoch: the shared loop in `pypots/base.py` and the custom ones of LIFTS, US-GAN, CRLI and VaDER. In VaDER the pretraining epochs count too, because they use the same optimizer.

## Validation

```
pytest tests/optim/lr_schedulers.py
```

20 passed.

- The comparison with the torch schedulers now runs three batches per epoch.
- A new test trains SAITS, LIFTS, US-GAN, CRLI and VaDER with a scheduler and checks the learning rate of every update. It fails for all five without the fix.
- All tests in `tests/optim`, `tests/base` and `tests/clustering`, and those of SAITS, LIFTS, US-GAN, TS2Vec and the TEFN forecaster: 170 passed.

Environment: Linux, CPU, Python 3.12. `ruff check` and `ruff format --check` pass with ruff 0.17.6 on `pypots` and `tests/optim`. Not run: the other model tests, GPU and DDP.

## Compatibility and licensing

This changes training runs that use a scheduler. Who has chosen `step_size`, `milestones` or `total_iters` in batches has to give them in epochs now. A custom training loop outside PyPOTS that calls `Optimizer.step()` also has to call `Optimizer.finish_epoch()`, otherwise its schedule stays at the first epoch; the guide for custom loops shows this. Training without a scheduler does not change. No new dependency and no reused code.

This differs from what #1024 tested: it compared the schedule per optimization step. The first learning rate it fixed is still right.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

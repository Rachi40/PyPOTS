## Summary

Adds the "Training and validation loss curves" item of #1006.

- Neural-network models have a new read-only property `training_history`. It holds the training loss and the validation metric of each epoch of the latest training, their names, and the best epoch.
- `pypots.utils.visual.plot_training_curves` takes a trained model or this dictionary. The two curves share one panel if they have the same name, and get a panel each otherwise, because an MAE loss and an MSE metric have different scales. A dashed line marks the epoch of the selected model.

The values come from the shared training recorder, so models with their own training loops, such as USGAN, CRLI, VaDER and LIFT-S, have a history too.

Refs #1006

## Validation

```
pytest tests/base/test_training_record.py tests/utils/visual.py
```

161 passed. The new tests cover the history of five models with and without validation data, the plotted values, one and two panels, missing values, input errors, and a trained SAITS model. The new example of the docs runs as written.

Environment: Linux, CPU, Python 3.12. `ruff check .` and `ruff format . --check` pass with ruff 0.17.6.

Not run: GPU tests and the Sphinx build of the docs.

## Compatibility and licensing

- Saved models do not change. The history is not part of the artifact, so `training_history` is `None` after `load()`. The docs say so.
- Values that are not finite are `None` in the history and gaps in the plot, as in the snapshots of the recorder. In distributed training, an item is also `None` where the recorder has no value for all ranks.
- No new dependency and no reused code.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

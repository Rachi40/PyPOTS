## Summary

Before: with `target_strategy="mix"`, the CSDI imputer takes the pattern of the hidden values from `for_pattern_mask` if the training set has it, and from the previous sample otherwise. For HDF5 files the check was `"for_pattern_mask" in self.data`, where `self.data` is the path of the file. So it looked for the words in the path, and the given masks were ignored without a message.

After: the check looks into the file. A training set gives the same samples from a dictionary and from a file.

The dataset of the CSDI forecaster already does it this way.

## Validation

```
pytest tests/data/test_csdi_dataset.py tests/imputation/csdi.py
```

11 passed. The new test builds the training samples of each strategy from arrays and from a file, with and without given masks, and compares them. Without the fix it fails for `hist` and `mix` with given masks.

Environment: Linux, CPU, Python 3.12. `ruff check .` and `ruff format . --check` pass with ruff 0.17.6.

## Compatibility and licensing

Training changes only for HDF5 files that contain `for_pattern_mask` with the strategy `mix`. Saved models still load. No reused code.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

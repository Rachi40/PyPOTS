## Summary

Before: with `decomp_method="dft_decomp"`, the forecast, imputation or anomaly detection result of TimeMixer for one sample depended on the other samples in the same batch. `DFT_series_decomp` had three mistakes:

- It ran the Fourier transform over the last dimension, the embedding channels, and not over the time steps.
- `freq[0] = 0` was meant to drop the zero frequency (the mean), but it zeroed all frequencies of the first row of the batch, so that row had no seasonal part.
- The threshold for the top-k frequencies was one minimum for the whole batch, so one sample decided which frequencies the others kept.

It also crashed when `d_model // 2 + 1` was smaller than `top_k`, for example with `d_model=4, top_k=5`.

After: each series is transformed along time, the mean stays in the trend, and the `top_k` strongest frequencies are chosen for each sample and channel separately. When a downsampled series has fewer than `top_k` frequencies, all of them are used.

Forecasting 12 steps from 48 on synthetic series with periods of 6, 8 and 12 steps (1,000 training samples, 15 epochs, `top_k=3`, three seeds):

| | test MSE per seed | largest change of a forecast when predicted alone instead of in the batch |
|---|---|---|
| `dft_decomp`, before | 0.0137, 0.0140, 0.0140 | 0.22 |
| `dft_decomp`, after | 0.0129, 0.0135, 0.0133 | 0.00 |

The MSE gain on this small example is modest. The main point is that a forecast no longer depends on the batch.

## Validation

```
python -m pytest tests/nn/timemixer_backbones.py
```

24 passed; 20 of them are new and all 20 fail without the fix. They check that a known sine wave is split off along time, short series and few channels, and that all three tasks give the same output for a sample alone and in a batch.

Full suite, as in `testing_ci.yml` (`tests/*/*.py tests/*/llms/*.py`):

- Python 3.10, torch 2.3.0, numpy 1.26.4: 1189 passed, 23 skipped
- Python 3.14, torch 2.9.0, numpy 2.3.5: 1192 passed, 22 skipped

Both runs could not cover three things, for reasons outside this change: the PhysioNet download test and the two TS-ICL modules need sites my test machine cannot reach, and the five Raindrop tests need `torch-scatter` and `torch-sparse`, which were not installed.

Environment: Linux, CPU. `ruff check .` and `ruff format . --check` pass with ruff 0.17.6. Not run: GPU and DDP.

## Compatibility and licensing

Only TimeMixer with `decomp_method="dft_decomp"` changes; the default is `moving_avg`. The layer has no parameters, so saved models still load, but a model trained with `dft_decomp` was trained on the old split and should be trained again. The original TimeMixer code has the same lines, so this intentionally differs from it. No new dependency and no reused code.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

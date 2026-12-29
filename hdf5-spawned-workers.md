## Summary

Before: training or predicting from an HDF5 file with `num_workers > 0` fails with `h5py objects cannot be pickled` when workers start with `spawn` or `forkserver`. These are the defaults on macOS and Windows, and on Linux since Python 3.14. `BaseDataset` opens the file in its constructor, and the DataLoader has to pickle the dataset to send it to the workers.

After: pickling leaves the open file out, and each worker opens the file for itself. The readers already did this when they had no open file.

To reproduce on `dev`:

```python
import multiprocessing

import numpy as np

from pypots.data.saving import save_dict_into_h5
from pypots.imputation import SAITS

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    X = np.random.default_rng(0).normal(size=(16, 6, 2)).astype("float32")
    save_dict_into_h5({"X": X}, "train.h5")
    saits = SAITS(6, 2, 1, 8, 2, 4, 4, 8, epochs=1, num_workers=2, device="cpu")
    saits.fit("train.h5")
```

This affects all models that read HDF5 files, because their datasets inherit from `BaseDataset`.

## Validation

```
pytest tests/data/saving.py tests/data/test_dataset_lifetime.py tests/data/test_dataset_workers.py tests/data/utils.py
```

10 passed. The new test reads an HDF5 file with two workers under each start method that the platform has, and compares the batches with those of the main process. Without the fix, it fails for `spawn` and `forkserver` and passes for `fork`. The example above trains with the fix.

Environment: Linux, CPU, Python 3.12. `ruff check .` and `ruff format . --check` pass with ruff 0.17.6.

Not run: macOS, Windows and Python 3.14.

## Compatibility and licensing

No change to the API, the dependencies or the behavior with `fork` and `num_workers=0`. The dataset in the main process keeps its open file. No reused code.

## Checklist

- [x] This PR targets `dev`, unless a maintainer has requested another base branch.
- [x] The change is focused and relevant discussion or issue links are included where applicable.
- [x] Scientific behavior and public API/data/checkpoint compatibility are preserved, or intentional changes and limitations are documented.
- [x] Relevant tests have been added or updated and run; device-specific claims distinguish real hardware from mocked/CPU tests.
- [x] Reused code, data, and weights have compatible licenses and required attribution; no confidential data or credentials are included.
- [x] Relevant examples, documentation, and localized READMEs have been updated where applicable.
- [x] `pre-commit run` (on staged changes), or `ruff check .` and `ruff format . --check`, pass locally.

Assisted by Claude Code

# CSC173 Activity

Group activity notebooks for CSC173, run with a `uv`-managed environment.

## Contents

| Path | What it is |
|---|---|
| `notebooks/CSC173_FineTuning_CNN.ipynb` | Fine-tuning a pretrained CNN (MobileNetV2) on the TensorFlow Flowers dataset: feature extraction, partial unfreezing, and a class-wide accuracy challenge. |
| `pyproject.toml` | Declares the notebook environment. `uv.lock` pins it. `.python-version` pins Python 3.12. |
| `scripts/` | CUDA launcher, notebook git filter, and the per-clone script that registers it. |

## Setup

Requires [uv](https://docs.astral.sh/uv/) (no system Python needed — uv fetches 3.12) and Git.

```bash
uv sync
uv run python scripts/setup_notebook_filters.py   # once per clone
```

`uv sync` builds `.venv/` with TensorFlow 2.21 (Keras 3), NumPy, matplotlib, JupyterLab and the
notebook tooling. It downloads roughly 2 GB of wheels on Linux, because the CUDA runtime ships as pip
packages.

### Launch the notebook

```bash
uv run python scripts/with_cuda.py jupyter lab notebooks/
```

Then pick the **Python (csc173-activity)** kernel. The kernelspec is installed inside the environment
(`.venv/share/jupyter/kernels/`), not in `~/.local/share/jupyter`, so it cannot shadow another
project's kernel; `uv run jupyter kernelspec list` shows it.

Re-register it if the environment is rebuilt:

```bash
uv run --frozen python -m ipykernel install --sys-prefix \
    --name csc173-activity --display-name "Python (csc173-activity)"
```

### GPU, and why the launcher exists

`tensorflow[and-cuda]` ships the CUDA and cuDNN shared libraries as pip packages, but it does not put
them on the dynamic linker's search path. Started plainly, TensorFlow prints *"Cannot dlopen some GPU
libraries"* and quietly runs on the CPU — the notebook still works, at roughly a tenth of the speed.

`scripts/with_cuda.py` prepends `site-packages/nvidia/*/lib` to `LD_LIBRARY_PATH` and then `exec`s the
command, so everything the server starts — kernels included — sees the GPU. `LD_LIBRARY_PATH` is read
when a process starts, which is why this is a launcher and not something a cell can set for itself.

Check it:

```bash
uv run --frozen python scripts/with_cuda.py python -c \
  "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

A non-empty list means the GPU is in use. Empty means CPU fallback.

### Google Colab

The notebook is also self-contained for Colab: upload it and choose
`Runtime → Change runtime type → T4 GPU`. Nothing from this local setup is needed there — the notebook
installs nothing and only imports `tensorflow`, `numpy` and `matplotlib`, all preinstalled on Colab.

## Running

The first run downloads the flowers dataset (~220 MB) into `flower_photos/`, which is git-ignored.

Headless execution, writing nothing back to the tracked notebook:

```bash
MPLBACKEND=Agg uv run --frozen python scripts/with_cuda.py jupyter nbconvert \
    --to notebook --execute --stdout notebooks/CSC173_FineTuning_CNN.ipynb > /dev/null
```

Drop the `with_cuda.py` wrapper to run on the CPU deliberately.

## Notebook Git hygiene

`.gitattributes` marks `*.ipynb` with the `nbstripout` clean filter and an `ipynb` textconv diff
driver. Outputs and execution counts are stripped on the way into Git, so a committed notebook is
always source-only and diffs are readable cell by cell instead of raw JSON. Your working copy keeps its
outputs.

The filter *command* lives in `.git/config`, which Git does not commit — hence the once-per-clone
`scripts/setup_notebook_filters.py`. `scripts/nbstripout_safe.py` is the wrapper it registers: Python so
it runs on Linux, macOS and Windows, restores `SIGPIPE` so a closed pager does not spray a traceback
over a diff, and owns the `--quiet` flag that current `nbstripout` releases reject.

### Merge conflicts

The filter does not make notebooks mergeable on its own. When two people edit the same notebook:

1. Keep the stripped blob as the base — `git checkout --ours`/`--theirs` on a raw notebook drags in
   whatever outputs the other side's last run left behind.
2. Resolve against the textconv diff (`git diff` renders cells, not JSON) in Jupyter or an editor, or
   re-apply the other branch's edits by hand when the conflict is structural.
3. `git add` the resolved file. The clean filter strips it again, so the committed blob stays
   source-only and the conflict cannot return through outputs.

A running Jupyter server renumbers cell ids when it re-saves, so resolve with the kernel closed and do
not re-save the notebook mid-merge.

# CSC173 Activity

Group activity notebooks for CSC173, run with a `uv`-managed environment.

## Contents

| Path | What it is |
|---|---|
| `notebooks/Group4_CSC173_FineTuning_CNN.ipynb` | Fine-tuning a pretrained CNN (MobileNetV2) on the TensorFlow Flowers dataset: feature extraction, partial unfreezing, and a class-wide accuracy challenge. |
| `pyproject.toml` | Declares the notebook environment. `uv.lock` pins it. `.python-version` pins Python 3.12. |
| `scripts/` | CUDA launcher and GPU kernel setup, the notebook git filter, and the per-clone scripts that register them. |

## Setup

Requires [uv](https://docs.astral.sh/uv/) (no system Python needed — uv fetches 3.12) and Git.

```bash
uv sync
uv run python scripts/setup_notebook_filters.py   # once per clone
uv run python scripts/setup_gpu.py                # once per clone; Linux + NVIDIA
```

`uv sync` builds `.venv/` with TensorFlow 2.21 (Keras 3), NumPy, matplotlib, JupyterLab and the
notebook tooling. It downloads roughly 2 GB of wheels on Linux, because the CUDA runtime ships as pip
packages.

### Launch the notebook

```bash
uv run jupyter lab notebooks/
```

`scripts/setup_gpu.py` writes the CUDA path into the repo-local kernels, so the server does not need to
be started through the launcher. Either **Python (csc173-activity)** or the default **Python 3** kernel
will see the GPU. The kernelspecs are installed inside the environment
(`.venv/share/jupyter/kernels/`), not in `~/.local/share/jupyter`, so they cannot shadow another
project's kernel; `uv run jupyter kernelspec list` shows them.

Re-register the kernel if the environment is rebuilt:

```bash
uv run --frozen python -m ipykernel install --sys-prefix \
    --name csc173-activity --display-name "Python (csc173-activity)"
```

Rerun `scripts/setup_gpu.py` afterwards: installing the kernel rewrites `kernel.json` and drops the
CUDA environment.

### GPU

`tensorflow[and-cuda]` ships the CUDA and cuDNN shared libraries as pip packages, but it does not put
them on the dynamic linker's search path. Started plainly, TensorFlow prints *"Cannot dlopen some GPU
libraries"* and quietly runs on the CPU — the notebook still works, at roughly a tenth of the speed.

`LD_LIBRARY_PATH` is read when a process starts, so a notebook cell cannot set it for itself.
`scripts/setup_gpu.py` computes the `site-packages/nvidia/*/lib` directories on *this* machine and
writes them into every repo-local kernelspec, together with an absolute path to the venv interpreter.
Whichever kernel the notebook selects, and however the server was launched, the kernel process now
sees the GPU. Nothing machine-specific is committed, so the same step works in every clone. On macOS
or a CPU-only install it is a no-op.

`scripts/with_cuda.py` does the same for commands that are not Jupyter kernels: it prepends the
directories to `LD_LIBRARY_PATH` and `exec`s the command. Use it for one-off checks and as a fallback
if `setup_gpu.py` has not been run:

```bash
uv run --frozen python scripts/with_cuda.py python -c \
  "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

A non-empty list means the GPU is in use. Empty means CPU fallback.

### Windows

Native Windows is **CPU-only**: TensorFlow dropped GPU support on native Windows after 2.10, and the
current `tensorflow` wheel has no CUDA build there, so `tensorflow[and-cuda]` is Linux-only. The
notebook still runs on the CPU (slower); `scripts/setup_gpu.py` pins the kernel to the venv interpreter
and skips `LD_LIBRARY_PATH`, which Windows does not use.

For a GPU on a Windows machine, run the checkout inside **WSL2** (Ubuntu), where it is an ordinary
Linux environment and everything above applies:

1. Install WSL2 and Ubuntu: `wsl --install -d Ubuntu`. The standard NVIDIA Windows driver provides the
   WSL GPU driver; check with `nvidia-smi` inside Ubuntu.
2. Clone the repo **into the Linux filesystem** (for example `~/activity`, not `/mnt/c/...`, which is
   much slower), then run the normal setup: `uv sync`, `setup_notebook_filters.py`, install the kernel,
   and `setup_gpu.py`.
3. Confirm with the TensorFlow check above.

Colab is the zero-setup alternative.

### Google Colab

The notebook is also self-contained for Colab: upload it and choose
`Runtime → Change runtime type → T4 GPU`. Nothing from this local setup is needed there — the notebook
installs nothing and only imports `tensorflow`, `numpy` and `matplotlib`, all preinstalled on Colab.

## Running

The first run downloads the flowers dataset (~220 MB) into `flower_photos/` beside the notebook, which
is git-ignored.

### Headless runs, and where the results go

```bash
uv run python scripts/run_notebook.py                      # execute and save the result
uv run python scripts/run_notebook.py --keep-on-error       # keep a run that failed part-way
```

The executed copy lands in `runs/<notebook>.ipynb`: open it to see the last run's figures, tables and
printed output. `runs/` is git-ignored, and the script refuses to write anywhere git *would* track, so a
run cannot end up in a commit by accident. The saved path goes to stdout, progress to stderr.

Nothing is written back to the tracked notebook, so the working copy is yours to run interactively.
Execution uses the notebook's own kernelspec, which `scripts/setup_gpu.py` has already pointed at the
CUDA libraries, so a headless run uses the GPU. `--timeout` sets the per-cell limit in seconds
(default 3600); prefix `CUDA_VISIBLE_DEVICES=` to force the CPU deliberately.

### The curve-reading gallery (section 5b)

The activity notebook's section 5b asks for six reference loss curves, but the distributed template
ships a literal `@@GALLERY@@` placeholder instead of a figure. `scripts/gallery.py` regenerates it:
it trains recipes A–F with the notebook's own protocol (same seed, split, augmentation and warmup),
then writes `runs/gallery/gallery.png` and `runs/gallery/histories.json` with the curves and the
plot → recipe order.

```bash
uv run --frozen python scripts/with_cuda.py python scripts/gallery.py   # ~7 min on a T4-class GPU
```

The figure embedded in the notebook is that PNG, so the gallery travels with the `.ipynb` instead of
living in a separate file.

## Notebook Git hygiene

`.gitattributes` marks `*.ipynb` with the `nbstripout` clean filter and an `ipynb` textconv diff
driver. Outputs and execution counts are stripped on the way into Git, so a committed notebook is
always source-only and diffs are readable cell by cell instead of raw JSON. **One path is exempt:**
`notebooks/Group4_CSC173_FineTuning_CNN.ipynb` is the delivered copy, its answers cite the outputs and its
5b gallery sits in a markdown cell, so that single path is committed exactly as it sits on disk. Your
working copy keeps its outputs either way — to put a run's outputs somewhere you can open later, use
`scripts/run_notebook.py`, which saves the executed notebook under the git-ignored `runs/`.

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

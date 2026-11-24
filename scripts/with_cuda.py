#!/usr/bin/env python3
"""Run a command with TensorFlow's pip-provided CUDA libraries on the linker path.

Why this exists: ``tensorflow[and-cuda]`` ships the CUDA and cuDNN shared objects as
ordinary pip packages under ``.venv/lib/.../site-packages/nvidia/*/lib``, but it does
not tell the dynamic linker where they are. Without that path TensorFlow loads, prints
"Cannot dlopen some GPU libraries" and quietly runs on the CPU — the kernel works, the
notebook just takes ten times longer.

``LD_LIBRARY_PATH`` is read by the dynamic loader once, when a process starts, so it has
to be set *before* ``python`` runs. Setting ``os.environ`` inside the process is too
late. That is why this is a launcher rather than a module import: it exports the path
and then replaces itself with the requested command.

Usage::

    uv run python scripts/with_cuda.py jupyter lab notebooks/
    uv run python scripts/with_cuda.py python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

Anything Jupyter starts inherits the environment, so kernels launched from that server see
the GPU too. Windows installs a CPU-only wheel and has no ``LD_LIBRARY_PATH``; the command
runs unchanged there.

Algorithm:

1. Locate the interpreter's ``site-packages`` (``sysconfig``), so it works from any CWD.
2. Collect each ``nvidia/<package>/lib`` directory that exists and holds ``.so`` files.
3. Prepend them to any existing ``LD_LIBRARY_PATH`` rather than replacing it, so a
   system CUDA toolkit stays available.
4. ``exec`` the remaining argv, replacing this process, and propagate its exit status.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path


def nvidia_lib_dirs() -> list[str]:
    """Return every ``nvidia/<package>/lib`` directory holding shared objects.

    The ``nvidia`` namespace is only present when the CUDA extra was installed, so a
    missing directory is an ordinary CPU-only install and yields an empty list.
    """
    site_packages = Path(sysconfig.get_paths()["purelib"])
    root = site_packages / "nvidia"
    if not root.is_dir():
        return []

    dirs: list[str] = []
    for lib_dir in sorted(root.glob("*/lib")):
        if any(lib_dir.glob("*.so*")):
            dirs.append(str(lib_dir))
    return dirs


def main(argv: list[str]) -> int:
    """Launch ``argv[1:]`` with the CUDA library path exported."""
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2

    dirs = nvidia_lib_dirs()
    if dirs and sys.platform != "win32":
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            dirs + ([existing] if existing else [])
        )
        print(
            f"with_cuda: {len(dirs)} CUDA library dirs on LD_LIBRARY_PATH",
            file=sys.stderr,
        )
    else:
        print(
            "with_cuda: no pip CUDA libraries found; running unchanged "
            "(TensorFlow will use the CPU). On native Windows, use WSL2 or Colab "
            "for a GPU.",
            file=sys.stderr,
        )

    # exec, not subprocess: the child must be this process so signals (Ctrl-C) and the
    # exit status reach the caller directly.
    try:
        os.execvp(argv[1], argv[1:])
    except FileNotFoundError:
        print(f"with_cuda: command not found: {argv[1]}", file=sys.stderr)
        return 127
    except PermissionError:
        print(f"with_cuda: not executable: {argv[1]}", file=sys.stderr)
        return 126
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

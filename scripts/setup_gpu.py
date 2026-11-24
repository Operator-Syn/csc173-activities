#!/usr/bin/env python3
"""Put the pip-installed CUDA libraries on the kernels' ``LD_LIBRARY_PATH``.

Run once per clone, after ``uv sync`` and after the kernel is installed::

    uv run python scripts/setup_gpu.py

Why this exists: ``tensorflow[and-cuda]`` ships CUDA and cuDNN as ordinary pip
packages under ``site-packages/nvidia/*/lib``, but TensorFlow does not add those
directories to the dynamic linker's search path. Started plainly, it prints
*"Cannot dlopen some GPU libraries"* and quietly runs on the CPU. The loader reads
``LD_LIBRARY_PATH`` once, when a process starts, so a notebook cell cannot fix this
for itself — the value has to be in the environment of the kernel process.

This script writes the value into every repo-local kernelspec (both
``csc173-activity`` and the default ``python3``), so it does not matter which kernel
the notebook selects or how the Jupyter server was launched. It computes the
absolute paths from the virtualenv on *this* machine, which is what makes the fix
portable across clones: nothing machine-specific is committed.

``scripts/with_cuda.py`` remains the equivalent for commands that are not Jupyter
kernels (and as a fallback if this script was not run).

Idempotent and cross-platform. On Linux (including WSL2) it adds the CUDA
directories. On native Windows it still pins the kernel to the venv interpreter but
skips ``LD_LIBRARY_PATH``, because current TensorFlow has no native Windows GPU
build — use WSL2 or Colab for a GPU there. On macOS or a CPU-only Linux install it
pins the interpreter and prints a note.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR_NAMES = ("lib", "bin")  # POSIX wheels use lib/, Windows wheels use bin/


def project_venv() -> Path | None:
    """Return the clone's ``.venv`` if it exists."""
    venv = REPO_ROOT / ".venv"
    return venv if venv.is_dir() else None


def project_python() -> Path | None:
    """Return the interpreter inside the project venv, covering both layouts."""
    venv = project_venv()
    if venv is None:
        return None
    for candidate in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):
        if candidate.exists():
            # Do not resolve the symlink: .venv/bin/python points at uv's base
            # interpreter, and running that target directly skips the venv's
            # site-packages. The symlink path is what activates the venv.
            return candidate
    return None


def is_wsl() -> bool:
    """True when running inside Windows Subsystem for Linux (a Linux platform)."""
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return False


def site_package_candidates() -> list[Path]:
    """Every plausible ``site-packages`` for this clone, running interpreter first."""
    candidates = [Path(sysconfig.get_paths()["purelib"])]
    venv = project_venv()
    if venv is not None:
        candidates.extend(sorted(venv.glob("lib/python*/site-packages")))
        candidates.append(venv / "Lib" / "site-packages")  # Windows layout

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(candidate)
    return unique


def cuda_lib_dirs() -> list[Path]:
    """Return the ``nvidia/<package>/{lib,bin}`` dirs that actually hold libraries."""
    for site_packages in site_package_candidates():
        nvidia = site_packages / "nvidia"
        if not nvidia.is_dir():
            continue
        dirs: list[Path] = []
        for name in LIB_DIR_NAMES:
            for lib_dir in sorted(nvidia.glob(f"*/{name}")):
                if any(lib_dir.glob("*.so*")) or any(lib_dir.glob("*.dll")):
                    dirs.append(lib_dir.resolve())
        if dirs:
            return dirs
    return []


def kernelspec_files() -> list[Path]:
    """Return the ``kernel.json`` files installed inside this clone's venv."""
    venv = project_venv()
    prefix = venv if venv is not None and (venv / "share" / "jupyter").is_dir() else Path(sys.prefix)
    return sorted((prefix / "share" / "jupyter" / "kernels").glob("*/kernel.json"))


def patch_kernel(
    spec_path: Path, ld_path: str | None, interpreter: Path, dry_run: bool
) -> bool:
    """Pin the interpreter and, when given, add the CUDA env to one kernelspec.

    ``ld_path=None`` means the platform has no usable CUDA loader path (native
    Windows, macOS, CPU-only Linux); the interpreter is still pinned.

    Returns True when the file needed a change.
    """
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    changed = False

    argv = spec.get("argv", [])
    # Pin any Python interpreter to this clone's venv. A bare ``python`` resolves
    # through PATH (which may not be the venv when Jupyter is started as
    # ``.venv/bin/jupyter``), and an absolute one may point at uv's base interpreter
    # (the venv's ``bin/python`` is a symlink to it, but running the target directly
    # skips the venv's site-packages).
    if argv and Path(argv[0]).name.lower().startswith("python"):
        target = str(interpreter)
        if argv[0] != target:
            argv[0] = target
            spec["argv"] = argv
            changed = True

    env = spec.get("env", {})
    if ld_path is None:
        # Native Windows ignores LD_LIBRARY_PATH; do not leave a stale value behind.
        if "LD_LIBRARY_PATH" in env:
            del env["LD_LIBRARY_PATH"]
            spec["env"] = env
            changed = True
    elif env.get("LD_LIBRARY_PATH") != ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
        spec["env"] = env
        changed = True

    if changed and not dry_run:
        spec_path.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Put the pip CUDA libraries on the repo-local kernels' LD_LIBRARY_PATH."
    )
    parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="print the LD_LIBRARY_PATH value and exit (useful in shell scripts)",
    )
    parser.add_argument("--dry-run", action="store_true", help="report changes without writing")
    args = parser.parse_args(argv)

    dirs = cuda_lib_dirs()
    if sys.platform == "win32":
        ld_path = None
        print(
            "setup_gpu: native Windows TensorFlow is CPU-only (GPU support stopped after "
            "TensorFlow 2.10), and Windows does not use LD_LIBRARY_PATH. The kernels will "
            "still be pinned to the venv interpreter. For a GPU, run this checkout inside "
            "WSL2 (Ubuntu) or use Colab.",
            file=sys.stderr,
        )
    elif dirs:
        ld_path = os.pathsep.join(str(d) for d in dirs)
        if is_wsl():
            print("setup_gpu: WSL detected; using the Linux CUDA path.", file=sys.stderr)
    else:
        ld_path = None
        print(
            "setup_gpu: no pip NVIDIA libraries found; this is a CPU-only install, so "
            "TensorFlow will use the CPU. The kernels will still be pinned to the venv "
            "interpreter.",
            file=sys.stderr,
        )

    if args.print_only:
        if ld_path is not None:
            print(ld_path)
        return 0

    specs = kernelspec_files()
    if not specs:
        print(
            "setup_gpu: no repo-local kernelspecs found. Install the kernel first:\n"
            "  uv run --frozen python -m ipykernel install --sys-prefix \\\n"
            '      --name csc173-activity --display-name "Python (csc173-activity)"\n'
            "then rerun this script.",
            file=sys.stderr,
        )
        return 1

    interpreter = project_python() or Path(sys.executable)
    for spec_path in specs:
        changed = patch_kernel(spec_path, ld_path, interpreter, args.dry_run)
        name = json.loads(spec_path.read_text(encoding="utf-8")).get(
            "display_name", spec_path.parent.name
        )
        action = "would update" if args.dry_run and changed else "updated" if changed else "unchanged"
        print(f"setup_gpu: {action}: {name} ({spec_path})", file=sys.stderr)

    if ld_path is not None:
        print(
            f"setup_gpu: {len(dirs)} CUDA library dirs are now on the kernels' LD_LIBRARY_PATH",
            file=sys.stderr,
        )
    else:
        print(
            "setup_gpu: kernels pinned to the venv interpreter (no CUDA loader path on "
            "this platform)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

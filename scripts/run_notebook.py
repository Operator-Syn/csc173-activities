#!/usr/bin/env python3
"""Execute a notebook headlessly and keep the executed copy as evidence of the run.

Run from anywhere in the checkout::

    uv run python scripts/run_notebook.py                # the course notebook
    uv run python scripts/run_notebook.py path/to/other.ipynb --timeout 900

Why this exists: ``.gitattributes`` sends every ``*.ipynb`` through the ``nbstripout``
clean filter, so the copy git stores — and the copy a teammate clones — never carries
outputs. The run that produced the numbers in the written answers therefore lives only
in the working copy, and the next run overwrites it. This script executes the notebook
and saves the executed copy under ``runs/``, which ``.gitignore`` excludes: the results
stay readable, and nobody can commit them by accident.

Algorithm:

1. Locate the repository root with git, resolve the notebook and the destination
   against it, so the script behaves the same from any working directory.
2. Refuse a destination inside the work tree that git would *not* ignore. Writing
   results somewhere git can see them is the one failure this script must not allow.
3. Execute through ``nbconvert --execute --to notebook``, which runs the notebook's own
   kernelspec — the ones ``scripts/setup_gpu.py`` puts the CUDA path into — and sets the
   kernel's working directory to the notebook's directory. That last part is
   load-bearing: the notebook resolves its dataset as the relative path
   ``flower_photos``, so it must run from ``notebooks/`` and not from ``runs/``.
4. Write to a staging name and rename onto the destination only once a notebook has
   actually been produced. A run that dies without writing must not leave the previous
   run sitting there looking like it was the latest one.
5. On success the path of the saved notebook goes to stdout (and nothing else does), so
   ``$(uv run python scripts/run_notebook.py)`` is usable; progress goes to stderr.
6. With ``--keep-on-error`` the executed notebook is kept even when a cell raises, the
   failing cells are reported with their exception type, and the exit status is still
   non-zero — a broken run must not read as a clean one.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_NOTEBOOK = Path("notebooks") / "Group4_CSC173_FineTuning_CNN.ipynb"
DEFAULT_OUT_DIR = Path("runs")
NBCONVERT = [sys.executable, "-m", "nbconvert"]


def repo_root() -> Path:
    """Return the top level of the current git work tree."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(f"error: not inside a git checkout ({exc})") from exc
    return Path(out)


def display(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root`` when it sits inside it, else the absolute path.

    A notebook or ``--out-dir`` outside the checkout is legal — a scratch copy, a shared
    drive — so no message may assume the path is contained in the work tree.
    """
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def check_ignored(root: Path, destination: Path) -> None:
    """Fail if git would track the file we are about to write.

    ``git check-ignore`` exit status is the answer: 0 means ignored, 1 means tracked-
    able, 128 means we are not in a repository (nothing to protect against). Checking
    the file rather than its directory catches both a directory rule such as ``runs/``
    and a single-file rule.
    """
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", str(destination)],
        cwd=root,
        check=False,
    )
    if result.returncode == 0:
        return
    if result.returncode == 1:
        raise SystemExit(
            f"error: {destination} is not git-ignored, so the results could be committed; "
            f"add a rule for {destination.parent.name}/ to .gitignore or pick another --out-dir"
        )
    # 128: not a repository. There is no ignore list to consult, and no repo to pollute.


def nbconvert_command(notebook: Path, write_to: Path, timeout: int, keep_on_error: bool) -> list[str]:
    """Build the nbconvert invocation.

    ``--output`` takes the file stem and ``--output-dir`` the directory, because
    nbconvert appends ``.ipynb`` itself. Execution errors abort the conversion unless
    ``--allow-errors`` is set, which is why it tracks ``--keep-on-error``.
    """
    command = [
        *NBCONVERT,
        "--to", "notebook",
        "--execute",
        f"--ExecutePreprocessor.timeout={timeout}",
        "--output", write_to.stem,
        "--output-dir", str(write_to.parent),
    ]
    if keep_on_error:
        command.append("--allow-errors")
    command.append(str(notebook))
    return command


def executions_environment() -> dict[str, str]:
    """Return the child environment, defaulting matplotlib to a headless backend.

    A notebook that draws figures without ``%matplotlib inline`` would otherwise need a
    display to open a window; ``Agg`` renders to an in-memory buffer instead. An
    explicit ``MPLBACKEND`` from the caller is left alone.
    """
    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    return env


def failed_cells(saved: Path) -> list[tuple[int, str]]:
    """Return ``(index, "ExceptionType: message")`` for every cell that errored.

    Only consulted with ``--keep-on-error``, where nbconvert exits 0 regardless. The
    saved notebook is read back rather than the subprocess output, so the report
    describes what was actually written to disk.
    """
    notebook = json.loads(saved.read_text(encoding="utf-8"))
    failures = []
    for index, cell in enumerate(notebook.get("cells", [])):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                summary = f"{output.get('ename', 'Error')}: {output.get('evalue', '')}".strip()
                failures.append((index, summary))
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute a notebook headlessly and save the executed copy under a git-ignored directory.",
    )
    parser.add_argument(
        "notebook",
        nargs="?",
        default=str(DEFAULT_NOTEBOOK),
        help=f"notebook to execute (default: {DEFAULT_NOTEBOOK})",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help=f"git-ignored directory for executed copies (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="per-cell execution timeout in seconds (default: 3600)",
    )
    parser.add_argument(
        "--keep-on-error",
        action="store_true",
        help="save the executed notebook even if a cell raises; still exits non-zero",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    notebook = (root / args.notebook).resolve()
    if not notebook.is_file():
        raise SystemExit(f"error: no such notebook: {notebook}")

    destination = (root / args.out_dir / f"{notebook.stem}.ipynb").resolve()
    check_ignored(root, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Staged so that a run which dies before writing cannot masquerade as this run.
    staging = destination.with_name(f".{destination.stem}.partial{destination.suffix}")

    print(f"Executing {display(notebook, root)} -> {display(destination, root)}", file=sys.stderr)
    result = subprocess.run(
        nbconvert_command(notebook, staging, args.timeout, args.keep_on_error),
        cwd=root,
        env=executions_environment(),
        check=False,
    )

    if result.returncode != 0 or not staging.is_file():
        staging.unlink(missing_ok=True)
        if destination.is_file():
            print(
                f"note: {display(destination, root)} still holds an earlier run, not this one",
                file=sys.stderr,
            )
        if result.returncode == 0:
            raise SystemExit("error: nbconvert exited 0 but wrote no notebook")
        hint = (
            "cell execution failed; rerun with --keep-on-error to keep the partial run"
            if result.returncode == 1
            else "nbconvert reported an error"
        )
        raise SystemExit(f"error: {hint} (exit {result.returncode})")

    failures = failed_cells(staging) if args.keep_on_error else []
    os.replace(staging, destination)

    if failures:
        for index, summary in failures:
            print(f"error: cell {index}: {summary}", file=sys.stderr)
        print(f"Saved the partial run to {destination}", file=sys.stderr)
        print(destination)
        return 1

    # stdout carries only the artifact path; everything else is progress or error.
    print(f"Saved {destination}", file=sys.stderr)
    print(destination)
    return 0


if __name__ == "__main__":
    sys.exit(main())

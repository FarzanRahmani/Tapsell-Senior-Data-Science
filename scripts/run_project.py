"""Build, execute, validate, and compile the reproducible submission."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import jupytext
import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def build_and_execute(*, execute: bool) -> None:
    """Convert paired sources, optionally running each in a fresh Python kernel."""
    sources = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.py"))
    if len(sources) != 4:
        raise ValueError(f"Expected four notebook sources; found {len(sources)}")
    for source in sources:
        notebook = jupytext.read(source)
        notebook.metadata["kernelspec"] = {
            "display_name": "Python 3 (Tapsell uv)",
            "language": "python",
            "name": "python3",
        }
        notebook.metadata["language_info"] = {
            "name": "python",
            "version": platform.python_version(),
        }
        notebook.metadata["jupytext"] = {"formats": "ipynb,py:percent"}
        target = source.with_suffix(".ipynb")
        started = time.perf_counter()
        if execute:
            print(f"Executing {target.name} in a fresh kernel...", flush=True)
            manager = AsyncKernelManager(kernel_name="python3")
            manager.kernel_spec.argv = [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ]
            client = NotebookClient(
                notebook,
                km=manager,
                timeout=600,
                allow_errors=False,
                resources={"metadata": {"path": str(ROOT)}},
            )
            try:
                client.execute(cleanup_kc=True)
            except Exception:
                nbformat.write(notebook, target)
                raise
        nbformat.write(notebook, target)
        print(f"Wrote {target.name} ({time.perf_counter() - started:.1f}s)", flush=True)


def validate() -> None:
    """Reject missing executions/errors and write a provenance manifest."""
    notebooks = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    if len(notebooks) != 4:
        raise ValueError("All four executed notebooks are required")
    counts = {}
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        if not code or any(cell.execution_count is None for cell in code):
            raise ValueError(f"Unexecuted cells in {path.name}")
        errors = [
            output
            for cell in code
            for output in cell.outputs
            if output.output_type == "error"
        ]
        if errors:
            raise ValueError(f"Notebook contains errors: {path.name}")
        if not any(cell.outputs for cell in code):
            raise ValueError(f"Notebook has no retained outputs: {path.name}")
        paired = jupytext.read(path.with_suffix(".py"))
        actual = [(cell.cell_type, cell.source.strip()) for cell in notebook.cells]
        expected = [(cell.cell_type, cell.source.strip()) for cell in paired.cells]
        if actual != expected:
            raise ValueError(f"Notebook/source drift: {path.name}; execute again")
        counts[path.name] = len(code)
    for question in range(1, 5):
        path = ROOT / "artifacts" / f"q{question}_summary.json"
        json.loads(path.read_text(encoding="utf-8"))
        if not list(path.parent.glob(f"q{question}_*.png")):
            raise ValueError(f"Missing figures for Q{question}")
    inputs = [
        *sorted((ROOT / "datasets").glob("*.csv")),
        *sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.py")),
        *notebooks,
        *sorted((ROOT / "scripts").glob("*.py")),
        ROOT / "report" / "report.tex",
        ROOT / "uv.lock",
        ROOT / "pyproject.toml",
    ]
    manifest = {
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in [
                "numpy",
                "pandas",
                "scipy",
                "matplotlib",
                "scikit-learn",
                "jupytext",
                "nbclient",
                "nbformat",
                "ruff",
            ]
        },
        "executed_code_cells": counts,
        "sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path)
            for path in inputs
        },
    }
    output = ROOT / "artifacts" / "execution_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated four executed notebooks: {counts}", flush=True)


def file_sha256(path: Path) -> str:
    """Hash an input without loading the whole CSV or leaking a file handle."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compile_report() -> None:
    """Run three LaTeX passes to stabilize references and contents pagination."""
    executable = shutil.which("pdflatex")
    if executable is None:
        raise RuntimeError(
            "Install TeX Live or MiKTeX with pdflatex to build the report"
        )
    for pass_number in range(1, 4):
        result = subprocess.run(
            [executable, "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
            cwd=ROOT / "report",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            print(result.stdout)
            result.check_returncode()
        print(f"LaTeX pass {pass_number}/3 complete", flush=True)
    for line in result.stdout.splitlines():
        if line.startswith("Output written on"):
            print(line, flush=True)


def main() -> None:
    """Dispatch explicit reproduction steps from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["build", "execute", "validate", "report", "all"]
    )
    action = parser.parse_args().action
    if action in {"build", "execute", "all"}:
        build_and_execute(execute=action != "build")
    if action in {"execute", "validate", "report", "all"}:
        validate()
    if action in {"report", "all"}:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "render_results.py")], check=True
        )
        compile_report()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()

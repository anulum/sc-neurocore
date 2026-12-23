# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The notebook runner finds, executes and judges notebooks

"""Execute small notebooks with real kernels through the notebook runner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from tools import run_notebooks

ROOT = Path(__file__).resolve().parents[2]


def _notebook(path: Path, *cells: str, tag: str | None = None) -> bytes:
    """Write a notebook and return its bytes.

    Parameters
    ----------
    path : Path
        Where to write it.
    *cells : str
        The source of each code cell.
    tag : str | None, default=None
        A tag for the first cell.

    Returns
    -------
    bytes
        What was written.
    """
    written: list[dict[str, object]] = [
        {
            "cell_type": "code",
            "execution_count": None,
            "id": f"cell-{number}",
            "metadata": {"tags": [tag]} if tag is not None and number == 0 else {},
            "outputs": [],
            "source": source,
        }
        for number, source in enumerate(cells)
    ]
    book = {"cells": written, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(book), encoding="utf-8")
    return path.read_bytes()


def test_every_tracked_notebook_runs_in_its_own_directory_and_stays_as_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tracked notebook runs beside its data, an untracked one does not run."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "books").mkdir()
    (tmp_path / "books/value.txt").write_text("7", encoding="utf-8")
    source = "value = int(open('value.txt').read())\nassert value == 7\nprint(value)"
    before = _notebook(tmp_path / "books/a.ipynb", source)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    _notebook(tmp_path / "untracked.ipynb", "raise SystemError")
    assert run_notebooks.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("books/a.ipynb: ok (")
    assert out.endswith("run-notebooks: 1 of 1 notebooks ran\n")
    assert (tmp_path / "books/a.ipynb").read_bytes() == before


def test_a_failing_cell_is_reported_and_the_other_notebooks_still_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An exception and a cell that takes too long both fail the run."""
    _notebook(tmp_path / "wrong.ipynb", "x = 1", "x / 0")
    _notebook(tmp_path / "slow.ipynb", "import time; time.sleep(60)")
    _notebook(tmp_path / "good.ipynb", "x = 1")
    names = ["wrong.ipynb", "slow.ipynb", "good.ipynb"]
    assert run_notebooks.main(["--root", str(tmp_path), "--timeout", "3", *names]) == 1
    printed = capsys.readouterr()
    assert "wrong.ipynb: FAILED" in printed.out
    assert "slow.ipynb: FAILED" in printed.out
    assert "good.ipynb: ok" in printed.out
    assert "1 of 3 notebooks ran" in printed.out
    assert "ZeroDivisionError" in printed.err


def test_a_tagged_cell_does_not_run_and_no_notebook_is_no_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the tag leaves a cell out, and an empty repository is not a pass."""
    _notebook(tmp_path / "tagged.ipynb", "x / 0", "y = 1", tag=run_notebooks.SKIP_TAG)
    assert run_notebooks.failure(tmp_path / "tagged.ipynb") is None
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert run_notebooks.main(["--root", str(tmp_path)]) == 2
    assert "no tracked notebook" in capsys.readouterr().err


def test_ci_runs_every_notebook_and_only_the_colab_installation_is_left_out() -> None:
    """The job names no notebook, and one cell of the repository carries the tag."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["notebooks"]["steps"]
    assert "python tools/run_notebooks.py" in [step.get("run") for step in steps]
    tagged = [
        (name, "".join(cell["source"]))
        for name in run_notebooks.tracked_notebooks(ROOT)
        for cell in json.loads((ROOT / name).read_text(encoding="utf-8"))["cells"]
        if run_notebooks.SKIP_TAG in cell["metadata"].get("tags", [])
    ]
    assert tagged == [("notebooks/quickstart_colab.ipynb", "!pip install -q sc-neurocore")]

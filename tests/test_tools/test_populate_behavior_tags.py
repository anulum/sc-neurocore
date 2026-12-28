# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the behaviour tag population tool

"""Tests of ``tools/populate_behavior_tags.py`` on a checkout of its own.

The tool writes into the package it is started in. Each test that lets it write lays out a
checkout whose descriptors and recorded measurement are real files, damages them and starts the
tool there as a user does.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.studio_linked_installation import REPOSITORY, SOURCE_PACKAGE, linked_installation
from tools.header_year import dated_text, present_year
from tools.host_limits import time_limit

TOOL = Path("tools/populate_behavior_tags.py")
DESCRIPTORS = Path("neurons/model_descriptors")
EVIDENCE = Path("neurons/behavior_evidence.json")
#: One model that fires, and one that Studio refuses because it declares no time step.
FIRING, UNTIMED = "ThetaNeuron", "TrueNorthNeuron"


def _start(checkout: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Start the tool of a checkout.

    Parameters
    ----------
    checkout : Path
        The folder that holds ``tools`` and ``src``.
    *arguments : str
        The command line after the script.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The ended process with its output.
    """
    return subprocess.run(
        [sys.executable, "-B", str(TOOL), *arguments],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout / "src")},
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=False,
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Lay out a checkout whose descriptors and recorded behaviour the tool may write.

    Parameters
    ----------
    tmp_path : Path
        The folder of this test.

    Returns
    -------
    Path
        The root of the checkout.
    """
    source = linked_installation(
        tmp_path,
        real_files=["neurons/model_catalogue.py", "studio/behavior_probe.py"],
        withheld=[str(DESCRIPTORS), str(EVIDENCE)],
    )
    shutil.copytree(SOURCE_PACKAGE / DESCRIPTORS, source / "sc_neurocore" / DESCRIPTORS)
    shutil.copy2(SOURCE_PACKAGE / EVIDENCE, source / "sc_neurocore" / EVIDENCE)
    (tmp_path / "tools").mkdir()
    names = ("populate_behavior_tags", "generate_model_descriptors", "header_year", "host_limits")
    for name in names:
        shutil.copy2(REPOSITORY / f"tools/{name}.py", tmp_path / f"tools/{name}.py")
    return tmp_path


def _written(checkout: Path) -> dict[str, object]:
    """Read every file that the tool may write, without the digests, which depend on the host.

    Parameters
    ----------
    checkout : Path
        The root of the checkout.

    Returns
    -------
    dict[str, object]
        The text of each descriptor by its file name and the recorded measurement.
    """
    package = checkout / "src/sc_neurocore"
    evidence = json.loads((package / EVIDENCE).read_text(encoding="utf-8"))
    for entry in (evidence, *evidence["models"].values()):
        del entry["result_sha256"]
    texts = {p.name: p.read_text(encoding="utf-8") for p in (package / DESCRIPTORS).iterdir()}
    return {**texts, EVIDENCE.name: evidence}


def test_the_committed_tags_of_two_models_are_what_the_probe_measures() -> None:
    """Measure one model that fires and one that cannot run, in the repository itself."""
    done = _start(REPOSITORY, "--check", "--models", FIRING, UNTIMED)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == "behaviour in step with the models (2 measured)\n"


def test_a_wrong_tag_and_a_stale_measurement_are_named_and_written_again(checkout: Path) -> None:
    """Name every kind of difference, then restore the files of the repository.

    The descriptor written again is a changed file, so its header names the present year.

    Parameters
    ----------
    checkout : Path
        A checkout with files of its own.
    """
    committed = _written(checkout)
    package = checkout / "src/sc_neurocore"
    descriptor = package / DESCRIPTORS / f"{UNTIMED}.toml"
    text = descriptor.read_text(encoding="utf-8")
    assert text.count("behavior_tags = []") == 1
    descriptor.write_text(
        text.replace("behavior_tags = []", 'behavior_tags = ["excitable", "tonic"]'),
        encoding="utf-8",
    )
    evidence = json.loads((package / EVIDENCE).read_text(encoding="utf-8"))
    evidence["models"][FIRING]["stochastic"] = True
    evidence["models"]["FormerNeuron"] = {"behavior_tags": ["excitable"]}
    (package / EVIDENCE).write_text(json.dumps(evidence), encoding="utf-8")

    refused = _start(checkout, "--check", "--jobs", "1", "--models", FIRING, UNTIMED)
    assert refused.returncode == 1, refused.stderr
    assert refused.stdout.splitlines() == [
        "behaviour out of step with the models (3):",
        "  FormerNeuron: recorded, but not in the catalogue",
        f"  {FIRING}: the descriptor holds, the recorded measurement is another one",
        f"  {UNTIMED}: committed ['excitable', 'tonic'] != measured []",
    ]

    before = present_year()
    done = _start(checkout, "--jobs", "2", "--models", FIRING, UNTIMED)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("measured 2 model(s); changed 1 tag set(s); rendered 1 ")
    written, name = _written(checkout), descriptor.name
    assert written.pop(name) in {dated_text(text, year) for year in (before, present_year())}
    assert written == {file: held for file, held in committed.items() if file != name}


def test_the_digest_of_another_host_is_no_difference(checkout: Path) -> None:
    """Accept a recorded entry whose digest alone differs from the new measurement.

    Parameters
    ----------
    checkout : Path
        A checkout with files of its own.
    """
    record = checkout / "src/sc_neurocore" / EVIDENCE
    evidence = json.loads(record.read_text(encoding="utf-8"))
    evidence["models"][FIRING]["result_sha256"] = "0" * 64
    record.write_text(json.dumps(evidence), encoding="utf-8")
    done = _start(checkout, "--check", "--jobs", "1", "--models", FIRING)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_model_that_is_not_in_the_catalogue_is_refused(checkout: Path) -> None:
    """Refuse an unknown name before anything is measured or written.

    Parameters
    ----------
    checkout : Path
        A checkout with files of its own.
    """
    committed = _written(checkout)
    refused = _start(checkout, "--models", "NoSuchNeuron")
    assert refused.returncode == 2
    assert "invalid choice: 'NoSuchNeuron'" in refused.stderr
    assert _written(checkout) == committed

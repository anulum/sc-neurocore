# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pages of the documentation run from their first example to their last

"""Run the examples of every page in order, as a reader does who types them in one session.

An example may use names of the ones before it. Where a block of output follows an example, the
example prints exactly that. Every page has a Python process of its own, like the reader's.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore._native import learning_bridge
from tests.engine_requirement import require_engine
from tests.test_docs_printed_examples import PAGES as PRINTED
from tests.tutorial_session_support import EXAMPLE

REPOSITORY = Path(__file__).resolve().parents[1]
DOCUMENTS = REPOSITORY / "docs"
#: Pages of the model catalogue; tests/test_docs_model_pages_in_order.py runs them.
MODELS = "api/models/"
#: Pages whose examples do not run here, with the reason. The table only gets shorter.
LEFT_OUT = {
    "api/bio.md": "its maintainer has not measured the examples yet",
    "api/bioware.md": "its maintainer has not measured the examples yet",
    "api/bridges/dna_mapper.md": "its maintainer has not measured the examples yet",
    "api/conversion.md": "needs the native libraries that the page builds",
    "api/evo_substrate.md": "needs the extension that the page builds and a file of the checkout",
    "api/gpu.md": "needs an engine built for a graphics card, and the card",
    "api/julia_solvers.md": "runs a benchmark in Julia with DifferentialEquations.jl",
    "api/proto.md": "imports the module that protoc writes",
    "api/quantum_cognition.md": "its maintainer has not measured the examples yet",
    "api/sc_compte_wm_network.md": "builds the Rust program of the network with Cargo",
    "api/transcriptomic.md": "its maintainer has not measured the examples yet",
    "development/licensing.md": "asks the licence service",
    "guides/INTEGRATION_GUIDE.md": "runs on the PYNQ board",
    "guides/local_llm_bridge.md": "talks to a language model that runs on the reader's machine",
    "reports/SC_NEUROCORE_COMPREHENSIVE_STATE_REPORT_2026-02-01.md": "a report of its date",
    "reports/SC_NEUROCORE_DRIVER_MANUAL.md": "a report of its date",
    "research/SC_NEUROCORE_V3.7_ADAPTIVE_RUNTIME_ENGINE_STUDY.md": "a study of its date",
    "studio/event-training.md": "reads the recordings that the operator has downloaded",
    "studio/replay-and-export.md": "shows an exported script without its digest",
    "tutorials/fpga_deploy_cookbook.md": "exports the network that the reader has trained",
}
#: Packages that a page tells its reader to install.
EXTRAS = ("jax", "matplotlib", "mpi4py", "nir", "pennylane", "pint", "sklearn", "tables", "torch")
#: Programs that the examples of a page start.
PROGRAMS = ("iverilog", "sby")
#: The opening of a Python example, also of one that an indent or another fence hides from EXAMPLE.
OPENING = re.compile(r"^[ \t]*(?:`{3,}|~{3,})[ \t]*(?:python|py)\b", re.M | re.I)


def pages_with_examples() -> list[str]:
    """Return the path of every page with a Python example, below the folder of the documents."""
    return sorted(
        page.relative_to(DOCUMENTS).as_posix()
        for page in DOCUMENTS.rglob("*.md")
        if page.relative_to(DOCUMENTS).parts[0] != "internal"
        and OPENING.search(page.read_text(encoding="utf-8"))
    )


PAGES = [
    name
    for name in pages_with_examples()
    if name not in LEFT_OUT and name not in PRINTED and not name.startswith(MODELS)
]


def run_page(page: Path, folder: Path) -> subprocess.CompletedProcess[str]:
    """Run one page in a process of its own that finds the packages of the checkout.

    Parameters
    ----------
    page : Path
        The page.
    folder : Path
        Working directory with any files the reader supplies.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The ended process with what it printed.
    """
    paths = [str(REPOSITORY / part) for part in ("bridge", "src", ".", "research")]
    if "PYTHONPATH" in os.environ:
        paths.append(os.environ["PYTHONPATH"])
    return subprocess.run(
        [sys.executable, "-P", "-m", "tests.tutorial_session_support", str(page), str(folder)],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths), "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )


def require_what_a_page_uses(text: str) -> None:
    """Skip a page whose reader has installed more than this environment holds.

    Parameters
    ----------
    text : str
        The page.
    """
    imported = set(re.findall(r"^ *(?:import|from) (\w+)", text, re.M))
    if "sc_neurocore_engine" in imported:
        require_engine()
    for package in EXTRAS:
        if package in imported and importlib.util.find_spec(package) is None:
            pytest.skip(f"the page uses {package}")
    for program in PROGRAMS:
        if f'"{program}"' in text and shutil.which(program) is None:
            pytest.skip(f"the page starts {program}")
    if "run_circt=True" in text and shutil.which("circt-opt") is None:
        assert os.environ.get("SC_NEUROCORE_REQUIRE_CIRCT") != "1", "This job requires circt-opt"
        pytest.skip("the page starts circt-opt")
    if "learning_bridge" in text and not learning_bridge.is_available():
        pytest.skip("the page uses the library of the learning rules")


def supply_what_a_page_reads(name: str, folder: Path) -> None:
    """Lay the files into a folder that the reader of a page has there.

    Parameters
    ----------
    name : str
        Path of the page below the folder of the documents.
    folder : Path
        Empty folder in which the examples run.
    """
    if name == "guides/bci_codec.md":
        from tests.codec_guide_inputs import write_electrode_recording

        write_electrode_recording(folder)
    elif name == "guides/spike_codec_cli.md":
        from tests.codec_guide_inputs import write_verified_events, write_waveform_outputs

        write_verified_events(folder)
        write_waveform_outputs(folder)
    elif name == "api/formal_equivalence.md":
        (folder / "hdl" / "equiv").mkdir(parents=True)
        for source in ("sc_lif_neuron.v", "equiv/sc_lif_reference.v"):
            shutil.copy(REPOSITORY / "hdl" / source, folder / "hdl" / source)


def check_page(name: str, folder: Path) -> None:
    """Run a page and hold it to the output it states.

    Parameters
    ----------
    name : str
        Path of the page below the folder of the documents.
    folder : Path
        Empty folder in which the examples run.
    """
    text = (DOCUMENTS / name).read_text(encoding="utf-8")
    assert len(EXAMPLE.findall(text)) == len(OPENING.findall(text))
    require_what_a_page_uses(text)
    supply_what_a_page_reads(name, folder)
    ended = run_page(DOCUMENTS / name, folder)
    assert ended.returncode == 0, ended.stdout + ended.stderr


@pytest.mark.parametrize("name", PAGES)
def test_a_page_runs_from_top_to_bottom(name: str, tmp_path: Path) -> None:
    """Every example runs after the ones above it and prints the output the page states.

    Parameters
    ----------
    name : str
        Path of the page below the folder of the documents.
    tmp_path : Path
        Empty folder in which the examples run.
    """
    check_page(name, tmp_path)


def test_the_hosted_shard_of_these_pages_brings_circt() -> None:
    """A page lowers a circuit with CIRCT, so the installer has to choose the shard of this module."""
    action = (REPOSITORY / ".github/actions/setup-circt/action.yml").read_text(encoding="utf-8")
    module = Path(__file__).relative_to(REPOSITORY).as_posix()
    assert "run_circt=True" in (DOCUMENTS / "api/compiler.md").read_text(encoding="utf-8")
    assert f" -e {module} " in action


def test_only_pages_with_examples_are_left_out() -> None:
    """A page that is gone, or whose last example is gone, leaves the table too."""
    assert set(LEFT_OUT) <= set(pages_with_examples())
    assert not set(LEFT_OUT) & set(PRINTED)


def test_a_page_that_prints_something_else_is_refused(tmp_path: Path) -> None:
    """The process names the page, the line, the stated output and the printed one.

    Parameters
    ----------
    tmp_path : Path
        Empty folder for the page.
    """
    page = tmp_path / "page.md"
    page.write_text(
        "Text.\n\n```python\nkept = 1\n```\n\n```python\nprint(kept + 1)\n```\n\n```text\n3\n```\n",
        encoding="utf-8",
    )
    ended = run_page(page, tmp_path)
    assert (ended.returncode, ended.stdout) == (1, "page.md:8\nstated:\n3\nprinted:\n2\n\n")


def test_an_example_reads_the_file_that_the_page_shows(tmp_path: Path) -> None:
    """A TOML block with a file name in its first line lies in the folder of the examples.

    Parameters
    ----------
    tmp_path : Path
        Empty folder for the page.
    """
    page = tmp_path / "page.md"
    page.write_text(
        "```toml\n[unnamed]\n```\n\n```toml\n# saved.toml\nanswer = 42\n```\n\n"
        "```python\nimport os, tomllib\n\nwith open('saved.toml', 'rb') as f:\n"
        "    print(tomllib.load(f), sorted(os.listdir()))\n```\n\n"
        "```text\n{'answer': 42} ['page.md', 'saved.toml']\n```\n",
        encoding="utf-8",
    )
    ended = run_page(page, tmp_path)
    assert (ended.returncode, ended.stdout) == (0, "")

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio model documentation availability tests

"""Hold the model reference pages to the installation that really serves them.

The catalogue looks for pages beside its own module (``studio/model_docs``, a
packaged distribution) and then in the checkout's ``docs/api/models``. The
working tree is read directly. Every other layout is a real installation laid
out under the test's directory: the catalogue module is a real copy, so its own
location decides where it looks, and every other file of the package links to
the source. A child interpreter imports that installation and answers through
the public functions and the HTTP route. No part of Studio is replaced. An
installation that needs a descriptor of its own has a real copy of the module
that reads the descriptors as well, for the same reason.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.neurons.model_catalogue import load_descriptor
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio import model_catalogue
from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]

_CHILD = """
import json, sys
from starlette.testclient import TestClient
from sc_neurocore.studio import model_catalogue
from sc_neurocore.studio.app import create_app

answers = {"origin": model_catalogue.__file__, "root": None, "pages": {}, "routes": {}}
root = model_catalogue.documentation_root()
answers["root"] = None if root is None else str(root)
for name in sys.argv[1:]:
    try:
        page = model_catalogue.model_documentation(name)
    except model_catalogue.ModelDocumentationUnavailable as unavailable:
        answers["pages"][name] = {"unavailable": str(unavailable)}
    except model_catalogue.ModelMetadataError as damaged:
        answers["pages"][name] = {"damaged": str(damaged)}
    else:
        answers["pages"][name] = page
with TestClient(create_app(), base_url="http://127.0.0.1") as client:
    for name in sys.argv[1:]:
        response = client.get(f"/api/models/{name}/doc")
        answers["routes"][name] = {"status": response.status_code, "text": response.text}
print(json.dumps(answers))
"""


@pytest.fixture(scope="module")
def installation(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Lay out a package whose catalogue module is a real file beside its own pages.

    Every other entry links to the source, so the code is the repository's own;
    only the documentation directories differ from test to test.
    """
    root = tmp_path_factory.mktemp("installation")
    source = REPOSITORY / "src" / "sc_neurocore"
    package = root / "src" / "sc_neurocore"
    package.mkdir(parents=True)
    _link_all(source, package, leave_out={"studio"})
    _link_all(source / "studio", package / "studio", leave_out={"model_catalogue.py", "model_docs"})
    shutil.copy2(source / "studio" / "model_catalogue.py", package / "studio")
    return root


@pytest.fixture
def descriptors(installation: Path) -> Iterator[Path]:
    """Give the installation descriptors of its own and return their directory.

    The module that reads them finds them beside itself, so it becomes a real copy.
    """
    source = REPOSITORY / "src" / "sc_neurocore" / "neurons"
    neurons = installation / "src" / "sc_neurocore" / "neurons"
    neurons.unlink()
    _link_all(source, neurons, leave_out={"model_catalogue.py", "model_descriptors"})
    shutil.copy2(source / "model_catalogue.py", neurons)
    _link_all(source / "model_descriptors", neurons / "model_descriptors")
    yield neurons / "model_descriptors"
    shutil.rmtree(neurons)
    neurons.symlink_to(source)


def _link_all(source: Path, target: Path, *, leave_out: Collection[str] = ()) -> None:
    """Fill a real directory with links to the entries of a directory of the source."""
    target.mkdir(exist_ok=True)
    for entry in source.iterdir():
        if entry.name not in {"__pycache__", *leave_out}:
            (target / entry.name).symlink_to(entry)


@pytest.fixture
def pages(installation: Path) -> Iterator[tuple[Path, Path]]:
    """Give each test the packaged and checkout page directories, both absent at first."""
    packaged = installation / "src" / "sc_neurocore" / "studio" / "model_docs"
    checkout = installation / "docs" / "api" / "models"
    yield packaged, checkout
    for directory in (packaged, installation / "docs"):
        if directory.exists():
            shutil.rmtree(directory)


def _ask(installation: Path, *names: str) -> dict[str, Any]:
    """Import the installation in a child interpreter and return its answers for ``names``."""
    child = subprocess.run(
        [sys.executable, "-B", "-c", _CHILD, *names],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(installation / "src")},
        cwd=installation,
        timeout=time_limit(600),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    answers: dict[str, Any] = json.loads(child.stdout.strip().splitlines()[-1])
    assert Path(answers["origin"]) == installation / "src" / "sc_neurocore" / "studio" / (
        "model_catalogue.py"
    )
    return answers


def _page(directory: Path, module: str, text: str) -> None:
    """Install one reference page."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{module}.md").write_text(text, encoding="utf-8")


def test_a_checkout_serves_the_page_it_generated() -> None:
    """The working tree resolves the pages it builds under `docs/api/models`."""
    page = model_catalogue.model_documentation("LapicqueNeuron")

    assert page is not None
    assert page["slug"] == "models/lapicque"
    assert page["markdown"]


def test_documentation_root_names_which_directory_answered() -> None:
    """A caller can ask where the pages came from without reading one."""
    root = model_catalogue.documentation_root()

    assert root is not None
    assert root.is_dir()


def test_a_packaged_directory_is_preferred_over_the_checkout(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """A distribution that carries its own pages serves those, not a stray tree.

    Preferring the package means packaging the pages later needs no code change.
    """
    packaged, checkout = pages
    _page(packaged, "lapicque", "# packaged page\n")
    _page(checkout, "lapicque", "# checkout page\n")

    answers = _ask(installation, "LapicqueNeuron")

    assert answers["root"] == str(packaged)
    assert answers["pages"]["LapicqueNeuron"]["markdown"] == "# packaged page\n"
    assert answers["routes"]["LapicqueNeuron"]["status"] == 200


def test_the_checkout_answers_when_nothing_is_packaged(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """Without packaged pages, the checkout beside the source is the one read."""
    _, checkout = pages
    _page(checkout, "lapicque", "# checkout page\n")

    answers = _ask(installation, "LapicqueNeuron")

    assert answers["root"] == str(checkout)
    assert answers["pages"]["LapicqueNeuron"]["markdown"] == "# checkout page\n"


def test_no_pages_installed_is_a_distribution_state_and_the_route_says_503(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """Every model undocumented for one reason is not a fact about any model.

    An installed wheel packages no pages and has no checkout beside it. Saying
    "this model has no documentation" there would blame the model for the
    distribution, so the function raises and the route answers 503, which an
    operator can act on, rather than 404. A name the catalogue does not hold is
    still answered before the pages are read.
    """
    del pages

    answers = _ask(installation, "LapicqueNeuron", "NoSuchNeuron")

    assert answers["root"] is None
    assert "no model reference" in answers["pages"]["LapicqueNeuron"]["unavailable"]
    assert answers["pages"]["NoSuchNeuron"] is None
    assert answers["routes"]["LapicqueNeuron"]["status"] == 503
    assert "no model reference pages are installed" in answers["routes"]["LapicqueNeuron"]["text"]


def test_a_model_without_a_page_is_still_just_that_and_the_route_says_404(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """With pages installed, a missing one is a fact about that model alone."""
    packaged, _ = pages
    _page(packaged, "something_else", "# other\n")

    answers = _ask(installation, "LapicqueNeuron")

    assert answers["pages"]["LapicqueNeuron"] is None
    assert answers["routes"]["LapicqueNeuron"]["status"] == 404


def test_every_model_is_served_the_page_that_it_declares() -> None:
    """The page of each registered model is the one its descriptor names, and it names the model."""
    pages = REPOSITORY / "docs" / "api" / "models"
    assert len(MODEL_MODULES) > 180
    for name in MODEL_MODULES:
        descriptor = load_descriptor(name)
        assert descriptor is not None, name
        page = model_catalogue.model_documentation(name)
        assert page is not None, name
        assert page["slug"] == descriptor.documentation_slug, name
        stem = descriptor.documentation_slug.removeprefix("models/")
        assert page["markdown"] == (pages / f"{stem}.md").read_text(encoding="utf-8"), name
        assert name in page["markdown"], name


def test_no_model_is_served_a_page_titled_with_another_model() -> None:
    """A page whose title is the name of a model belongs to that model alone."""
    titled = {}
    for name in MODEL_MODULES:
        page = model_catalogue.model_documentation(name)
        assert page is not None, name
        title = page["markdown"].partition("\n")[0].removeprefix("# ").strip("` ")
        if title in MODEL_MODULES:
            titled[name] = title
    assert len(titled) > 100
    assert {name: title for name, title in titled.items() if title != name} == {}


def test_two_models_of_one_module_each_get_their_own_page(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """The module that defines two models does not decide which page they get."""
    packaged, _ = pages
    _page(packaged, "perfect_integrator", "# strict boundary\n")
    _page(packaged, "sc_inclusive_perfect_integrator", "# inclusive boundary\n")
    names = ("PerfectIntegratorNeuron", "SCInclusivePerfectIntegratorNeuron")
    assert MODEL_MODULES[names[0]] == MODEL_MODULES[names[1]]

    answers = _ask(installation, *names)

    assert [answers["pages"][name] for name in names] == [
        {
            "name": names[0],
            "slug": "models/perfect_integrator",
            "markdown": "# strict boundary\n",
        },
        {
            "name": names[1],
            "slug": "models/sc_inclusive_perfect_integrator",
            "markdown": "# inclusive boundary\n",
        },
    ]
    assert [json.loads(answers["routes"][name]["text"]) for name in names] == [
        answers["pages"][name] for name in names
    ]


def test_a_missing_page_is_not_replaced_by_the_page_of_a_sibling(
    installation: Path, pages: tuple[Path, Path]
) -> None:
    """The page of another model of the same module is no answer for a page that is missing."""
    packaged, _ = pages
    _page(packaged, "perfect_integrator", "# strict boundary\n")

    answers = _ask(installation, "SCInclusivePerfectIntegratorNeuron")

    assert answers["pages"]["SCInclusivePerfectIntegratorNeuron"] is None
    assert answers["routes"]["SCInclusivePerfectIntegratorNeuron"]["status"] == 404


def test_a_model_without_a_descriptor_is_looked_up_under_its_module(
    installation: Path, pages: tuple[Path, Path], descriptors: Path
) -> None:
    """Until a new model has a descriptor, its page is the one the generator would name."""
    packaged, _ = pages
    _page(packaged, "lapicque", "# page of the module\n")
    (descriptors / "LapicqueNeuron.toml").unlink()

    answers = _ask(installation, "LapicqueNeuron")

    assert answers["pages"]["LapicqueNeuron"] == {
        "name": "LapicqueNeuron",
        "slug": "models/lapicque",
        "markdown": "# page of the module\n",
    }
    assert answers["routes"]["LapicqueNeuron"]["status"] == 200


def test_a_damaged_descriptor_is_a_fault_and_not_a_missing_page(
    installation: Path, pages: tuple[Path, Path], descriptors: Path
) -> None:
    """A page that cannot be known is not reported as one that does not exist."""
    packaged, _ = pages
    _page(packaged, "lapicque", "# page of the module\n")
    (descriptors / "LapicqueNeuron.toml").unlink()
    (descriptors / "LapicqueNeuron.toml").write_text("[metadata\n", encoding="utf-8")

    answers = _ask(installation, "LapicqueNeuron", "AdExNeuron")

    assert "LapicqueNeuron" in answers["pages"]["LapicqueNeuron"]["damaged"]
    assert answers["routes"]["LapicqueNeuron"]["status"] == 500
    assert "Internal error" in answers["routes"]["LapicqueNeuron"]["text"]
    assert answers["routes"]["AdExNeuron"]["status"] == 404

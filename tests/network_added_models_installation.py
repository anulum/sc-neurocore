# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — An installation whose catalogue has models of its own

"""Lay out an installation of the package whose model catalogue holds further models.

No model of the published catalogue that the native network run accepts fires without input, and the
run has no input. An installation with the models of :mod:`tests.network_added_models` has one that
does, so the installed engine, not something in its place, computes spikes for :class:`Network`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from sc_neurocore.neurons.model_descriptor import MODEL_DESCRIPTOR_SCHEMA_VERSION
from tests import network_added_models
from tests.studio_linked_installation import linked_installation

#: Module of the added models inside the installation.
MODULE = "added_models"

_REGISTRY = "neurons/models/__init__.py"
_READER = "neurons/model_catalogue.py"
#: A real file in the folder of the descriptors makes the folder one that takes further files.
_DESCRIPTOR = "neurons/model_descriptors/CazellesMapNeuron.toml"
_TABLE = "_CLASS_TO_MODULE = {\n"


def added_models_installation(root: Path) -> Path:
    """Lay out the package with the added models in its catalogue.

    Each model gets a line in the table of the model files and a descriptor that declares ``v`` as
    its state, which is what a model of the catalogue has.

    Parameters
    ----------
    root : Path
        An empty directory of the test.

    Returns
    -------
    Path
        The directory to put on the ``PYTHONPATH`` of a child interpreter.
    """
    source = linked_installation(root, real_files=[_REGISTRY, _READER, _DESCRIPTOR])
    neurons = source / "sc_neurocore" / "neurons"
    # The copy lies beside the package and is linked into it. Coverage names a file by its real place,
    # and a file inside would be counted as a source of the package that nobody finds afterwards. A
    # test may change the copy, so the link must not lead to the file of the repository.
    added = root / "added" / f"{MODULE}.py"
    added.parent.mkdir()
    shutil.copy2(str(network_added_models.__file__), added)
    (neurons / "models" / added.name).symlink_to(added)
    registry = source / "sc_neurocore" / _REGISTRY
    published = registry.read_text(encoding="utf-8")
    assert published.count(_TABLE) == 1
    # On the line of the brace, so that every line below keeps its number: coverage takes this copy
    # for the file of the repository.
    entries = "".join(f' "{name}": "{MODULE}",' for name in network_added_models.__all__)
    registry.write_text(
        published.replace(_TABLE, f"{_TABLE.rstrip()}{entries}\n"), encoding="utf-8"
    )
    for name in network_added_models.__all__:
        (neurons / "model_descriptors" / f"{name}.toml").write_text(
            f"[metadata]\nschema_version = {MODEL_DESCRIPTOR_SCHEMA_VERSION}\n"
            f'name = "{name}"\nclass_name = "{name}"\nmodule = "{MODULE}"\n'
            "\n[state.v]\ninit = 0.0\n",
            encoding="utf-8",
        )
    return source


__all__ = ["MODULE", "added_models_installation"]

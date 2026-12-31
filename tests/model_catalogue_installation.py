# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A model catalogue whose files a test may change

"""Lay out the model catalogue as real files, so that a test can add, change or take away one of them.

The registry of models, the identity table, the schemas and the descriptors are read from the place of their own module.
A question to the catalogue is asked in a child process that imports the changed installation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.studio_linked_installation import linked_installation, run_in_installation

#: The modules that hold the tables of the catalogue or look for its files beside themselves.
_REAL = (
    "neurons/descriptor_generator.py",
    "neurons/model_catalogue.py",
    "neurons/model_identity.py",
    "neurons/model_taxonomy.py",
    "neurons/schema_module_aliases.py",
    "neurons/universal_dsl.py",
    "neurons/models/__init__.py",
    "neurons/model_descriptors/AdExNeuron.toml",
    "neurons/model_descriptors/SCLapicqueLIFNeuron.toml",
    "neurons/model_schemas/adex.toml",
)
_ASK = """
import json, sys
question, argument = json.loads(sys.argv[1])
try:
    if question == "identities":
        from sc_neurocore.neurons.model_identity import identity_registry
        answer = {"answer": {
            name: {
                "schemas": [profile.stem for profile in identity.schema_profiles],
                "kind": identity.kind,
                "basis": identity.source.basis,
                "revalidation": identity.revalidation,
                "missing_gates": identity.missing_gates,
            }
            for name, identity in identity_registry().items()
        }}
    elif question == "coverage":
        from sc_neurocore.neurons.model_catalogue import catalogue_descriptor_coverage
        answer = {"answer": catalogue_descriptor_coverage().to_public_dict()}
    elif question == "profile":
        from sc_neurocore.neurons.model_identity import identity_registry
        from sc_neurocore.neurons.profile_registry import profile_row
        identity = identity_registry()[argument]
        row = profile_row(identity, identity.schema_profiles[0].stem)
        answer = {"answer": [row.method_agreement, row.descriptor_method, row.descriptor_dt]}
    else:
        from sc_neurocore.neurons.descriptor_generator import generate_descriptor_payload
        answer = {"answer": generate_descriptor_payload(argument)}
except Exception as error:
    answer = {"error": type(error).__name__, "text": str(error)}
print(json.dumps(answer))
"""


@dataclass(frozen=True)
class CatalogueInstallation:
    """An installation whose catalogue consists of real files.

    Attributes
    ----------
    source : Path
        The directory for ``PYTHONPATH``.
    """

    source: Path

    def file(self, name: str) -> Path:
        """Return the path of a file below ``sc_neurocore/neurons``.

        Parameters
        ----------
        name : str
            Path below that folder.

        Returns
        -------
        Path
            The file, which need not exist.
        """
        return self.source / "sc_neurocore/neurons" / name

    def replace(self, name: str, written: str, instead: str) -> None:
        """Replace a passage that stands once in a real file.

        Parameters
        ----------
        name : str
            Path below ``sc_neurocore/neurons``.
        written : str
            The passage.
        instead : str
            What stands there afterwards.
        """
        file = self.file(name)
        assert not file.is_symlink(), name
        text = file.read_text(encoding="utf-8")
        assert text.count(written) == 1, f"{written!r} stands {text.count(written)} times"
        file.write_text(text.replace(written, instead), encoding="utf-8")

    def enter(self, name: str, table: str, entry: str) -> None:
        """Put an entry first into a table of a real module.

        The entry stands on the line that opens the table, so every other line keeps its number.

        Parameters
        ----------
        name : str
            Path below ``sc_neurocore/neurons``.
        table : str
            The line that opens the table.
        entry : str
            The entry with its comma.
        """
        self.replace(name, f"{table}\n", f"{table} {entry}\n")

    def register(self, class_name: str, module: str, source: str) -> None:
        """Add a model with its own module to the registry.

        The module lies beside the installation and is linked into it, because a measurement of the repository must not
        find a module there that the repository does not have.

        Parameters
        ----------
        class_name : str
            Name of the model class.
        module : str
            Name of the module below ``neurons/models``.
        source : str
            Text of the module.
        """
        added = self.source.parent / "added_models" / f"{module}.py"
        added.parent.mkdir(exist_ok=True)
        added.write_text(source, encoding="utf-8")
        self.file(f"models/{module}.py").symlink_to(added)
        self.enter("models/__init__.py", "_CLASS_TO_MODULE = {", f'"{class_name}": "{module}",')

    def identities(self) -> dict[str, Any]:
        """Ask for the identity registry.

        Returns
        -------
        dict[str, Any]
            For each name its schemas, kind, source basis, revalidation and missing gates as ``answer``, or the type of the ``error`` and its ``text``.
        """
        return run_in_installation(self.source, _ASK, json.dumps(["identities", None]))

    def descriptor(self, class_name: str) -> dict[str, Any]:
        """Generate the descriptor of a model.

        Parameters
        ----------
        class_name : str
            Name of the model class.

        Returns
        -------
        dict[str, Any]
            The payload as ``answer``, or the type of the ``error`` and its ``text``.
        """
        return run_in_installation(self.source, _ASK, json.dumps(["descriptor", class_name]))

    def coverage(self) -> dict[str, Any]:
        """Ask how many models have a descriptor.

        Returns
        -------
        dict[str, Any]
            The public form of the coverage as ``answer``, or the ``error`` and its ``text``.
        """
        return run_in_installation(self.source, _ASK, json.dumps(["coverage", None]))

    def profile(self, class_name: str) -> dict[str, Any]:
        """Compare the first schema of a model with its descriptor.

        Parameters
        ----------
        class_name : str
            Name of the model class.

        Returns
        -------
        dict[str, Any]
            The agreement of the method, and the descriptor's method and step, as ``answer``, or the ``error`` and its
            ``text``.
        """
        return run_in_installation(self.source, _ASK, json.dumps(["profile", class_name]))


def catalogue_installation(root: Path, *, withheld: Iterable[str] = ()) -> CatalogueInstallation:
    """Lay out an installation whose catalogue a test may change.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    withheld : Iterable[str], default=()
        Files or folders below ``neurons`` that the installation lacks.

    Returns
    -------
    CatalogueInstallation
        The installation.
    """
    absent = {f"neurons/{name}" for name in withheld}
    real = [name for name in _REAL if not any(name.startswith(entry) for entry in absent)]
    return CatalogueInstallation(linked_installation(root, real_files=real, withheld=absent))


__all__ = ["CatalogueInstallation", "catalogue_installation"]

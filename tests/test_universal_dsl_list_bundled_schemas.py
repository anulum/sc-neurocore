# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestListBundledSchemas from former test_universal_dsl.py

"""Focused suite: TestListBundledSchemas from former test_universal_dsl.py."""

from __future__ import annotations

from pathlib import Path

from sc_neurocore.neurons.universal_dsl import (
    list_bundled_schemas,
)
from tests.studio_linked_installation import linked_installation, run_in_installation


class TestListBundledSchemas:
    """Test discovery of bundled schemas."""

    def test_lists_all_bundled(self) -> None:
        """Check that the core bundled schemas are all listed."""
        names = list_bundled_schemas()
        assert "lif" in names
        assert "fitzhugh_nagumo" in names
        assert "izhikevich" in names
        assert "hindmarsh_rose" in names
        assert "adex" in names

    def test_returns_sorted(self) -> None:
        """Check that the bundled schema names come back sorted."""
        names = list_bundled_schemas()
        assert names == sorted(names)

    def test_an_installation_without_schemas_has_none(self, tmp_path: Path) -> None:
        """The list is empty when the folder of the schemas is not installed."""
        source = linked_installation(tmp_path, real_files=[], withheld=["neurons/model_schemas"])
        answer = run_in_installation(
            source,
            "import json\n"
            "from sc_neurocore.neurons import universal_dsl\n"
            "print(json.dumps({'file': universal_dsl.__file__,"
            " 'names': universal_dsl.list_bundled_schemas()}))",
        )
        assert answer == {
            "file": str(source / "sc_neurocore/neurons/universal_dsl.py"),
            "names": [],
        }

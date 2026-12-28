# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that the JSON and TOML schemas of two adaptation models agree

"""The two forms of a model schema say the same."""

from __future__ import annotations
import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility path.
    import tomli as tomllib

ROOT = Path(__file__).parents[1] / "src/sc_neurocore/neurons/model_schemas"


def test_source_schema_json_toml_parity() -> None:
    """Both files of the Benda-Herz model hold the same values."""
    assert json.loads((ROOT / "benda_herz.json").read_text()) == tomllib.loads(
        (ROOT / "benda_herz.toml").read_text()
    )


def test_sc_schema_json_toml_parity() -> None:
    """Both files of the project's stochastic model hold the same values."""
    assert json.loads((ROOT / "sc_stochastic_rate_adaptation.json").read_text()) == tomllib.loads(
        (ROOT / "sc_stochastic_rate_adaptation.toml").read_text()
    )

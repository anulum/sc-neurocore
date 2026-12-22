# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron schema loading tests

"""Load the bundled neuron schemas and files of a caller, and refuse what is not a schema."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from sc_neurocore.neurons.universal_dsl import load_schema


class TestSchemaLoading:
    """Test TOML and JSON schema loading from bundled schemas."""

    def test_load_lif_toml(self) -> None:
        """Check that the bundled LIF schema loads by bare name."""
        schema = load_schema("lif")
        assert schema["metadata"]["name"] == "LIF"
        assert schema["metadata"]["schema_version"] == 1
        assert "v" in schema["dynamics"]

    def test_load_lif_json(self) -> None:
        """Check that the LIF schema loads from its JSON path."""
        schema_dir = Path(__file__).parent.parent / "src/sc_neurocore/neurons/model_schemas"
        schema = load_schema(schema_dir / "lif.json")
        assert schema["metadata"]["name"] == "LIF"

    def test_load_fitzhugh_nagumo(self) -> None:
        """Check the FitzHugh-Nagumo year and its two equations."""
        schema = load_schema("fitzhugh_nagumo")
        assert schema["metadata"]["year"] == 1961
        assert "v" in schema["dynamics"]
        assert "w" in schema["dynamics"]

    def test_load_izhikevich(self) -> None:
        """Check the Izhikevich year and its two state variables."""
        schema = load_schema("izhikevich")
        assert schema["metadata"]["year"] == 2003
        assert "v" in schema["state"]
        assert "u" in schema["state"]

    def test_load_hindmarsh_rose(self) -> None:
        """Check the Hindmarsh-Rose year and its three state variables."""
        schema = load_schema("hindmarsh_rose")
        assert schema["metadata"]["year"] == 1984
        assert len(schema["state"]) == 3

    def test_load_adex(self) -> None:
        """Check the AdEx year and its ``delta_T`` parameter."""
        schema = load_schema("adex")
        assert schema["metadata"]["year"] == 2005
        assert "delta_T" in schema["parameters"]

    def test_escape_rate_toml_and_json_are_semantically_identical(self) -> None:
        """Check that escape-rate TOML equals JSON and carries its DOI, method and seed."""
        schema_dir = Path(__file__).parent.parent / "src/sc_neurocore/neurons/model_schemas"
        toml = load_schema(schema_dir / "escape_rate.toml")
        json_schema = load_schema(schema_dir / "escape_rate.json")
        assert toml == json_schema
        assert toml["metadata"]["doi"] == "10.1162/089976600300015899"
        assert toml["integration"]["method"] == "exp_euler"
        assert toml["threshold"]["rng_seed"] == 0xACE1

    def test_nonexistent_schema_raises(self) -> None:
        """Check that an unknown bare schema name raises ``FileNotFoundError``."""
        with pytest.raises(FileNotFoundError):
            load_schema("nonexistent_model_xyz")

    def test_unsupported_format_raises(self, tmp_path: Path) -> None:
        """Check that a schema file with a YAML suffix is refused."""
        path = tmp_path / "schema.yaml"
        path.write_text("test: true", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported schema format"):
            load_schema(path)

    def test_explicit_missing_schema_path_raises(self, tmp_path: Path) -> None:
        """Check that a missing explicit schema path raises ``FileNotFoundError``."""
        with pytest.raises(FileNotFoundError, match="Schema file not found"):
            load_schema(tmp_path / "missing.json")

    def test_toml_loader_reads_the_same_schema_through_tomli(self, tmp_path: Path) -> None:
        """Check that the loader's ``tomli`` path reads what ``tomllib`` reads.

        No supported Python takes that path by itself, so an interpreter of its own reports
        version 3.10 to the loader. It imports ``tomli`` first: the compiled package holds
        only the code for the Python that really runs.
        """
        schema_path = tmp_path / "fallback.toml"
        schema_path.write_text(
            '[metadata]\nschema_version = 1\nname = "Fallback"\n'
            '[state]\nv = 0.0\n[dynamics]\nv = "I"\n',
            encoding="utf-8",
        )
        code = (
            "import json, sys, tomli\n"
            "from sc_neurocore.neurons.universal_dsl import load_schema\n"
            "sys.modules.pop('tomllib', None)\n"
            "sys.version_info = (3, 10)\n"
            "schema = load_schema(sys.argv[1])\n"
            "print(json.dumps([schema, 'tomllib' in sys.modules]))\n"
        )
        loaded = subprocess.run(
            [sys.executable, "-c", code, str(schema_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert loaded.returncode == 0, loaded.stderr
        assert json.loads(loaded.stdout) == [load_schema(schema_path), False]

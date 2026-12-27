# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a formal bundle's module name cannot leave its directory or its script

"""A formal-evidence module name is a plain HDL identifier, so every artefact stays inside its bundle.

The adaptive-precision formal bundle wrote ``<module_name>.v``, ``_sva.sv``, ``.sby`` and the
manifest with the caller's module name, so ``../name`` wrote beside the bundle directory, and the
name also reached the Verilog, SVA and SymbiYosys text. The writer, the SymbiYosys script generator
and the Studio request schema now refuse any name that is not a plain identifier.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from sc_neurocore.compiler.formal_evidence import write_precision_formal_evidence_bundle
from sc_neurocore.compiler.sby_formal import generate_sby_script
from sc_neurocore.compiler.synapse_precision import SynapsePrecision
from sc_neurocore.studio.api.schemas import AdaptivePrecisionFormalBundleRequest

_REFUSED_NAMES = [
    "../escaped",
    "/tmp/escaped",
    "a/b",
    "name\nmodule x",
    "a;b",
    "module",
    "1name",
    "",
    "name\n",
    "a" * 65,
]
_REFUSED_IDS = [
    "parent",
    "absolute",
    "separator",
    "newline",
    "semicolon",
    "keyword",
    "digit",
    "empty",
    "trailing-newline",
    "overlong",
]


def _assignment() -> SynapsePrecision:
    """Return one valid synapse precision assignment.

    Returns
    -------
    SynapsePrecision
        A single 8-bit, 256-cycle assignment.
    """
    return SynapsePrecision(
        layer_index=0,
        layer_name="l0",
        output_index=0,
        input_index=0,
        bit_width=8,
        bitstream_length=256,
        sensitivity=1.0,
        quantization_error_bound=0.01,
        stochastic_error_bound=0.01,
        total_error_bound=0.02,
    )


@pytest.mark.parametrize("name", _REFUSED_NAMES, ids=_REFUSED_IDS)
def test_the_writer_refuses_a_name_that_is_not_an_identifier(name: str, tmp_path: Path) -> None:
    """A refused name raises before any file is written, inside or beside the bundle.

    Parameters
    ----------
    name : str
        A module name outside the identifier rule.
    tmp_path : Path
        Holds the bundle and the absolute-name witness inside this test's own directory.
    """
    if name == "/tmp/escaped":
        name = str(tmp_path / "escaped")
    out = tmp_path / "bundle"
    with pytest.raises(ValueError, match="module name"):
        write_precision_formal_evidence_bundle(out, [_assignment()], module_name=name)
    assert sorted(p.name for p in tmp_path.iterdir()) in ([], ["bundle"])
    assert not out.exists() or list(out.iterdir()) == []


def test_a_valid_name_writes_only_inside_the_bundle(tmp_path: Path) -> None:
    """Every artefact of a valid bundle is a direct child of its directory.

    Parameters
    ----------
    tmp_path : Path
        Holds the bundle directory.
    """
    out = tmp_path / "bundle"
    manifest = write_precision_formal_evidence_bundle(out, [_assignment()], module_name="monitor")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]
    for name in ("monitor.v", "monitor_sva.sv", "monitor.sby", "monitor_formal_manifest.json"):
        assert (out / name).is_file()
    assert manifest["module_name"] == "monitor"


@pytest.mark.parametrize("name", _REFUSED_NAMES, ids=_REFUSED_IDS)
def test_the_symbiyosys_script_refuses_a_name_that_is_not_an_identifier(name: str) -> None:
    """The script generator refuses a module name that could add a line or a directive.

    Parameters
    ----------
    name : str
        A module name outside the identifier rule.
    """
    with pytest.raises(ValueError, match="module name"):
        generate_sby_script(name)
    with pytest.raises(ValueError, match="top module name"):
        generate_sby_script("monitor", top=name)


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("sva_file", "a.sv\n[script]"),
        ("sva_file", "../a.sv"),
        ("solver", "smtbmc\nx"),
        ("engine", "z3 x"),
    ],
    ids=["sva-newline", "sva-parent", "solver-newline", "engine-space"],
)
def test_the_symbiyosys_script_refuses_arguments_that_add_lines(argument: str, value: str) -> None:
    """The SVA file name, solver and engine cannot carry a new line or a path.

    Parameters
    ----------
    argument : str
        The keyword argument under test.
    value : str
        Its refused value.
    """
    with pytest.raises(ValueError, match="Invalid"):
        if argument == "sva_file":
            generate_sby_script("monitor", sva_file=value)
        elif argument == "solver":
            generate_sby_script("monitor", solver=value)
        else:
            assert argument == "engine"
            generate_sby_script("monitor", engine=value)


@pytest.mark.parametrize(
    "name", _REFUSED_NAMES[:5] + _REFUSED_NAMES[6:], ids=_REFUSED_IDS[:5] + _REFUSED_IDS[6:]
)
def test_the_studio_request_refuses_a_name_that_is_not_an_identifier(name: str) -> None:
    """The Studio request schema refuses such a name before any work starts.

    Parameters
    ----------
    name : str
        A module name outside the identifier pattern.
    """
    with pytest.raises(ValidationError):
        AdaptivePrecisionFormalBundleRequest(layer_weights=[[[0.5]]], module_name=name)


def test_the_studio_request_admits_a_plain_identifier() -> None:
    """A plain identifier passes the Studio request schema."""
    request = AdaptivePrecisionFormalBundleRequest(layer_weights=[[[0.5]]], module_name="monitor")
    assert request.module_name == "monitor"


def test_a_preexisting_artefact_link_is_refused_before_writing(tmp_path: Path) -> None:
    """A valid name cannot replace a sibling file through a preexisting artefact link.

    Parameters
    ----------
    tmp_path : Path
        Holds the bundle and an unchanged sibling file owned by this test.
    """
    out = tmp_path / "bundle"
    out.mkdir()
    sibling = tmp_path / "sibling.v"
    sibling.write_text("existing content", encoding="utf-8")
    (out / "monitor.v").symlink_to(sibling)
    with pytest.raises(ValueError, match="outside"):
        write_precision_formal_evidence_bundle(out, [_assignment()], module_name="monitor")
    assert sibling.read_text(encoding="utf-8") == "existing content"
    assert sorted(path.name for path in out.iterdir()) == ["monitor.v"]


def test_the_published_request_schema_excludes_line_endings() -> None:
    """The public JSON Schema explicitly excludes CR and LF from the module name."""
    schema = AdaptivePrecisionFormalBundleRequest.model_json_schema()
    module_name = schema["properties"]["module_name"]
    assert module_name["not"] == {"pattern": "[\\r\\n]"}

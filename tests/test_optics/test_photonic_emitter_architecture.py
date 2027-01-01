# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Photonic responsibility and fidelity contracts

"""Architecture, byte-fidelity, validation, and compatibility regression tests."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
from pathlib import Path
import pickle

import numpy as np

import sc_neurocore.optics.photonic_emitter as facade
from sc_neurocore.optics.photonic_emitter import (
    BitstreamToOptical,
    CrosstalkModel,
    PhotonicCompiler,
    PhotonicEmitter,
    PhotonicTarget,
)

_REPOSITORY = Path(__file__).resolve().parents[2]


@dataclass
class _Node:
    type: str
    id: str
    inputs: list[str]
    output: str


@dataclass
class _Graph:
    nodes: list[_Node]


def _json_digest(value: object) -> str:
    """Return a canonical SHA-256 digest for JSON-compatible evidence."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def test_facade_preserves_exact_public_surface_signatures_and_pickle_identity() -> None:
    """Keep historical imports and serialised qualified names stable."""
    expected = {
        "BitstreamToOptical",
        "CompilationResult",
        "CrosstalkModel",
        "FDTD2DSolver",
        "FDTDSolver",
        "MeepAdapter",
        "OpticalModulation",
        "OpticalPulse",
        "PhotonicCompiler",
        "PhotonicEmitter",
        "PhotonicTarget",
        "WaveguidePair",
    }
    assert set(facade.__all__) == expected
    assert not hasattr(facade, "_public_class")
    for name in expected:
        public_class = getattr(facade, name)
        assert public_class.__module__ == "sc_neurocore.optics.photonic_emitter"

    restored = pickle.loads(pickle.dumps(PhotonicTarget.lightmatter()))
    assert type(restored) is PhotonicTarget
    assert restored == PhotonicTarget.lightmatter()
    assert list(inspect.signature(PhotonicCompiler.compile_bitstream).parameters) == [
        "self",
        "bitstream",
        "run_fdtd",
        "fdtd_steps",
    ]
    assert list(inspect.signature(CrosstalkModel.analyze_pairs).parameters) == [
        "self",
        "pair_indices",
        "gaps_nm",
        "coupling_lengths_um",
        "wavelength_nm",
        "core_index",
        "cladding_index",
    ]


def test_responsibility_modules_have_one_way_imports_and_a_definition_free_facade() -> None:
    """Each private module imports only its declared siblings, and the facade defines nothing."""
    directory = _REPOSITORY / "src/sc_neurocore/optics"
    allowed = {
        "_photonic_types.py": set(),
        "_photonic_conversion.py": {"_photonic_types"},
        "_photonic_fdtd.py": {"_photonic_types"},
        "_photonic_emitter.py": set(),
        "_photonic_compiler.py": {
            "_photonic_conversion",
            "_photonic_emitter",
            "_photonic_fdtd",
            "_photonic_types",
        },
        "_photonic_meep.py": {"_photonic_types"},
        "_photonic_crosstalk.py": {"_photonic_types"},
    }
    for filename, expected_imports in allowed.items():
        source = (directory / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        relative = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is not None
        }
        assert relative == expected_imports

    facade_source = (directory / "photonic_emitter.py").read_text(encoding="utf-8")
    assert not any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef))
        for node in ast.walk(ast.parse(facade_source))
    )


def test_valid_outputs_remain_byte_exact_after_responsibility_split() -> None:
    """Pin every deterministic valid-output family to its pre-split payload."""
    bits = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
    expected_conversions = {
        "lightmatter": "2cfb8a45a94838cc1c7c76dc760d54f85f918b615ca86cfbb28f49b0407d64fc",
        "silicon_photonics": "b135e883506a4cced5f477e0634e3320d31e0ac8a1aea0ec069e1ab8dba76396",
        "two_d_waveguide": "93ddd92e0a4cb569bbe0fcb7c8d8c495c56feb8d866fb2df04c9a15a7fad657f",
    }
    for target_name, expected_digest in expected_conversions.items():
        target = getattr(PhotonicTarget, target_name)()
        pulses = [asdict(pulse) for pulse in BitstreamToOptical(target).convert(bits)]
        assert _json_digest(pulses) == expected_digest

    for target, expected_digest in (
        (
            PhotonicTarget.lightmatter(),
            "2a6579ea6c98dc6dd1ad7857cd37a4db1fc5b9a1069cb65560acb21657236d1f",
        ),
        (
            PhotonicTarget.silicon_photonics(),
            "800df560af6c9b7a6efa89170165e60086f0267876651ba68aa6a711f902a6cd",
        ),
    ):
        result = PhotonicCompiler(target).compile_bitstream(bits)
        assert _json_digest(asdict(result)) == expected_digest

    graph = _Graph(
        [
            _Node("LIF_MEMBRANE", "n1", ["bus"], "spike"),
            _Node("SC_AND", "m1", ["a", "b"], "bus"),
        ]
    )
    assert _json_digest(PhotonicEmitter("imec").emit_lumerical_netlist(graph)) == (
        "66b06068fb8ace20c5796f644cb6c592ce74f1796fb5a8bd9da2bf90ce516be9"
    )

    compiler = PhotonicCompiler(PhotonicTarget.lightmatter())
    assert _json_digest(compiler.generate_mzi_verilog(12)) == (
        "dcd838cfa22ca3e6175038747a3c4d3d3b6d66147b38e382ff85c4196ac8c372"
    )
    assert _json_digest(compiler.generate_microring_verilog(12)) == (
        "0ed414ad90074959561c10263490e68a7c250696582af55edf6091dc6218aaf5"
    )

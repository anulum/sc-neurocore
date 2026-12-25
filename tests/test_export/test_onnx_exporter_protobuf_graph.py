# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCOnnxExporter protobuf graph contracts

"""The protobuf file is valid ONNX and holds what the layers hold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore import __version__
from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from tests.test_export.onnx_exporter_support import LAYERS, make_layers

onnx = pytest.importorskip("onnx")


def _export(layers: list[Any], path: Path) -> Any:
    """Export ``layers``, let ONNX check the file, and return the model."""
    SCOnnxExporter.export(layers, str(path))
    onnx.checker.check_model(str(path), full_check=True)
    return onnx.load(str(path))


def _shape(value: Any) -> list[object]:
    """Return the name or the size of every dimension of a graph input or output."""
    dimensions = value.type.tensor_type.shape.dim
    return [dimension.dim_param or dimension.dim_value for dimension in dimensions]


def test_the_model_leads_from_the_input_through_every_layer(tmp_path: Path) -> None:
    """The names chain the nodes, and both ends state their size."""
    model = _export(make_layers(), tmp_path / "model.onnx")

    assert (model.producer_name, model.producer_version) == ("sc-neurocore", __version__)
    assert {(opset.domain, opset.version) for opset in model.opset_import} == {
        ("", 17),
        ("sc_neurocore", 1),
    }
    assert [
        (node.name, node.domain, list(node.input), list(node.output)) for node in model.graph.node
    ] == [
        ("Layer_0", "sc_neurocore", ["input_0", "Layer_0_weights"], ["output_0"]),
        ("Layer_1", "sc_neurocore", ["output_0", "Layer_1_weights"], ["output_1"]),
    ]
    (first,), (last,) = model.graph.input, model.graph.output
    assert (first.name, _shape(first)) == ("input_0", ["batch", 3])
    assert (last.name, _shape(last)) == ("output_1", ["batch", 1])


@pytest.mark.parametrize("kind", LAYERS)
def test_a_node_and_its_initializers_hold_the_layer(tmp_path: Path, kind: str) -> None:
    """Size, length, encoding and every array of the layer are in the file."""
    build, op_type, sc_mode, arrays = LAYERS[kind]
    layer = build()

    graph = _export([layer], tmp_path / "model.onnx").graph

    (node,) = graph.node
    attributes = {entry.name: onnx.helper.get_attribute_value(entry) for entry in node.attribute}
    expected: dict[str, object] = {
        "n_neurons": 2,
        "length": 16,
        "layer_type": type(layer).__name__.encode(),
    }
    if sc_mode is not None:
        expected["sc_mode"] = sc_mode.encode()
    assert (node.op_type, attributes) == (op_type, expected)
    held = arrays(layer)
    stored = {entry.name: onnx.numpy_helper.to_array(entry) for entry in graph.initializer}
    assert set(stored) == {f"Layer_0_{key}" for key in held}
    for key, array in held.items():
        np.testing.assert_array_equal(stored[f"Layer_0_{key}"], array.astype(np.float32))


@pytest.mark.parametrize(
    ("kind", "inputs"),
    [
        ("unipolar", ["weights"]),
        ("bipolar with a bias", ["weights", "bias"]),
        ("recurrent", ["weights", "", "recurrent_weights"]),
    ],
)
def test_the_place_of_an_input_tells_what_it_is(
    tmp_path: Path, kind: str, inputs: list[str]
) -> None:
    """A reservoir without a bias leaves the place of the bias empty, as ONNX does."""
    (node,) = _export([LAYERS[kind][0]()], tmp_path / "model.onnx").graph.node
    assert list(node.input) == ["input_0", *(f"Layer_0_{key}" if key else "" for key in inputs)]


def test_without_onnx_the_export_says_what_to_install(tmp_path: Path) -> None:
    """An interpreter that never had the package gives the reason and writes nothing."""
    python = reduced_interpreter(tmp_path / "reduced", withheld=["onnx"])
    target = tmp_path / "model.onnx"
    source = """
import json, sys
from sc_neurocore.exceptions import SCDependencyError
from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from sc_neurocore.layers import VectorizedSCLayer

try:
    SCOnnxExporter.export([VectorizedSCLayer(3, 2, length=8)], sys.argv[1])
except SCDependencyError as error:
    print(json.dumps({"refused": str(error)}))
"""
    assert run_in_reduced_interpreter(python, source, str(target)) == {
        "refused": "ONNX protobuf export requires onnx: pip install sc-neurocore[full]",
    }
    assert not target.exists()

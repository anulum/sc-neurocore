# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCOnnxExporter JSON graph contracts

"""The JSON file and its sidecars hold what the layers hold."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import shutil
from typing import Any, cast

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from sc_neurocore import __version__
from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from sc_neurocore.layers import SCConv2DLayer, SCDenseLayer, VectorizedSCLayer
from tests.test_export.onnx_exporter_support import LAYERS, make_layers

_ROOT = Path(__file__).resolve().parents[2]


def _export(layers: list[Any], path: Path) -> dict[str, Any]:
    """Export ``layers`` and return the written graph."""
    SCOnnxExporter.export(layers, str(path))
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def test_the_graph_leads_from_the_input_through_every_layer(tmp_path: Path) -> None:
    """The names chain the nodes, and both ends state their size."""
    graph = _export(make_layers(), tmp_path / "model.json")

    assert (graph["producer_name"], graph["producer_version"]) == ("sc-neurocore", __version__)
    assert [(node["name"], node["input"], node["output"]) for node in graph["nodes"]] == [
        ("Layer_0", ["input_0"], ["output_0"]),
        ("Layer_1", ["output_0"], ["output_1"]),
    ]
    assert graph["inputs"] == [{"name": "input_0", "type": "tensor(float)", "shape": ["batch", 3]}]
    assert graph["outputs"] == [
        {"name": "output_1", "type": "tensor(float)", "shape": ["batch", 1]}
    ]


@pytest.mark.parametrize("kind", LAYERS)
def test_a_node_and_its_sidecars_hold_the_layer(tmp_path: Path, kind: str) -> None:
    """Size, length, encoding and every array of the layer are in the files, unrounded."""
    build, op_type, sc_mode, arrays = LAYERS[kind]
    layer = build()

    (node,) = _export([layer], tmp_path / "model.json")["nodes"]

    attributes = node["attributes"]
    assert node["op_type"] == op_type
    assert (attributes["n_neurons"], attributes["length"]) == (2, 16)
    assert attributes["layer_type"] == type(layer).__name__
    assert attributes.get("sc_mode") == sc_mode
    assert attributes["has_weights"] is True
    held = arrays(layer)
    assert {key for key in attributes if key.endswith("_file")} == {f"{key}_file" for key in held}
    for key, array in held.items():
        np.testing.assert_array_equal(np.load(tmp_path / attributes[f"{key}_file"]), array)


def test_a_moved_export_still_finds_its_weights(tmp_path: Path) -> None:
    """The graph names a sidecar beside it and not a path of the machine that wrote it."""
    layer = VectorizedSCLayer(3, 2, length=16, seed=1)
    (tmp_path / "here").mkdir()
    _export([layer], tmp_path / "here" / "model.json")
    moved = Path(shutil.move(tmp_path / "here", tmp_path / "there"))

    text = (moved / "model.json").read_text(encoding="utf-8")

    name = json.loads(text)["nodes"][0]["attributes"]["weights_file"]
    np.testing.assert_array_equal(np.load(moved / name), layer.weights)
    assert str(tmp_path) not in text


@settings(max_examples=25, deadline=None)
@given(sizes=st.lists(st.integers(1, 6), min_size=2, max_size=5), length=st.integers(1, 300))
def test_a_network_can_be_built_again_from_its_file(
    tmp_path_factory: pytest.TempPathFactory, sizes: list[int], length: int
) -> None:
    """Layers read back from the file compute what the exported ones compute."""
    layers = [
        VectorizedSCLayer(n_in, n_out, length=length, seed=index, use_gpu=False)
        for index, (n_in, n_out) in enumerate(zip(sizes, sizes[1:]))
    ]
    folder = tmp_path_factory.mktemp("network")
    graph = _export(layers, folder / "model.json")

    for index, (node, layer) in enumerate(zip(graph["nodes"], layers, strict=True)):
        attributes = node["attributes"]
        weights = np.load(folder / attributes["weights_file"])
        exported = {"weight": weights, "encoding": attributes["sc_mode"]}
        rebuilt, again = (
            VectorizedSCLayer.from_exported_weights(
                stored, length=attributes["length"], use_gpu=False, seed=index
            )
            for stored in (exported, {"weight": layer.weights})
        )
        stimulus = np.linspace(0.0, 1.0, layer.n_inputs)
        np.testing.assert_array_equal(rebuilt.forward(stimulus), again.forward(stimulus))


def _with_weights(values: Any) -> VectorizedSCLayer:
    """Return a layer whose weights a caller replaced."""
    layer = VectorizedSCLayer(3, 2, length=16, seed=1)
    layer.weights = np.asarray(values, dtype=np.float64)
    return layer


def _without_length() -> VectorizedSCLayer:
    """Return a layer whose bitstream length a caller set to nothing."""
    layer = VectorizedSCLayer(3, 2, length=16, seed=1)
    layer.length = 0
    return layer


@pytest.mark.parametrize(
    ("layers", "reason"),
    [
        (lambda: [], "An export needs at least one layer."),
        (
            lambda: [
                SCDenseLayer(1, [0.5], [0.5], x_min=0.0, x_max=1.0, w_min=0.0, w_max=1.0, length=16)
            ],
            "Layer 0 (SCDenseLayer) has no n_inputs, so a file cannot describe it.",
        ),
        (
            lambda: [*make_layers(), SCConv2DLayer(1, 1, 3)],
            "Layer 2 (SCConv2DLayer) has no n_inputs, so a file cannot describe it.",
        ),
        (
            lambda: [_without_length()],
            "Layer 0 (VectorizedSCLayer) has no length, so a file cannot describe it.",
        ),
        (
            lambda: make_layers()[::-1],
            "Layer 1 (VectorizedSCLayer) takes 3 inputs, but the layer before it has 1 neurons.",
        ),
        (
            lambda: [_with_weights([[0.5, 0.5]])],
            "Layer 0 (VectorizedSCLayer): weights has shape (1, 2), not (2, 3).",
        ),
        (
            lambda: [_with_weights([[0.5, float("nan"), 0.5]] * 2)],
            "Layer 0 (VectorizedSCLayer): weights holds a value that is not finite.",
        ),
    ],
    ids=[
        "no layer",
        "fixed inputs",
        "convolution",
        "no length",
        "wrong order",
        "wrong shape",
        "not finite",
    ],
)
@pytest.mark.parametrize("name", ["model.json", "model.onnx"])
def test_a_network_that_a_file_cannot_hold_is_refused(
    tmp_path: Path, layers: Any, reason: str, name: str
) -> None:
    """Both formats give the reason and leave no file behind."""
    if name.endswith(".onnx"):
        pytest.importorskip("onnx")
    with pytest.raises(ValueError) as refused:
        SCOnnxExporter.export(layers(), str(tmp_path / name))
    assert str(refused.value) == reason
    assert list(tmp_path.iterdir()) == []


def test_a_layer_without_weights_is_refused(tmp_path: Path) -> None:
    """Weights that a caller took away are not replaced by silence."""
    layer = VectorizedSCLayer(3, 2, length=16, seed=1)
    del layer.weights
    with pytest.raises(ValueError, match=r"Layer 0 \(VectorizedSCLayer\) has no weights"):
        SCOnnxExporter.export([layer], str(tmp_path / "model.json"))


@pytest.mark.parametrize("missing", ["parent", "file"])
def test_a_file_that_cannot_be_written_is_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, missing: str
) -> None:
    """The error of the operating system reaches the caller and the log."""
    target = tmp_path / "missing" / "model.json"
    if missing == "file":
        target.mkdir(parents=True)
    with pytest.raises(OSError):
        SCOnnxExporter.export(make_layers(), str(target))
    assert f"Failed to export ONNX schema to {target}" in caplog.text


def test_a_jax_layer_states_its_own_length(tmp_path: Path) -> None:
    """The layer calls its length ``bitstream_length``; the file had 256 for every one."""
    pytest.importorskip("jax")
    from sc_neurocore.layers import JaxSCDenseLayer

    layer = JaxSCDenseLayer(2, 3, bitstream_length=16, seed=1)
    (node,) = _export([layer], tmp_path / "model.json")["nodes"]
    assert node["attributes"]["length"] == 16
    np.testing.assert_array_equal(
        np.load(tmp_path / node["attributes"]["weights_file"]), layer.weights
    )


def test_the_example_of_the_manual_runs(tmp_path: Path) -> None:
    """The first example of the page builds its layers and writes both formats."""
    pytest.importorskip("onnx")
    page = (_ROOT / "docs/api/export.md").read_text(encoding="utf-8")
    example = page.split("```python\n", 2)[1].split("```", 1)[0]
    with contextlib.chdir(tmp_path):
        exec(compile(example, "docs/api/export.md", "exec"), {})
    assert (tmp_path / "model.onnx").stat().st_size > 0
    graph = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert [node["attributes"]["n_neurons"] for node in graph["nodes"]] == [8, 2]

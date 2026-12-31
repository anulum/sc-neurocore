# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ONNX export for SC networks

"""ONNX export for SC networks.

Supports two formats:
- ``.onnx`` (protobuf) — standard ONNX ModelProto via ``onnx`` library
- ``.json`` — legacy JSON schema (no external dependencies)

SC layers use stochastic bitstream ops not in the ONNX standard.
We map them to a custom domain ``sc_neurocore`` with op types
``SC_Dense`` and ``SC_Custom``.

A file holds what a layer holds: its class, its size, the length of its bitstreams,
its encoding if it has one, and its weights, recurrent weights and bias. A layer that
does not say one of these is refused, and nothing is written in its place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import os
from typing import Any

import numpy as np

from sc_neurocore._version import VERSION

logger = logging.getLogger(__name__)

_CUSTOM_DOMAIN = "sc_neurocore"
_OPSET_VERSION = 1


def _classify_op(layer: Any) -> str:
    name = layer.__class__.__name__
    if "Dense" in name or "Vectorized" in name:
        return "SC_Dense"
    return "SC_Custom"


@dataclass(frozen=True, slots=True)
class _LayerRecord:
    """What a file holds of one layer. ``arrays`` has the keys of ``_layer_arrays``."""

    name: str
    op_type: str
    n_inputs: int
    n_neurons: int
    attributes: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray[Any, Any]]


def _size(layer: Any, where: str, *names: str) -> int:
    """Return the first of ``names`` that the layer states as a positive integer."""
    for name in names:
        value = getattr(layer, name, None)
        if isinstance(value, (int, np.integer)) and value >= 1:
            return int(value)
    raise ValueError(f"{where} has no {names[0]}, so a file cannot describe it.")


def _layer_arrays(layer: Any) -> dict[str, Any]:
    """Return ``weights``, ``recurrent_weights`` and ``bias``, those that the layer has."""
    arrays: dict[str, Any] = {}
    if hasattr(layer, "weights"):
        arrays["weights"] = layer.weights
    elif hasattr(layer, "weights_csr"):
        arrays["weights"] = layer.weights_csr.toarray()
    elif hasattr(layer, "get_weights"):
        arrays["weights"] = layer.get_weights()
    elif hasattr(layer, "W_in"):
        arrays["weights"] = layer.W_in
        arrays["recurrent_weights"] = layer.W_rec
    bias = getattr(layer, "bias_values", None)
    if bias is not None:
        arrays["bias"] = bias
    return arrays


def _layer_records(layers: Sequence[Any]) -> list[_LayerRecord]:
    """Read every layer before a file is opened, and check that each feeds the next."""
    if not layers:
        raise ValueError("An export needs at least one layer.")
    records: list[_LayerRecord] = []
    for index, layer in enumerate(layers):
        layer_type = type(layer).__name__
        where = f"Layer {index} ({layer_type})"
        n_inputs = _size(layer, where, "n_inputs")
        n_neurons = _size(layer, where, "n_neurons")
        if records and records[-1].n_neurons != n_inputs:
            raise ValueError(
                f"{where} takes {n_inputs} inputs, but the layer before it has "
                f"{records[-1].n_neurons} neurons."
            )
        attributes: dict[str, int | str] = {
            "n_neurons": n_neurons,
            "length": _size(layer, where, "length", "bitstream_length"),
            "layer_type": layer_type,
        }
        if hasattr(layer, "sc_mode"):
            attributes["sc_mode"] = str(layer.sc_mode)
        arrays = {key: np.asarray(value) for key, value in _layer_arrays(layer).items()}
        if "weights" not in arrays:
            raise ValueError(f"{where} has no weights, so a file cannot describe it.")
        shapes = {
            "weights": (n_neurons, n_inputs),
            "recurrent_weights": (n_neurons, n_neurons),
            "bias": (n_neurons,),
        }
        for key, array in arrays.items():
            if array.shape != shapes[key]:
                raise ValueError(f"{where}: {key} has shape {array.shape}, not {shapes[key]}.")
            if not np.isfinite(array).all():
                raise ValueError(f"{where}: {key} holds a value that is not finite.")
        records.append(
            _LayerRecord(
                f"Layer_{index}", _classify_op(layer), n_inputs, n_neurons, attributes, arrays
            )
        )
    return records


class SCOnnxExporter:
    """Export SC networks to ONNX protobuf or legacy JSON."""

    @staticmethod
    def export(layers: list[Any], filename: str) -> None:
        """Export *layers* to *filename*.

        Parameters
        ----------
        layers : list[Any]
            Layers of the network, the first one first. Each has ``n_inputs``,
            ``n_neurons``, a bitstream length and weights, and takes as many inputs as
            the layer before it has neurons.
        filename : str
            File to write. ``.onnx`` selects protobuf, anything else the legacy JSON.
            JSON puts every array into a ``.npy`` file beside it.

        Raises
        ------
        ValueError
            If ``layers`` is empty, a layer does not state one of its values, its arrays
            do not fit its size or are not finite, or two layers do not fit together.
            Nothing is written then.
        SCDependencyError
            If ``onnx`` is needed and not installed.
        OSError
            If a file cannot be written.
        """
        if filename.endswith(".onnx"):
            SCOnnxExporter._export_protobuf(layers, filename)
        else:
            SCOnnxExporter._export_json(layers, filename)

    # ── protobuf path ────────────────────────────────────────────

    @staticmethod
    def _export_protobuf(layers: list[Any], filename: str) -> None:
        try:
            import onnx
            from onnx import TensorProto, helper, numpy_helper
        except ImportError:
            from sc_neurocore.exceptions import SCDependencyError

            raise SCDependencyError(
                "ONNX protobuf export requires onnx: pip install sc-neurocore[full]"
            )

        records = _layer_records(layers)
        nodes: list[Any] = []
        initializers: list[Any] = []
        prev = "input_0"

        for i, record in enumerate(records):
            # The place of an input tells what it is, and "" stands for one that is left out.
            inputs = [prev]
            for key in ("weights", "bias", "recurrent_weights"):
                name = f"{record.name}_{key}" if key in record.arrays else ""
                inputs.append(name)
                if name:
                    tensor = np.asarray(record.arrays[key], dtype=np.float32)
                    initializers.append(numpy_helper.from_array(tensor, name=name))
            while not inputs[-1]:
                inputs.pop()

            prev = f"output_{i}"
            nodes.append(
                helper.make_node(
                    record.op_type,
                    inputs=inputs,
                    outputs=[prev],
                    name=record.name,
                    domain=_CUSTOM_DOMAIN,
                    **record.attributes,
                )
            )

        input_vi = helper.make_tensor_value_info(
            "input_0", TensorProto.FLOAT, ["batch", records[0].n_inputs]
        )
        output_vi = helper.make_tensor_value_info(
            prev, TensorProto.FLOAT, ["batch", records[-1].n_neurons]
        )

        graph = helper.make_graph(
            nodes,
            "sc_neurocore_graph",
            [input_vi],
            [output_vi],
            initializer=initializers,
        )

        opset_imports = [
            helper.make_opsetid("", 17),
            helper.make_opsetid(_CUSTOM_DOMAIN, _OPSET_VERSION),
        ]

        model = helper.make_model(graph, opset_imports=opset_imports)
        model.producer_name = "sc-neurocore"
        model.producer_version = VERSION
        model.ir_version = 8

        onnx.save(model, filename)
        logger.info("Exported ONNX protobuf to %s", filename)

    # ── legacy JSON path ─────────────────────────────────────────

    @staticmethod
    def _export_json(layers: list[Any], filename: str) -> None:
        records = _layer_records(layers)
        nodes: list[dict[str, Any]] = []
        try:
            for i, record in enumerate(records):
                attributes: dict[str, Any] = {**record.attributes, "has_weights": True}
                for key, array in record.arrays.items():
                    sidecar = f"{filename}_layer_{i}_{key}.npy"
                    np.save(sidecar, array)
                    attributes[f"{key}_file"] = os.path.basename(sidecar)
                nodes.append(
                    {
                        "op_type": record.op_type,
                        "name": record.name,
                        "input": [f"output_{i - 1}" if i else "input_0"],
                        "output": [f"output_{i}"],
                        "attributes": attributes,
                    }
                )
            graph = {
                "producer_name": "sc-neurocore",
                "producer_version": VERSION,
                "nodes": nodes,
                "inputs": [
                    {
                        "name": "input_0",
                        "type": "tensor(float)",
                        "shape": ["batch", records[0].n_inputs],
                    }
                ],
                "outputs": [
                    {
                        "name": f"output_{len(records) - 1}",
                        "type": "tensor(float)",
                        "shape": ["batch", records[-1].n_neurons],
                    }
                ],
            }
            text = json.dumps(graph, indent=4, allow_nan=False)
            with open(filename, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError as exc:
            logger.error("Failed to export ONNX schema to %s: %s", filename, exc)
            raise

        logger.info("Exported ONNX-schema JSON to %s", filename)

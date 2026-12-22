# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Export of trained weights for bitstream inference

"""Turn trained weights into the values of bitstreams.

A bitstream carries a value in [0, 1], or in [-1, 1] when its bits count as -1 and 1. Each
layer is scaled on its own, and the export holds what restores the trained weight:

- unipolar: ``trained = weight * weight_scale + weight_offset``;
- bipolar: ``trained = weight * weight_scale``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class SCWeightNoiseModel:
    """Deterministic export-time noise model for SC weight probabilities.

    Parameters
    ----------
    mode : str
        ``"binomial"`` replaces a probability by the share of ones in a bitstream drawn
        with it, ``"gaussian"`` adds normal noise, ``"none"`` changes nothing.
    bitstream_length : int
        Bits drawn for each weight in the binomial mode.
    seed : int
        Seed of the first layer; the next layers take the following numbers.
    sigma : float
        Standard deviation of the normal noise on a probability.

    Raises
    ------
    ValueError
        If the mode is unknown, the length is not positive, or ``sigma`` is negative or
        not finite.
    """

    mode: str = "binomial"
    bitstream_length: int = 256
    seed: int = 0
    sigma: float = 0.0

    def __post_init__(self) -> None:
        """Refuse an unknown mode, a non-positive bitstream length or an unusable sigma."""
        if self.mode not in {"none", "binomial", "gaussian"}:
            raise ValueError(f"unsupported SC weight noise mode: {self.mode}")
        if self.bitstream_length <= 0:
            raise ValueError("bitstream_length must be positive")
        if not 0.0 <= self.sigma < math.inf:
            raise ValueError("sigma must be non-negative and finite")

    def metadata(self) -> dict[str, Any]:
        """Return the noise model as a plain dictionary for export metadata."""
        return {
            "mode": self.mode,
            "bitstream_length": self.bitstream_length,
            "seed": self.seed,
            "sigma": self.sigma,
        }


SCWeightNoiseSpec = SCWeightNoiseModel | str | Mapping[str, Any] | None


def _noise_model(spec: SCWeightNoiseSpec) -> SCWeightNoiseModel | None:
    if spec is None or isinstance(spec, SCWeightNoiseModel):
        return spec
    if isinstance(spec, str):
        return SCWeightNoiseModel(mode=spec)
    return SCWeightNoiseModel(**dict(spec))


def _with_noise(
    probabilities: torch.Tensor, model: SCWeightNoiseModel, layer_index: int
) -> torch.Tensor:
    generator = torch.Generator(device=probabilities.device)
    generator.manual_seed(model.seed + layer_index)
    if model.mode == "binomial":
        draws = torch.rand(
            (*probabilities.shape, model.bitstream_length),
            generator=generator,
            device=probabilities.device,
            dtype=probabilities.dtype,
        )
        return (draws < probabilities.unsqueeze(-1)).to(probabilities.dtype).mean(dim=-1)
    noise = torch.randn(
        probabilities.shape,
        generator=generator,
        device=probabilities.device,
        dtype=probabilities.dtype,
    )
    return (probabilities + noise * model.sigma).clamp(0.0, 1.0)


def export_sc_layers(
    layers: Iterable[tuple[torch.Tensor, torch.Tensor | None]],
    include_bias: bool = True,
    noise_model: SCWeightNoiseSpec = None,
    encoding: str = "unipolar",
) -> list[dict[str, Any]]:
    """Export the weights of trained layers as the values of bitstreams.

    Parameters
    ----------
    layers : iterable of (Tensor, Tensor or None)
        Weight matrix and bias of each layer.
    include_bias : bool
        Export the bias of the layers that have one.
    noise_model : SCWeightNoiseModel, str, mapping or None
        Noise on the exported weights: a model, the name of its mode or its settings.
    encoding : {"unipolar", "bipolar"}
        ``"unipolar"`` maps the range of a layer's weights to [0, 1], for AND gates;
        ``"bipolar"`` divides by the largest magnitude and keeps the signs, for XNOR
        gates.

    Returns
    -------
    list of dict
        One dictionary for each layer with ``weight``, ``encoding`` and ``weight_scale``,
        with the unipolar encoding also ``weight_offset``, and ``noise_model`` and
        ``bias`` where they apply. The unipolar bias is the trained one; the bipolar bias
        is divided by ``weight_scale`` like the weights.

    Raises
    ------
    ValueError
        If the encoding or the noise model is unknown, or if the weights of a layer, their
        range or an exported bias are not finite.
    """
    if encoding not in {"unipolar", "bipolar"}:
        raise ValueError("encoding must be 'unipolar' or 'bipolar'")
    model = _noise_model(noise_model)
    exported: list[dict[str, Any]] = []
    for index, (trained, trained_bias) in enumerate(layers):
        weight = trained.detach()
        offset = torch.zeros_like(weight[0, 0]) if encoding == "bipolar" else weight.min()
        scale = (weight - offset).abs().max()
        if not torch.isfinite(scale):
            raise ValueError(f"layer {index}: the weights or their range are not finite")
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        weight = (weight - offset) / scale
        if model is not None and model.mode != "none":
            if encoding == "bipolar":
                weight = 2.0 * _with_noise((weight + 1.0) / 2.0, model, index) - 1.0
            else:
                weight = _with_noise(weight, model, index)
        entry: dict[str, Any] = {"weight": weight, "encoding": encoding, "weight_scale": scale}
        if encoding == "unipolar":
            entry["weight_offset"] = offset
        if model is not None:
            entry["noise_model"] = model.metadata()
        if include_bias and trained_bias is not None:
            bias = trained_bias.detach().clone()
            if not torch.isfinite(bias).all():
                raise ValueError(f"layer {index}: the bias is not finite")
            entry["bias"] = bias / scale if encoding == "bipolar" else bias
        exported.append(entry)
    return exported

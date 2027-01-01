# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN training utilities

"""SNN training utilities: spike monitors, reset, population readout."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn


def reset_states(monitors: list[Any] | None = None) -> None:
    """Clear SpikeMonitor recorded data.

    Parameters
    ----------
    monitors : list[Any] | None, default=None
        The monitors to clear.
        Monitors to reset. If None, does nothing.

    Note: this does NOT reset membrane voltages or adaptation variables.
    To reset neuron state, re-initialize the model or call forward()
    with fresh zero-initialized hidden states. To reset a single
    monitor, call ``monitor.reset()`` directly.
    """
    if monitors is None:
        return
    for mon in monitors:
        if hasattr(mon, "reset"):
            mon.reset()


class SpikeMonitor:
    """Record the spikes of every spiking cell of a model during forward passes.

    A spiking cell is a module with a ``surrogate_fn``, for example those of
    ``SpikingNet`` and ``ConvSpikingNet``. Each of its calls adds one time step: the
    returned tensor, or the first one of a returned tuple.

    Parameters
    ----------
    model : nn.Module
        Model whose cells are observed until :meth:`remove`.

    Examples
    --------
    >>> import torch
    >>> from sc_neurocore.training import SpikingNet
    >>> model = SpikingNet(n_input=4, n_hidden=8, n_output=2, n_layers=1)
    >>> monitor = SpikeMonitor(model)
    >>> spike_counts, membrane = model(torch.ones(5, 3, 4))
    >>> monitor.layer_names
    ['lifs.0', 'lifs.1']
    >>> monitor.get("lifs.0").shape
    torch.Size([5, 3, 8])
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._hooks: list[Any] = []
        self._records: dict[str, list[torch.Tensor]] = {}
        self._attach()

    def _attach(self) -> None:
        for name, module in self.model.named_modules():
            if hasattr(module, "surrogate_fn"):  # LIF-like cell
                self._records[name] = []
                hook = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(hook)

    def _make_hook(self, name: str) -> Callable[..., None]:
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            spikes = output[0] if isinstance(output, tuple) and output else output
            if isinstance(spikes, torch.Tensor):
                self._records[name].append(spikes.detach())

        return hook

    def get(self, name: str) -> torch.Tensor | None:
        """Return the recorded spikes of a cell.

        Parameters
        ----------
        name : str
            One of :attr:`layer_names`.

        Returns
        -------
        torch.Tensor | None
            Shape ``(T, *shape)`` over all calls since the last :meth:`reset`, which
            must have had one batch size. None if nothing is recorded under the name.
        """
        if name in self._records and self._records[name]:
            return torch.stack(self._records[name])
        return None

    @property
    def layer_names(self) -> list[str]:
        """Return names of modules that currently have spike hooks attached."""
        return list(self._records.keys())

    def reset(self) -> None:
        """Clear recorded spike tensors while keeping hooks attached."""
        for v in self._records.values():
            v.clear()

    def remove(self) -> None:
        """Remove forward hooks and clear all recorded spike tensors."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._records.clear()


def model_info(model: nn.Module) -> dict[str, Any]:
    """Summarise the parameters and the spiking cells of a model.

    Parameters
    ----------
    model : nn.Module
        Any module; cells are the submodules with a ``surrogate_fn``.

    Returns
    -------
    dict[str, Any]
        ``total_params``, ``trainable_params`` and ``spiking_cells`` as counts,
        ``cell_types`` as sorted class names and ``learnable_dynamics`` as the names of
        the trained leak and threshold parameters.
    """
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cell_types = set()
    n_lif_cells = 0
    for m in model.modules():
        if hasattr(m, "surrogate_fn"):
            cell_types.add(type(m).__name__)
            n_lif_cells += 1

    learnable_dynamics = []
    for name, _p in model.named_parameters():
        if "beta_logit" in name or "threshold_log" in name:
            learnable_dynamics.append(name)

    return {
        "total_params": n_params,
        "trainable_params": n_trainable,
        "spiking_cells": n_lif_cells,
        "cell_types": sorted(cell_types),
        "learnable_dynamics": learnable_dynamics,
    }


def population_decode(
    spike_counts: torch.Tensor,
    preferred_values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode spike counts with a population-vector weighted average.

    Instead of argmax, computes a weighted average of preferred values
    based on spike counts. More informative than winner-take-all.

    Parameters
    ----------
    spike_counts : torch.Tensor
        Shape (batch, n_neurons). Spike counts per neuron.
    preferred_values : torch.Tensor | None, default=None
        Shape (n_neurons,) or (n_neurons, d). If None, uses neuron indices.

    Returns
    -------
    torch.Tensor
        Decoded values, shape (batch,) or (batch, d). A sample without spikes has no
        decoded value: it is NaN and sends no gradient back.

    Raises
    ------
    ValueError
        If the counts are not two-dimensional or the preferred values do not name one
        value or vector for each neuron.
    """
    if spike_counts.dim() != 2:
        raise ValueError(
            f"spike_counts must have the shape (batch, n_neurons), got {tuple(spike_counts.shape)}"
        )
    n_neurons = spike_counts.shape[1]
    if preferred_values is None:
        preferred_values = torch.arange(n_neurons, device=spike_counts.device)
    if preferred_values.dim() not in (1, 2) or preferred_values.shape[0] != n_neurons:
        raise ValueError(
            f"preferred_values must have {n_neurons} rows, one for each neuron, "
            f"got the shape {tuple(preferred_values.shape)}"
        )

    counts = spike_counts.to(torch.promote_types(spike_counts.dtype, torch.float32))
    dtype = torch.promote_types(counts.dtype, preferred_values.dtype)
    total = counts.sum(dim=1, keepdim=True)
    silent = total == 0
    weights = (counts / total.masked_fill(silent, 1.0)).to(dtype)
    decoded = weights @ preferred_values.to(dtype)
    return decoded.masked_fill(silent if decoded.dim() == 2 else silent[:, 0], math.nan)

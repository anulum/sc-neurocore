# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Loss functions for SNN training

"""Loss functions for SNN training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def spike_count_loss(spike_counts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Take the cross-entropy with the spike counts as logits.

    Parameters
    ----------
    spike_counts : torch.Tensor
        Floating-point counts, shape ``(batch, n_classes)``.
    targets : torch.Tensor
        Class of each sample, shape ``(batch,)``.

    Returns
    -------
    torch.Tensor
        Mean over the batch.

    Notes
    -----
    Bohte (2011) trains spiking networks by error back-propagation with a quadratic
    error measure. This function takes the cross-entropy instead.
    """
    return F.cross_entropy(spike_counts, targets)


def membrane_loss(membrane_acc: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Take the cross-entropy with the accumulated membrane potentials as logits.

    Parameters
    ----------
    membrane_acc : torch.Tensor
        Potentials summed over time, shape ``(batch, n_classes)``.
    targets : torch.Tensor
        Class of each sample, shape ``(batch,)``.

    Returns
    -------
    torch.Tensor
        Mean over the batch.
    """
    return F.cross_entropy(membrane_acc, targets)


def _rates(spike_counts: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    if n_timesteps < 1:
        raise ValueError(f"n_timesteps must be at least 1, got {n_timesteps}")
    return spike_counts / n_timesteps


def spike_rate_loss(
    spike_counts: torch.Tensor,
    targets: torch.Tensor,
    n_timesteps: int,
    target_rate: float = 0.8,
) -> torch.Tensor:
    """Take the mean-square distance of the spike rates from a target pattern.

    The class of the sample should fire at ``target_rate``. The other classes share the
    rest of 1 evenly.

    Parameters
    ----------
    spike_counts : torch.Tensor
        Counts over the window, shape ``(batch, n_classes)``.
    targets : torch.Tensor
        Class of each sample, shape ``(batch,)``.
    n_timesteps : int
        Length of the window, at least 1.
    target_rate : float, default=0.8
        Spikes per step of the right class, from 0 to 1.

    Returns
    -------
    torch.Tensor
        Mean over all samples and classes.

    Raises
    ------
    ValueError
        If ``n_timesteps`` or ``target_rate`` is out of its domain.
    """
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate must lie in [0, 1], got {target_rate}")
    rates = _rates(spike_counts, n_timesteps)
    n_classes = rates.shape[1]
    bg_rate = (1.0 - target_rate) / max(n_classes - 1, 1)
    target_rates = torch.full_like(rates, bg_rate)
    target_rates.scatter_(1, targets.unsqueeze(1), target_rate)
    return F.mse_loss(rates, target_rates)


def spike_l1_loss(spike_counts: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    """Penalise the mean magnitude of the spike rates, which favours sparse firing.

    Parameters
    ----------
    spike_counts : torch.Tensor
        Counts over the window, any shape.
    n_timesteps : int
        Length of the window, at least 1.

    Returns
    -------
    torch.Tensor
        Mean over all counts.

    Raises
    ------
    ValueError
        If ``n_timesteps`` is below 1.
    """
    return _rates(spike_counts, n_timesteps).abs().mean()


def spike_l2_loss(spike_counts: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    """Penalise the mean square of the spike rates, which weighs busy neurons most.

    Parameters
    ----------
    spike_counts : torch.Tensor
        Counts over the window, any shape.
    n_timesteps : int
        Length of the window, at least 1.

    Returns
    -------
    torch.Tensor
        Mean over all counts.

    Raises
    ------
    ValueError
        If ``n_timesteps`` is below 1.
    """
    return _rates(spike_counts, n_timesteps).square().mean()

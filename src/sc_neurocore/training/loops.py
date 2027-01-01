# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Training and evaluation loops for SNN models

"""Training and evaluation loops for SNN models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from typing import Any
import warnings

import torch
from torch.utils.data import DataLoader

from .losses import spike_count_loss


_CUDA_ARCHITECTURE = re.compile(r"sm_(\d+)(\d)")


def build_has_kernels(architecture: str, build: Sequence[str]) -> bool:
    """Return whether a build of PyTorch has kernels for a graphics card.

    Kernels for a CUDA compute capability run on every card of the same major version
    and of an equal or higher minor version. Kernels for an AMD card run on the
    architecture for which they were made only.

    Parameters
    ----------
    architecture : str
        Architecture of the card, for example ``sm_61`` or ``gfx1030``.
    build : Sequence[str]
        Architectures of the build, as ``torch.cuda.get_arch_list()`` names them.

    Returns
    -------
    bool
        Whether a computation on the card can start.
    """
    card = _CUDA_ARCHITECTURE.fullmatch(architecture)
    if card is None:
        return architecture in build
    kernels = [found for name in build if (found := _CUDA_ARCHITECTURE.fullmatch(name))]
    return any(found[1] == card[1] and found[2] <= card[2] for found in kernels)


def _device_usable(device: torch.device) -> bool:
    """Return whether the device has kernels, computes a sum and gives it back.

    The architecture is compared first: with ROCm, a sum on a card without kernels does
    not raise an error but ends the process.
    """
    try:
        with warnings.catch_warnings():
            # PyTorch warns of a card for which its build has no kernels.
            warnings.simplefilter("ignore")
            card = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
            served = card is None or build_has_kernels(
                card.gcnArchName.split(":")[0]
                if torch.version.hip
                else f"sm_{card.major}{card.minor}",
                torch.cuda.get_arch_list(),
            )
            return served and torch.ones(1, device=device).add(1).item() == 2
    except (AssertionError, RuntimeError):
        return False


def auto_device() -> torch.device:
    """Select the first device that computes: the CUDA devices in order, MPS, the CPU.

    A graphics card for which the installed build of PyTorch has no kernels is passed
    over without a warning. Every other device is tried with a small sum.

    Returns
    -------
    torch.device
        The device, with its index for CUDA.

    Notes
    -----
    A build of PyTorch for ROCm calls its devices CUDA devices too.
    """
    cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    names = [*(f"cuda:{index}" for index in range(cards)), "mps", "cpu"]
    return next(device for device in map(torch.device, names) if _device_usable(device))


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    n_timesteps: int,
    loss_fn: Callable[..., torch.Tensor],
    device: str | torch.device,
    flatten_input: bool,
    after_batch: Callable[[torch.Tensor], None],
) -> tuple[float, float]:
    """Return mean loss and accuracy over all samples; ``after_batch`` gets each loss."""
    if n_timesteps < 1:
        raise ValueError(f"n_timesteps must be at least 1, got {n_timesteps}")
    total_loss = 0.0
    correct = 0
    total = 0

    for data, targets in loader:
        data, targets = data.to(device), targets.to(device)
        if not torch.isfinite(data).all():
            raise ValueError("the loader gave a sample with NaN or infinity")
        if flatten_input:
            data = data.reshape(data.shape[0], -1)
        # Prepend time dimension: (batch, ...) -> (T, batch, ...)
        spike_counts, _ = model(data.expand(n_timesteps, *data.shape))
        loss = loss_fn(spike_counts, targets)
        after_batch(loss)

        total_loss += loss.item() * targets.shape[0]
        correct += int((spike_counts.argmax(dim=1) == targets).sum().item())
        total += targets.shape[0]

    if total == 0:
        raise ValueError("the loader gave no sample")
    return total_loss / total, correct / total


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    n_timesteps: int,
    loss_fn: Callable[..., torch.Tensor] = spike_count_loss,
    device: str | torch.device = "cpu",
    max_grad_norm: float | None = None,
    flatten_input: bool = True,
) -> tuple[float, float]:
    """Train a network with every batch of a loader once.

    Parameters
    ----------
    model : torch.nn.Module
        Network that takes ``(n_timesteps, batch, ...)`` and returns spike counts of shape
        ``(batch, n_classes)`` and a second value, which is not used. It is set to training
        mode and must be on ``device``.
    loader : DataLoader[Any]
        Batches of samples and classes.
    optimizer : torch.optim.Optimizer
        Optimiser of the parameters of ``model``.
    n_timesteps : int
        Number of time steps for which each sample is presented.
    loss_fn : Callable[..., torch.Tensor], default=spike_count_loss
        Function of spike counts and classes that returns the mean loss of the batch.
    device : str | torch.device, default="cpu"
        Device to which each batch is moved.
    max_grad_norm : float | None, default=None
        Largest norm of all gradients together; they are not clipped if not given.
    flatten_input : bool, default=True
        Whether each sample becomes a vector. A convolutional network needs ``False``.

    Returns
    -------
    tuple[float, float]
        Mean loss and share of correct classes over all samples. Each batch is judged
        before its own update.

    Raises
    ------
    ValueError
        If ``n_timesteps`` is below one, a sample is not finite or the loader is empty.
    """

    def _update(loss: torch.Tensor) -> None:
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    model.train()
    return _run_epoch(model, loader, n_timesteps, loss_fn, device, flatten_input, _update)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    n_timesteps: int,
    loss_fn: Callable[..., torch.Tensor] = spike_count_loss,
    device: str | torch.device = "cpu",
    flatten_input: bool = True,
) -> tuple[float, float]:
    """Measure a network on every batch of a loader, without gradients.

    Parameters
    ----------
    model : torch.nn.Module
        Network as for :func:`train_epoch`. It is set to evaluation mode and stays in it.
    loader : DataLoader[Any]
        Batches of samples and classes.
    n_timesteps : int
        Number of time steps for which each sample is presented.
    loss_fn : Callable[..., torch.Tensor], default=spike_count_loss
        Function of spike counts and classes that returns the mean loss of the batch.
    device : str | torch.device, default="cpu"
        Device to which each batch is moved.
    flatten_input : bool, default=True
        Whether each sample becomes a vector. A convolutional network needs ``False``.

    Returns
    -------
    tuple[float, float]
        Mean loss and share of correct classes over all samples.

    Raises
    ------
    ValueError
        If ``n_timesteps`` is below one, a sample is not finite or the loader is empty.
    """
    model.eval()
    return _run_epoch(model, loader, n_timesteps, loss_fn, device, flatten_input, lambda _: None)

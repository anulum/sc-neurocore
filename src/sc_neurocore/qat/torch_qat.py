# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PyTorch Quantization-Aware Training for SNNs

"""Quantisation-aware training of spiking networks in PyTorch.

Three feedforward networks with leaky integrate-and-fire cells train for hardware
that cannot hold their full weights:

- :class:`QuantizedLIFNet` rounds the weights to 2 to 24 bits at a step taken from
  the largest weight.
- :class:`LSQPACTLIFNet` learns the steps of the weights and the range of the input.
- :class:`SCAwareLIFNet` adds the noise that a weight has when a bitstream of finite
  length carries it.

The forward pass uses the weights of the hardware; the backward pass treats the
rounding and the noise as if they were not there (straight-through estimator). The
``export_…`` methods return what the forward pass used.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.nn as nn

from ..training.snn_modules import LIFCell, _hidden_layer_widths
from ..training.surrogate import atan_surrogate
from ._integer_grid import finite_copy, integer_bounds
from .lsq import LSQLinear
from .pact import PACTActivation


class _StraightThrough(torch.autograd.Function):
    """Use one tensor in the forward pass and give its gradient to another."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
        """Return the tensor that takes the place of ``x``."""
        return used.view_as(used)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Pass the gradient to ``x`` unchanged."""
        return grad_output, None


class _BipolarClamp(torch.autograd.Function):
    """Clamp to ``[-1, 1]`` with a gradient that can lead a value back into the range."""

    @staticmethod
    def forward(ctx: Any, w: torch.Tensor) -> torch.Tensor:
        """Return ``w`` limited to the values that a bipolar bitstream can carry."""
        ctx.save_for_backward(w)
        return w.clamp(-1.0, 1.0)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        """Drop only the gradients whose descent leads out of the range or farther away."""
        (w,) = ctx.saved_tensors
        outward = ((w >= 1.0) & (grad_output < 0.0)) | ((w <= -1.0) & (grad_output > 0.0))
        return grad_output.masked_fill(outward, 0.0)


def _symmetric_codes(x: torch.Tensor, n_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the codes of ``x``, as floats, and the step taken from its largest value."""
    largest = integer_bounds(n_bits)[1]
    scale = x.abs().max().clamp(min=1e-8) / largest
    return (x / scale).round().clamp(-largest, largest), scale


def ste_quantize(x: torch.Tensor, n_bits: int, symmetric: bool = True) -> torch.Tensor:
    """Round a tensor to an integer grid over its own range.

    A range smaller than ``1e-8`` gets the grid of ``1e-8``.

    Parameters
    ----------
    x : torch.Tensor
        Values to round, not empty.
    n_bits : int
        Bit width from 2 to 24.
    symmetric : bool, default=True
        ``True`` for ``2**n_bits - 1`` levels around zero up to the largest magnitude,
        ``False`` for ``2**n_bits`` levels from the smallest value to the largest.

    Returns
    -------
    torch.Tensor
        The rounded values. Their gradient goes to ``x`` unchanged.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24.
    """
    values = x.detach()
    if symmetric:
        codes, scale = _symmetric_codes(values, n_bits)
        rounded = codes * scale
    else:
        low = values.min()
        scale = (values.max() - low).clamp(min=1e-8) / integer_bounds(n_bits, unsigned=True)[1]
        rounded = ((values - low) / scale).round() * scale + low
    return cast(torch.Tensor, _StraightThrough.apply(x, rounded))


class QuantizedLinear(nn.Module):
    """Linear layer whose weights are rounded to a grid up to the largest weight.

    Parameters
    ----------
    in_features, out_features : int
        Layer dimensions.
    n_bits : int, default=8
        Weight bit width from 2 to 24.
    bias : bool, default=True
        Whether to include a full-precision bias.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24.
    """

    def __init__(
        self, in_features: int, out_features: int, n_bits: int = 8, bias: bool = True
    ) -> None:
        """Check the grid and draw the weights."""
        super().__init__()
        integer_bounds(n_bits)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.n_bits = n_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer with rounded weights.

        Parameters
        ----------
        x : torch.Tensor
            Input whose last axis has ``in_features`` values.

        Returns
        -------
        torch.Tensor
            The output of the layer.
        """
        w_q = ste_quantize(self.linear.weight, self.n_bits)
        return nn.functional.linear(x, w_q, self.linear.bias)

    def export_quantized(self) -> dict[str, Any]:
        """Export the integer weights.

        Returns
        -------
        dict[str, Any]
            ``weight_int`` in the smallest of ``int8``, ``int16`` and ``int32`` that holds
            the bit width, ``scale``, ``n_bits`` and, if the layer has one, a copy of its
            ``bias``. ``weight_int * scale`` are the weights of :meth:`forward`.

        Raises
        ------
        ValueError
            If a weight or a bias is not finite.
        """
        codes, scale = _symmetric_codes(finite_copy(self.linear.weight), self.n_bits)
        dtype = torch.int32 if self.n_bits > 16 else torch.int16 if self.n_bits > 8 else torch.int8
        result = {"weight_int": codes.to(dtype), "scale": scale.item(), "n_bits": self.n_bits}
        if self.linear.bias is not None:
            result["bias"] = finite_copy(self.linear.bias)
        return result


class SCAwareLinear(nn.Module):
    """Linear layer whose weights carry the noise of a finite bitstream while it trains.

    A bipolar bitstream of ``L`` bits carries the weight ``w`` as the probability
    ``(w + 1) / 2`` of a one. The value read back is ``w`` on average, with a standard
    deviation of ``sqrt((1 - w**2) / L)``. Training mode adds normal noise of that size to
    each weight; evaluation mode uses the weights themselves. Both limit them to
    ``[-1, 1]``.

    The noise is a sample and takes no part in the gradient. A weight outside the range
    keeps the gradient that leads it back.

    Parameters
    ----------
    in_features, out_features : int
        Layer dimensions.
    bitstream_length : int, default=256
        Bits of the stream that carries a weight.
    bias : bool, default=True
        Whether to include a full-precision bias, which carries no noise.

    Raises
    ------
    ValueError
        If the bitstream has no bits.
    """

    def __init__(
        self, in_features: int, out_features: int, bitstream_length: int = 256, bias: bool = True
    ) -> None:
        """Draw the weights and limit them to the bipolar range."""
        super().__init__()
        if bitstream_length < 1:
            raise ValueError(f"bitstream_length must be at least 1, got {bitstream_length}")
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.bitstream_length = bitstream_length
        with torch.no_grad():
            self.linear.weight.clamp_(-1.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer, with fresh noise on the weights in training mode.

        Parameters
        ----------
        x : torch.Tensor
            Input whose last axis has ``in_features`` values.

        Returns
        -------
        torch.Tensor
            The output of the layer.
        """
        w = cast(torch.Tensor, _BipolarClamp.apply(self.linear.weight))
        if self.training:
            deviation = ((1.0 - w.detach() ** 2) / self.bitstream_length).sqrt()
            w = w + torch.randn_like(deviation) * deviation
        return nn.functional.linear(x, w, self.linear.bias)


_Layer = QuantizedLinear | SCAwareLinear | LSQLinear


class _FeedforwardLIF(nn.Module):
    """Linear layers of one kind, each followed by leaky integrate-and-fire cells.

    The public networks name :class:`torch.nn.Module` beside this class, because it is their base
    in the released interface.
    """

    def __init__(
        self,
        sizes: Sequence[int],
        make_layer: Callable[[int, int], _Layer],
        beta: float,
        surrogate_fn: Callable[..., torch.Tensor],
    ) -> None:
        super().__init__()
        self.n_output = sizes[-1]
        self.linears = nn.ModuleList(map(make_layer, sizes[:-1], sizes[1:]))
        self.lifs = nn.ModuleList(LIFCell(beta=beta, surrogate_fn=surrogate_fn) for _ in sizes[1:])

    @property
    def _layers(self) -> list[_Layer]:
        return [cast(_Layer, layer) for layer in self.linears]

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input of the first layer for one time step."""
        return x

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the network over all time steps.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(time, batch, n_input)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Spike count and summed membrane potential of each output, both of shape
            ``(batch, n_output)``.
        """
        v = [torch.zeros(x.shape[1], n.linear.out_features, device=x.device) for n in self._layers]
        spike_sum = torch.zeros(x.shape[1], self.n_output, device=x.device)
        mem_sum = torch.zeros_like(spike_sum)
        for step in x:
            h = self._encode(step)
            for i, (layer, cell) in enumerate(zip(self._layers, self.lifs, strict=True)):
                h, v[i] = cell(layer(h), v[i])
            spike_sum = spike_sum + h
            mem_sum = mem_sum + v[-1]
        return spike_sum, mem_sum


class QuantizedLIFNet(_FeedforwardLIF, nn.Module):
    """Feedforward spiking network whose weights are rounded while it trains.

    It takes the widths of :class:`~sc_neurocore.training.SpikingNet` and returns the same
    readout.

    Parameters
    ----------
    n_input : int
        Input feature count.
    n_hidden : int | Sequence[int]
        One width for every hidden layer, or the widths themselves.
    n_output : int
        Output class count.
    n_layers : int, default=2
        Hidden layer count when ``n_hidden`` is a single width.
    n_bits : int, default=8
        Weight bit width from 2 to 24.
    beta : float, default=0.9
        Membrane decay of every cell.
    surrogate_fn : Callable[..., torch.Tensor], default=atan_surrogate
        Surrogate gradient of every cell.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24, or if the widths are not those of a network.

    Examples
    --------
    >>> net = QuantizedLIFNet(784, 128, 10, n_bits=4)
    >>> x = torch.randn(25, 32, 784)  # (T, batch, features)
    >>> spikes, mem = net(x)
    >>> spikes.shape
    torch.Size([32, 10])
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int | Sequence[int],
        n_output: int,
        n_layers: int = 2,
        n_bits: int = 8,
        beta: float = 0.9,
        surrogate_fn: Callable[..., torch.Tensor] = atan_surrogate,
    ) -> None:
        """Build the layers and their cells."""
        super().__init__(
            [n_input, *_hidden_layer_widths(n_hidden, n_layers), n_output],
            lambda width, outputs: QuantizedLinear(width, outputs, n_bits=n_bits),
            beta,
            surrogate_fn,
        )
        self.n_bits = n_bits

    def export_quantized(self) -> list[dict[str, Any]]:
        """Export the integer weights of all layers.

        Returns
        -------
        list[dict[str, Any]]
            The result of :meth:`QuantizedLinear.export_quantized` for each layer.

        Raises
        ------
        ValueError
            If a weight or a bias is not finite.
        """
        return [cast(QuantizedLinear, layer).export_quantized() for layer in self.linears]

    def effective_bits(self) -> float:
        """Return the mean number of bits of a weight, for reports.

        Returns
        -------
        float
            The bit width of the network, since all its layers share one.
        """
        return float(self.n_bits)


class SCAwareLIFNet(_FeedforwardLIF, nn.Module):
    """Feedforward spiking network that trains with the noise of bitstream weights.

    The weights lie in ``[-1, 1]``, the range of a bipolar bitstream, and carry the noise
    described in :class:`SCAwareLinear` in training mode.

    Parameters
    ----------
    n_input : int
        Input feature count.
    n_hidden : int | Sequence[int]
        One width for every hidden layer, or the widths themselves.
    n_output : int
        Output class count.
    n_layers : int, default=2
        Hidden layer count when ``n_hidden`` is a single width.
    bitstream_length : int, default=256
        Bits of the stream that carries a weight.
    beta : float, default=0.9
        Membrane decay of every cell.
    surrogate_fn : Callable[..., torch.Tensor], default=atan_surrogate
        Surrogate gradient of every cell.

    Raises
    ------
    ValueError
        If the bitstream has no bits, or if the widths are not those of a network.

    Examples
    --------
    >>> net = SCAwareLIFNet(784, 128, 10, bitstream_length=256)
    >>> x = torch.randn(25, 32, 784)
    >>> spikes, mem = net(x)
    >>> spikes.shape
    torch.Size([32, 10])
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int | Sequence[int],
        n_output: int,
        n_layers: int = 2,
        bitstream_length: int = 256,
        beta: float = 0.9,
        surrogate_fn: Callable[..., torch.Tensor] = atan_surrogate,
    ) -> None:
        """Build the layers and their cells."""
        super().__init__(
            [n_input, *_hidden_layer_widths(n_hidden, n_layers), n_output],
            lambda width, outputs: SCAwareLinear(width, outputs, bitstream_length),
            beta,
            surrogate_fn,
        )
        self.bitstream_length = bitstream_length

    def export_bipolar_weights(self) -> list[dict[str, Any]]:
        """Export the weights that a bipolar bitstream can carry.

        Returns
        -------
        list[dict[str, Any]]
            For each layer ``weight``, limited to ``[-1, 1]``, and ``bias``, both as NumPy
            arrays that further training does not change.

        Raises
        ------
        ValueError
            If a weight or a bias is not finite.
        """
        return [
            {
                "weight": finite_copy(layer.linear.weight).clamp(-1.0, 1.0).cpu().numpy(),
                "bias": finite_copy(layer.linear.bias).cpu().numpy(),
            }
            for layer in self._layers
        ]


class LSQPACTLIFNet(_FeedforwardLIF, nn.Module):
    """Feedforward SNN with LSQ weights and a PACT-quantised analogue input.

    Combines the learned-step per-channel weight quantiser
    (:class:`~sc_neurocore.qat.lsq.LSQLinear`) with the parameterised-clipping
    activation quantiser (:class:`~sc_neurocore.qat.pact.PACTActivation`): the
    continuous input current is clipped and quantised by a learned bound before
    the first layer, and every dense layer's weights carry an independently
    learned per-output-neuron step size. Inter-layer signals are binary spikes,
    so only the input needs activation quantisation. The clip starts at zero:
    a negative input current is cut off.

    Parameters
    ----------
    n_input : int
        Input feature count.
    n_hidden : int | Sequence[int]
        One width for every hidden layer, or the widths themselves.
    n_output : int
        Output class count.
    n_layers : int, default=2
        Hidden layer count when ``n_hidden`` is a single width.
    weight_bits : int, default=4
        Bit width of the LSQ weight quantiser, from 2 to 24.
    act_bits : int, default=4
        Bit width of the PACT input-activation quantiser, from 2 to 24.
    beta : float, default=0.9
        LIF membrane decay.
    surrogate_fn : Callable[..., torch.Tensor], default=atan_surrogate
        Surrogate-gradient spike function.
    per_channel : bool, default=True
        Learn a per-output-neuron weight step (default) or a single scalar step.

    Raises
    ------
    ValueError
        If a bit width is outside 2 to 24, or if the widths are not those of a network.

    Examples
    --------
    >>> net = LSQPACTLIFNet(784, 128, 10, weight_bits=4, act_bits=4)
    >>> x = torch.randn(25, 32, 784)  # (T, batch, features)
    >>> spikes, mem = net(x)
    >>> spikes.shape
    torch.Size([32, 10])
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int | Sequence[int],
        n_output: int,
        n_layers: int = 2,
        weight_bits: int = 4,
        act_bits: int = 4,
        beta: float = 0.9,
        surrogate_fn: Callable[..., torch.Tensor] = atan_surrogate,
        per_channel: bool = True,
    ) -> None:
        """Build the input quantiser, the layers and their cells."""
        super().__init__(
            [n_input, *_hidden_layer_widths(n_hidden, n_layers), n_output],
            lambda width, outputs: LSQLinear(
                width, outputs, n_bits=weight_bits, per_channel=per_channel
            ),
            beta,
            surrogate_fn,
        )
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.input_quant = PACTActivation(n_bits=act_bits)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Clip the input current to the learned bound and quantise it."""
        return cast(torch.Tensor, self.input_quant(x))

    def export_quantized(self) -> dict[str, Any]:
        """Export LSQ integer weights per layer plus the PACT input scale.

        Returns
        -------
        dict[str, Any]
            ``layers`` (per-layer LSQ export dicts), ``input_scale`` (the PACT
            activation step), and ``act_bits``.

        Raises
        ------
        ValueError
            If a weight, a step, a bias or the bound of the input is not finite.
        """
        _, input_scale = self.input_quant.quantize(torch.zeros(1))
        return {
            "layers": [cast(LSQLinear, layer).export_quantized() for layer in self.linears],
            "input_scale": input_scale,
            "act_bits": self.act_bits,
        }

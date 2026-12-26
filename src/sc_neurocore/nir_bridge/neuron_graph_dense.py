# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Dense hardware lowering for NIR weight operators

"""Lower shape-known NIR convolution and pooling operators to dense matrices."""

from __future__ import annotations

from math import prod
from typing import Any

import numpy as np

from sc_neurocore._host_memory import host_memory_share
from sc_neurocore.nir_bridge.refusals import NirRefusal


class DenseRoom:
    """Count the weights that one network becomes, before they take memory.

    A convolution of a few numbers becomes a dense matrix of outputs times inputs, and
    every population that reads one weight node gets weights of its own. So each size is
    compared with a limit before the matrix exists.

    Parameters
    ----------
    limit : int | None
        Most weights that the matrices may hold together, and most that the connections
        may hold together. ``None`` takes what the memory of the host allows, for both.
    """

    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self.left = host_memory_share() // np.dtype(np.float32).itemsize if limit is None else limit

    def for_connections(self) -> DenseRoom:
        """Return the room for the weights of the connections, once the matrices exist.

        Returns
        -------
        DenseRoom
            A stated limit again in full; the memory of the host is what the matrices left.
        """
        return self if self._limit is None else DenseRoom(self._limit)

    def take(self, owner: str, shape: tuple[int, ...]) -> None:
        """Count a matrix, or refuse one that the network has no room for.

        Parameters
        ----------
        owner : str
            What becomes the matrix, as the refusal names it.
        shape : tuple[int, ...]
            Rows and columns of the matrix.

        Raises
        ------
        NirRefusal
            If the matrix holds more weights than are left.
        """
        # A matrix without columns takes no memory, but its rows are still walked.
        if prod(max(size, 1) for size in shape) > self.left:
            raise NirRefusal(
                f"{owner} becomes {' x '.join(map(str, shape))} weights, and this network may "
                f"hold {self.left} more"
            )
        self.left -= prod(shape)

    def zeros(self, node_name: str, outputs: int, inputs: int) -> np.ndarray[Any, Any]:
        """Return an empty matrix for a node, or refuse it as :meth:`take` does.

        Parameters
        ----------
        node_name : str
            Node that becomes the matrix.
        outputs : int
            Rows of the matrix.
        inputs : int
            Columns of the matrix.

        Returns
        -------
        np.ndarray[Any, Any]
            ``float32`` zeros of shape ``(outputs, inputs)``.
        """
        self.take(f"node {node_name!r}", (outputs, inputs))
        return np.zeros((outputs, inputs), dtype=np.float32)


def _meeting(start: int, kernel: int, dilation: int, length: int) -> tuple[slice, slice]:
    """Return the kernel positions that meet the input, and the input positions they read.

    The positions outside the input are never walked, whatever the kernel and the padding.

    Parameters
    ----------
    start : int
        Input position under the first kernel position; negative within the padding.
    kernel : int
        Number of kernel positions.
    dilation : int
        Distance of two neighbouring kernel positions in the input.
    length : int
        Number of input positions.

    Returns
    -------
    tuple[slice, slice]
        Two slices of the same length, which is zero where the kernel misses the input.
    """
    first = max(0, -(start // dilation))
    stop = max(first, min(kernel, (length - 1 - start) // dilation + 1))
    place = start + first * dilation
    return slice(first, stop), slice(place, place + (stop - first) * dilation, dilation)


def _group_channels(out_channel: int, outputs_per_group: int, inputs_per_group: int) -> slice:
    """Return the input channels that a convolution joins to one output channel."""
    first = out_channel // outputs_per_group * inputs_per_group
    return slice(first, first + inputs_per_group)


def _conv1d_to_dense_matrix(
    node: Any,
    node_name: str,
    room: DenseRoom,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Lower a shape-known NIR Conv1d node to an exact dense matrix."""
    weight = np.asarray(getattr(node, "weight", None), dtype=np.float32)
    if weight.ndim != 3:
        raise NirRefusal(f"Conv1d node {node_name!r} weight must have shape (C_out, C_in/group, K)")

    input_shape = getattr(node, "input_shape", None)
    if input_shape is None:
        raise NirRefusal(f"Conv1d node {node_name!r} requires input_shape for FPGA lowering")
    input_length = int(np.asarray(input_shape).reshape(-1)[0])
    if input_length <= 0:
        raise NirRefusal(f"Conv1d node {node_name!r} input_shape must be positive")

    stride = int(getattr(node, "stride", 1))
    padding = getattr(node, "padding", 0)
    if isinstance(padding, str):
        raise NirRefusal(f"Conv1d node {node_name!r} string padding requires explicit pre-lowering")
    padding = int(padding)
    dilation = int(getattr(node, "dilation", 1))
    groups = int(getattr(node, "groups", 1))
    if stride <= 0 or padding < 0 or dilation <= 0 or groups <= 0:
        raise NirRefusal(f"Conv1d node {node_name!r} has invalid stride/padding/dilation/groups")

    out_channels, in_channels_per_group, kernel_size = weight.shape
    if out_channels % groups != 0:
        raise NirRefusal(f"Conv1d node {node_name!r} output channels must be divisible by groups")
    in_channels = in_channels_per_group * groups
    output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    if output_length <= 0:
        raise NirRefusal(f"Conv1d node {node_name!r} output length is not positive")

    dense = room.zeros(node_name, out_channels * output_length, in_channels * input_length)
    cells = dense.reshape(out_channels, output_length, in_channels, input_length)
    for out_channel in range(out_channels):
        channels = _group_channels(out_channel, out_channels // groups, in_channels_per_group)
        for out_position in range(output_length):
            start = out_position * stride - padding
            samples, inputs = _meeting(start, kernel_size, dilation, input_length)
            cells[out_channel, out_position, channels, inputs] = weight[out_channel, :, samples]

    raw_bias = getattr(node, "bias", None)
    if raw_bias is None:
        bias = np.zeros(out_channels, dtype=np.float32)
    else:
        bias = np.asarray(raw_bias, dtype=np.float32).reshape(-1)
    if bias.size != out_channels:
        raise NirRefusal(f"Conv1d node {node_name!r} bias length must equal output channels")
    return dense, np.repeat(bias, output_length).astype(np.float32, copy=False)


def _conv2d_to_dense_matrix(
    node: Any,
    node_name: str,
    room: DenseRoom,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Lower a shape-known NIR Conv2d node to an exact dense matrix."""
    weight = np.asarray(getattr(node, "weight", None), dtype=np.float32)
    if weight.ndim != 4:
        raise NirRefusal(
            f"Conv2d node {node_name!r} weight must have shape (C_out, C_in/group, K_h, K_w)"
        )

    input_shape = getattr(node, "input_shape", None)
    if input_shape is None:
        raise NirRefusal(f"Conv2d node {node_name!r} requires input_shape for FPGA lowering")
    if len(input_shape) != 2:
        raise NirRefusal(f"Conv2d node {node_name!r} input_shape must be (height, width)")
    input_height, input_width = (int(value) for value in input_shape)
    if input_height <= 0 or input_width <= 0:
        raise NirRefusal(f"Conv2d node {node_name!r} input_shape must be positive")

    stride_height, stride_width = (int(value) for value in node.stride)
    pad_height, pad_width = node.padding
    if isinstance(pad_height, str) or isinstance(pad_width, str):
        raise NirRefusal(f"Conv2d node {node_name!r} string padding requires explicit pre-lowering")
    pad_height = int(pad_height)
    pad_width = int(pad_width)
    dilation_height, dilation_width = (int(value) for value in node.dilation)
    groups = int(node.groups)
    if (
        stride_height <= 0
        or stride_width <= 0
        or pad_height < 0
        or pad_width < 0
        or dilation_height <= 0
        or dilation_width <= 0
        or groups <= 0
    ):
        raise NirRefusal(f"Conv2d node {node_name!r} has invalid stride/padding/dilation/groups")

    out_channels, in_channels_per_group, kernel_height, kernel_width = weight.shape
    if out_channels % groups != 0:
        raise NirRefusal(f"Conv2d node {node_name!r} output channels must be divisible by groups")
    in_channels = in_channels_per_group * groups
    output_height = (
        input_height + 2 * pad_height - dilation_height * (kernel_height - 1) - 1
    ) // stride_height + 1
    output_width = (
        input_width + 2 * pad_width - dilation_width * (kernel_width - 1) - 1
    ) // stride_width + 1
    if output_height <= 0 or output_width <= 0:
        raise NirRefusal(f"Conv2d node {node_name!r} output shape is not positive")

    output_shape = getattr(node, "output_shape", None)
    if output_shape is not None:
        expected_output_shape = (out_channels, output_height, output_width)
        if tuple(int(value) for value in output_shape) != expected_output_shape:
            raise NirRefusal(
                f"Conv2d node {node_name!r} output_shape {output_shape} does not match "
                f"computed shape {expected_output_shape}"
            )

    dense = room.zeros(
        node_name,
        out_channels * output_height * output_width,
        in_channels * input_height * input_width,
    )
    cells = dense.reshape(
        out_channels, output_height, output_width, in_channels, input_height, input_width
    )
    for out_channel in range(out_channels):
        channels = _group_channels(out_channel, out_channels // groups, in_channels_per_group)
        for out_y in range(output_height):
            top = out_y * stride_height - pad_height
            lines, in_y = _meeting(top, kernel_height, dilation_height, input_height)
            for out_x in range(output_width):
                left = out_x * stride_width - pad_width
                samples, in_x = _meeting(left, kernel_width, dilation_width, input_width)
                cells[out_channel, out_y, out_x, channels, in_y, in_x] = weight[
                    out_channel, :, lines, samples
                ]

    raw_bias = getattr(node, "bias", None)
    if raw_bias is None:
        bias = np.zeros(out_channels, dtype=np.float32)
    else:
        bias = np.asarray(raw_bias, dtype=np.float32).reshape(-1)
    if bias.size != out_channels:
        raise NirRefusal(f"Conv2d node {node_name!r} bias length must equal output channels")
    return dense, np.repeat(bias, output_height * output_width).astype(np.float32, copy=False)


def _pool2d_to_dense_matrix(
    node: Any,
    node_name: str,
    room: DenseRoom,
) -> tuple[np.ndarray[Any, Any], None]:
    """Lower a shape-known NIR Pool2d node to an exact dense matrix."""
    class_name = type(node).__name__
    input_shape = getattr(node, "input_shape", None)
    output_shape = getattr(node, "output_shape", None)
    if input_shape is None or output_shape is None:
        primitive = class_name.removeprefix("SC").removesuffix("Node")
        raise NirRefusal(
            f"{primitive} node {node_name!r} requires input/output shape metadata for FPGA lowering"
        )
    if len(input_shape) != 3 or len(output_shape) != 3:
        raise NirRefusal(f"{class_name} {node_name!r} requires CHW input/output shape metadata")

    channels, input_height, input_width = (int(value) for value in input_shape)
    out_channels, output_height, output_width = (int(value) for value in output_shape)
    if channels <= 0 or input_height <= 0 or input_width <= 0:
        raise NirRefusal(f"{class_name} {node_name!r} has invalid input shape {input_shape}")
    if out_channels != channels or output_height <= 0 or output_width <= 0:
        raise NirRefusal(f"{class_name} {node_name!r} has invalid output shape {output_shape}")

    kernel_height, kernel_width = (int(value) for value in node.kernel_size)
    stride_height, stride_width = (int(value) for value in node.stride)
    pad_height, pad_width = (int(value) for value in node.padding)
    if (
        kernel_height <= 0
        or kernel_width <= 0
        or stride_height <= 0
        or stride_width <= 0
        or pad_height < 0
        or pad_width < 0
    ):
        raise NirRefusal(f"{class_name} {node_name!r} has invalid kernel/stride/padding")

    dense = room.zeros(
        node_name, channels * output_height * output_width, channels * input_height * input_width
    )
    coefficient = 1.0
    if class_name == "SCAvgPool2dNode":
        coefficient = 1.0 / float(kernel_height * kernel_width)

    cells = dense.reshape(
        channels, output_height, output_width, channels, input_height, input_width
    )
    for out_y in range(output_height):
        _, in_y = _meeting(out_y * stride_height - pad_height, kernel_height, 1, input_height)
        for out_x in range(output_width):
            _, in_x = _meeting(out_x * stride_width - pad_width, kernel_width, 1, input_width)
            for channel in range(channels):
                cells[channel, out_y, out_x, channel, in_y, in_x] = coefficient
    return dense, None


def _weight_matrix_and_bias(
    node: Any,
    node_name: str,
    room: DenseRoom,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
    """Return dense weight and bias arrays for a weight-carrying NIR node."""
    class_name = type(node).__name__
    if class_name == "SCConv1dNode":
        return _conv1d_to_dense_matrix(node, node_name, room)
    if class_name == "SCConv2dNode":
        return _conv2d_to_dense_matrix(node, node_name, room)
    if class_name in {"SCSumPool2dNode", "SCAvgPool2dNode"}:
        return _pool2d_to_dense_matrix(node, node_name, room)

    weight = getattr(node, "weight", None)
    bias = getattr(node, "bias", None)
    if weight is None:
        weight = getattr(node, "weights", None)
    if weight is None:
        raise NirRefusal(f"Weight node {node_name!r} does not expose weights")
    dense_weight = np.asarray(weight, dtype=np.float32)
    dense_bias = None if bias is None else np.asarray(bias, dtype=np.float32)
    return dense_weight, dense_bias

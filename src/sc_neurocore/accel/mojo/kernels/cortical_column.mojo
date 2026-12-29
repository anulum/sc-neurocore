# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo acceleration for network/cortical_column

# Build: mojo build --emit shared-lib --target-cpu x86-64-v3 -o libcortical_column.so cortical_column.mojo
#
# The products of the stacked delay matrices of the cortical column with the spikes
# that arrive, added to one output. A row takes its elements in the order of the
# matrices, as the Rust, Go and Julia kernels do. The rows are taken one after another:
# the standard library of Mojo 1.0 has no parallel loop.
#
# A pointer cannot be a parameter of an exported function. Every array, and every table
# of the addresses of arrays, therefore arrives as an address.

from std.memory import UnsafePointer


def _address(table: Int, index: Int) -> Int:
    return UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=table)[index]


@export
def py_parallel_csr_multi_spmv_add_c(
    n_blocks: Int32,
    n_rows: Int32,
    indptr_table: Int,
    indices_table: Int,
    data_table: Int,
    x_table: Int,
    x_lengths: Int,
    y_address: Int,
) -> Int32:
    """Add the products of all blocks to the output and return 0.

    A negative size or a NULL address, also one inside the tables, returns 1 and leaves the
    output as it was.
    """
    var blocks = Int(n_blocks)
    var rows = Int(n_rows)
    if blocks < 0 or rows < 0:
        return 1
    if blocks == 0 or rows == 0:
        return 0
    if (
        indptr_table == 0
        or indices_table == 0
        or data_table == 0
        or x_table == 0
        or x_lengths == 0
        or y_address == 0
    ):
        return 1
    var lengths = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=x_lengths)
    for block in range(blocks):
        var offsets = _address(indptr_table, block)
        var length = Int(lengths[block])
        if offsets == 0 or length < 0 or (length > 0 and _address(x_table, block) == 0):
            return 1
        var entries = Int(
            UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=offsets)[rows]
        )
        if entries < 0 or (
            entries > 0
            and (_address(indices_table, block) == 0 or _address(data_table, block) == 0)
        ):
            return 1
    var y = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=y_address)
    for row in range(rows):
        var total = Float64(0.0)
        for block in range(blocks):
            var indptr = UnsafePointer[Int32, MutAnyOrigin](
                unsafe_from_address=_address(indptr_table, block)
            )
            var indices = UnsafePointer[Int32, MutAnyOrigin](
                unsafe_from_address=_address(indices_table, block)
            )
            var data = UnsafePointer[Float64, MutAnyOrigin](
                unsafe_from_address=_address(data_table, block)
            )
            var x = UnsafePointer[Float64, MutAnyOrigin](
                unsafe_from_address=_address(x_table, block)
            )
            for element in range(Int(indptr[row]), Int(indptr[row + 1])):
                total += data[element] * x[Int(indices[element])]
        y[row] += total
    return 0

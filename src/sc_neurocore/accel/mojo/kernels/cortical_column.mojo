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
):
    var y = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=y_address)
    for row in range(Int(n_rows)):
        var total = Float64(0.0)
        for block in range(Int(n_blocks)):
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

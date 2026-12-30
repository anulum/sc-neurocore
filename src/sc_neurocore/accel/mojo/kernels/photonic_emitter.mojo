# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fail-closed photonic crosstalk C ABI
#
# Build:
#   mojo build --emit shared-lib -o libphotonic_emitter.so photonic_emitter.mojo
#
# The core index must exceed the positive cladding index. Any positive
# difference in binary64 is admitted. The caller owns the input and output
# buffers. Supply three writable Float64 values per pair.
# Output triples are coupling coefficient per µm, coupling ratio, isolation dB.
# A negative return code denotes invalid input; validation occurs before writes.

from std.ffi import external_call
from std.math import isfinite, pi, sqrt
from std.memory import UnsafePointer


comptime ISOLATION_CEILING_DB = 300.0
comptime ISOLATION_RATIO_FLOOR = 1.0e-15


@always_inline
def _valid_material(
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
) -> Bool:
    return (
        isfinite(wavelength_nm)
        and wavelength_nm * 1.0e-3 > 0.0
        and isfinite(core_index)
        and core_index > 0.0
        and isfinite(cladding_index)
        and cladding_index > 0.0
        and core_index > cladding_index
    )


@always_inline
def _coefficient(
    gap_nm: Float64,
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
) -> Float64:
    """Form the dimensionless attenuation even when the decay length would overflow."""
    var contrast = core_index * sqrt(
        ((core_index - cladding_index) / core_index)
        * (1.0 + cladding_index / core_index)
    )
    var scaled: Float64
    # Scale down an index contrast of at least one. When scaling up, divide the smaller factor first.
    var divide_gap = (
        contrast < 1.0 if wavelength_nm >= 1.0 else gap_nm < contrast
    )
    if divide_gap:
        scaled = (gap_nm / wavelength_nm) * contrast
    else:
        scaled = (contrast / wavelength_nm) * gap_nm
    # Use the same double-precision libm functions as the host near 20 dB.
    var difference = 0.1 * external_call["exp", Float64](-2.0 * pi * scaled)
    return pi * difference / (wavelength_nm * 1.0e-3)


@always_inline
def _valid_pair(
    gap_nm: Float64,
    coupling_length_um: Float64,
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
) -> Bool:
    return (
        isfinite(gap_nm)
        and gap_nm >= 0.0
        and isfinite(coupling_length_um)
        and coupling_length_um >= 0.0
        and _valid_material(wavelength_nm, core_index, cladding_index)
        and (
            wavelength_nm * 1.0e-3 >= pi * 0.1
            or isfinite(
                _coefficient(gap_nm, wavelength_nm, core_index, cladding_index)
                * coupling_length_um
            )
        )
    )


@always_inline
def _write_pair(
    gap_nm: Float64,
    coupling_length_um: Float64,
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
    output: UnsafePointer[Float64, MutAnyOrigin],
    offset: Int,
):
    var coefficient = _coefficient(
        gap_nm, wavelength_nm, core_index, cladding_index
    )
    var amplitude = external_call["sin", Float64](
        coefficient * coupling_length_um
    )
    var ratio = amplitude * amplitude
    var isolation = ISOLATION_CEILING_DB
    if ratio >= ISOLATION_RATIO_FLOOR:
        isolation = -10.0 * external_call["log10", Float64](ratio)
    output[offset] = coefficient
    output[offset + 1] = ratio
    output[offset + 2] = isolation


@export
def photonic_crosstalk_pair_c(
    gap_nm: Float64,
    coupling_length_um: Float64,
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
    output_addr: Int,
) -> Int64:
    if output_addr == 0 or not _valid_pair(
        gap_nm,
        coupling_length_um,
        wavelength_nm,
        core_index,
        cladding_index,
    ):
        return -1
    var output = UnsafePointer[Float64, MutAnyOrigin](
        unsafe_from_address=output_addr
    )
    _write_pair(
        gap_nm,
        coupling_length_um,
        wavelength_nm,
        core_index,
        cladding_index,
        output,
        0,
    )
    return 0


@export
def photonic_crosstalk_batch_c(
    gaps_addr: Int,
    lengths_addr: Int,
    pair_count: Int,
    wavelength_nm: Float64,
    core_index: Float64,
    cladding_index: Float64,
    output_addr: Int,
) -> Int64:
    if (
        gaps_addr == 0
        or lengths_addr == 0
        or output_addr == 0
        or pair_count < 0
        or not _valid_material(wavelength_nm, core_index, cladding_index)
    ):
        return -1
    var gaps = UnsafePointer[Float64, MutAnyOrigin](
        unsafe_from_address=gaps_addr
    )
    var lengths = UnsafePointer[Float64, MutAnyOrigin](
        unsafe_from_address=lengths_addr
    )
    for index in range(pair_count):
        if not _valid_pair(
            gaps[index],
            lengths[index],
            wavelength_nm,
            core_index,
            cladding_index,
        ):
            return -1

    var output = UnsafePointer[Float64, MutAnyOrigin](
        unsafe_from_address=output_addr
    )
    for index in range(pair_count):
        _write_pair(
            gaps[index],
            lengths[index],
            wavelength_nm,
            core_index,
            cladding_index,
            output,
            3 * index,
        )
    return 0

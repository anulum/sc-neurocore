# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spin dynamics and waveform compression

"""Check the observables of the spin models and the contents of a waveform packet."""

from __future__ import annotations

import struct
from importlib.util import find_spec

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.kane_mapper import KaneSiliconMapper
from sc_neurocore.quantum_cognition.radical_pair import RadicalPairModel, RadicalPairParams
from sc_neurocore.quantum_cognition.spin_pool import SpinCouplingTensor, SpinPoolMPS
from sc_neurocore.spike_codec.waveform_codec import WaveformCodec
from sc_neurocore.spike_codec.waveform_compression import ZSTD_MAGIC, inflate, section_method


def test_kane_mapper_repr_exposes_physical_layout() -> None:
    """Mapper representation reports spacing, depth, and topology."""
    rendered = repr(KaneSiliconMapper())
    assert "spacing=" in rendered
    assert "depth=" in rendered
    assert "topology=" in rendered


def test_radical_pair_constructor_and_tensor_validation_boundaries() -> None:
    """Radical-pair models reject invalid quadrature, tensors, and bath size."""
    with pytest.raises(ValueError, match="quadrature_order"):
        RadicalPairModel(RadicalPairParams(quadrature_order=1))

    explicit = RadicalPairModel.from_hyperfine_tensors(
        tensors_1=[np.eye(3)],
        tensors_2=[],
        exchange_j=1.0,
        recombination_rate=0.1,
        lifetime_us=1.0,
        quadrature_order=2,
    )
    assert explicit.params.hyperfine_tensors_1

    malformed = RadicalPairModel(RadicalPairParams(hyperfine_tensors_1=[np.zeros((2, 2))]))
    with pytest.raises(ValueError, match=r"shape \(3, 3\)"):
        malformed.singlet_yield()

    # With zero hyperfine coupling the electrons stay in the initial singlet.
    uncoupled = RadicalPairModel(RadicalPairParams(hyperfine_a=0.0))
    assert uncoupled.singlet_yield() == pytest.approx(1.0)

    oversized = RadicalPairModel(
        RadicalPairParams(hyperfine_tensors_1=[np.eye(3) for _ in range(9)])
    )
    with pytest.raises(ValueError, match="up to 8 nuclei"):
        oversized.singlet_yield()


def test_radical_pair_recombination_state_and_repr_boundaries() -> None:
    """Recombination inputs fail closed and state metadata remains inspectable."""
    with pytest.raises(ValueError, match="recombination_rate"):
        RadicalPairModel(RadicalPairParams(recombination_rate=0.0)).singlet_yield()
    with pytest.raises(ValueError, match="lifetime_us"):
        RadicalPairModel(RadicalPairParams(lifetime_us=0.0)).singlet_yield()

    model = RadicalPairModel()
    state = model.get_state()
    assert state["hyperfine_a_mhz"] == model.params.hyperfine_a
    assert "RadicalPairModel(" in repr(model)


def test_spin_pool_rejects_zero_norm_and_invalid_exact_couplings() -> None:
    """MPS export and exact evolution reject degenerate or malformed state."""
    pool = SpinPoolMPS(n_sites=2)
    pool.tensors = [
        np.zeros((1, 2, 1), dtype=np.complex128),
        np.zeros((1, 2, 1), dtype=np.complex128),
    ]
    with pytest.raises(ValueError, match="zero norm"):
        pool.to_statevector()

    pool = SpinPoolMPS(n_sites=2)
    with pytest.raises(IndexError, match="out of range"):
        pool.evolve_exact([SpinCouplingTensor(0, 2, np.eye(3))], 0.1)
    with pytest.raises(ValueError, match=r"shape \(3, 3\)"):
        pool.evolve_exact([SpinCouplingTensor(0, 1, np.zeros((2, 2)))], 0.1)
    with pytest.raises(IndexError, match="Two-site RDM"):
        SpinPoolMPS(n_sites=1).get_local_atp_efficiency(0)


def test_spin_pool_heisenberg_handles_identity_and_reversed_sites() -> None:
    """A self coupling adds only a phase. Exchanging the two sites leaves the gate unchanged."""
    initial = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    pool = SpinPoolMPS(n_sites=2)
    pool.set_statevector(initial)
    pool.evolve_exact([SpinCouplingTensor(0, 0, np.eye(3))], 0.25)
    np.testing.assert_allclose(np.abs(pool.to_statevector()) ** 2, initial.real, atol=1e-14)

    # At 1 MHz a quarter of a microsecond splits the probability equally.
    pool.set_statevector(initial)
    pool.evolve_exact([SpinCouplingTensor(0, 1, np.eye(3))], 0.25)
    forward = pool.to_statevector()
    np.testing.assert_allclose(np.abs(forward) ** 2, [0.0, 0.5, 0.5, 0.0], atol=1e-14)
    pool.set_statevector(initial)
    pool.evolve_exact([SpinCouplingTensor(1, 0, np.eye(3))], 0.25)
    np.testing.assert_allclose(pool.to_statevector(), forward, atol=1e-14)


def test_waveform_codec_uses_optional_zstd_and_wavelet_paths() -> None:
    """Read both compressed frames and check the recovered pulses and quiet interval."""
    # Every block of 16 samples has a constant offset. Averaging keeps it,
    # whereas thresholding the wavelet details suppresses the alternation.
    noise = np.repeat(np.tile([0.5, -0.5], 32), 16)
    samples = np.column_stack((noise, -noise)).astype(np.float32)
    samples[64, 0], samples[960, 1] = -96, -80
    codec = WaveformCodec(backend="python", mode="full", snippet_samples=16)
    packet, info = codec.compress(samples)
    assert (info.n_spikes_detected, info.n_templates) == (2, 1)

    # WFC2 ends in a length-prefixed background and a four-byte checksum.
    background = packet[-4 - info.background_bytes : -4]
    end = len(packet) - 8 - info.background_bytes
    snippets = packet[end - info.snippet_bytes : end]
    # One 16-byte template, two one-byte identifiers and two scale factors.
    residual_frame = snippets[struct.calcsize("!Hf16sI2B2ffI") :]
    assert struct.unpack_from("!II", background) == (64, 2)
    background_frame = background[struct.calcsize("!IIf2f") :]
    for frame in (residual_frame, background_frame):
        assert frame.startswith(ZSTD_MAGIC) == (section_method() != "zlib")
    assert len(inflate(residual_frame, expected=16)) == 16
    assert len(inflate(background_frame, expected=128)) == 128

    decoded = WaveformCodec.decompress(packet, backend="python")
    assert decoded.spike_raster is not None
    assert np.argwhere(decoded.spike_raster).tolist() == [[64, 0], [960, 1]]
    assert decoded.waveform is not None
    np.testing.assert_allclose(decoded.waveform[[64, 960], [0, 1]], [-96, -80], atol=1.0)
    middle = decoded.waveform[400:624]
    if find_spec("pywt") is not None:
        assert np.max(np.abs(middle)) < 0.05
    else:
        np.testing.assert_allclose(middle, samples[400:624], atol=0.1)

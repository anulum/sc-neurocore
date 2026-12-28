# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Typed descriptions of existing codec contracts

"""Immutable codec descriptions, wire contracts and runtime probe results.

Descriptions record existing interfaces and formats. They do not certify
performance, decoder hardening or complete native implementations. Convert a
description with :func:`dataclasses.asdict` for JSON serialisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

NativeCodecScope: TypeAlias = Literal[
    "none", "predictor_kernels", "signal_kernels", "channel_coder", "packet_coder", "container"
]
CodecFidelity: TypeAlias = Literal["lossless", "lossy", "configurable"]


@dataclass(frozen=True, slots=True)
class CodecWireFormat:
    """Describe a currently readable or writable wire representation.

    Attributes
    ----------
    name : str
        Format identifier used by a variant's ``formats`` field.
    magic_hex : str | None
        Leading marker in hexadecimal, or None when there is no fixed marker.
    byte_order : str
        Field byte order. The format guide describes individual bit layouts.
    dimensions_in_header : bool
        Whether dimensions occur in the representation, independently of whether
        the current public decoder still requires explicit dimensions.
    required_decode_metadata : tuple[str, ...]
        Configuration, sample counts or preceding state required outside the packet.
    checksum : str | None
        Embedded integrity check, or None when the format has none.
    readable : bool
        Whether current public decoders accept this format.
    writable : bool
        Whether current public encoders emit this format.
    notes : tuple[str, ...], default=()
        Compatibility restrictions and interpretation details.
    """

    name: str
    magic_hex: str | None
    byte_order: str
    dimensions_in_header: bool
    required_decode_metadata: tuple[str, ...]
    checksum: str | None
    readable: bool
    writable: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CodecVariant:
    """Describe one existing mode, predictor or event-timing choice.

    Attributes
    ----------
    name : str
        Value of the descriptor's variant parameter, or its sole fixed variant.
    fidelity : CodecFidelity
        Preservation of the descriptor's input under the documented input contract.
        Configurable variants depend on parameters described in ``notes``.
    native_scope : NativeCodecScope
        Extent of Rust support, from individual kernels to a complete container.
    native_module : str | None
        Importable module containing the required native callables.
    native_symbols : tuple[str, ...]
        Callables needed for both directions of the declared native component.
    optional_modules : tuple[str, ...]
        Additional Python modules required by this particular variant.
    formats : tuple[str, ...]
        Format identifiers from the enclosing descriptor.
    notes : tuple[str, ...], default=()
        Fidelity conditions, state rules and native implementation boundaries.
    """

    name: str
    fidelity: CodecFidelity
    native_scope: NativeCodecScope
    native_module: str | None
    native_symbols: tuple[str, ...]
    optional_modules: tuple[str, ...]
    formats: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CodecDescriptor:
    """Describe a codec family or a distinct existing stream API.

    Attributes
    ----------
    name : str
        Stable lookup identifier.
    title : str
        Human-readable name.
    category : Literal["family", "stream_api"]
        Classification of the six batch families and two stream APIs.
    family : str
        Related algorithm family. A stream API can belong to an existing family.
    input_kind : Literal["binary_raster", "numeric_waveform", "int16_waveform"]
        Input contract, with time rows and channel columns.
    output_kind : Literal["binary_raster", "waveform_result", "int16_waveform", "spike_events_and_power"]
        Kind of decoded result. Each decoder defines its own signature.
    encoder_entrypoint : str
        Public class path for the encoder.
    decoder_entrypoint : str
        Public class path for the decoder. Batch codecs use the encoder class.
    encode_method : str
        Public method that produces the packet or stream.
    decode_method : str
        Public method that reads the packet or stream.
    encoder_required_parameters : tuple[str, ...]
        Required encoder constructor arguments.
    decoder_required_parameters : tuple[str, ...]
        Required decoder constructor arguments.
    decode_required_parameters : tuple[str, ...]
        Required decode method arguments after the payload.
    configuration_parameters : tuple[str, ...]
        Existing encoder constructor parameter names.
    variant_parameter : str | None
        Constructor parameter selecting a variant, or None for a fixed interface.
    backend_parameter : bool
        Whether the encoder accepts ``backend='auto'|'python'|'rust'`` explicitly.
        Automatic predictive kernels are not such a selector.
    stateful : bool
        Whether model state persists between packets on the same instance.
    variants : tuple[CodecVariant, ...]
        Existing choices, with the constructor default first.
    wire_formats : tuple[CodecWireFormat, ...]
        Read/write representations and their external metadata requirements.
    input_dtype : str
        Intended input values. Each class defines how it converts the data.
    input_layout : str, default="time_channel"
        Time-major two-dimensional layout.
    time_unit : str, default="sample_index"
        Timestamp and window-count unit. Supply the sample rate separately
        unless the codec configuration includes it.
    uses_codecs : tuple[str, ...], default=()
        Other catalogue entries used inside this implementation.
    notes : tuple[str, ...], default=()
        Input assumptions, additional methods and integration boundaries.
    """

    name: str
    title: str
    category: Literal["family", "stream_api"]
    family: str
    input_kind: Literal["binary_raster", "numeric_waveform", "int16_waveform"]
    output_kind: Literal[
        "binary_raster", "waveform_result", "int16_waveform", "spike_events_and_power"
    ]
    encoder_entrypoint: str
    decoder_entrypoint: str
    encode_method: str
    decode_method: str
    encoder_required_parameters: tuple[str, ...]
    decoder_required_parameters: tuple[str, ...]
    decode_required_parameters: tuple[str, ...]
    configuration_parameters: tuple[str, ...]
    variant_parameter: str | None
    backend_parameter: bool
    stateful: bool
    variants: tuple[CodecVariant, ...]
    wire_formats: tuple[CodecWireFormat, ...]
    input_dtype: str
    input_layout: str = "time_channel"
    time_unit: str = "sample_index"
    uses_codecs: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def variant(self, name: str | None = None) -> CodecVariant:
        """Return a named variant, or the constructor default.

        Parameters
        ----------
        name : str | None, default=None
            Exact case-sensitive variant name. None selects the first variant.

        Returns
        -------
        CodecVariant
            Immutable variant description.

        Raises
        ------
        ValueError
            If the descriptor has no variants or the requested name is unknown.
        """
        if name is None and self.variants:
            return self.variants[0]
        for variant in self.variants:
            if variant.name == name:
                return variant
        available = ", ".join(variant.name for variant in self.variants)
        raise ValueError(f"Unknown variant {name!r} for {self.name!r}. Available: {available}")


@dataclass(frozen=True, slots=True)
class CodecAvailability:
    """Report an explicit runtime probe without selecting an encoder backend.

    Attributes
    ----------
    name : str
        Catalogue identifier that was probed.
    variant : str
        Selected variant, including the default when no variant was requested.
    python_available : bool
        Public Python entry points and optional variant modules are importable.
    rust_components_available : bool
        Native support for both directions is available now. See native_scope
        for the operations the probe covers. Existing instances retain their
        cached backend choices.
    native_scope : NativeCodecScope
        Scope of the native callables, as declared by the variant.
    backend_choices : tuple[str, ...]
        Explicit backend selectors available for both encoding and decoding.
        Empty when the interface has no backend parameter or cannot be loaded.
    diagnostics : tuple[str, ...]
        Missing modules, missing symbols or actual loader errors observed by the probe.
    encoder_only_backends : tuple[str, ...], default=()
        Additional importable encoder selectors. Device initialisation still happens
        when constructing an encoder.
    decoder_only_backends : tuple[str, ...], default=()
        Additional selectors that can read this variant but cannot write it.
    """

    name: str
    variant: str
    python_available: bool
    rust_components_available: bool
    native_scope: NativeCodecScope
    backend_choices: tuple[str, ...]
    diagnostics: tuple[str, ...]
    encoder_only_backends: tuple[str, ...] = ()
    decoder_only_backends: tuple[str, ...] = ()

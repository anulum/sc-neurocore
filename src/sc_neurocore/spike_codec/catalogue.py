# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec discovery and explicit runtime availability

"""Describe existing codecs without constructing them or probing optional backends."""

from __future__ import annotations

from importlib import import_module

from ._catalogue_data import DESCRIPTORS
from .catalogue_types import CodecAvailability, CodecDescriptor


def list_codec_descriptors() -> tuple[CodecDescriptor, ...]:
    """Return immutable descriptions of six families and two stream APIs.

    Returns
    -------
    tuple[CodecDescriptor, ...]
        Descriptions sorted by name, including optional variants independently
        of installation. Use ``probe_codec`` for an explicit runtime check.
    """
    return DESCRIPTORS


def describe_codec(name: str) -> CodecDescriptor:
    """Look up an existing codec's interface and wire contracts.

    Parameters
    ----------
    name : str
        Exact case-sensitive catalogue identifier.

    Returns
    -------
    CodecDescriptor
        Static immutable description. Lookup performs no backend probing.

    Raises
    ------
    ValueError
        If the name is not in the catalogue.
    """
    for descriptor in DESCRIPTORS:
        if descriptor.name == name:
            return descriptor
    available = ", ".join(item.name for item in DESCRIPTORS)
    raise ValueError(f"Unknown codec {name!r}. Available: {available}")


def _check_module(
    module_name: str,
    symbols: tuple[str, ...],
    diagnostics: list[str],
    *,
    strict_native_import: bool = False,
    full_waveform: bool = False,
) -> str:
    """Check actual imports and callable exports, retaining loader diagnostics.

    Parameters
    ----------
    module_name : str
        Module owning the required public exports.
    symbols : tuple[str, ...]
        Required callable names, including lazily resolved module attributes.
    diagnostics : list[str]
        Destination for actual import errors and missing callable names.
    strict_native_import : bool, default=False
        Treat import refusal of a present native extension as a broken load.
    full_waveform : bool, default=False
        Check that the full-mode writer corrects errors across electrodes.

    Returns
    -------
    str
        ``available``, ``decoder_only``, ``missing`` or ``broken`` for the module.
    """
    try:
        if strict_native_import:
            # Check the package first. Python 3.15 audits dotted imports even
            # when the parent is absent and no extension can be loaded.
            import_module(module_name.partition(".")[0])
        module = import_module(module_name)
        missing = tuple(symbol for symbol in symbols if not callable(getattr(module, symbol, None)))
    except ImportError as exc:
        diagnostics.append(f"{module_name}: {type(exc).__name__}: {exc}")
        if strict_native_import:
            from .codec import _installed_native_extension

            if _installed_native_extension():
                return "broken"
        return "missing"
    except (OSError, RuntimeError) as exc:
        diagnostics.append(f"{module_name}: {type(exc).__name__}: {exc}")
        return "broken"
    if missing:
        diagnostics.append(f"{module_name}: missing callable(s): {', '.join(missing)}")
        return "missing"
    if full_waveform:
        from ._waveform_container import supports_channel_feedback

        if not supports_channel_feedback(module):
            diagnostics.append(f"{module_name}: missing channel feedback for full mode")
            return "decoder_only"
    return "available"


def probe_codec(name: str, variant: str | None = None) -> CodecAvailability:
    """Probe public entry points and actual native component imports explicitly.

    Parameters
    ----------
    name : str
        Exact catalogue identifier.
    variant : str | None, default=None
        Mode, predictor or timing choice. None selects the constructor default.
        The catalogue lookup raises ``ValueError`` for an unknown name or variant.

    Returns
    -------
    CodecAvailability
        Import availability and diagnostics. This probe neither constructs a
        codec nor qualifies data, hardware, performance or full Rust containers.
        Predictive kernels are cached by their owning module; installing an engine
        later does not update existing instances. Start a fresh process in that case.
        Native loader OSError or RuntimeError excludes ``auto`` from advertised
        choices. An ImportError loading a present extension does as well
        for every family. The optional GPU waveform entry is an encoder-only
        selector. An earlier Rust container can still read full-mode packets.
        Both cases appear separately from the bidirectional backend choices.
        An absent engine permits the classes' documented Python fallback.
    """
    descriptor = describe_codec(name)
    selected = descriptor.variant(variant)
    diagnostics: list[str] = []
    python_available = True
    for entrypoint in dict.fromkeys((descriptor.encoder_entrypoint, descriptor.decoder_entrypoint)):
        module, _, symbol = entrypoint.rpartition(".")
        if _check_module(module, (symbol,), diagnostics) != "available":
            python_available = False
    for module in selected.optional_modules:
        if _check_module(module, (), diagnostics) != "available":
            python_available = False

    native_status = "missing"
    if selected.native_module is not None:
        native_status = _check_module(
            selected.native_module,
            selected.native_symbols,
            diagnostics,
            strict_native_import=True,
            full_waveform=descriptor.name == "waveform" and selected.name == "full",
        )
    choices: tuple[str, ...] = ()
    if descriptor.backend_parameter and python_available:
        choices = ("python",)
        if native_status != "broken":
            choices = ("auto", "python")
        if native_status == "available":
            choices += ("rust",)
    encoder_only: tuple[str, ...] = ()
    if descriptor.name == "lossless_stream" and python_available and native_status == "available":
        gpu_status = _check_module(
            selected.native_module or "", ("WaveformLosslessGpuEncoder",), []
        )
        if gpu_status == "available":
            encoder_only = ("gpu",)
    return CodecAvailability(
        name=descriptor.name,
        variant=selected.name,
        python_available=python_available,
        rust_components_available=native_status == "available",
        native_scope=selected.native_scope,
        backend_choices=choices,
        diagnostics=tuple(diagnostics),
        encoder_only_backends=encoder_only,
        decoder_only_backends=("rust",) if choices and native_status == "decoder_only" else (),
    )

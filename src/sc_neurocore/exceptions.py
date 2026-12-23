# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — exception hierarchy

"""SC-NeuroCore exception hierarchy.

All public exceptions inherit from ``SCNeuroError`` so callers can
catch broad or narrow::

    try:
        layer.forward(bad_input)
    except SCEncodingError:
        ...
    except SCNeuroError:
        ...
"""

from __future__ import annotations


class SCNeuroError(Exception):
    """Base exception for all SC-NeuroCore errors."""


# --- Domain exceptions (ValueError subclasses for backward compat) ---


class SCEncodingError(SCNeuroError, ValueError):
    """Probability or bitstream value outside valid range."""


class SCConfigError(SCNeuroError, ValueError):
    """Invalid configuration parameter (layer size, threshold, etc.).

    Reserved: the package raises plain ``ValueError`` for configuration errors.
    """


class SCWeightError(SCNeuroError, ValueError):
    """Weight value or shape mismatch.

    Reserved: the weight loaders raise plain ``ValueError`` or ``KeyError``.
    """


class SCCompilerError(SCNeuroError, ValueError):
    """Compiler configuration, target or tool-output error.

    Raised by ``sc_neurocore.compiler.pipeline`` and ``mlir_emitter`` for an unknown
    target, an invalid output name, a path outside the work directory and a tool that
    left no usable output.
    """


# --- Runtime exceptions ---


class SCDependencyError(SCNeuroError, RuntimeError):
    """Optional dependency (JAX, Torch, PennyLane, Qiskit) not installed.

    Raised where a function needs a package that is not a dependency of the base
    installation, among them the JAX backend, the quantum hardware bridge and the
    learning callbacks.
    """


class SCHardwareError(SCNeuroError, RuntimeError):
    """FPGA/hardware driver or bitstream error.

    Raised by the PYNQ driver for a bitstream without the expected IP block and by the
    network's Verilog export for a population or a number format it cannot represent.
    """


# --- Existing specific exceptions ---


class BitstreamOverflowError(SCEncodingError):
    """Bitstream length exceeds the maximum supported width.

    Reserved: nothing in the package raises it.
    """


class SeedCollisionError(SCNeuroError):
    """Two encoders received the same LFSR seed, breaking decorrelation.

    Reserved: the encoders do not detect two equal seeds, and nothing raises it.
    """


class BitwidthMismatchError(SCNeuroError):
    """Operands have incompatible fixed-point widths.

    Reserved: the compiler refuses unsupported formats with ``ValueError``.
    """


class CoverageGateError(SCNeuroError):
    """Test coverage fell below the required threshold.

    Reserved: the coverage gates are workflow steps, and nothing raises it.
    """


class HardwareSimMismatchError(SCHardwareError):
    """Python golden model and Verilog RTL produced different results.

    Reserved: the co-simulations report a mismatch in their results or as a failed
    assertion.
    """


class IRCompilationError(SCCompilerError):
    """IR graph failed verification or code generation.

    Reserved: the compiler raises the parent ``SCCompilerError``.
    """

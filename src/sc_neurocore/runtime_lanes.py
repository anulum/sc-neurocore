# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Which execution lanes a distribution provides

"""What each execution lane needs, and whether this installation has it.

The published wheel is pure Python. It always carries the Python reference
implementations; the Rust engine is a separate optional package. The wheel
ships the adaptive-threshold Julia model source, which needs JuliaCall, and
selected Go and Mojo sources, which need built shared libraries. The wider
native model catalogue needs a source checkout. Dense IF conversion and
event-dataset sources serve their own public APIs and do not by themselves
make a model lane present. A lane's
availability is therefore read from the installation itself -- the importable
packages and the files beside this module -- never inferred from a checkout
the code happens to sit next to. A lane whose resources are present can still
refuse an individual kernel: each kernel checks its own artefact before use.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.machinery import EXTENSION_SUFFIXES
import importlib.util
from pathlib import Path
import sys
from typing import Literal

Lane = Literal["python", "rust", "julia", "go", "mojo"]
Distribution = Literal["bundled", "bundled-source", "optional-package", "source-checkout"]

ACCEL_ROOT = Path(__file__).resolve().parent / "accel"
"""The installed ``sc_neurocore.accel`` directory, read as files: importing the
package would load its numerical dependencies just to report on them."""

WHEEL_JULIA_SUBSETS = ("conversion", "datasets")
"""Julia source directories the wheel ships for their own public APIs; the dense
IF replay and event-dataset loaders use them, the model kernels do not."""


@dataclass(frozen=True, slots=True)
class LaneContract:
    """How a distribution provides one execution lane.

    Attributes
    ----------
    lane : Lane
        The lane's name, as the kernels' ``backend`` arguments use it.
    distribution : Distribution
        ``bundled`` ships ready to use, ``bundled-source`` ships selected kernel
        sources needing an optional runtime, ``optional-package`` needs a
        separately installed package, and ``source-checkout`` needs built
        artefacts from a checkout.
    requirement : str
        What an installation needs for the lane, in words a user can act on.
    """

    lane: Lane
    distribution: Distribution
    requirement: str


@dataclass(frozen=True, slots=True)
class LaneStatus:
    """Whether this installation has one lane's resources.

    Attributes
    ----------
    lane : Lane
        The lane's name.
    distribution : Distribution
        How distributions provide it.
    resources_present : bool
        Whether the packages and files the lane needs are present here.
    detail : str
        What was found, or what is missing and how to provide it.
    """

    lane: Lane
    distribution: Distribution
    resources_present: bool
    detail: str


CONTRACT: tuple[LaneContract, ...] = (
    LaneContract(
        "python",
        "bundled",
        "Always available: the Python reference implementations ship in every distribution.",
    ),
    LaneContract(
        "rust",
        "optional-package",
        "Install the sc_neurocore_engine package; the pure-Python wheel does not "
        "contain the compiled engine.",
    ),
    LaneContract(
        "julia",
        "bundled-source",
        "Install juliacall (the `julia` extra) for the wheel's adaptive-threshold "
        "Julia model source. The rest of the model catalogue needs a source checkout; "
        "each model checks its own source. Conversion and dataset sources alone "
        "do not provide a model kernel.",
    ),
    LaneContract(
        "go",
        "source-checkout",
        "Build the Go shared libraries in a source checkout; the wheel ships no built "
        "libraries, but includes adaptive-threshold and dense IF conversion Go sources.",
    ),
    LaneContract(
        "mojo",
        "source-checkout",
        "Build the Mojo shared libraries with the Mojo toolchain in a source checkout; "
        "the wheel ships no built libraries, but includes adaptive-threshold and "
        "dense IF conversion Mojo sources.",
    ),
)


def _importable(module: str) -> bool:
    # ``None`` in ``sys.modules`` blocks an import, and a module loaded without
    # a spec is still loaded; answering from ``sys.modules`` first keeps
    # ``find_spec`` from raising on either. Only top-level names are probed.
    if module in sys.modules:
        return sys.modules[module] is not None
    return importlib.util.find_spec(module) is not None


def _engine_present() -> tuple[bool, str]:
    # A source checkout holds the package without its compiled library. The package looks
    # for the library in every folder of its name on the search path.
    name = "sc_neurocore_engine"
    if not _importable(name):
        return False, f"The {name} package is not installed."
    spec = None if name in sys.modules else importlib.util.find_spec(name)
    if spec is not None and spec.submodule_search_locations is not None:
        folders = {
            *map(Path, spec.submodule_search_locations),
            *(Path(entry) / name for entry in sys.path),
        }
        if not any(
            (folder / (name + end)).is_file() for folder in folders for end in EXTENSION_SUFFIXES
        ):
            return False, f"The {name} package is here without its compiled library."
    return True, f"The {name} package is installed."


def _has_files(directory: Path, pattern: str) -> bool:
    return directory.is_dir() and any(path.is_file() for path in directory.rglob(pattern))


def _has_model_kernels(julia_root: Path) -> bool:
    # Conversion and dataset sources serve other APIs, not neuron-model kernels.
    return julia_root.is_dir() and any(
        path.is_file() and path.relative_to(julia_root).parts[0] not in WHEEL_JULIA_SUBSETS
        for path in julia_root.rglob("*.jl")
    )


def _present(lane: Lane, accel_root: Path) -> tuple[bool, str]:
    if lane == "python":
        return True, "Python reference implementations are part of this package."
    if lane == "rust":
        return _engine_present()
    if lane == "julia":
        kernels = _has_model_kernels(accel_root / "julia")
        if kernels and _importable("juliacall"):
            return True, "Julia kernel sources and juliacall are present."
        missing = [
            what
            for what, found in (
                ("Julia kernel sources", kernels),
                ("juliacall", _importable("juliacall")),
            )
            if not found
        ]
        return False, f"Missing here: {', '.join(missing)}."
    library = "Go" if lane == "go" else "Mojo"
    if _has_files(accel_root / lane, "*.so"):
        return True, f"Built {library} shared libraries are present."
    return False, f"No built {library} shared libraries are present."


def lane_statuses(*, accel_root: Path = ACCEL_ROOT) -> tuple[LaneStatus, ...]:
    """Report, for every lane, whether this installation has its resources.

    Parameters
    ----------
    accel_root : Path, default=ACCEL_ROOT
        The ``sc_neurocore.accel`` directory to inspect; this installation's by
        default.

    Returns
    -------
    tuple[LaneStatus, ...]
        One status per lane, in contract order. A lane without its resources
        carries both what is missing and the contract's requirement.
    """
    statuses: list[LaneStatus] = []
    for contract in CONTRACT:
        present, found = _present(contract.lane, accel_root)
        detail = found if present else f"{found} {contract.requirement}"
        statuses.append(LaneStatus(contract.lane, contract.distribution, present, detail))
    return tuple(statuses)


__all__ = [
    "ACCEL_ROOT",
    "CONTRACT",
    "Distribution",
    "Lane",
    "LaneContract",
    "LaneStatus",
    "WHEEL_JULIA_SUBSETS",
    "lane_statuses",
]

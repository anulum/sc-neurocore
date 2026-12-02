# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime effect evidence

"""Compare the first enabled runtime failure with the simulator's observable exit."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sc_neurocore.compiler._ir_equivalence_reference import RuntimeCheck
from sc_neurocore.safety_cert.dense_cosim import CosimError

PHASE_TAG = "SCN_GRAPH_PHASE"
_MESSAGES = {"SCIR overflow": "overflow", "SCIR arithmetic domain": "domain"}
_PHASE_MARK = re.compile(rf"{PHASE_TAG} (\d+) (before_edge|after_edge)")
_FATAL = re.compile(r"FATAL: .+:\d+: (SCIR overflow|SCIR arithmetic domain)")


@dataclass(frozen=True)
class ExpectedFailure:
    """Checks that can terminate the first failing phase of a stimulus."""

    cycle: int
    phase: str
    checks: tuple[tuple[str, str], ...]

    def record(self) -> dict[str, object]:
        """Record all eligible check identities and kinds for this phase."""
        return {
            "cycle": self.cycle,
            "phase": self.phase,
            "checks": [{"id": identity, "kind": kind} for identity, kind in self.checks],
        }


def expected_failure(
    checks: Sequence[RuntimeCheck], values: dict[str, int], cycle: int, phase: str
) -> ExpectedFailure | None:
    """Identify independently false predicates with a live enable."""
    active = tuple(
        (check.id, check.kind)
        for check in checks
        if not values[check.condition.signal]
        and (check.enable is None or values[check.enable.signal])
    )
    return ExpectedFailure(cycle, phase, active) if active else None


def match_termination(
    output: str, exit_status: int, expected: ExpectedFailure | None
) -> dict[str, object] | None:
    """Check the real Icarus exit and normalised diagnostic at the marked phase."""
    position: tuple[int, str] | None = None
    observed: tuple[int, str] | None = None
    kinds: set[str] = set()
    for line in output.splitlines():
        phase = _PHASE_MARK.fullmatch(line)
        if phase:
            position = int(phase[1]), phase[2]
        elif line.startswith("FATAL:"):
            diagnostic = _FATAL.fullmatch(line)
            if diagnostic is None or position is None:
                raise CosimError("unrecognised or unmarked graph simulation fatal")
            if observed is not None and observed != position:
                raise CosimError("graph simulation continued after a runtime fatal")
            observed = position
            kinds.add(_MESSAGES[diagnostic[1]])

    if expected is None:
        if exit_status != 0 or observed is not None:
            raise CosimError(f"unexpected graph runtime termination: {observed!r}")
        return None

    allowed = {kind for _, kind in expected.checks}
    if exit_status != 1 or observed is None:
        raise CosimError(
            f"missing graph runtime failure at cycle {expected.cycle} {expected.phase}"
        )
    cycle, phase_name = observed
    if observed != (expected.cycle, expected.phase) or not kinds.issubset(allowed):
        raise CosimError(
            f"graph runtime failure differs at cycle {cycle} {phase_name} "
            f"({', '.join(sorted(kinds))}); "
            f"expected cycle {expected.cycle} {expected.phase} ({', '.join(sorted(allowed))})"
        )
    return {"cycle": cycle, "phase": phase_name, "kinds": sorted(kinds)}

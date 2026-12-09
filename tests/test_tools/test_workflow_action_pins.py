# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — every external action runs at one commit across all workflows

"""Each external GitHub Action is pinned to the same commit wherever it is used.

Dependabot updates an action's pin per file, so a workflow left on an older commit stays
behind unnoticed and the update reopens. The workflows and local composite actions therefore
pin every external action to one full commit name.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
USES = re.compile(r"uses:\s*([^\s@#'\"]+)@([^\s#'\"]+)")


def _external_pins() -> dict[str, dict[str, list[str]]]:
    """Return each external action's pins with the places that use them.

    Returns
    -------
    dict
        Action name to pin to ``path:line`` locations.
    """
    files = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
    files += sorted((ROOT / ".github/actions").glob("**/action.y*ml"))
    pins: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = USES.search(line)
            if match and not match.group(1).startswith(("./", "docker://")):
                where = f"{path.relative_to(ROOT)}:{number}"
                pins[match.group(1)][match.group(2)].append(where)
    return pins


def test_every_external_action_is_pinned_to_a_full_commit_name() -> None:
    """A pin is a 40-character commit name, never a tag or branch."""
    loose = {
        (action, pin): places
        for action, by_pin in _external_pins().items()
        for pin, places in by_pin.items()
        if not re.fullmatch(r"[0-9a-f]{40}", pin)
    }
    assert loose == {}


def test_every_external_action_has_one_pin_across_the_workflows() -> None:
    """No action runs at two different commits in two places."""
    split = {action: dict(by_pin) for action, by_pin in _external_pins().items() if len(by_pin) > 1}
    assert split == {}

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Code owners are accounts that can own paths, and the maintainer records agree

"""CODEOWNERS names accounts GitHub accepts, and MAINTAINERS.md, GOVERNANCE.md and SECURITY-INSIGHTS.yml agree.

The repository belongs to the personal account ``anulum``. A repository owned by a personal account cannot give
a team access, so a team such as ``@org/team`` is an unknown owner there and GitHub ignores the rule. Every owner
must therefore be a user handle, and each one must be a maintainer MAINTAINERS.md lists.
"""

from __future__ import annotations

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
HANDLE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")


def _owner_rules() -> list[tuple[str, list[str]]]:
    """Return the CODEOWNERS rules as (pattern, owners) pairs.

    Returns
    -------
    list of tuple of (str, list of str)
        Each rule's path pattern and its owners, in file order.
    """
    rules = []
    for line in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            pattern, *owners = stripped.split()
            rules.append((pattern, owners))
    return rules


def _maintainer_handles() -> set[str]:
    """Return the GitHub handles MAINTAINERS.md links.

    Returns
    -------
    set of str
        Handles such as ``@anulum``.
    """
    text = (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")
    return set(re.findall(r"\[(@[A-Za-z0-9-]+)\]\(https://github\.com/[A-Za-z0-9-]+\)", text))


def test_every_rule_names_user_handles_only() -> None:
    """Each rule has an owner, and every owner is a user handle, not a team of an organisation."""
    rules = _owner_rules()
    assert rules, "CODEOWNERS has rules."
    for pattern, owners in rules:
        assert owners, pattern
        for owner in owners:
            assert HANDLE.match(owner), (pattern, owner)


def test_every_code_owner_is_a_listed_maintainer() -> None:
    """A code owner is a maintainer MAINTAINERS.md lists with a link to the account."""
    handles = _maintainer_handles()
    assert handles, "MAINTAINERS.md links each maintainer's GitHub account."
    owners = {owner for _, rules in _owner_rules() for owner in rules}
    assert owners <= handles, sorted(owners - handles)


def test_the_maintainer_records_agree() -> None:
    """The project lead of GOVERNANCE.md is a listed maintainer and the Security Insights administrator."""
    governance = (ROOT / "GOVERNANCE.md").read_text(encoding="utf-8")
    lead = re.search(r"## Project Lead\s+\*\*([^*]+)\*\*", governance)
    assert lead, "GOVERNANCE.md names the project lead."
    maintainers = (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")
    assert f"| {lead.group(1)} (" in maintainers
    insights = yaml.safe_load((ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8"))
    admins = {admin["name"] for admin in insights["project"]["administrators"]}
    core = {member["name"] for member in insights["repository"]["core-team"]}
    assert lead.group(1) in admins and lead.group(1) in core
    assert "/maintainers" not in governance, "No team the personal account cannot have."

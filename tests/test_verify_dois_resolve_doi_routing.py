# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Routing of a DOI to the registry that issued it

"""A DOI is asked at the registry that issued it, and each answer has its own outcome."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tests.loopback_https import PublicHosts, public_hosts
from tests.verify_dois_support import verify_dois
from tools.host_limits import time_limit

_RESOLVE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import verify_dois
print(json.dumps(verify_dois.resolve_doi(sys.argv[2])))
"""


def _crossref(doi: str) -> str:
    """Return the address at which Crossref describes a DOI."""
    return f"https://api.crossref.org/works/{doi}?mailto={verify_dois.MAILTO}"


def _resolve(hosts: PublicHosts, doi: str) -> dict[str, Any]:
    """Resolve a DOI in a process that reaches the registries through ``hosts``."""
    result = subprocess.run(
        [sys.executable, "-c", _RESOLVE, str(Path(verify_dois.__file__).parent), doi],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **hosts.environment},
        timeout=time_limit(120),
    )
    outcome: dict[str, Any] = json.loads(result.stdout)
    return outcome


class TestResolveDoiRouting:
    """The registry follows from the DOI, and nobody else is asked."""

    def test_arxiv_doi_routes_to_datacite(self, tmp_path: Path) -> None:
        """An arXiv DOI is resolved through DataCite and never sent to Crossref."""
        attributes = {
            "creators": [{"name": "Higuchi, Saya"}],
            "publicationYear": 2024,
            "titles": [{"title": "Balanced Resonate-and-Fire Neurons"}],
        }
        body = json.dumps({"data": {"attributes": attributes}}).encode("utf-8")
        datacite = "https://api.datacite.org/dois/10.48550/arXiv.2402.14603"
        with public_hosts(tmp_path, {datacite: (200, body), _crossref("x"): (500, b"")}) as hosts:
            outcome = _resolve(hosts, "10.48550/arXiv.2402.14603")
        assert hosts.addresses == [datacite]
        assert outcome == {
            "registry": "datacite",
            "resolves": True,
            "first_author": "higuchi",
            "year": 2024,
            "title": "Balanced Resonate-and-Fire Neurons",
        }

    def test_plain_doi_routes_to_crossref(self, tmp_path: Path) -> None:
        """A plain DOI is resolved through Crossref, which learns who asks."""
        doi = "10.1523/jneurosci.10-09-03178.1990"
        message = {
            "author": [{"family": "Jahr", "given": "C. E."}],
            "issued": {"date-parts": [[1990, 9, 1]]},
            "title": ["Voltage dependence of NMDA-activated macroscopic conductances"],
        }
        body = json.dumps({"message": message}).encode("utf-8")
        with public_hosts(tmp_path, {_crossref(doi): (200, body)}) as hosts:
            outcome = _resolve(hosts, doi)
        assert hosts.requests == [
            (_crossref(doi), f"sc-neurocore-doi-verify ({verify_dois.MAILTO})")
        ]
        assert outcome["registry"] == "crossref"
        assert outcome["resolves"] is True
        assert (outcome["first_author"], outcome["year"]) == ("jahr", 1990)

    def test_not_found_marks_unresolved(self, tmp_path: Path) -> None:
        """A DOI the registry does not know is marked unresolved, without an error."""
        doi = "10.9999/does.not.exist"
        with public_hosts(tmp_path, {_crossref(doi): (404, b"Resource not found.")}) as hosts:
            assert _resolve(hosts, doi) == {"registry": "crossref", "resolves": False}
        assert hosts.addresses == [_crossref(doi)]

    def test_network_error_marks_unresolved(self, tmp_path: Path) -> None:
        """A registry that cannot be reached and one that fails give an error, no verdict."""
        failed = {"registry": "crossref", "resolves": False, "error": "network-or-parse"}
        with public_hosts(tmp_path, {"https://example.org/": (200, b"")}) as hosts:
            assert _resolve(hosts, "10.1000/x") == failed
        assert hosts.addresses == []
        for status, body in ((500, b"{}"), (200, b"no json"), (200, b"[]")):
            with public_hosts(tmp_path, {_crossref("10.1000/x"): (status, body)}) as hosts:
                assert _resolve(hosts, "10.1000/x") == failed

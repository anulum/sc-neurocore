# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HTTP checks on a running Studio installation

"""Read an installed Studio over HTTP and check its UI and model identities."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException

from tools.host_limits import time_limit

UI_PATH = "/studios/sc-neurocore/"
_ASSET = re.compile(r'(?:src|href)="(/studios/sc-neurocore/[^"]+)"')


class AcceptanceFailure(RuntimeError):
    """An installed Studio did not serve what a user needs."""


@dataclass(frozen=True)
class Response:
    """One HTTP exchange, without following redirects."""

    status: int
    headers: dict[str, str]
    body: bytes


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        """Leave the original status and Location available to the check.

        Parameters
        ----------
        *args : object
            Redirect details provided by urllib.
        **kwargs : object
            Named redirect details provided by urllib.
        """
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def fetch(url: str, *, timeout: float | None = None) -> Response:
    """Read the headers and body of one GET, including error responses.

    Parameters
    ----------
    url : str
        Address of a resource on the local server.
    timeout : float | None, default=None
        Socket timeout in seconds. By default the host scales a ten-second limit.

    Returns
    -------
    Response
        Status, lower-case header names and response bytes.

    Raises
    ------
    AcceptanceFailure
        Naming the request and limit if the HTTP exchange did not complete.
    """
    seconds = time_limit(10) if timeout is None else timeout
    try:
        try:
            response = _OPENER.open(url, timeout=seconds)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            status = response.status
            if not isinstance(status, int):
                raise AcceptanceFailure(f"GET {url} returned no HTTP status")
            return Response(
                status,
                {k.lower(): v for k, v in response.headers.items()},
                response.read(),
            )
    except (OSError, HTTPException) as exc:
        raise AcceptanceFailure(f"GET {url} failed (time limit {seconds:g} s) — {exc}") from exc


def asset_paths(index_html: str) -> list[str]:
    """Collect the assets the interface page loads under its published path.

    Parameters
    ----------
    index_html : str
        HTML returned by the local server.

    Returns
    -------
    list[str]
        Distinct asset paths in page order.
    """
    return list(dict.fromkeys(_ASSET.findall(index_html)))


def _model_names(body: bytes) -> list[str]:
    """Read the exposed model names without discarding duplicate rows.

    Parameters
    ----------
    body : bytes
        Catalogue returned by the server.

    Returns
    -------
    list[str]
        One model name per row.

    Raises
    ------
    AcceptanceFailure
        If the body is not a JSON list of records with model names.
    """
    try:
        rows = json.loads(body)
    except ValueError as exc:
        raise AcceptanceFailure("GET /api/models returned invalid JSON") from exc
    if not isinstance(rows, list):
        raise AcceptanceFailure("GET /api/models did not return a list")
    names: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(name := row.get("name"), str):
            raise AcceptanceFailure(f"GET /api/models has no model name at row {index + 1}")
        names.append(name)
    return names


def check_served(origin: str, *, catalogue: Sequence[str]) -> dict[str, int]:
    """Check the root redirect, the interface, its assets and the whole catalogue.

    Parameters
    ----------
    origin : str
        Loopback URL including the port, without a trailing slash.
    catalogue : Sequence[str]
        Model names from the registry in the installation being checked.

    Returns
    -------
    dict[str, int]
        The asset and model counts that passed.

    Raises
    ------
    AcceptanceFailure
        Naming the first check that did not hold.
    """
    root = fetch(f"{origin}/")
    if root.status not in (302, 307) or root.headers.get("location") != UI_PATH:
        raise AcceptanceFailure(
            f"the root answered {root.status} to {root.headers.get('location')!r}, expected a redirect to {UI_PATH}"
        )
    page = fetch(f"{origin}{UI_PATH}")
    assets = asset_paths(page.body.decode("utf-8", "replace")) if page.status == 200 else []
    if not assets:
        raise AcceptanceFailure(
            f"the interface page answered {page.status} and names no asset under {UI_PATH}"
        )
    for asset in assets:
        served = fetch(f"{origin}{asset}")
        if served.status != 200 or not served.body:
            raise AcceptanceFailure(f"the asset {asset} answered {served.status}")
    models = fetch(f"{origin}/api/models")
    if models.status != 200:
        raise AcceptanceFailure(
            f"GET /api/models answered {models.status}, expected {len(catalogue)} models"
        )
    observed = Counter(_model_names(models.body))
    expected = Counter(catalogue)
    if observed != expected:
        raise AcceptanceFailure(
            f"the catalogue listed {observed.total()} models, expected {expected.total()}. "
            f"Missing {sorted((expected - observed).elements())}. "
            f"Unexpected or repeated {sorted((observed - expected).elements())}."
        )
    return {"assets": len(assets), "models": observed.total()}

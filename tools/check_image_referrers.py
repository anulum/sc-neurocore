# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — signature and attestations of the published image among its OCI referrers
"""List the OCI referrers of an image digest and require the release's evidence among them.

``docker.yml`` signs the pushed image with cosign and attests its build provenance and
its bill of materials. Each of the three is a Sigstore bundle stored in the
registry as a *referrer* of the image digest. This tool reads them back the way the OCI
distribution specification says a client must:

- ``GET /v2/<repository>/referrers/<digest>`` first; a ``404`` means the registry has no
  referrers API (GHCR is one), so the referrers are read from the fallback tag
  ``sha256-<hex>`` instead;
- each referrer manifest must name the image digest as its ``subject``, and its layer
  is read as a Sigstore bundle. A DSSE envelope holds an in-toto statement whose
  subject must be the image digest; its ``predicateType`` says what it is. Cosign 3
  stores an image signature that way, with the predicate ``COSIGN_SIGN``; a bundle
  carrying a bare message signature is read as a signature too.

It refuses the listing unless every required kind is present (``provenance``: SLSA build
provenance, ``sbom``: an SPDX document, ``signature``: a cosign image signature), and writes
the listing as JSON for the release evidence. It never verifies a signature itself;
``cosign verify`` and ``gh attestation verify`` do that against the signer's identity.
Registry tokens are fetched the standard way (``WWW-Authenticate: Bearer``), with basic
credentials from the environment variables named on the command line. Every address, also
the one that a challenge or a redirect names, must be ``https``, or ``http`` on the loopback
interface. A redirect target never receives the token or the credentials, and a challenge
of its own is not answered.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from http.client import HTTPMessage
from pathlib import Path
from typing import IO

BUNDLE = "application/vnd.dev.sigstore.bundle.v0.3+json"
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
PROVENANCE = "https://slsa.dev/provenance/v1"
COSIGN_SIGN = "https://sigstore.dev/cosign/sign/v1"
SPDX_PREFIX = "https://spdx.dev/Document"
KINDS = ("provenance", "sbom", "signature")
MAX_DOCUMENT_BYTES = 4 << 20
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_REPOSITORY = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+")
_CHALLENGE = re.compile(r'(\w+)="([^"]*)"')
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


class ReferrerError(Exception):
    """Raised when the referrers cannot be read or do not hold the required evidence."""


def _require_protected(url: str) -> None:
    """Refuse an address that is neither ``https`` nor ``http`` on the loopback interface."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
    except ValueError as error:
        raise ReferrerError(f"{url!r} is not an address: {error}") from error
    if not host or not (parts.scheme == "https" or (parts.scheme == "http" and host in _LOOPBACK)):
        raise ReferrerError(f"{url!r} is not an https address")


class _ProtectedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an address that the tool would open itself."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Return the request for the new address, without the authorisation of the old one."""
        _require_protected(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_ProtectedRedirect)


def _request(url: str, accept: str | None, authorisation: str | None) -> urllib.request.Request:
    """Prepare one ``GET`` whose authorisation stays with the address it is meant for."""
    _require_protected(url)
    request = urllib.request.Request(url, headers={} if accept is None else {"Accept": accept})
    if authorisation is not None:
        # an ordinary header goes along with a redirect, to whatever host that names
        request.add_unredirected_header("Authorization", authorisation)
    return request


class Registry:
    """A minimal OCI distribution client: bearer tokens, manifests and blobs.

    Parameters
    ----------
    base : str
        Registry base URL, such as ``https://ghcr.io``.
    repository : str
        Repository path, such as ``anulum/sc-neurocore``.
    credentials : tuple[str, str] | None, default=None
        Basic credentials for the token request, or ``None`` for an anonymous token.
    """

    def __init__(
        self, base: str, repository: str, credentials: tuple[str, str] | None = None
    ) -> None:
        self.base = base.rstrip("/")
        self.repository = repository
        self.credentials = credentials
        self.token: str | None = None

    def _send(self, url: str, accept: str) -> tuple[int, bytes, str]:
        """Return the status, body and own challenge of one ``GET``, keeping error statuses."""
        request = _request(url, accept, None if self.token is None else f"Bearer {self.token}")
        try:
            with _OPENER.open(request, timeout=30) as response:
                return response.status, response.read(MAX_DOCUMENT_BYTES + 1), ""
        except urllib.error.HTTPError as error:
            with error:
                # a redirect target that asks for credentials is not the registry
                asked = error.url == url
                return error.code, b"", error.headers.get("WWW-Authenticate", "") if asked else ""
        except urllib.error.URLError as error:
            raise ReferrerError(f"cannot reach {url}: {error.reason}") from error

    def _authorise(self, challenge: str) -> None:
        """Fetch a bearer token for the ``WWW-Authenticate`` challenge."""
        scheme, _, parameters = challenge.partition(" ")
        fields = dict(_CHALLENGE.findall(parameters))
        if scheme.lower() != "bearer" or "realm" not in fields:
            raise ReferrerError(f"unsupported registry challenge: {challenge!r}")
        query = {key: fields[key] for key in ("service", "scope") if key in fields}
        url = fields["realm"] + ("?" + urllib.parse.urlencode(query) if query else "")
        basic = None
        if self.credentials is not None:
            pair = ":".join(self.credentials).encode("utf-8")
            basic = "Basic " + base64.b64encode(pair).decode("ascii")
        request = _request(url, None, basic)
        try:
            with _OPENER.open(request, timeout=30) as response:
                answer = json.loads(response.read(MAX_DOCUMENT_BYTES))
        except (urllib.error.URLError, ValueError) as error:
            raise ReferrerError(f"cannot get a registry token from {url}: {error}") from error
        token = (
            (answer.get("token") or answer.get("access_token"))
            if isinstance(answer, dict)
            else None
        )
        if not isinstance(token, str) or not token:
            raise ReferrerError(f"the registry token answer from {url} holds no token")
        self.token = token

    def get(self, path: str, accept: str) -> tuple[int, bytes]:
        """Return the status and body of ``GET /v2/<repository>/<path>``.

        A ``401`` with a bearer challenge is answered once with a token, then retried.

        Parameters
        ----------
        path : str
            Path below the repository, such as ``manifests/<digest>``.
        accept : str
            Media types for the ``Accept`` header.

        Returns
        -------
        tuple[int, bytes]
            The final status and body.

        Raises
        ------
        ReferrerError
            When the registry cannot be reached, the token cannot be fetched, an address is
            not protected, or a body exceeds ``MAX_DOCUMENT_BYTES``.
        """
        url = f"{self.base}/v2/{self.repository}/{path}"
        status, body, challenge = self._send(url, accept)
        if status == 401 and self.token is None:
            self._authorise(challenge)
            status, body, challenge = self._send(url, accept)
        if len(body) > MAX_DOCUMENT_BYTES:
            raise ReferrerError(f"{url} answered more than {MAX_DOCUMENT_BYTES} bytes")
        return status, body


def _document(body: bytes, what: str) -> dict[str, object]:
    """Decode ``body`` as one JSON object."""
    try:
        value = json.loads(body)
    except ValueError as error:
        raise ReferrerError(f"{what} is not JSON: {error}") from error
    if not isinstance(value, dict):
        raise ReferrerError(f"{what} is not a JSON object")
    return value


def referrer_index(registry: Registry, digest: str) -> tuple[str, list[dict[str, object]]]:
    """Return how the referrers were found and their index entries.

    Parameters
    ----------
    registry : Registry
        The image's registry and repository.
    digest : str
        The image digest, ``sha256:<hex>``.

    Returns
    -------
    tuple[str, list[dict[str, object]]]
        ``"api"``, ``"tag"`` or ``"none"``, and the index's manifest entries.

    Raises
    ------
    ReferrerError
        When the registry answers anything but 200 or 404, or the index is malformed.
    """
    status, body = registry.get(f"referrers/{digest}", INDEX)
    source = "api"
    if status == 404:
        source = "tag"
        status, body = registry.get(f"manifests/{digest.replace(':', '-')}", INDEX)
        if status == 404:
            return "none", []
    if status != 200:
        raise ReferrerError(f"the registry answered {status} for the referrers of {digest}")
    manifests = _document(body, "the referrers index").get("manifests")
    if not isinstance(manifests, list) or not all(isinstance(m, dict) for m in manifests):
        raise ReferrerError("the referrers index has no list of manifest entries")
    return source, manifests


def _verified_blob(registry: Registry, digest: str) -> bytes:
    """Fetch the blob ``digest`` and check that its bytes hash to it."""
    status, body = registry.get(f"blobs/{digest}", "*/*")
    if status != 200:
        raise ReferrerError(f"the registry answered {status} for blob {digest}")
    if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
        raise ReferrerError(f"blob {digest} does not hash to its digest")
    return body


def classify(registry: Registry, image_digest: str, entry: Mapping[str, object]) -> dict[str, str]:
    """Read one referrer and say what it is.

    Parameters
    ----------
    registry : Registry
        The image's registry and repository.
    image_digest : str
        The image digest every referrer must name as its subject.
    entry : Mapping[str, object]
        One manifest entry of the referrers index.

    Returns
    -------
    dict[str, str]
        The referrer's ``digest``, ``artifactType``, ``kind`` (``provenance``, ``sbom``,
        ``signature``, ``attestation`` for another predicate, or ``other``) and, for an
        attestation, its ``predicateType``.

    Raises
    ------
    ReferrerError
        When the referrer manifest cannot be read, names another subject, or its bundle
        is malformed.
    """
    digest = entry.get("digest")
    if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
        raise ReferrerError(f"a referrers index entry has no sha256 digest: {entry!r}")
    status, body = registry.get(f"manifests/{digest}", MANIFEST)
    if status != 200:
        raise ReferrerError(f"the registry answered {status} for referrer {digest}")
    manifest = _document(body, f"referrer {digest}")
    subject = manifest.get("subject")
    if not isinstance(subject, dict) or subject.get("digest") != image_digest:
        raise ReferrerError(f"referrer {digest} does not name {image_digest} as its subject")
    artifact_type = str(manifest.get("artifactType") or "")
    found = {"digest": digest, "artifactType": artifact_type, "kind": "other"}
    layers = manifest.get("layers")
    if artifact_type != BUNDLE or not isinstance(layers, list) or not layers:
        return found
    kind, predicate = _bundle_kind(registry, digest, image_digest, layers[0])
    found["kind"] = kind
    if predicate is not None:
        found["predicateType"] = predicate
    return found


def _bundle_kind(
    registry: Registry, referrer: str, image_digest: str, layer: object
) -> tuple[str, str | None]:
    """Read the Sigstore bundle in ``layer`` and return its kind and in-toto predicate."""
    blob = layer.get("digest") if isinstance(layer, dict) else None
    if not isinstance(blob, str) or _DIGEST.fullmatch(blob) is None:
        raise ReferrerError(f"referrer {referrer} has no sha256 bundle layer")
    bundle = _document(_verified_blob(registry, blob), f"the bundle of referrer {referrer}")
    if isinstance(bundle.get("messageSignature"), dict):
        return "signature", None
    envelope = bundle.get("dsseEnvelope")
    payload = envelope.get("payload") if isinstance(envelope, dict) else None
    if not isinstance(payload, str):
        raise ReferrerError(f"the bundle of referrer {referrer} is neither a signature nor DSSE")
    try:
        statement = _document(base64.b64decode(payload, validate=True), "a DSSE payload")
    except ValueError as error:
        raise ReferrerError(f"the DSSE payload of referrer {referrer} is not base64") from error
    _require_subject(statement, image_digest, referrer)
    predicate = str(statement.get("predicateType", ""))
    if predicate == COSIGN_SIGN:
        return "signature", predicate
    if predicate == PROVENANCE:
        return "provenance", predicate
    if predicate.startswith(SPDX_PREFIX):
        return "sbom", predicate
    return "attestation", predicate


def _require_subject(statement: Mapping[str, object], image_digest: str, referrer: str) -> None:
    """Refuse an in-toto statement none of whose subjects is the image digest."""
    algorithm, _, value = image_digest.partition(":")
    subjects = statement.get("subject")
    entries = subjects if isinstance(subjects, list) else []
    for entry in entries:
        digests = entry.get("digest") if isinstance(entry, dict) else None
        if isinstance(digests, dict) and digests.get(algorithm) == value:
            return
    raise ReferrerError(f"the statement in referrer {referrer} is not about {image_digest}")


def check(registry: Registry, digest: str, required: Sequence[str]) -> dict[str, object]:
    """List the referrers of ``digest`` and require each kind in ``required``.

    Parameters
    ----------
    registry : Registry
        The image's registry and repository.
    digest : str
        The image digest, ``sha256:<hex>``.
    required : Sequence[str]
        Kinds that must be present, from ``KINDS``.

    Returns
    -------
    dict[str, object]
        The listing: ``repository``, ``digest``, ``source`` and ``referrers``.

    Raises
    ------
    ReferrerError
        When a referrer cannot be read, or a required kind is missing.
    """
    source, entries = referrer_index(registry, digest)
    referrers = [classify(registry, digest, entry) for entry in entries]
    present = {referrer["kind"] for referrer in referrers}
    missing = [kind for kind in required if kind not in present]
    if missing:
        raise ReferrerError(
            f"{registry.repository}@{digest} lacks {', '.join(missing)} among "
            f"{len(referrers)} referrer(s) found through the {source}"
        )
    return {
        "repository": registry.repository,
        "digest": digest,
        "source": source,
        "referrers": referrers,
    }


def summary(listing: Mapping[str, object]) -> str:
    """Return one line naming the kinds a listing holds and how they were found.

    Parameters
    ----------
    listing : Mapping[str, object]
        A listing returned by :func:`check`.

    Returns
    -------
    str
        For example ``provenance, sbom, signature through the tag``.
    """
    referrers = listing.get("referrers")
    entries = referrers if isinstance(referrers, list) else []
    kinds = sorted({str(entry.get("kind")) for entry in entries if isinstance(entry, dict)})
    return f"{', '.join(kinds) or 'none'} through the {listing.get('source')}"


def _require_names(digest: str, repository: str) -> None:
    """Refuse a digest or a repository that is not written the way the registry writes it."""
    if _DIGEST.fullmatch(digest) is None:
        raise ReferrerError(f"--digest must be sha256:<64 hex>, got {digest!r}")
    if _REPOSITORY.fullmatch(repository) is None:
        raise ReferrerError(f"--repository must be a lowercase owner/name, got {repository!r}")


def _credentials(
    environ: Mapping[str, str], username_env: str | None, password_env: str | None
) -> tuple[str, str] | None:
    """Read basic credentials from the named environment variables, if any are named."""
    if username_env is None and password_env is None:
        return None
    if username_env is None or password_env is None:
        raise ReferrerError("--username-env and --password-env go together")
    values = (environ.get(username_env, ""), environ.get(password_env, ""))
    if not all(values):
        raise ReferrerError(f"{username_env} and {password_env} must both be set")
    return values


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Check the referrers of one image digest and write the listing.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``sys.argv[1:]`` when not given.
    environ : Mapping[str, str] | None, default=None
        Environment the credential variables are read from; ``os.environ`` when not given.

    Returns
    -------
    int
        ``0`` when every required kind is present, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", required=True, help="Registry base URL.")
    parser.add_argument("--repository", required=True, help="Repository, e.g. owner/name.")
    parser.add_argument("--digest", required=True, help="Image digest, sha256:<hex>.")
    parser.add_argument(
        "--require", action="append", choices=KINDS, default=[], help="A kind that must be present."
    )
    parser.add_argument("--username-env", default=None, help="Variable holding the username.")
    parser.add_argument("--password-env", default=None, help="Variable holding the password.")
    parser.add_argument("--output", type=Path, default=None, help="Write the listing here.")
    args = parser.parse_args(argv)
    try:
        _require_names(args.digest, args.repository)
        credentials = _credentials(
            os.environ if environ is None else environ, args.username_env, args.password_env
        )
        registry = Registry(args.registry, args.repository, credentials)
        listing = check(registry, args.digest, args.require)
    except ReferrerError as error:
        print(f"image referrers: {error}", file=sys.stderr)
        return 1
    text = json.dumps(listing, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    print(f"{args.repository}@{args.digest}: {summary(listing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

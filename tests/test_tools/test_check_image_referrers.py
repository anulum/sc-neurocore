# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — image referrer check tests
"""``tools/check_image_referrers.py`` against a real local OCI distribution endpoint.

The endpoint is a real HTTP server on the loopback interface that serves real OCI index
and manifest documents and real Sigstore bundle blobs, addressed by their own sha256
digests, through both the referrers API and the referrers tag fallback, with and without
bearer-token authentication. ``docker.yml`` runs the same tool against the registry
it pushed to.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tools.check_image_referrers import (
    BUNDLE,
    COSIGN_SIGN,
    INDEX,
    MANIFEST,
    MAX_DOCUMENT_BYTES,
    PROVENANCE,
    ReferrerError,
    Registry,
    check,
    main,
    summary,
)
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "anulum/sc-neurocore"
IMAGE = "sha256:" + hashlib.sha256(b"image manifest").hexdigest()


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True).encode("utf-8")


@dataclass
class Origin:
    """Routes the endpoint serves: path below ``/v2/<repository>/`` to status and body."""

    routes: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    token: str | None = None
    challenge: str = ""
    token_answer: bytes = b""
    credentials_seen: list[str] = field(default_factory=list)
    redirects: dict[str, str] = field(default_factory=dict)
    authorisations_seen: list[str] = field(default_factory=list)

    def add_referrer(
        self, bundle: Mapping[str, object] | None, *, subject: str = IMAGE, artifact: str = BUNDLE
    ) -> dict[str, object]:
        """Store a bundle blob and its referrer manifest; return the index entry."""
        layers: list[dict[str, object]] = []
        if bundle is not None:
            blob = _json(bundle)
            self.routes[f"blobs/{_digest(blob)}"] = (200, blob)
            layers.append({"mediaType": artifact, "digest": _digest(blob), "size": len(blob)})
        manifest = _json(
            {
                "schemaVersion": 2,
                "mediaType": MANIFEST,
                "artifactType": artifact,
                "layers": layers,
                "subject": {"mediaType": MANIFEST, "digest": subject, "size": 14},
            }
        )
        self.routes[f"manifests/{_digest(manifest)}"] = (200, manifest)
        return {"mediaType": MANIFEST, "digest": _digest(manifest), "artifactType": artifact}

    def publish(self, entries: list[dict[str, object]], *, through: str) -> None:
        """Serve ``entries`` through the referrers API or only the fallback tag."""
        index = _json({"schemaVersion": 2, "mediaType": INDEX, "manifests": entries})
        if through == "api":
            self.routes[f"referrers/{IMAGE}"] = (200, index)
        else:
            self.routes[f"referrers/{IMAGE}"] = (404, b"")
            self.routes[f"manifests/{IMAGE.replace(':', '-')}"] = (200, index)


def _statement(predicate: str, subject: str = IMAGE) -> dict[str, object]:
    algorithm, _, value = subject.partition(":")
    payload = _json(
        {
            "_type": "https://in-toto.io/Statement/v1",
            "subject": [{"name": "image", "digest": {algorithm: value}}],
            "predicateType": predicate,
        }
    )
    return {
        "mediaType": BUNDLE,
        "dsseEnvelope": {
            "payload": base64.b64encode(payload).decode("ascii"),
            "payloadType": "application/vnd.in-toto+json",
            "signatures": [],
        },
    }


SIGNATURE = _statement(COSIGN_SIGN)
MESSAGE_SIGNATURE: dict[str, object] = {
    "mediaType": BUNDLE,
    "messageSignature": {"messageDigest": {"algorithm": "SHA2_256"}, "signature": "c2ln"},
}
SBOM = _statement("https://spdx.dev/Document/v2.3")
PROVENANCE_BUNDLE = _statement(PROVENANCE)


class _Handler(BaseHTTPRequestHandler):
    origin: Origin

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        origin = self.origin
        origin.authorisations_seen.append(self.headers.get("Authorization", ""))
        if self.path.startswith("/token"):
            origin.credentials_seen.append(self.headers.get("Authorization", ""))
            self._answer(200, origin.token_answer)
            return
        if (
            origin.token is not None
            and self.headers.get("Authorization") != f"Bearer {origin.token}"
        ):
            self.send_response(401)
            self.send_header("WWW-Authenticate", origin.challenge)
            self.end_headers()
            return
        path = self.path.removeprefix(f"/v2/{REPOSITORY}/")
        if path in origin.redirects:
            self.send_response(307)
            self.send_header("Location", origin.redirects[path])
            self.end_headers()
            return
        self._answer(*origin.routes.get(path, (404, b"")))

    def _answer(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def _served() -> Iterator[tuple[Origin, str]]:
    """Serve a fresh origin on the loopback interface; yield it and its base URL."""
    origin = Origin()
    handler = type("Handler", (_Handler,), {"origin": origin})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield origin, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def served() -> Iterator[tuple[Origin, str]]:
    """Serve the registry of a test."""
    with _served() as registry:
        yield registry


def _complete(origin: Origin, *, through: str) -> None:
    origin.publish(
        [
            origin.add_referrer(PROVENANCE_BUNDLE),
            origin.add_referrer(SBOM),
            origin.add_referrer(SIGNATURE),
        ],
        through=through,
    )


@pytest.mark.parametrize("through", ["api", "tag"])
def test_the_three_release_referrers_are_found_through_either_path(
    served: tuple[Origin, str], through: str
) -> None:
    """Provenance, SBOM and signature are classified whether the API or the tag holds them."""
    origin, base = served
    _complete(origin, through=through)
    listing = check(Registry(base, REPOSITORY), IMAGE, ["provenance", "sbom", "signature"])
    assert listing["source"] == through
    referrers = listing["referrers"]
    assert isinstance(referrers, list)
    assert sorted(entry["kind"] for entry in referrers) == ["provenance", "sbom", "signature"]
    assert {entry.get("predicateType") for entry in referrers} == {
        PROVENANCE,
        "https://spdx.dev/Document/v2.3",
        COSIGN_SIGN,
    }
    assert summary(listing) == f"provenance, sbom, signature through the {through}"


def test_a_bare_message_signature_bundle_counts_as_a_signature(served: tuple[Origin, str]) -> None:
    """A bundle holding a message signature instead of a DSSE statement is a signature."""
    origin, base = served
    origin.publish([origin.add_referrer(MESSAGE_SIGNATURE)], through="api")
    listing = check(Registry(base, REPOSITORY), IMAGE, ["signature"])
    referrers = listing["referrers"]
    assert isinstance(referrers, list)
    assert [entry.get("predicateType") for entry in referrers] == [None]


def test_a_missing_kind_is_named_and_other_artefacts_do_not_count(
    served: tuple[Origin, str],
) -> None:
    """An unrelated artefact, another predicate or an empty bundle manifest is not evidence."""
    origin, base = served
    origin.publish(
        [
            origin.add_referrer(PROVENANCE_BUNDLE),
            origin.add_referrer(_statement("https://example.test/other/v1")),
            origin.add_referrer(SIGNATURE, artifact="application/vnd.example.other"),
            origin.add_referrer(None),
        ],
        through="tag",
    )
    with pytest.raises(ReferrerError, match="lacks sbom, signature among 4 referrer"):
        check(Registry(base, REPOSITORY), IMAGE, ["provenance", "sbom", "signature"])
    listing = check(Registry(base, REPOSITORY), IMAGE, ["provenance"])
    referrers = listing["referrers"]
    assert isinstance(referrers, list)
    assert sorted(entry["kind"] for entry in referrers) == [
        "attestation",
        "other",
        "other",
        "provenance",
    ]


def test_an_image_without_referrers_reads_as_none(served: tuple[Origin, str]) -> None:
    """No API and no fallback tag means no referrers, which fails any requirement."""
    origin, base = served
    origin.routes[f"referrers/{IMAGE}"] = (404, b"")
    listing = check(Registry(base, REPOSITORY), IMAGE, [])
    assert (listing["source"], listing["referrers"], summary(listing)) == (
        "none",
        [],
        "none through the none",
    )
    with pytest.raises(ReferrerError, match="lacks signature among 0 referrer"):
        check(Registry(base, REPOSITORY), IMAGE, ["signature"])


def _dsse(payload: bytes) -> dict[str, object]:
    """Wrap a payload in the envelope of an attestation."""
    return {"dsseEnvelope": {"payload": base64.b64encode(payload).decode("ascii")}}


#: Referrers with a broken bundle or subject: the bundle and the image its manifest names.
_BROKEN_REFERRERS: dict[str, tuple[dict[str, object], str]] = {
    "wrong subject": (SIGNATURE, _digest(b"other")),
    "neither signature nor DSSE": ({"mediaType": BUNDLE}, IMAGE),
    "payload not base64": ({"dsseEnvelope": {"payload": "not base64!"}}, IMAGE),
    "statement about another image": (
        _statement(COSIGN_SIGN, subject=_digest(b"other image")),
        IMAGE,
    ),
    "statement without subjects": (
        _dsse(_json({"predicateType": COSIGN_SIGN, "subject": "image"})),
        IMAGE,
    ),
    "payload not an object": (_dsse(b"[1]"), IMAGE),
}
#: Answers of the registry that are no index of referrers.
_BROKEN_ANSWERS = {
    "index not json": (200, b"not json"),
    "index not an object": (200, b"[]"),
    "index without manifests": (200, b'{"manifests": "none"}'),
    "server error": (500, b""),
    "oversized": (200, b" " * (MAX_DOCUMENT_BYTES + 1)),
}


def _tampered(origin: Origin, case: str) -> None:
    """Serve one kind of evidence that must be refused."""
    if case in _BROKEN_ANSWERS:
        origin.routes[f"referrers/{IMAGE}"] = _BROKEN_ANSWERS[case]
        return
    bundle, subject = _BROKEN_REFERRERS.get(case, (SIGNATURE, IMAGE))
    entry = origin.add_referrer(bundle, subject=subject)
    blob = next(path for path in origin.routes if path.startswith("blobs/"))
    if case == "blob altered":
        origin.routes[blob] = (200, b'{"messageSignature": {}}')
    elif case == "blob missing":
        del origin.routes[blob]
    elif case == "referrer missing":
        entry = {"digest": _digest(b"absent")}
    elif case == "entry without digest":
        entry = {"mediaType": MANIFEST}
    elif case == "layer without digest":
        path = f"manifests/{entry['digest']}"
        manifest = json.loads(origin.routes[path][1])
        manifest["layers"] = [{"mediaType": BUNDLE}]
        origin.routes[path] = (200, _json(manifest))
    origin.publish([entry], through="api")


_TAMPERING = {
    "wrong subject": "does not name",
    "blob altered": "does not hash to its digest",
    "blob missing": "answered 404 for blob",
    "referrer missing": "answered 404 for referrer",
    "entry without digest": "has no sha256 digest",
    "neither signature nor DSSE": "neither a signature nor DSSE",
    "payload not base64": "is not base64",
    "payload not an object": "is not a JSON object",
    "statement about another image": "is not about",
    "statement without subjects": "is not about",
    "layer without digest": "has no sha256 bundle layer",
    "index not json": "is not JSON",
    "index not an object": "is not a JSON object",
    "index without manifests": "no list of manifest entries",
    "server error": "answered 500 for the referrers",
    "oversized": "answered more than",
}


@pytest.mark.parametrize("case", sorted(_TAMPERING))
def test_malformed_or_tampered_referrers_are_refused(served: tuple[Origin, str], case: str) -> None:
    """Every malformed document, wrong binding or wrong digest stops the check."""
    origin, base = served
    _tampered(origin, case)
    with pytest.raises(ReferrerError, match=_TAMPERING[case]):
        check(Registry(base, REPOSITORY), IMAGE, [])


def _challenge(base: str) -> str:
    return (
        f'Bearer realm="{base}/token",service="registry.test",scope="repository:{REPOSITORY}:pull"'
    )


def test_a_bearer_challenge_is_answered_with_the_given_credentials(
    served: tuple[Origin, str],
) -> None:
    """A 401 is answered once with a token fetched with basic credentials, then retried."""
    origin, base = served
    _complete(origin, through="tag")
    origin.token, origin.challenge = "granted", _challenge(base)
    origin.token_answer = _json({"token": "granted"})
    listing = check(Registry(base, REPOSITORY, ("seat", "secret")), IMAGE, ["signature"])
    assert listing["source"] == "tag"
    expected = "Basic " + base64.b64encode(b"seat:secret").decode("ascii")
    assert origin.credentials_seen == [expected]


def test_an_anonymous_token_and_an_access_token_answer_are_accepted(
    served: tuple[Origin, str],
) -> None:
    """Without credentials the token is anonymous; ``access_token`` is read as well."""
    origin, base = served
    _complete(origin, through="api")
    origin.token, origin.challenge = "granted", f'Bearer realm="{base}/token"'
    origin.token_answer = _json({"access_token": "granted"})
    check(Registry(base, REPOSITORY), IMAGE, ["signature"])
    assert origin.credentials_seen == [""]


@pytest.mark.parametrize(
    ("challenge", "answer", "reason"),
    [
        ('Basic realm="registry"', b"", "unsupported registry challenge"),
        ('Bearer service="registry.test"', b"", "unsupported registry challenge"),
        ("{base}", b'{"token": ""}', "holds no token"),
        ("{base}", b"[]", "holds no token"),
        ("{base}", b"not json", "cannot get a registry token"),
    ],
)
def test_a_challenge_that_cannot_be_answered_is_refused(
    served: tuple[Origin, str], challenge: str, answer: bytes, reason: str
) -> None:
    """A non-bearer challenge, a realm-less one or a token answer without a token stops."""
    origin, base = served
    _complete(origin, through="api")
    origin.token = "granted"
    origin.challenge = _challenge(base) if challenge == "{base}" else challenge
    origin.token_answer = answer
    with pytest.raises(ReferrerError, match=reason):
        check(Registry(base, REPOSITORY), IMAGE, [])


@pytest.mark.parametrize(
    "realm",
    [
        "http://registry.example/token",
        "file:///etc/hostname",
        "ftp://registry.example/token",
        "https:///token",
        "/token",
        "https://[registry",
    ],
)
def test_a_token_address_without_protection_never_sees_the_credentials(
    served: tuple[Origin, str], realm: str
) -> None:
    """The registry names the token address, so a plain or a local one is refused unopened."""
    origin, base = served
    origin.token, origin.challenge = "granted", f'Bearer realm="{realm}"'
    with pytest.raises(ReferrerError, match="is not an (https )?address"):
        check(Registry(base, REPOSITORY, ("seat", "secret")), IMAGE, [])
    assert origin.authorisations_seen == [""]


def test_a_registry_without_protection_is_refused() -> None:
    """A plain ``http`` registry is refused before anything is sent."""
    with pytest.raises(ReferrerError, match="is not an https address"):
        check(Registry("http://registry.example", REPOSITORY), IMAGE, [])


def test_a_redirect_target_gets_no_token(served: tuple[Origin, str]) -> None:
    """A blob store that the registry redirects to answers without having seen the token."""
    origin, base = served
    _complete(origin, through="api")
    origin.token, origin.challenge = "granted", _challenge(base)
    origin.token_answer = _json({"token": "granted"})
    with _served() as (store, address):
        for path in [path for path in origin.routes if path.startswith("blobs/")]:
            store.routes[path] = origin.routes.pop(path)
            origin.redirects[path] = f"{address}/v2/{REPOSITORY}/{path}"
        check(Registry(base, REPOSITORY), IMAGE, ["provenance", "sbom", "signature"])
        assert store.authorisations_seen == ["", "", ""]
    assert origin.authorisations_seen.count("Bearer granted") == 7


def test_a_redirect_target_cannot_ask_for_the_credentials(served: tuple[Origin, str]) -> None:
    """Only the registry names the token service; the challenge of another host is refused."""
    origin, base = served
    with _served() as (store, address):
        origin.redirects[f"referrers/{IMAGE}"] = f"{address}/v2/{REPOSITORY}/referrers/{IMAGE}"
        store.token, store.challenge = "granted", _challenge(address)
        store.token_answer = _json({"token": "granted"})
        with pytest.raises(ReferrerError, match="unsupported registry challenge"):
            check(Registry(base, REPOSITORY, ("seat", "secret")), IMAGE, [])
        assert (store.authorisations_seen, store.credentials_seen) == ([""], [])


def test_a_redirect_to_an_address_without_protection_is_refused(
    served: tuple[Origin, str],
) -> None:
    """The same rule holds for the address that a redirect names."""
    origin, base = served
    origin.redirects[f"referrers/{IMAGE}"] = "http://registry.example/index"
    with pytest.raises(ReferrerError, match="'http://registry.example/index' is not an https"):
        check(Registry(base, REPOSITORY), IMAGE, [])


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_an_unreachable_registry_on_the_loopback_interface_is_reported(host: str) -> None:
    """Each name of the loopback interface is asked over ``http``; a refusal is reported."""
    port = _closed_port()
    with pytest.raises(ReferrerError, match="cannot reach"):
        check(Registry(f"http://{host}:{port}", REPOSITORY), IMAGE, [])


def test_an_unreachable_token_realm_is_reported(served: tuple[Origin, str]) -> None:
    """A realm that refuses the connection is reported as a token failure."""
    origin, base = served
    origin.token = "granted"
    origin.challenge = f'Bearer realm="http://127.0.0.1:{_closed_port()}/token"'
    with pytest.raises(ReferrerError, match="cannot get a registry token"):
        check(Registry(base, REPOSITORY), IMAGE, [])


def test_main_writes_the_listing_and_reads_credentials_from_the_environment(
    served: tuple[Origin, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line requires the kinds, uses the named variables and writes JSON."""
    origin, base = served
    _complete(origin, through="tag")
    origin.token, origin.challenge = "granted", _challenge(base)
    origin.token_answer = _json({"token": "granted"})
    environ = {"REGISTRY_USER": "seat", "REGISTRY_PASSWORD": "secret"}
    output = tmp_path / "referrers.json"
    argv = [
        "--registry",
        base,
        "--repository",
        REPOSITORY,
        "--digest",
        IMAGE,
        "--username-env",
        "REGISTRY_USER",
        "--password-env",
        "REGISTRY_PASSWORD",
        "--output",
        str(output),
    ]
    for kind in ("provenance", "sbom", "signature"):
        argv += ["--require", kind]
    assert main(argv, environ) == 0
    assert capsys.readouterr().out.strip() == (
        f"{REPOSITORY}@{IMAGE}: provenance, sbom, signature through the tag"
    )
    assert json.loads(output.read_text(encoding="utf-8"))["digest"] == IMAGE


@pytest.mark.parametrize(
    ("extra", "environment", "reason"),
    [
        (["--digest", "sha256:short"], {}, "--digest must be"),
        (["--repository", "Anulum/X"], {}, "--repository must be"),
        (["--username-env", "REGISTRY_USER"], {}, "go together"),
        (["--username-env", "U", "--password-env", "P"], {"U": "seat"}, "must both be set"),
        (["--require", "signature"], {}, "lacks signature"),
    ],
)
def test_main_reports_refusals_with_exit_one(
    served: tuple[Origin, str],
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    environment: dict[str, str],
    reason: str,
) -> None:
    """Bad arguments, half-named credentials and missing evidence exit 1 with a reason."""
    origin, base = served
    origin.routes[f"referrers/{IMAGE}"] = (404, b"")
    argv = ["--registry", base, "--repository", REPOSITORY, "--digest", IMAGE, *extra]
    assert main(argv, environment) == 1
    assert reason in capsys.readouterr().err


def test_the_script_runs_as_a_program(served: tuple[Origin, str]) -> None:
    """``python tools/check_image_referrers.py`` is the form ``docker.yml`` runs."""
    origin, base = served
    _complete(origin, through="api")
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "check_image_referrers.py"),
            "--registry",
            base,
            "--repository",
            REPOSITORY,
            "--digest",
            IMAGE,
            "--require",
            "signature",
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "through the api" in done.stdout


def test_main_without_an_output_file_only_prints_the_summary(
    served: tuple[Origin, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without ``--output`` the listing is checked and summarised, and nothing is written."""
    origin, base = served
    _complete(origin, through="api")
    argv = ["--registry", base, "--repository", REPOSITORY, "--digest", IMAGE]
    assert main(argv, {}) == 0
    assert capsys.readouterr().out.strip().endswith("through the api")
    assert list(tmp_path.iterdir()) == []

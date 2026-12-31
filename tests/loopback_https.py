# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public HTTPS addresses answered on the loopback address

"""Answer the HTTPS addresses that a tool reads, without the network and without changing the tool.

A tool that reads a fixed public address is started in a process whose proxy is this server. The server opens the tunnel
that the tool asks for, speaks TLS under the name of the public host with a certificate that only this process trusts,
and gives the answers that the test wrote down. The tool's own checks of address, certificate and status all run.
"""

from __future__ import annotations

import ssl
import subprocess
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from tools.host_limits import time_limit


@dataclass
class PublicHosts:
    """The running server.

    Attributes
    ----------
    environment : dict of str to str
        Variables under which a child process reaches the public hosts here, and nothing else.
    requests : list of tuple
        Address and ``User-Agent`` of each request, in order.
    bodies : list of bytes
        What each POST request carried, in order.
    """

    environment: dict[str, str]
    requests: list[tuple[str, str]] = field(default_factory=list)
    bodies: list[bytes] = field(default_factory=list)

    @property
    def addresses(self) -> list[str]:
        """The address of each request."""
        return [address for address, _ in self.requests]


def _certificate(root: Path, hosts: list[str]) -> tuple[Path, Path]:
    """Make a certificate for the hosts and its key, both used by one test."""
    certificate, key = root / "certificate.pem", root / "key.pem"
    names = ",".join(f"DNS:{host}" for host in hosts)
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-nodes", "-days", "2", "-subj", "/CN=loopback"),
            *("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"),
            *("-addext", f"subjectAltName={names}"),
            *("-addext", "keyUsage=critical,digitalSignature,keyCertSign"),
            *("-keyout", str(key), "-out", str(certificate)),
        ],
        capture_output=True,
        check=True,
        timeout=time_limit(60),
    )
    return certificate, key


@contextmanager
def public_hosts(root: Path, answers: Mapping[str, tuple[int, bytes]]) -> Iterator[PublicHosts]:
    """Serve public HTTPS addresses until the block ends.

    Parameters
    ----------
    root : Path
        A directory of the test for the certificate.
    answers : mapping of str to tuple of int and bytes
        Status and body by full address, for example ``https://index.crates.io/3/a/abc``. Any other address of the same
        hosts is answered with 404, and a tunnel to another host is refused.

    Yields
    ------
    PublicHosts
        The variables for the child process and the requests so far.
    """
    hosts = sorted({urlsplit(address).netloc for address in answers})
    certificate, key = _certificate(root, hosts)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, key)

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        host = ""

        def do_CONNECT(self) -> None:
            host, _, port = self.path.partition(":")
            if host not in hosts or port != "443":
                self.send_error(403)
                return
            self.send_response(200)
            self.end_headers()
            self.host = host
            self.connection = tls.wrap_socket(self.connection, server_side=True)
            self.rfile = self.connection.makefile("rb")
            self.wfile = self.connection.makefile("wb")

        def do_GET(self) -> None:
            address = f"https://{self.host}{self.path}"
            served.requests.append((address, self.headers.get("User-Agent", "")))
            status, body = answers.get(address, (404, b""))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self) -> None:
            served.bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.do_GET()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        proxy = f"http://127.0.0.1:{server.server_port}"
        served = PublicHosts(
            {
                **dict.fromkeys(("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"), proxy),
                **dict.fromkeys(("NO_PROXY", "no_proxy"), ""),
                "SSL_CERT_FILE": str(certificate),
            }
        )
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield served
        finally:
            server.shutdown()
            thread.join()


__all__ = ["PublicHosts", "public_hosts"]

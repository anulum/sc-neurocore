# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM, checkpoint loading, and NeuroML I/O security tests

"""Real-transport and real-filesystem security witnesses for local_llm, checkpoints, and NeuroML."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import pytest

from sc_neurocore.adapters.neuroml import import_neuroml
from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMError,
    LocalLLMProvider,
)
from sc_neurocore.security.checkpoint_loading import (
    CheckpointTrustError,
    safe_load_checkpoint,
    safe_load_legacy_checkpoint,
)
from tools.host_limits import time_limit


@contextmanager
def _loopback_server(
    handler_cls: type[BaseHTTPRequestHandler],
) -> Iterator[tuple[str, int]]:
    """Run a real loopback HTTP server bound to an ephemeral port."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ("127.0.0.1", port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=time_limit(300))


def test_local_llm_refuses_http_redirect_and_ignores_proxy() -> None:
    """Refuse 3xx redirects so a local server cannot redirect requests off loopback."""
    target_hits: list[str] = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            target_hits.append(self.path)
            body = b'{"message":{"content":"redirected"}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with _loopback_server(_TargetHandler) as (_, target_port):
        redirect_url = f"http://127.0.0.1:{target_port}/api/chat"

        class _RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    _ = self.rfile.read(length)
                self.send_response(307)
                self.send_header("Location", redirect_url)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        # Exercise direct in-process redirect refusal and a broken-proxy child subprocess.
        with _loopback_server(_RedirectHandler) as (_, redir_port):
            base_url = f"http://127.0.0.1:{redir_port}"
            bridge = LocalLLMBridge(
                LocalLLMConfig(
                    base_url=base_url,
                    provider=LocalLLMProvider.OLLAMA,
                    timeout_sec=time_limit(300),
                )
            )
            with pytest.raises(LocalLLMError, match="redirect"):
                bridge.chat("summarise spikes")

            probe_code = (
                "import sys\n"
                "from sc_neurocore.bridges.local_llm import (\n"
                "    LocalLLMBridge, LocalLLMConfig, LocalLLMError, LocalLLMProvider,\n"
                ")\n"
                f"b = LocalLLMBridge(LocalLLMConfig(base_url={base_url!r}, "
                f"provider=LocalLLMProvider.OLLAMA, timeout_sec={time_limit(300)!r}))\n"
                "try:\n"
                "    b.chat('summarise spikes')\n"
                "    sys.exit(2)\n"
                "except LocalLLMError as exc:\n"
                "    assert 'redirect' in str(exc).lower(), str(exc)\n"
            )
            child_env = {
                **os.environ,
                "HTTP_PROXY": "http://192.0.2.1:1",
                "http_proxy": "http://192.0.2.1:1",
            }
            proc = subprocess.run(
                [sys.executable, "-c", probe_code],
                env=child_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr

    assert target_hits == []


def test_local_llm_enforces_bounded_response_and_error_bodies() -> None:
    """Refuse oversized JSON responses and bound HTTP error body reads."""

    class _LargeBodyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                _ = self.rfile.read(length)
            if self.path.endswith("/error/api/chat"):
                body = b"E" * 40_000
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b'{"message":{"content":"' + (b"A" * 2048) + b'"}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with _loopback_server(_LargeBodyHandler) as (_, port):
        bounded = LocalLLMBridge(
            LocalLLMConfig(
                base_url=f"http://127.0.0.1:{port}",
                provider=LocalLLMProvider.OLLAMA,
                max_response_bytes=512,
                timeout_sec=time_limit(300),
            )
        )
        with pytest.raises(LocalLLMError, match="maximum size"):
            bounded.chat("summarise spikes")

        err_bridge = LocalLLMBridge(
            LocalLLMConfig(
                base_url=f"http://127.0.0.1:{port}/error",
                provider=LocalLLMProvider.OLLAMA,
                timeout_sec=time_limit(300),
            )
        )
        with pytest.raises(LocalLLMError, match="HTTP error 500") as exc_info:
            err_bridge.chat("summarise spikes")
        assert len(str(exc_info.value)) <= 20_000

    with pytest.raises(ValueError, match="max_response_bytes must be a positive integer"):
        LocalLLMConfig(max_response_bytes=0)
    with pytest.raises(ValueError, match="max_response_bytes must be a positive integer"):
        LocalLLMConfig(max_response_bytes=True)


def test_checkpoint_loading_rejects_bool_max_bytes_and_parent_symlinks(tmp_path: Path) -> None:
    """Reject boolean max_bytes, parent symlinks, ENOTDIR, and post-fstat growth."""
    import torch

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    checkpoint = real_dir / "weights.pt"
    torch.save({"w": torch.tensor([1.0])}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    via_parent_symlink = link_dir / "weights.pt"

    with pytest.raises(CheckpointTrustError, match="max_bytes must be a positive integer"):
        safe_load_checkpoint(checkpoint, trusted_sha256={checkpoint.name: digest}, max_bytes=True)

    with pytest.raises(CheckpointTrustError, match="max_bytes must be a positive integer"):
        safe_load_legacy_checkpoint(
            checkpoint, trusted_sha256={checkpoint.name: digest}, max_bytes=True
        )

    with pytest.raises(CheckpointTrustError, match="symlink"):
        safe_load_checkpoint(
            via_parent_symlink,
            trusted_sha256={via_parent_symlink.name: digest},
        )

    with pytest.raises(CheckpointTrustError, match="symlink"):
        safe_load_legacy_checkpoint(
            via_parent_symlink,
            trusted_sha256={via_parent_symlink.name: digest},
        )

    # Full-path digest lookup succeeds when basename is absent from the trusted map.
    loaded = safe_load_checkpoint(checkpoint, trusted_sha256={str(checkpoint.resolve()): digest})
    assert float(loaded["w"][0]) == pytest.approx(1.0)

    # Non-ELOOP OSError (ENOTDIR opening child under a regular file) fails closed.
    with pytest.raises(CheckpointTrustError, match="Unable to open checkpoint path"):
        safe_load_checkpoint(
            checkpoint / "child.pt",
            trusted_sha256={"child.pt": digest},
        )

    # Pseudo-regular file with st_size == 0 whose read exceeds max_bytes fails closed.
    proc_stat = Path(f"/proc/{os.getpid()}/stat")
    if proc_stat.exists():
        with pytest.raises(CheckpointTrustError, match="exceeds maximum allowed size"):
            safe_load_checkpoint(proc_stat, trusted_sha256={"stat": digest}, max_bytes=16)


def test_neuroml_refuses_dtd_entity_expansion_symlinks_and_oversized_files(
    tmp_path: Path,
) -> None:
    """Refuse DTD/entity payloads, symlinks, non-regular paths, and oversized NeuroML files."""
    dtd_doc = tmp_path / "billion_laughs.nml"
    dtd_doc.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE neuroml [<!ENTITY a "xxxxxxxxxx"><!ENTITY b "&a;&a;&a;">]>\n'
        '<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="n">\n'
        "  <notes>&b;</notes>\n"
        "</neuroml>\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DTD|entity|forbidden"):
        import_neuroml(dtd_doc)

    real_dir = tmp_path / "real_nml"
    real_dir.mkdir()
    valid = real_dir / "valid.nml"
    valid.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="n">\n'
        '  <iafCell id="c1" leakReversal="-65mV" thresh="-50mV" reset="-65mV" C="200pF" leakConductance="10nS"/>\n'
        "</neuroml>\n",
        encoding="utf-8",
    )
    link = tmp_path / "link.nml"
    link.symlink_to(valid)
    with pytest.raises(ValueError, match="symlink"):
        import_neuroml(link)

    link_dir = tmp_path / "link_nml_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        import_neuroml(link_dir / "valid.nml")

    with pytest.raises(ValueError, match="maximum allowed size"):
        import_neuroml(valid, max_bytes=32)

    proc_stat = Path(f"/proc/{os.getpid()}/stat")
    if proc_stat.exists():
        with pytest.raises(ValueError, match="maximum allowed size"):
            import_neuroml(proc_stat, max_bytes=16)

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        import_neuroml(valid, max_bytes=True)

    directory = tmp_path / "dir.nml"
    directory.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        import_neuroml(directory)

    missing = tmp_path / "missing.nml"
    with pytest.raises(FileNotFoundError):
        import_neuroml(missing)

    cells: list[Any] = import_neuroml(valid)
    assert len(cells) == 1
    assert cells[0].cell_id == "c1"

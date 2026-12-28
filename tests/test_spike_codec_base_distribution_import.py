# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec package works without the packages the base distribution leaves out

"""The waveform codecs import and round-trip with every package excluded from the wheel blocked."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = """
import importlib.abc
import sys

BLOCKED = {blocked!r}


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if any(name == b or name.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"No module named {{name!r}} (not in the base distribution)")
        return None


sys.meta_path.insert(0, Block())
import numpy as np

from sc_neurocore.spike_codec import LosslessStreamDecoder, LosslessStreamEncoder, WaveformCodec
from sc_neurocore.spike_codec.spike_events import SpikeEventDecoder, SpikeEventEncoder

x = (np.arange(400).reshape(200, 2) % 50 * 64).astype(np.int16)
for backend in ("python", "auto"):
    packet = LosslessStreamEncoder(2, 16, 1, backend).encode(x)
    assert (LosslessStreamDecoder(2, 16, 1, backend).decode(packet, 200) == x).all()
    stream, _ = WaveformCodec(mode="lossless", backend=backend).compress(x)
    assert (WaveformCodec.decompress(stream, backend=backend).waveform == x).all()
    events = SpikeEventEncoder(2, 19531.0, backend=backend).encode(x)
    assert SpikeEventDecoder(2, 20, backend=backend).decode(events, 200).events.shape == (10, 2)
print("ok")
"""


def test_codecs_work_without_packages_excluded_from_the_base_distribution() -> None:
    """Importing the codec package must not need a package the wheel excludes (e.g. world_model)."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["packages"]["find"]["exclude"]
    blocked = sorted({pattern.removesuffix(".*") for pattern in patterns})
    assert "sc_neurocore.world_model" in blocked
    script = textwrap.dedent(_SCRIPT.format(blocked=blocked))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        env=env,
        check=False,
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr[-2000:]


def test_static_discovery_loads_no_numeric_backend() -> None:
    """Read the same eight descriptors through the API and CLI in a fresh interpreter."""
    script = """
import json
import sys
from dataclasses import asdict
from contextlib import redirect_stdout
from io import StringIO

sys.path.insert(0, sys.argv[1])
from sc_neurocore import spike_codec
import ast
from pathlib import Path
stub = ast.parse(Path(spike_codec.__file__).with_suffix(".pyi").read_bytes())
modules = {node.module for node in stub.body if isinstance(node, ast.ImportFrom) and node.level == 1}
assert modules
assert not any(f"{spike_codec.__name__}.{name}" in sys.modules for name in modules)
before = set(sys.modules)
names = dir(spike_codec)
assert modules <= set(names)
assert set(sys.modules) == before
from sc_neurocore.cli import main

descriptors = spike_codec.list_codec_descriptors()
assert len(descriptors) == 8
assert all(spike_codec.describe_codec(item.name) is item for item in descriptors)
output = StringIO()
with redirect_stdout(output):
    assert main(["codec", "discover"]) == 0
expected = json.loads(json.dumps([asdict(item) for item in descriptors]))
assert json.loads(output.getvalue()) == {"codecs": expected}
assert not {"numpy", "scipy", "torch", "sc_neurocore_engine"}.intersection(sys.modules)
assert set(spike_codec.__all__) <= set(dir(spike_codec))
assert spike_codec.codec.SpikeCodec is spike_codec.SpikeCodec
for name in spike_codec.__all__:
    value = getattr(spike_codec, name)
    assert value is getattr(spike_codec, name)
"""
    _run_isolated(script)


def test_codec_module_and_class_share_one_implementation() -> None:
    """Allow package-level module access alongside public class imports."""
    import sc_neurocore.spike_codec as codecs

    assert "codec" in dir(codecs)
    assert codecs.codec.SpikeCodec is codecs.SpikeCodec


def test_concurrent_first_access_returns_the_same_codec() -> None:
    """Hold one lookup after its cache miss while a second thread resolves the class."""
    script = f"""
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

sys.path.insert(0, sys.argv[1])
from sc_neurocore import spike_codec

limit = {time_limit(30)}
entered = Event()
release = Event()


def pause_lookup(frame, event, arg):
    if (event == "call" and frame.f_globals is vars(spike_codec)
            and frame.f_code.co_name == "__getattr__"):
        sys.setprofile(None)
        entered.set()
        assert release.wait(limit)


def first_reader():
    sys.setprofile(pause_lookup)
    try:
        return spike_codec.SpikeCodec
    finally:
        sys.setprofile(None)


with ThreadPoolExecutor(max_workers=1) as pool:
    pending = pool.submit(first_reader)
    try:
        assert entered.wait(limit)
        resolved = spike_codec.SpikeCodec
    finally:
        release.set()
    assert pending.result(timeout=limit) is resolved
"""
    _run_isolated(script)


def _run_isolated(script: str) -> None:
    """Run the program with the same package and an empty module cache.

    Parameters
    ----------
    script : str
        Python source to execute in the child interpreter.
    """
    import sc_neurocore

    root = Path(sc_neurocore.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-IB", "-c", script, str(root)],
        capture_output=True,
        text=True,
        timeout=time_limit(90),
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_public_codec_types_match_runtime_exports() -> None:
    """Check that the distributed stub re-exports each symbol from its defining module."""
    import ast
    from importlib import import_module

    from sc_neurocore import spike_codec

    stub = Path(spike_codec.__file__).with_suffix(".pyi")
    declarations = ast.parse(stub.read_bytes())
    bindings = [
        (alias.asname, node.module, alias.name)
        for node in declarations.body
        if isinstance(node, ast.ImportFrom) and node.level == 1
        for alias in node.names
    ]
    (public,) = [
        ast.literal_eval(node.value)
        for node in declarations.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
    ]
    assert public == spike_codec.__all__
    assert len(public) == len(bindings)
    assert set(public) == {name for name, _, _ in bindings}
    for name, module, symbol in bindings:
        assert name is not None and name == symbol
        original = getattr(import_module(f".{module}", spike_codec.__name__), symbol)
        assert original is getattr(spike_codec, name)

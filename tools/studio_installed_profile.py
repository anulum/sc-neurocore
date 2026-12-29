# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Check the installed Studio against the two release wheels

"""Inspect one isolated Studio interpreter before starting its browser tests.

Run with the installed Python and ``-I``. Read the archives themselves, the
installer's direct references and the installed files. Equal versions alone
cannot distinguish two builds from different revisions. The JSON on stdout
is also the inventory the browser report identifies by its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from importlib import import_module, metadata
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile


def _require(condition: bool, reason: str) -> None:
    """Refuse a failed installation check even under optimised Python."""
    if not condition:
        raise ValueError(reason)


def _origin(module: str) -> Path:
    """Return the installed import path, refusing modules outside the active environment."""
    location = Path(str(import_module(module).__file__)).resolve(strict=True)
    _require(location.is_relative_to(Path(sys.prefix).resolve()), f"Foreign import of {module}")
    return location


def _wheel(module: str, archive: Path) -> dict[str, str | int]:
    """Match the installed distribution, its loaded module and its files to one archive."""
    distribution = metadata.distribution(module)
    reference = json.loads(distribution.read_text("direct_url.json") or "{}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    _require(
        reference.get("archive_info", {}).get("hashes", {}).get("sha256") == digest,
        f"{module} does not come from the supplied wheel",
    )
    site = Path(str(distribution.locate_file(""))).resolve()
    _require(site.is_relative_to(Path(sys.prefix).resolve()), f"Foreign distribution of {module}")
    with ZipFile(archive) as wheel:
        members = [
            name
            for name in wheel.namelist()
            if name.startswith(f"{module}/") and not name.endswith("/")
        ]
        _require(len(members) == len(set(members)), f"Repeated {module} member")
        _require(
            _origin(module).relative_to(site).as_posix() in members, f"Unexpected {module} origin"
        )
        if module == "sc_neurocore_engine":
            binding = _origin(f"{module}.{module}").relative_to(site).as_posix()
            _require(
                binding in members and binding.endswith(tuple(EXTENSION_SUFFIXES)),
                "The installed engine is not the wheel's native extension",
            )
        for member in members:
            path = (site / member).resolve(strict=True)
            _require(path.is_relative_to(site / module), f"Member outside {module}")
            _require(path.read_bytes() == wheel.read(member), f"Installed file differs: {member}")
    _require(import_module(module).__version__ == distribution.version, f"Wrong {module} version")
    return {
        "file": archive.name,
        "sha256": digest,
        "version": distribution.version,
        "members": len(members),
    }


def _training(profile: str) -> None:
    """Check the backend actually importable in this interpreter, including the CPU build."""
    cpu = profile == "cpu"
    _require(
        (find_spec("torch") is not None) == cpu, f"Unexpected PyTorch availability for {profile}"
    )
    _require(find_spec("torchvision") is None, "Unexpected torchvision in the training checks")
    if cpu:
        for package in ("torch", "safetensors"):
            _origin(package)
        torch = import_module("torch")
        _require(
            torch.version.cuda is None
            and torch.version.hip is None
            and torch.__version__.endswith("+cpu"),
            "Training requires the CPU build of PyTorch",
        )


def main() -> None:
    """Print one checked inventory or exit with a diagnostic.

    Parameters come from the command line in the order profile, Python wheel
    and engine wheel. Both distributions must have been installed locally by
    pip in this isolated environment. Import, file and validation errors stop
    the command before it emits an inventory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("base", "cpu"))
    parser.add_argument("core", type=Path)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    _require(
        bool(sys.flags.isolated) and sys.prefix != sys.base_prefix,
        "Use the installed Python with -I",
    )
    core = _wheel("sc_neurocore", args.core)
    native = _wheel("sc_neurocore_engine", args.engine)
    _require(native["version"] == core["version"], "Core and engine versions differ")
    _training(args.profile)
    graph = import_module("sc_neurocore_engine.ir").ScGraphBuilder("installed")
    graph.output("value", graph.input("drive", "i16"))
    _require(not graph.build().verify(), "The installed engine rejected the input graph")
    packages: dict[str, str] = {}
    for dist in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        _require(name not in packages, f"Duplicate installed distribution: {name}")
        packages[name] = dist.version
    print(
        json.dumps(
            {
                "profile": args.profile,
                "python": platform.python_version(),
                "interpreter": sys.executable,
                "prefix": str(Path(sys.prefix).resolve()),
                "module": str(_origin("sc_neurocore")),
                "packages": packages,
                "core": core,
                "engine": native,
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

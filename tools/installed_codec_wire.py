#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Historical packet replay for installed codec wheels

"""Replay historical packets through the accepted wheel's public codec interfaces."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

if TYPE_CHECKING:
    from installed_codec_cases import Output


class WireCase(TypedDict):
    """An ordered historical packet sequence and its original decoded fields."""

    codec: str
    variant: str
    workload: str
    packets: list[str]
    output_sha256: list[str | None]


class WireFixture(TypedDict):
    """The frozen codec source, producing wheel and packet cases."""

    schema: int
    version: str
    source: str
    producer_wheel_sha256: str
    cases: list[WireCase]


def output_fingerprints(output: Output) -> list[str | None]:
    """Fingerprint each field's dtype, shape and little-endian C-order values.

    Parameters
    ----------
    output : tuple of ndarray or None
        Decoder fields in public acquisition order. A missing field is
        represented by None and stays distinct from an empty array.

    Returns
    -------
    list of str or None
        The SHA-256 fingerprint for each present field.
    """
    fingerprints: list[str | None] = []
    for field in output:
        if field is None:
            fingerprints.append(None)
            continue
        dtype = field.dtype.newbyteorder("<")
        header = json.dumps((dtype.str, field.shape), separators=(",", ":")).encode("ascii")
        values = field.astype(dtype, copy=False).tobytes(order="C")
        fingerprints.append(hashlib.sha256(header + values).hexdigest())
    return fingerprints


def main() -> None:
    """Replay historical packets after installed-wheel acceptance.

    The same isolated interpreter must have run the wheel acceptance step.
    Write the replay receipt only after every historical case matches.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(checkout):
        parser.error("run with python -I from outside the checkout")

    # Load the replay plan but import its codecs from the accepted installation.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installed_codec_cases import cases

    accepted = args.acceptance.read_bytes()
    profile = json.loads(accepted)["profile"]
    if profile not in ("python", "native"):
        raise ValueError("historical replay needs Python-only or matched native wheel acceptance")
    backends = ("python", "rust") if profile == "native" else ("python",)
    fixture_bytes = Path(__file__).with_name("installed_codec_wire_v4_3.json").read_bytes()
    fixture = cast(WireFixture, json.loads(fixture_bytes))
    if fixture["schema"] != 1 or len(fixture["cases"]) != 28:
        raise ValueError("expected the complete set of 28 historical codec workloads")
    historical = {
        (entry["codec"], entry["variant"], entry["workload"]): entry for entry in fixture["cases"]
    }
    if len(historical) != len(fixture["cases"]):
        raise ValueError("duplicate historical codec workload")
    plan = {(case.family, case.variant, case.workload): case for case in cases(None)}
    reports = []
    for key, entry in historical.items():
        if key not in plan:
            raise ValueError(f"missing replay workload: {'/'.join(key)}")
        packets = tuple(base64.b64decode(packet, validate=True) for packet in entry["packets"])
        if not packets:
            raise ValueError(f"missing historical packets: {'/'.join(key)}")
        for backend in backends:
            restored = plan[key].run(backend, packets)
            if restored.decoder_backend != backend:
                raise ValueError(f"{'/'.join(key)} did not use the requested {backend} decoder")
            if output_fingerprints(restored.output) != entry["output_sha256"]:
                raise ValueError(
                    f"{'/'.join(key)} changed historical decoded fields with {backend}"
                )
        reports.append(
            {
                "codec": key[0],
                "variant": key[1],
                "workload": key[2],
                "packets": len(packets),
            }
        )
    receipt = {
        "schema": 1,
        "profile": profile,
        "acceptance_sha256": hashlib.sha256(accepted).hexdigest(),
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "reference_version": fixture["version"],
        "reference_source": fixture["source"],
        "producer_wheel_sha256": fixture["producer_wheel_sha256"],
        "decoders": backends,
        "cases": reports,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"{len(reports)} historical codec workloads verified with {', '.join(backends)}")


if __name__ == "__main__":
    main()

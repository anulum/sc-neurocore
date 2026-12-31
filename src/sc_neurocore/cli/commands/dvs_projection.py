# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verify camera projections at the dataset CLI

"""Verify the complete ordered projection before emitting a consumer receipt."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path


def add_dvs_projection_command(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register verification of a pinned Bridge camera projection."""
    verify = actions.add_parser(
        "verify-dvs-projection", help="Verify and decode every batch of a Bridge DVS projection"
    )
    verify.add_argument("directory", type=Path, help="Directory containing projection.json")
    verify.add_argument("--receipt-digest", required=True, help="Independently pinned raw SHA-256")
    verify.add_argument("--scratch", required=True, type=Path, help="Private batch snapshot parent")
    verify.add_argument(
        "--max-bytes", required=True, type=int, help="Physical input byte allowance"
    )
    verify.add_argument("--max-batch-bytes", type=int, default=64 << 20)
    verify.add_argument("--max-receipt-bytes", type=int, default=1 << 20)
    verify.add_argument("--max-batches", type=int, default=4096)
    verify.add_argument(
        "--backend", choices=("auto", "numpy", "go", "rust", "julia", "mojo"), default="auto"
    )
    verify.set_defaults(handler=run_dvs_projection_verify)


def run_dvs_projection_verify(args: argparse.Namespace) -> int:
    """Return a whole-recording consumer receipt, or return a typed refusal."""
    from sc_neurocore.datasets.dvs_projection import open_dvs_projection
    from sc_neurocore.datasets.dvs_projection_receipt import DvsProjectionLimits

    try:
        recording = open_dvs_projection(
            args.directory,
            expected_receipt_digest=args.receipt_digest,
            limits=DvsProjectionLimits(
                args.max_bytes, args.max_batch_bytes, args.max_receipt_bytes, args.max_batches
            ),
            scratch=args.scratch,
            backend=args.backend,
        )
        observed = sha256()
        for batch in recording.batches():
            observed.update(batch.astype("<f8", copy=False).tobytes())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"DVS projection refused: {exc}", file=sys.stderr)
        return 2
    receipt = recording.receipt
    print(
        json.dumps(
            {
                "status": "verified",
                "receipt_digest": receipt.digest,
                "source_digest": receipt.source_digest,
                "target_digest": receipt.target_digest,
                "inventory_digest": receipt.inventory_digest,
                "conversion_digest": receipt.conversion_digest,
                "stream_id": receipt.stream_id,
                "width": receipt.width,
                "height": receipt.height,
                "polarity": receipt.polarity,
                "origin_ticks": str(receipt.origin_ticks),
                "milliseconds_per_tick": str(receipt.milliseconds_per_tick),
                "clock_identity": receipt.clock_identity,
                "source_unit": receipt.source_unit,
                "events": receipt.projected_records,
                "batches": len(receipt.files),
                "dense_digest": "sha256:" + observed.hexdigest(),
                "backend_requested": args.backend,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Batch recording conversion

"""Convert a bounded batch through the installed recording API, one file at a time."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording

MAX_FILES = 256


def _file_key(path: Path) -> Path | tuple[int, int]:
    """Compare existing files by identity and prospective files by resolved path."""
    resolved = path.resolve()
    try:
        info = resolved.stat()
    except OSError:
        # Missing or unreadable inputs still get individual error receipts.
        return resolved
    return info.st_dev, info.st_ino


def main(argv: Sequence[str] | None = None) -> int:
    """Write ordered JSON receipts and return a nonzero status on any file error."""
    try:
        return _run_batch(argv)
    except KeyboardInterrupt:
        print(json.dumps({"error": "codec batch interrupted"}), file=sys.stderr)
        return 130


def _run_batch(argv: Sequence[str] | None) -> int:
    """Validate all paths before processing the inputs in order."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    encode = modes.add_parser("encode", help="write one framed recording per input")
    decode = modes.add_parser("decode", help="verify each recording and export all fields")
    for command in (encode, decode):
        command.add_argument("--output-dir", type=Path, required=True, help="existing directory")
        command.add_argument("--backend", choices=("auto", "python", "rust"), default="auto")
        command.add_argument("inputs", type=Path, nargs="+")
    encode.add_argument("--codec", required=True)
    encode.add_argument("--variant", required=True)
    encode.add_argument("--frame-rows", type=int)
    encode.add_argument("--sample-rate", type=int)
    encode.add_argument("--rows", type=int)
    encode.add_argument("--channels", type=int)
    encode.add_argument("--legacy-rle", action="store_true")
    encode.add_argument("--option", action="append", default=[], metavar="NAME=VALUE")
    encode.add_argument(
        "--max-output-bytes", type=int, metavar="BYTES", help="limit each encoded file"
    )
    decode.add_argument(
        "--max-decoded-bytes", type=int, metavar="BYTES", help="limit decoded data per recording"
    )
    args = parser.parse_args(argv)
    if len(args.inputs) > MAX_FILES:
        parser.error(f"at most {MAX_FILES} inputs per batch")
    if not args.output_dir.is_dir():
        parser.error("--output-dir must be an existing directory")

    options = None
    if args.mode == "encode":
        settings: dict[str, str | int] = {}
        for item in args.option:
            name, _, value = item.partition("=")
            if not name or not value or name in settings:
                parser.error("expected unique NAME=VALUE options")
            try:
                settings[name] = value if name == "entropy" else int(value)
            except ValueError:
                parser.error(f"{name} requires an integer")
        options = RecordingOptions(
            codec=args.codec,
            variant=args.variant,
            frame_rows=args.frame_rows,
            rows=args.rows,
            channels=args.channels,
            sample_rate_hz=args.sample_rate,
            legacy_rle=args.legacy_rle,
            codec_options=settings,
        )

    suffix = ".sc-codec" if options is not None else ".npz"
    outputs = [args.output_dir / (path.name + suffix) for path in args.inputs]
    try:
        if any("\x00" in str(path) for path in args.inputs):
            raise ValueError("input paths cannot contain null characters")
        sources = {_file_key(path) for path in args.inputs}
        targets = {_file_key(path) for path in outputs}
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    if sources & targets or len(targets) != len(outputs):
        parser.error("outputs must be distinct from each other and from all inputs")

    status = 0
    for index, (source, destination) in enumerate(zip(args.inputs, outputs, strict=True)):
        receipt: dict[str, object] = {
            "index": index,
            "input": str(source),
            "output": str(destination),
        }
        try:
            if options is not None:
                saved = encode_recording(
                    source,
                    destination,
                    options,
                    backend=args.backend,
                    max_output_bytes=args.max_output_bytes,
                )
                receipt.update(
                    backend=saved.backend,
                    file=asdict(saved.header),
                    bytes=saved.size_bytes,
                    content_sha256=saved.content_sha256,
                )
            else:
                loaded = decode_recording(
                    source,
                    destination,
                    backend=args.backend,
                    max_decoded_bytes=args.max_decoded_bytes,
                )
                receipt.update(
                    backend=loaded.backend,
                    file=asdict(loaded.header),
                    verified=True,
                    fields=[asdict(field) for field in loaded.fields],
                )
            receipt["ok"] = True
        except (
            OSError,
            ValueError,
            RuntimeError,
            ImportError,
            EOFError,
            OverflowError,
            wave.Error,
        ) as error:
            status = 1
            receipt.update(ok=False, error=str(error), type=type(error).__name__)
        print(json.dumps(receipt, sort_keys=True), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

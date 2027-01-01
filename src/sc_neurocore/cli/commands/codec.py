# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed codec commands

"""Discover, encode, decode, verify and time codecs on real recording files."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
import wave
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..codec.recording import RecordingOptions

_BACKENDS = ("auto", "python", "rust")
_MAX_VERIFY_FILES = 256
_PROCESSING_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    ImportError,
    EOFError,
    OverflowError,
    wave.Error,
)


def _failure(error: Exception) -> dict[str, str]:
    from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal

    kind = error.fault_type if isinstance(error, RecordingRefusal) else type(error).__name__
    return {"error": str(error), "type": kind}


def _source_options(args: argparse.Namespace) -> RecordingOptions:
    from ..codec.recording import RecordingOptions

    options: dict[str, str | int] = {}
    for item in args.option:
        name, equals, value = item.partition("=")
        if not equals or not name or not value or name in options:
            raise ValueError("options must be unique NAME=VALUE pairs")
        options[name] = value if name == "entropy" else int(value)
    return RecordingOptions(
        codec=args.codec,
        variant=args.variant,
        frame_rows=args.frame_rows,
        sample_rate_hz=args.sample_rate,
        rows=args.rows,
        channels=args.channels,
        codec_options=options,
        legacy_rle=args.legacy_rle,
    )


def _discover(args: argparse.Namespace) -> dict[str, object]:
    from sc_neurocore.spike_codec import list_codec_descriptors

    catalogue = list_codec_descriptors()
    result: dict[str, object] = {"codecs": [asdict(item) for item in catalogue]}
    if args.probe:
        from sc_neurocore.spike_codec import probe_codec

        result["availability"] = [
            asdict(probe_codec(item.name, variant.name))
            for item in catalogue
            for variant in item.variants
        ]
    return result


def _inspect(args: argparse.Namespace) -> dict[str, object]:
    if args.file:
        from ..codec.file import read_codec_header

        if args.variant is not None:
            raise ValueError("--variant is only valid when inspecting a catalogue codec")
        with args.file.open("rb") as stream:
            header, _ = read_codec_header(stream)
        return {"file": asdict(header), "verified": False}
    from sc_neurocore.spike_codec import describe_codec, probe_codec

    return {
        "codec": asdict(describe_codec(args.codec)),
        "availability": asdict(probe_codec(args.codec, args.variant)),
    }


def _encode(args: argparse.Namespace) -> dict[str, object]:
    """Write the framed recording within the requested total file size."""
    from ..codec.recording import encode_recording

    result = encode_recording(
        args.input,
        args.output,
        _source_options(args),
        backend=args.backend,
        overwrite=args.force,
        max_output_bytes=args.max_output_bytes,
    )
    return {
        "file": asdict(result.header),
        "backend": result.backend,
        "native_scope": result.native_scope,
        "bytes": result.size_bytes,
        "content_sha256": result.content_sha256,
    }


def _read(args: argparse.Namespace) -> dict[str, object]:
    """Apply the same decoded size limit to verification and export."""
    from ..codec.recording import decode_recording

    output: Path | None = args.output
    result = decode_recording(
        args.input,
        output,
        backend=args.backend,
        field_name=args.field if output is not None else "all",
        overwrite=output is not None and args.force,
        max_decoded_bytes=args.max_decoded_bytes,
    )
    return {
        "file": asdict(result.header),
        "backend": result.backend,
        "native_scope": result.native_scope,
        "fields": [asdict(field) for field in result.fields],
        "verified": True,
    }


def _measure(args: argparse.Namespace, backend: str) -> dict[str, object]:
    from ..codec.recording import open_recording_source, recording_header
    from ..codec.routes import make_file_decoder, make_file_encoder

    options = _source_options(args)
    with open_recording_source(args.input, options) as samples:
        header = recording_header(args.input, samples, options)
        encoder = make_file_encoder(header, backend)
        decoder = make_file_decoder(header, "auto" if backend == "gpu" else backend)
        payload_hash, output_hash = hashlib.sha256(), hashlib.sha256()
        encode_ns = decode_ns = payload_bytes = 0
        for window in samples.windows(header.frame_sizes()):
            before = perf_counter_ns()
            packet = encoder.encode(window)
            encoded = perf_counter_ns()
            decoded = decoder.decode(packet, window.shape[0])
            finished = perf_counter_ns()
            encode_ns += encoded - before
            decode_ns += finished - encoded
            payload_bytes += len(packet)
            payload_hash.update(struct.pack("!I", len(packet)))
            payload_hash.update(packet)
            for name, values in sorted(decoded.items()):
                output_hash.update(name.encode("ascii"))
                output_hash.update(values.tobytes())
    return {
        "file": asdict(header),
        "backend": encoder.backend,
        "decoder_backend": decoder.backend,
        "native_scope": encoder.native_scope,
        "decoder_native_scope": decoder.native_scope,
        "encode_ns": encode_ns,
        "decode_ns": decode_ns,
        "payload_bytes": payload_bytes,
        "packet_sha256": payload_hash.hexdigest(),
        "decoded_sha256": output_hash.hexdigest(),
    }


def _check_benchmark_input(path: Path, expected: str) -> None:
    """Report a changed recording even if the change made a later read invalid."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("benchmark input changed during measurement")


def _benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Measure repeated runs against a single unchanged recording."""
    if not 1 <= args.repetitions <= 100:
        raise ValueError("benchmark repetitions must be between 1 and 100")
    backends = ("python", "rust") if args.backend == "compare" else (args.backend,)
    with args.input.open("rb") as source:
        input_hash = hashlib.file_digest(source, "sha256").hexdigest()
    runs = []
    expected = None
    for index in range(args.repetitions):
        for backend in backends if index % 2 == 0 else reversed(backends):
            try:
                result = _measure(args, backend)
            except ValueError:
                _check_benchmark_input(args.input, input_hash)
                raise
            hashes = (result["packet_sha256"], result["decoded_sha256"])
            if expected is not None and hashes != expected:
                raise ValueError("benchmark backends or repetitions disagree on packets or output")
            expected = hashes
            runs.append(result)
    _check_benchmark_input(args.input, input_hash)
    return {"platform": platform.platform(), "input_sha256": input_hash, "runs": runs}


def _verify_many(args: argparse.Namespace) -> int:
    """Emit one ordered receipt per recording without sharing decoder state."""
    if len(args.inputs) > _MAX_VERIFY_FILES:
        raise ValueError(f"verify-many accepts at most {_MAX_VERIFY_FILES} files")
    status = 0
    for index, path in enumerate(args.inputs):
        request = argparse.Namespace(
            input=path, output=None, backend=args.backend, max_decoded_bytes=args.max_decoded_bytes
        )
        try:
            result = _read(request)
        except _PROCESSING_ERRORS as error:
            status = 1
            result = {"verified": False, **_failure(error)}
        receipt = {"index": index, "input": str(path), **result}
        print(json.dumps(receipt, sort_keys=True, allow_nan=False), flush=True)
    return status


def _report(
    args: argparse.Namespace, execute: Callable[[argparse.Namespace], dict[str, object] | int]
) -> int:
    """Print a single result or preserve the status of a streaming command."""
    try:
        result = execute(args)
        if isinstance(result, int):
            return result
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except KeyboardInterrupt:
        print(json.dumps({"error": "codec command interrupted"}, allow_nan=False), file=sys.stderr)
        return 130
    except _PROCESSING_ERRORS as error:
        print(json.dumps(_failure(error), allow_nan=False), file=sys.stderr)
        return 1
    return 0


def _add_source(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input", type=Path, help="numeric .npy, PCM16 .wav, event .csv or legacy RLE"
    )
    parser.add_argument("--codec", required=True, help="catalogue codec name")
    parser.add_argument("--variant", help="catalogue variant (defaults to the codec's default)")
    parser.add_argument("--frame-rows", type=int, help="maximum source rows per packet")
    parser.add_argument("--sample-rate", type=int, help="sample rate in Hz for an NPY recording")
    parser.add_argument("--rows", type=int, help="total sample rows for event CSV or legacy RLE")
    parser.add_argument("--channels", type=int, help="total channels for event CSV or legacy RLE")
    parser.add_argument("--legacy-rle", action="store_true", help="import legacy BCI spike bytes")
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="repeatable codec option",
    )


def add_codec_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the installed recording codec commands and their file options."""
    codec = subparsers.add_parser("codec", help="discover codecs and process recording files")
    codec.set_defaults(handler=lambda args: _report(args, _discover), probe=False)
    commands = codec.add_subparsers(dest="codec_action", metavar="ACTION")
    discover = commands.add_parser("discover", help="list catalogue codecs and their variants")
    discover.add_argument(
        "--probe", action="store_true", help="check installed backends for every variant"
    )

    inspect = commands.add_parser("inspect", help="inspect catalogue availability or file metadata")
    target = inspect.add_mutually_exclusive_group(required=True)
    target.add_argument("codec", nargs="?", help="catalogue codec name")
    target.add_argument("--file", type=Path, help="file written by codec encode")
    inspect.add_argument("--variant", help="variant to probe")
    inspect.set_defaults(handler=lambda args: _report(args, _inspect))

    encode = commands.add_parser("encode", help="encode a recording to framed codec packets")
    _add_source(encode)
    encode.add_argument("output", type=Path)
    encode.add_argument(
        "--force", action="store_true", help="replace the destination after success"
    )
    encode.add_argument("--backend", choices=(*_BACKENDS, "gpu"), default="auto")
    encode.add_argument(
        "--max-output-bytes", type=int, metavar="BYTES", help="limit the complete encoded file"
    )
    encode.set_defaults(handler=lambda args: _report(args, _encode))

    decode = commands.add_parser("decode", help="verify and decode packet data to NumPy arrays")
    decode.add_argument("input", type=Path)
    decode.add_argument("output", type=Path, help=".npy for one field or .npz for named arrays")
    decode.add_argument(
        "--field",
        choices=("all", "raster", "waveform", "spikes", "events", "power", "offsets"),
        default="all",
    )
    decode.add_argument(
        "--force", action="store_true", help="replace the destination after success"
    )
    decode.set_defaults(handler=lambda args: _report(args, _read))

    verify = commands.add_parser("verify", help="check integrity and decode every packet")
    verify.add_argument("input", type=Path)
    verify.set_defaults(handler=lambda args: _report(args, _read), output=None)

    many = commands.add_parser(
        "verify-many", help=f"verify up to {_MAX_VERIFY_FILES} recordings and emit JSON Lines"
    )
    many.add_argument("inputs", type=Path, nargs="+", metavar="FILE")
    many.set_defaults(handler=lambda args: _report(args, _verify_many))
    for reader in (decode, verify, many):
        reader.add_argument("--backend", choices=_BACKENDS, default="auto")
        reader.add_argument(
            "--max-decoded-bytes",
            type=int,
            metavar="BYTES",
            help="limit the combined size of all decoded fields per recording",
        )

    benchmark = commands.add_parser("benchmark", help="time matched codec round trips")
    _add_source(benchmark)
    benchmark.add_argument("--repetitions", type=int, default=3)
    benchmark.add_argument("--backend", choices=("compare", *_BACKENDS, "gpu"), default="compare")
    benchmark.set_defaults(handler=lambda args: _report(args, _benchmark))

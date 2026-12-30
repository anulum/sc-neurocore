#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — compiled Go/Mojo accelerator backend builder

r"""Build the compiled Go and Mojo accelerator shared libraries.

Each neuron backend is loaded through a ``ctypes`` loader that opens a
``lib<name>.so`` sitting **beside its own source file** (the Go source under
``accel/go/**`` and the Mojo source under ``accel/mojo/**``). The output name
is not always the source name — ``hindmarsh_rose.go`` builds ``libhr.so`` — so
the authoritative source→output pairing is taken from the ``go build`` and
``mojo build`` recipes embedded in the model modules. Parsing those recipes
means this builder cannot drift from what the loaders document.

The shared libraries are gitignored build artefacts, so CI must run this before
the backend/benchmark tests, otherwise every compiled-backend test fails with
``RuntimeError: lib<name>.so is not built``.

A Go library is built into a temporary folder and only the ``.so`` is copied
beside its source: cgo also writes a C header beside its output, and the
header beside the source is the committed ABI that tests pin byte for byte.
A header cgo writes differently is reported in the summary, never written.

On a failed build, print the complete compiler output so the first error is
available in the CI log even when many later warnings follow it. Required
backend failures still exit non-zero.

Usage::

    python tools/build_accel_backends.py --language all
    python tools/build_accel_backends.py --language go --require theta,adex
    python tools/build_accel_backends.py --language mojo \
        --mojo-command "pixi run --manifest-path src/sc_neurocore/accel/mojo/pixi.toml mojo"
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ACCEL_ROOT = _REPO_ROOT / "src" / "sc_neurocore" / "accel"
_PRUNED_DIRS = frozenset({".pixi", "__pycache__", ".git", "node_modules", "target"})

# Authoritative build recipes embedded in the model / accel modules.
_GO_HINT = re.compile(r"buildmode=c-shared -o (lib[a-z0-9_]+\.so) ([a-z0-9_]+\.go)")
_MOJO_HINT = re.compile(
    r"emit shared-lib(?: --target-cpu \S+)? -o (lib[a-z0-9_]+\.so) ([a-z0-9_]+\.mojo)"
)
_MOJO_IMPORTS = re.compile(
    r"mojo build -I (\S+) --emit shared-lib(?: --target-cpu \S+)? -o (lib[a-z0-9_]+\.so)"
)
_REQUIRED_NAME_ALIASES = {
    # The maintained public model is `ermentrout_kopell_map`; its historical
    # Mojo source retains the explicit `_neuron` suffix.
    "ermentrout_kopell_map_neuron": "ermentrout_kopell_map",
}


@dataclass(frozen=True)
class BackendTarget:
    """A single compiled backend: one source file, one output library."""

    language: str  # "go" or "mojo"
    name: str  # neuron/source stem, e.g. "hindmarsh_rose"
    source: Path  # absolute path to the .go / .mojo source
    output: Path  # absolute path of the lib<name>.so to produce (beside source)
    imports: str = ""  # folder of imported Mojo packages, relative to the source's folder


@dataclass(frozen=True)
class BuildResult:
    """Outcome of building one target."""

    target: BackendTarget
    ok: bool
    detail: str
    header_differs: bool = False  # cgo wrote a header unlike the one beside the source


def _read_text(paths: Iterable[Path]) -> str:
    """Concatenate the text of every readable file in ``paths``."""
    chunks: list[str] = []
    for path in paths:
        try:
            chunks.append(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    return "\n".join(chunks)


def _hint_pairs(text: str, pattern: re.Pattern[str]) -> dict[str, str]:
    """Map source basename -> output library name for every recipe in ``text``."""
    pairs: dict[str, str] = {}
    for output, source in pattern.findall(text):
        pairs[source] = output
    return pairs


def _loader_lib_parts(node: ast.AST) -> tuple[str, list[str]] | None:
    """Return ``(root_name, segments)`` for a library path a loader constructs.

    Two idioms are recognised, both anchored on a ``*_ROOT`` name so an arbitrary
    expression elsewhere in the module is never mistaken for a library path:

    * ``os.path.join(_ACCEL_ROOT, "go", "neurons", "theta", "libtheta.so")``
    * ``_PACKAGE_ROOT / "accel" / "mojo" / "world_model" / "liblgssm.so"``
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
    ):
        root = next(
            (a.id for a in node.args if isinstance(a, ast.Name) and a.id.endswith("ROOT")),
            None,
        )
        if root is None:
            return None
        parts = [
            a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
        ]
        return (root, parts) if parts else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        segments: list[str] = []
        cursor: ast.AST = node
        while isinstance(cursor, ast.BinOp) and isinstance(cursor.op, ast.Div):
            if not (isinstance(cursor.right, ast.Constant) and isinstance(cursor.right.value, str)):
                return None
            segments.append(cursor.right.value)
            cursor = cursor.left
        if isinstance(cursor, ast.Name) and cursor.id.endswith("ROOT"):
            return (cursor.id, list(reversed(segments)))
    return None


def _is_library_loader(function: ast.expr) -> bool:
    """Return whether a call target opens a shared library: ``ctypes.CDLL`` or the guarded Mojo loader."""
    if isinstance(function, ast.Attribute):
        return (
            function.attr == "CDLL"
            and isinstance(function.value, ast.Name)
            and function.value.id == "ctypes"
        ) or function.attr == "load_mojo_library"
    return isinstance(function, ast.Name) and function.id == "load_mojo_library"


def _is_kernel_opener(function: ast.expr) -> bool:
    """Return whether a call target is ``open_native_kernel``, by its name or through its module."""
    if isinstance(function, ast.Attribute):
        return function.attr == "open_native_kernel"
    return isinstance(function, ast.Name) and function.id == "open_native_kernel"


def _opened_path(node: ast.AST) -> ast.expr | None:
    """Return the expression of the path that a call opens as a library, without a ``str`` around it."""
    if not isinstance(node, ast.Call) or not node.args:
        return None
    path = node.args[0]
    if _is_kernel_opener(node.func):
        return path
    if len(node.args) != 1 or not _is_library_loader(node.func):
        return None
    if (
        isinstance(path, ast.Call)
        and isinstance(path.func, ast.Name)
        and path.func.id == "str"
        and len(path.args) == 1
    ):
        return path.args[0]
    return path


def _name_beside_the_module(path: ast.expr) -> str | None:
    """Return the file name that a path gives beside the module itself, else ``None``."""
    name: ast.expr
    if isinstance(path, ast.BinOp) and isinstance(path.op, ast.Div):
        expected, folder, name = "Path(__file__).resolve().parent", path.left, path.right
    elif (
        isinstance(path, ast.Call)
        and isinstance(path.func, ast.Attribute)
        and path.func.attr == "with_name"
        and len(path.args) == 1
    ):
        expected, folder, name = "Path(__file__)", path.func.value, path.args[0]
    else:
        return None
    if ast.unparse(folder) != expected:
        return None
    return name.value if isinstance(name, ast.Constant) and isinstance(name.value, str) else None


def _self_contained_cdll_name(node: ast.AST) -> str | None:
    """Return the library name from a direct package-local loader call.

    Self-contained fidelity backends keep their loader and shared object in the
    same package and use this deliberately narrow idiom::

        ctypes.CDLL(str(Path(__file__).with_name("libmodel.so")))

    A Mojo library is loaded through the package's one guarded loader, which
    refuses a host below the build's instruction-set level before it calls
    ``ctypes.CDLL``; the same idiom through it is matched too::

        load_mojo_library(str(Path(__file__).with_name("libmodel.so")))

    A wrapper that opens its library through the package's shared opener names
    the path as the first argument, and both idioms of the path are matched::

        open_native_kernel(Path(__file__).resolve().parent / "libmodel.so", ...)

    Matching the complete call (rather than every arbitrary ``with_name`` in a
    module) keeps discovery tied to an actual runtime loader.
    """
    path = _opened_path(node)
    name = None if path is None else _name_beside_the_module(path)
    return name if name is not None and name.startswith("lib") and name.endswith(".so") else None


def _loader_output_paths(language: str, py_files: Sequence[Path], accel_root: Path) -> set[Path]:
    """Extract the absolute ``lib*.so`` paths the ctypes loaders open.

    These are the authoritative build destinations: the loader for a backend
    opens exactly the path this returns, so producing the library there is what
    makes the compiled-backend tests pass.
    """
    package_root = accel_root.parent
    language_root = accel_root / language
    outputs: set[Path] = set()
    for py_file in py_files:
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            matched = _loader_lib_parts(node)
            if matched is not None:
                root, parts = matched
                if parts[-1].endswith(".so") and language in parts:
                    base = accel_root if "ACCEL" in root else package_root
                    outputs.add(base.joinpath(*parts))
            local_name = _self_contained_cdll_name(node)
            if local_name is not None and py_file.is_relative_to(language_root):
                outputs.add(py_file.with_name(local_name))
    return outputs


def _iter_files(root: Path, suffix: str) -> list[Path]:
    """All ``*<suffix>`` files under ``root``, skipping vendored/build directories.

    Loaders live in several packages (``neurons/models``, ``accel``,
    ``world_model`` ...) and Mojo build recipes live in the ``.mojo`` sources,
    so the whole tree is scanned; pruning ``.pixi``/``__pycache__`` keeps it fast.
    """
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _PRUNED_DIRS]
        found.extend(Path(dirpath) / name for name in filenames if name.endswith(suffix))
    return sorted(found)


def discover_targets(
    language: str,
    *,
    accel_root: Path = _ACCEL_ROOT,
) -> list[BackendTarget]:
    """Discover every buildable backend for ``language`` ("go" or "mojo").

    The loader library-path expressions give the authoritative output directory
    and name (unambiguous), and the embedded build recipes give the matching
    source file name (``libhr.so`` <- ``hindmarsh_rose.go``). The source sits
    beside its library, so the two together pin one concrete build per backend.
    The whole package tree is scanned so loaders outside ``neurons/models`` /
    ``accel`` (e.g. ``world_model`` LGSSM) are discovered too.
    """
    py_files = _iter_files(accel_root.parent, ".py")
    pattern = _GO_HINT if language == "go" else _MOJO_HINT
    suffix = ".go" if language == "go" else ".mojo"
    # Recipes live both in the Python model modules and in the source-file header
    # comments (Mojo recipes such as ``libhr.so <- hindmarsh_rose.mojo`` only
    # appear beside the ``.mojo`` source), so read both for the source pairing.
    recipe_text = _read_text(py_files + _iter_files(accel_root, suffix))
    source_for_output = {out: src for src, out in _hint_pairs(recipe_text, pattern).items()}
    imports = {out: folder for folder, out in _MOJO_IMPORTS.findall(recipe_text)}

    targets: list[BackendTarget] = []
    for output in sorted(_loader_output_paths(language, py_files, accel_root)):
        # Prefer the recipe pairing (needed for renamed outputs such as
        # libhr.so <- hindmarsh_rose.go); fall back to the lib<stem>.so naming
        # convention used by the primary neurons that carry no explicit recipe,
        # then to a source that has the name of the module with the loader
        # (libchialvo.so <- chialvo_map.go, opened by chialvo_map.py).
        candidates = []
        recipe_name = source_for_output.get(output.name)
        if recipe_name is not None:
            candidates.append(recipe_name)
        candidates.append(_conventional_source_name(output.name, suffix))
        source = _beside(output, candidates) or _beside(
            output, (module + suffix for module in _loader_modules(output.name, py_files))
        )
        if source is None:
            continue
        targets.append(
            BackendTarget(
                language=language,
                name=_target_name(source, output, suffix),
                source=source,
                output=output,
                imports=imports.get(output.name, "") if language == "mojo" else "",
            )
        )
    return targets


def _beside(output: Path, names: Iterable[str]) -> Path | None:
    """Return the first of the named sources that lies beside a library, or ``None``."""
    return next((path for name in names if (path := output.parent / name).is_file()), None)


def _loader_modules(output_name: str, py_files: Iterable[Path]) -> list[str]:
    """Return the names of the modules that name a library, as a source of that name may build it."""
    return [path.stem for path in py_files if output_name in _read_text([path])]


def _conventional_source_name(output_name: str, suffix: str) -> str:
    """``libcoba_lif.so`` -> ``coba_lif.go`` (strip the ``lib`` prefix and ``.so``)."""
    stem = output_name[: -len(".so")]
    if stem.startswith("lib"):
        stem = stem[len("lib") :]
    return stem + suffix


def _target_name(source: Path, output: Path, suffix: str) -> str:
    """Return the logical backend name, hiding a source-only ``_abi`` suffix."""
    source_stem = source.name[: -len(suffix)]
    output_stem = output.name.removeprefix("lib").removesuffix(".so")
    if source_stem.endswith("_abi") and source_stem.removesuffix("_abi") == output_stem:
        return output_stem
    return source_stem


def _required_name(target_name: str) -> str:
    """Return the shared CI requirement name for a language-specific target."""
    return _REQUIRED_NAME_ALIASES.get(target_name, target_name)


def _go_command(output: Path) -> list[str]:
    """Return the package-mode c-shared build of the working folder, writing to ``output``.

    Package mode ("." rather than the single source file) is the reproducible
    build the loaders document: it compiles every non-test file in the backend
    directory, so a multi-file backend links. cgo writes its C header beside
    ``output``, which is a temporary folder, so the committed header beside the
    source is never overwritten.
    """
    return [
        "go",
        "build",
        "-buildmode=c-shared",
        "-o",
        str(output),
        ".",
    ]


def _mojo_command(target: BackendTarget, mojo_command: Sequence[str]) -> list[str]:
    """Return the build of one Mojo library, run in the folder of its source."""
    return [
        *mojo_command,
        "build",
        *(["-I", target.imports] if target.imports else []),
        "--emit",
        "shared-lib",
        # Pin a portable ISA baseline (x86-64-v3 == AVX2/FMA/BMI, no AVX-512). Mojo's
        # --target-cpu defaults to the host CPU, so a build host that reports AVX-512 emits
        # AVX-512 mask ops (e.g. `kmovd`) into the kernel. A CI runner whose CPU lacks AVX-512F
        # then raises SIGILL (Illegal instruction) executing its own freshly-built library,
        # crashing the parity tests. x86-64-v3 is the actual capability ceiling of the hosted
        # GitHub runners (AVX2 present, AVX-512 absent), so it keeps 256-bit SIMD while running
        # everywhere. Production builds may override with a wider --target-cpu.
        "--target-cpu",
        "x86-64-v3",
        "-o",
        target.output.name,
        target.source.name,
    ]


def build_target(
    target: BackendTarget,
    *,
    mojo_command: Sequence[str] = ("mojo",),
    runner: Callable[[list[str], Path], subprocess.CompletedProcess[str]] | None = None,
) -> BuildResult:
    """Build one target; retain both compiler streams if it fails."""
    run = runner if runner is not None else _default_runner
    if target.language == "go":
        return _build_go(target, run)
    failed = _run_build(run, _mojo_command(target, mojo_command), target)
    if failed is not None:
        return failed
    if not target.output.is_file():
        return BuildResult(target, False, "build reported success but no library produced")
    return BuildResult(target, True, "ok")


def _run_build(
    run: Callable[[list[str], Path], subprocess.CompletedProcess[str]],
    cmd: list[str],
    target: BackendTarget,
) -> BuildResult | None:
    """Run one build in the source's folder; return the failure, or ``None`` on exit 0."""
    try:
        completed = run(cmd, target.source.parent)
    except FileNotFoundError as exc:
        return BuildResult(target, False, f"toolchain missing: {exc}")
    if completed.returncode == 0:
        return None
    streams = [
        f"{name}:\n{output.rstrip()}"
        for name, output in (("stdout", completed.stdout), ("stderr", completed.stderr))
        if output
    ]
    detail = f"exit {completed.returncode}; source={target.source}"
    if streams:
        detail += "\n" + "\n".join(streams)
    return BuildResult(target, False, detail)


def _build_go(
    target: BackendTarget,
    run: Callable[[list[str], Path], subprocess.CompletedProcess[str]],
) -> BuildResult:
    """Build a Go library in a temporary folder and copy only the ``.so`` beside its source."""
    with tempfile.TemporaryDirectory(prefix="sc-go-cshared-") as scratch:
        built = Path(scratch) / target.output.name
        failed = _run_build(run, _go_command(built), target)
        if failed is not None:
            return failed
        if not built.is_file():
            return BuildResult(target, False, "build reported success but no library produced")
        _install_library(built, target.output)
        pinned = target.output.with_suffix(".h")
        written = built.with_suffix(".h")
        differs = (
            pinned.is_file() and written.is_file() and written.read_bytes() != pinned.read_bytes()
        )
    if differs:
        note = f"; cgo wrote a header that differs from {pinned.name} (not written)"
        return BuildResult(target, True, "CGO_ENABLED=1" + note, header_differs=True)
    return BuildResult(target, True, "CGO_ENABLED=1")


def _install_library(built: Path, output: Path) -> None:
    """Put the built library at ``output`` as a new file: a copy beside it, then a rename.

    The rename replaces the folder entry, not the file it named. A process
    that has the former library loaded keeps reading the former file, and an
    ``output`` that is a symbolic link is replaced by the library instead of
    written through, so the file the link named is left as it was. The copy
    takes the mode the build gave the library. A copy that fails removes its
    partial file and leaves the former library in place.
    """
    handle, staged = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".partial", dir=output.parent
    )
    os.close(handle)
    try:
        shutil.copyfile(built, staged)
        shutil.copymode(built, staged)
        os.replace(staged, output)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise


def _default_runner(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if cmd[:1] == ["go"]:
        env["CGO_ENABLED"] = "1"
        # The accel go.mod pins a newer Go than CI's setup-go installs; force
        # toolchain auto-management so Go fetches the version go.mod requires
        # instead of failing under a GOTOOLCHAIN=local runner.
        env["GOTOOLCHAIN"] = "auto"
    return subprocess.run(  # noqa: S603 - fixed argv from trusted recipes, no shell
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--language",
        choices=("go", "mojo", "all"),
        default="all",
        help="which backend language(s) to build",
    )
    parser.add_argument(
        "--mojo-command",
        default="mojo",
        help="mojo invocation (may be a pixi-run wrapper); shell-split",
    )
    parser.add_argument(
        "--require",
        default="",
        help="comma-separated backend names that MUST build (non-zero exit if not)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the requested backends and report; exit non-zero on required failures."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    languages = ("go", "mojo") if args.language == "all" else (args.language,)
    mojo_command = tuple(shlex.split(args.mojo_command))
    required = {name.strip() for name in args.require.split(",") if name.strip()}

    results: list[BuildResult] = []
    for language in languages:
        targets = discover_targets(language)
        print(f"[{language}] discovered {len(targets)} backend target(s)")
        for target in targets:
            result = build_target(target, mojo_command=mojo_command)
            results.append(result)
            status = "OK  " if result.ok else "FAIL"
            print(f"  {status} {language}:{target.name} -> {target.output.name} ({result.detail})")

    built = sum(1 for r in results if r.ok)
    failed = [r for r in results if not r.ok]
    print(f"built {built}/{len(results)} backend libraries; {len(failed)} failed")
    drifted = sorted(r.target.name for r in results if r.header_differs)
    if drifted:
        print(f"cgo headers that differ from the tracked ones (not written): {', '.join(drifted)}")

    required_failures = [r for r in failed if _required_name(r.target.name) in required]
    if required_failures:
        names = ", ".join(sorted(r.target.name for r in required_failures))
        print(f"REQUIRED backends failed to build: {names}", file=sys.stderr)
        return 1
    if required:
        missing = required - {_required_name(r.target.name) for r in results}
        if missing:
            print(f"REQUIRED backends were never discovered: {sorted(missing)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

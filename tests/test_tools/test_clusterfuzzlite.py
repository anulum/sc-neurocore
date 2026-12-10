# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ClusterFuzzLite fuzzes every cargo-fuzz target with the repository's fuzzing toolchain

"""ClusterFuzzLite builds every cargo-fuzz target of ``engine/fuzz`` and fuzzes the ones a change affects.

The builder is the OSS-Fuzz Rust image pinned by digest, with the nightly ``fuzz.yml`` pins
installed, so both fuzzing lanes build the same targets with the same compiler, from the engine crate
as ``fuzz.yml`` does. ``build.sh`` copies every target ``cargo fuzz list`` names. ``cflite.yml`` fuzzes the affected targets of
every engine or fuzzing change and every target weekly.
"""

from __future__ import annotations

import os
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[2]
LITE = ROOT / ".clusterfuzzlite"
#: The commit the ``v1`` tag of google/clusterfuzzlite points to. The tag is annotated, so its
#: own object name (``82652fb4…``) is not a commit and must not be pinned.
CLUSTERFUZZLITE_V1_COMMIT = "884713a6c30a92e5e8544c39945cd7cb630abcd1"


def _fuzz_nightly() -> str:
    """Return the nightly toolchain ``fuzz.yml`` fuzzes with.

    Returns
    -------
    str
        The ``nightly-YYYY-MM-DD`` toolchain name.
    """
    text = (ROOT / ".github/workflows/fuzz.yml").read_text(encoding="utf-8")
    toolchains: set[str] = set(re.findall(r"nightly-\d{4}-\d{2}-\d{2}", text))
    assert len(toolchains) == 1, toolchains
    return toolchains.pop()


def test_the_builder_is_pinned_and_uses_the_fuzzing_nightly() -> None:
    """The image is pinned by digest and installs the nightly that fuzz.yml uses."""
    dockerfile = (LITE / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(
        r"^FROM gcr\.io/oss-fuzz-base/base-builder-rust@sha256:[0-9a-f]{64}$", dockerfile, re.M
    )
    nightly = _fuzz_nightly()
    assert f"rustup toolchain install {nightly} --profile minimal" in dockerfile
    assert "COPY .clusterfuzzlite/build.sh $SRC/" in dockerfile
    assert yaml.safe_load((LITE / "project.yaml").read_text(encoding="utf-8")) == {
        "language": "rust"
    }


def test_the_build_copies_every_listed_target() -> None:
    """build.sh builds the engine's targets with the fuzzing nightly and copies each one cargo fuzz lists."""
    build = LITE / "build.sh"
    assert os.access(build, os.X_OK)
    text = build.read_text(encoding="utf-8")
    nightly = _fuzz_nightly()
    assert text.startswith("#!/bin/bash -eu\n")
    assert 'cd "$SRC/sc-neurocore/engine"' in text
    assert f"cargo +{nightly} fuzz build -O --debug-assertions" in text
    assert f"for target in $(cargo +{nightly} fuzz list); do" in text
    assert 'test -n "$binary"' in text and 'cp "$binary" "$OUT/"' in text
    manifest = (ROOT / "engine/fuzz/Cargo.toml").read_text(encoding="utf-8")
    names = re.findall(r'\[\[bin\]\]\nname = "([^"]+)"', manifest)
    assert names == ["parse_ir", "roundtrip_ir", "bitstream", "csr_matrix"]


def test_every_engine_change_is_fuzzed_and_every_target_weekly() -> None:
    """The workflow builds with AddressSanitizer and fuzzes in code-change or batch mode."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/cflite.yml").read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True))
    for event in ("pull_request", "push"):
        assert {"engine/**", ".clusterfuzzlite/**"} <= set(on[event]["paths"]), event
    assert on["schedule"]
    steps = workflow["jobs"]["fuzz"]["steps"]
    build, run = steps[1], steps[2]
    assert re.fullmatch(r"google/clusterfuzzlite/actions/build_fuzzers@[0-9a-f]{40}", build["uses"])
    assert re.fullmatch(r"google/clusterfuzzlite/actions/run_fuzzers@[0-9a-f]{40}", run["uses"])
    for step in (build, run):
        assert step["with"]["language"] == "rust" and step["with"]["sanitizer"] == "address"
    assert "'batch'" in run["with"]["mode"] and "'code-change'" in run["with"]["mode"]
    assert "github.sha" in workflow["concurrency"]["group"]


def test_both_actions_are_pinned_to_the_v1_commit_not_its_tag_object() -> None:
    """``build_fuzzers`` and ``run_fuzzers`` name the commit of ``v1``, which GitHub resolves."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/cflite.yml").read_text(encoding="utf-8"))
    pins = {
        step["uses"]
        for step in workflow["jobs"]["fuzz"]["steps"]
        if str(step.get("uses", "")).startswith("google/clusterfuzzlite/")
    }
    assert pins == {
        f"google/clusterfuzzlite/actions/build_fuzzers@{CLUSTERFUZZLITE_V1_COMMIT}",
        f"google/clusterfuzzlite/actions/run_fuzzers@{CLUSTERFUZZLITE_V1_COMMIT}",
    }


def test_the_build_links_with_rust_lld_like_the_fuzz_workflow() -> None:
    """The build selects rust-lld before it builds, so the unused PyO3 glue is removed at link time."""
    build = (LITE / "build.sh").read_text(encoding="utf-8")
    flags = "-Clinker-features=+lld -Clink-self-contained=+linker -Zunstable-options"
    export_at = build.index(f'export RUSTFLAGS="${{RUSTFLAGS:-}} {flags}"')
    assert export_at < build.index("fuzz build -O --debug-assertions")

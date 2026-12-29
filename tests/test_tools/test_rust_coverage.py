# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cargo line coverage floor integrity

"""Check Rust coverage manifests and exercise regression refusals through the CLI."""

from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import pytest

from tools.rust_coverage import FLOORS, engine_key, floors

ROOT = Path(__file__).resolve().parents[2]


def test_owned_rust_packages_have_line_floors() -> None:
    """Require every non-fuzz first-party Cargo package, including native subcrates."""
    text = (ROOT / FLOORS).read_text()
    records = floors(text)
    engine = {key for key in records if key.partition(":")[0] == "engine"}
    assert engine == {"engine:avx2", "engine:avx512"}
    assert {"crates/evo_substrate_core", "crates/evo_substrate_core:python"} <= records.keys()
    counts = tomllib.loads(text)
    assert counts["engine:avx2"][1] == counts["engine:avx512"][1]
    measured = {key.partition(":")[0] for key in records}
    owned = set()
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*Cargo.toml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for name in listed.stdout.rstrip("\0").split("\0"):
        if name.startswith("bridge/vendor/"):
            continue
        manifest = ROOT / name
        package = tomllib.loads(manifest.read_text()).get("package")
        if package and not package.get("metadata", {}).get("cargo-fuzz"):
            owned.add(manifest.parent.relative_to(ROOT).as_posix())
    assert measured == owned


@pytest.mark.parametrize(
    "text", ["", "a = 1", "a = [1]", "a = [true, 1]", "a = [0, 1]", "a = [3, 2]"]
)
def test_invalid_counts_are_refused(text: str) -> None:
    """Reject empty reports and values that would create an ineffective floor.

    Parameters
    ----------
    text : str
        Invalid coverage ledger.
    """
    with pytest.raises(ValueError):
        floors(text)


def test_coverage_does_not_round_up() -> None:
    """Distinguish a one-line regression below the printed percentage precision."""
    assert floors("a = [99999999, 100000000]")["a"] == Fraction(99999999, 100000000) < 1


@pytest.mark.parametrize("key", ["engine", "crates/removed", "crates/evo_substrate_core:python"])
def test_cli_refuses_lower_or_missing_floor(tmp_path: Path, key: str) -> None:
    """Protect the previous revision before spending time on the Rust build.

    Parameters
    ----------
    tmp_path : Path
        Isolated checkout containing the altered ledger.
    key : str
        Lowered or missing package in the new revision.
    """
    previous = tmp_path / "previous.toml"
    previous.write_text(f'"{key}" = [9, 10]')
    (tmp_path / FLOORS).parent.mkdir()
    (tmp_path / FLOORS).write_text("engine = [8, 10]")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/rust_coverage.py"), "engine", "--base", str(previous)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert f"Removed or reduced Rust coverage floor for {key}" in result.stdout


# Linux model and flags fields from an i5-11600K and a Xeon E5-2640.
# The EPYC 7763 flags are from lscpu on a hosted runner, in cpuinfo format.
ROCKET_LAKE = (
    "processor : 0\nmodel name : 11th Gen Intel(R) Core(TM) i5-11600K @ 3.90GHz\n"
    "flags : fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush "
    "dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art "
    "arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf "
    "tsc_known_freq pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 "
    "xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c "
    "rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb ssbd ibrs ibpb stibp ibrs_enhanced "
    "tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms "
    "invpcid mpx avx512f avx512dq rdseed adx smap avx512ifma clflushopt intel_pt avx512cd "
    "sha_ni avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves dtherm ida arat pln pts hwp "
    "hwp_notify hwp_act_window hwp_epp hwp_pkg_req vnmi avx512vbmi umip pku ospke "
    "avx512_vbmi2 gfni vaes vpclmulqdq avx512_vnni avx512_bitalg avx512_vpopcntdq rdpid fsrm "
    "md_clear flush_l1d arch_capabilities\n"
)
SANDY_BRIDGE = (
    "processor : 0\nmodel name : Intel(R) Xeon(R) CPU E5-2640 0 @ 2.50GHz\n"
    "flags : fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush "
    "dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc "
    "arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni "
    "pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 cx16 xtpr pdcm pcid dca sse4_1 "
    "sse4_2 x2apic popcnt tsc_deadline_timer aes xsave avx lahf_lm epb pti ssbd ibrs ibpb "
    "stibp tpr_shadow flexpriority ept vpid xsaveopt dtherm ida arat pln pts vnmi md_clear "
    "flush_l1d ibpb_exit_to_user\n"
)
MILAN = (
    "processor : 0\nmodel name : AMD EPYC 7763 64-Core Processor\n"
    "flags : fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush "
    "mmx fxsr sse sse2 ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm constant_tsc rep_good "
    "nopl tsc_reliable nonstop_tsc cpuid extd_apicid aperfmperf tsc_known_freq pni pclmulqdq "
    "ssse3 fma cx16 pcid sse4_1 sse4_2 movbe popcnt aes xsave avx f16c rdrand hypervisor "
    "lahf_lm cmp_legacy svm cr8_legacy abm sse4a misalignsse 3dnowprefetch osvw topoext "
    "vmmcall fsgsbase bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clflushopt clwb "
    "sha_ni xsaveopt xsavec xgetbv1 xsaves user_shstk clzero xsaveerptr rdpru arat npt "
    "nrip_save tsc_scale vmcb_clean flushbyasid decodeassists pausefilter pfthreshold "
    "v_vmsave_vmload umip vaes vpclmulqdq rdpid fsrm\n"
)

# A partial AVX-512 implementation takes different branches for vector popcount.
PARTIAL = ROCKET_LAKE.replace(" avx512_vpopcntdq", "")
BOTH = '"engine:avx2" = [8, 10]\n"engine:avx512" = [9, 10]\n'


def inspect_profile(
    folder: Path, cpuinfo: str, ledger: str = BOTH, previous: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the public processor inspection without starting a build.

    Parameters
    ----------
    folder : Path
        Private test root.
    cpuinfo : str
        Processor records for the CLI.
    ledger : str, default=BOTH
        Current coverage counts.
    previous : str | None, default=None
        Base revision counts, if supplied.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Process status and diagnostics.
    """
    (folder / FLOORS).parent.mkdir()
    (folder / FLOORS).write_text(ledger, encoding="utf-8")
    (folder / "cpuinfo").write_text(cpuinfo, encoding="utf-8")
    args = [
        sys.executable,
        str(ROOT / "tools/rust_coverage.py"),
        "engine",
        "--inspect-cpuinfo",
        "cpuinfo",
    ]
    if previous is not None:
        (folder / "base.toml").write_text(previous, encoding="utf-8")
        args.extend(["--base", "base.toml"])
    return subprocess.run(args, cwd=folder, capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    ("cpuinfo", "expected"),
    [
        (MILAN, "engine:avx2"),
        (ROCKET_LAKE, "engine:avx512"),
        (
            ROCKET_LAKE + "\n" + ROCKET_LAKE.replace("processor : 0", "processor : 1"),
            "engine:avx512",
        ),
    ],
)
def test_engine_profile(tmp_path: Path, cpuinfo: str, expected: str) -> None:
    """Select only the measured processor class.

    Parameters
    ----------
    tmp_path : Path
        Private CLI root.
    cpuinfo : str
        Linux processor blocks.
    expected : str
        Required coverage key.
    """
    result = inspect_profile(tmp_path, cpuinfo, previous=BOTH)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == f"Rust coverage profile: {expected}"


@pytest.mark.parametrize(
    ("cpuinfo", "model", "missing"),
    [
        (SANDY_BRIDGE, "E5-2640", "avx2"),
        (SANDY_BRIDGE + MILAN.replace("processor : 0", "processor : 1"), "E5-2640", "avx2"),
        (MILAN + "flags : avx2 fma popcnt", "EPYC", "Ambiguous flags"),
        (MILAN + "\nprocessor : 1\n", "unknown processor", "avx2"),
        (ROCKET_LAKE.replace(" avx512bw ", " "), "i5-11600K", "avx512bw"),
        (ROCKET_LAKE.replace(" avx512f ", " "), "i5-11600K", "avx512f"),
        (PARTIAL, "i5-11600K", "avx512_vpopcntdq"),
        (
            ROCKET_LAKE + "\n" + PARTIAL.replace("processor : 0", "processor : 1"),
            "i5-11600K",
            "avx512_vpopcntdq",
        ),
        (MILAN + "\n" + ROCKET_LAKE.replace("processor : 0", "processor : 1"), "EPYC", "avx512f"),
        (MILAN.replace(" fma ", " "), "EPYC", "fma"),
        (MILAN.replace(" popcnt ", " "), "EPYC", "popcnt"),
        ("", "unknown processor", "avx2"),
    ],
)
def test_unsupported_processor(tmp_path: Path, cpuinfo: str, model: str, missing: str) -> None:
    """Reject incomplete or inconsistent dispatch before invoking Cargo.

    Parameters
    ----------
    tmp_path : Path
        Private CLI root.
    cpuinfo : str
        Unsupported processor records.
    model : str
        Processor named in the refusal.
    missing : str
        Required common flag.
    """
    result = inspect_profile(tmp_path, cpuinfo)
    assert result.returncode == 1
    assert model in result.stdout and missing in result.stdout


@pytest.mark.parametrize(
    ("cpuinfo", "ledger", "base", "reason"),
    [
        (
            MILAN,
            BOTH.replace("[9, 10]", "[8, 10]"),
            BOTH,
            "reduced Rust coverage floor for engine:avx512",
        ),
        (
            ROCKET_LAKE,
            BOTH.replace("[8, 10]", "[7, 10]"),
            BOTH,
            "reduced Rust coverage floor for engine:avx2",
        ),
        (MILAN, BOTH, "engine = [9, 10]", "reduced Rust coverage floor for engine"),
        (MILAN, BOTH.replace("[9, 10]", "[18, 20]"), BOTH, "same total"),
        (MILAN, BOTH.splitlines()[0], None, "engine:avx512"),
        (ROCKET_LAKE, BOTH.splitlines()[1], None, "engine:avx2"),
        (MILAN, BOTH + "engine = [8, 10]", None, "Expected exactly"),
    ],
)
def test_both_records_required(
    tmp_path: Path, cpuinfo: str, ledger: str, base: str | None, reason: str
) -> None:
    """Protect both profiles even when the runner can exercise only one.

    Parameters
    ----------
    tmp_path : Path
        Private CLI root.
    cpuinfo : str
        Supported processor records.
    ledger : str
        Altered current counts.
    base : str | None
        Previous counts if available.
    reason : str
        Required diagnostic.
    """
    result = inspect_profile(tmp_path, cpuinfo, ledger, base)
    assert result.returncode == 1 and reason in result.stdout


@pytest.mark.parametrize(("suite", "status"), [("engine", 1), ("standalone", 2)])
def test_missing_processor_listing(tmp_path: Path, suite: str, status: int) -> None:
    """Report a missing input or reject inspection outside the engine suite.

    Parameters
    ----------
    tmp_path : Path
        Isolated ledger directory.
    suite : str
        Command under test.
    status : int
        Expected process exit status.
    """
    (tmp_path / FLOORS).parent.mkdir()
    (tmp_path / FLOORS).write_text(BOTH)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/rust_coverage.py"),
            suite,
            "--inspect-cpuinfo",
            "missing",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status
    if suite == "engine":
        assert "missing" in result.stdout and not result.stderr
    else:
        assert "--inspect-cpuinfo requires engine" in result.stderr


def require_coverage_tools() -> None:
    """Require the hosted toolchain and name missing local prerequisites."""
    reason = "Rust line coverage needs cargo, nightly-2026-12-06 and cargo-llvm-cov"
    if (
        shutil.which("cargo")
        and subprocess.run(
            ["cargo", "+nightly-2026-12-06", "llvm-cov", "--version"],
            # Without this rustup downloads a missing toolchain instead of saying so.
            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"},
            capture_output=True,
            check=False,
        ).returncode
        == 0
    ):
        return
    if os.environ.get("SC_NEUROCORE_REQUIRE_RUST_COVERAGE") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.mark.parametrize(
    ("suite", "covered", "total", "diagnostic"),
    [
        ("engine", 8, 9, ""),
        ("engine", 7, 9, "counts changed"),
        ("engine", 9, 9, "fell below"),
        ("engine", 16, 18, "counts changed"),
        ("standalone", 8, 9, ""),
        ("standalone", 7, 9, "improved"),
        ("standalone", 9, 9, "fell below"),
    ],
)
def test_measured_line_counts(
    tmp_path: Path, suite: str, covered: int, total: int, diagnostic: str
) -> None:
    """Measure a crate with one untested return using the real coverage tool.

    Parameters
    ----------
    tmp_path : Path
        Isolated Cargo package and target directory.
    suite : str
        Engine or standalone measurement.
    covered : int
        Recorded number of covered lines.
    total : int
        Recorded number of executable lines.
    diagnostic : str
        Required refusal message, empty for an exact match.
    """
    require_coverage_tools()
    directory = "engine" if suite == "engine" else "crates/tiny"
    key = directory
    if suite == "engine":
        try:
            key = engine_key(Path("/proc/cpuinfo").read_text())
        except (ValueError, OSError) as error:
            pytest.skip(f"Engine coverage needs a supported Linux CPU: {error}")
    records = {"engine:avx2": [1, total], "engine:avx512": [1, total]}
    records[key] = [covered, total]
    (tmp_path / FLOORS).parent.mkdir()
    (tmp_path / FLOORS).write_text(
        "".join(f'"{name}" = {pair}\n' for name, pair in records.items())
    )
    crate = tmp_path / directory
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        '[workspace]\n[package]\nname = "tiny"\nversion = "0.0.0"\nedition = "2021"\n'
    )
    (crate / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "tiny"\nversion = "0.0.0"\n'
    )
    (crate / "src/lib.rs").write_text(
        """pub fn sign(x: i32) -> i32 {
    if x < 0 {
        return -1;
    }
    1
}
#[test]
fn positive() {
    assert_eq!(sign(3), 1);
}
"""
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/rust_coverage.py"), suite],
        cwd=tmp_path,
        env={**os.environ, "CARGO_TARGET_DIR": str(tmp_path / "target")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == int(bool(diagnostic)), result.stdout + result.stderr
    assert result.stdout.count(": 8/9 lines") == 1
    assert f"{directory}: 8/9 lines" in result.stdout
    if suite == "engine":
        assert f"Rust coverage profile: {key}" in result.stdout
    if diagnostic:
        assert diagnostic in result.stdout

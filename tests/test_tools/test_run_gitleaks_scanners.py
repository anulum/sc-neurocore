# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the Gitleaks scanner lane

"""The Gitleaks lane judges the commits of a checkout, and the allowlist stays narrow.

The scans run the real Gitleaks on small checkouts. Where it is not installed
they are skipped. The hosted security job installs it and sets
``SC_NEUROCORE_REQUIRE_GITLEAKS=1``, so there an absent Gitleaks fails them.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any

import pytest

from tools.security_scan.run_gitleaks_scanners import (
    commits_scanned,
    count_leaks,
    main,
    run_gitleaks_scanner,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / ".gitleaks.toml"
RULE = "generic-api-key"
EQUATION_RECORDS = "benchmarks/results/local_python_2026-12-10"
REPLAY_PACKS = (
    "studio/native_clock_v2/adex",
    "studio/native_clock_v2/astrocyte",
    "studio_cazelles_legacy_current",
    "studio_replay_4_3_0_reset_name",
    "studio_replay_v2_decimal_model",
    "studio_replay_v2_decimal_ode",
)

needs_gitleaks = pytest.mark.skipif(
    shutil.which("gitleaks") is None and os.environ.get("SC_NEUROCORE_REQUIRE_GITLEAKS") != "1",
    reason="needs the Gitleaks that the hosted security job installs",
)


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _base62(label: str, length: int = 32) -> str:
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    return "".join(alphabet[byte % 62] for byte in hashlib.sha256(label.encode()).digest())[:length]


def _allowlists() -> list[dict[str, Any]]:
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return list(config["allowlists"])


def _allowlisted(rule: str, path: str, secret: str) -> bool:
    """Apply the configured allowlists as Gitleaks does for AND allowlists on the secret."""
    for allowlist in _allowlists():
        if rule not in allowlist["targetRules"]:
            continue
        if not any(re.search(pattern, path) for pattern in allowlist["paths"]):
            continue
        if any(re.search(pattern, secret) for pattern in allowlist["regexes"]):
            return True
    return False


def _checkout(root: Path, *texts: str) -> Path:
    """Make a Git checkout with one commit of the same file for each text."""
    root.mkdir()
    git = ["git", "-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null"]
    git += ["-c", "commit.gpgsign=false"]
    git += ["-c", "user.name=Lane Test", "-c", "user.email=lane-test@example.org"]
    subprocess.run([*git, "init", "-q"], cwd=root, check=True, capture_output=True)
    for text in texts:
        (root / "settings.py").write_text(text, encoding="utf-8")
        for arguments in (["add", "settings.py"], ["commit", "-q", "-m", "settings"]):
            subprocess.run([*git, *arguments], cwd=root, check=True, capture_output=True)
    return root


@needs_gitleaks
def test_a_clean_history_is_judged_with_the_configuration_of_the_checkout(tmp_path: Path) -> None:
    """The summary names the commits it covers and the digest of the allowlist."""
    checkout = _checkout(tmp_path / "tree", "threshold = 1.0\n")
    shutil.copy(CONFIG_PATH, checkout / ".gitleaks.toml")

    summary = run_gitleaks_scanner(repo_root=checkout, output_dir=tmp_path / "packet")

    assert summary["passed"] is True, summary
    assert (summary["finding_count"], summary["scanned_commits"]) == (0, 1)
    assert (summary["leak_detected"], summary["problem"]) == (False, None)
    assert summary["config_sha256"] == hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    written = (tmp_path / "packet" / "security" / "gitleaks_summary.json").read_text("utf-8")
    assert json.loads(written) == summary


@needs_gitleaks
def test_a_planted_key_is_counted_and_does_not_reach_the_packet(tmp_path: Path) -> None:
    """A finding is recorded for triage without its value, and the lane has its judgement."""
    key = _base62("planted in a checkout of its own")
    checkout = _checkout(tmp_path / "tree", f'api_key = "{key}"\n')

    summary = run_gitleaks_scanner(repo_root=checkout, output_dir=tmp_path / "packet")

    assert summary["passed"] is True, summary
    assert (summary["finding_count"], summary["leak_detected"]) == (1, True)
    assert (summary["config"], summary["config_sha256"]) == (None, None)
    packet = [path for path in (tmp_path / "packet").rglob("*") if path.is_file()]
    assert not [path for path in packet if key in path.read_text("utf-8")]


@needs_gitleaks
@pytest.mark.parametrize("variable", ["GITLEAKS_CONFIG", "GITLEAKS_CONFIG_TOML"])
def test_the_environment_does_not_replace_the_configuration_of_the_checkout(
    tmp_path: Path, variable: str
) -> None:
    """A configuration that allows every file, named by the environment, hides no planted key."""
    checkout = _checkout(tmp_path / "tree", f'api_key = "{_base62("planted under " + variable)}"\n')
    shutil.copy(CONFIG_PATH, checkout / ".gitleaks.toml")
    allows_all = "[extend]\nuseDefault = true\n[[allowlists]]\npaths = ['.*']\n"
    (tmp_path / "allows_all.toml").write_text(allows_all, encoding="utf-8")
    named = {
        "GITLEAKS_CONFIG": str(tmp_path / "allows_all.toml"),
        "GITLEAKS_CONFIG_TOML": allows_all,
    }
    command = [sys.executable, str(REPO_ROOT / "tools/security_scan/run_gitleaks_scanners.py")]
    command += ["--repo-root", str(checkout), "--output-dir", str(tmp_path / "packet")]

    ended = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=os.environ | {variable: named[variable]},
        check=False,
    )

    summary = json.loads(ended.stdout)
    assert (ended.returncode, summary["finding_count"], summary["scanned_commits"]) == (0, 1, 1)
    assert summary["config_sha256"] == hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


@needs_gitleaks
def test_a_folder_without_history_is_no_clean_scan(tmp_path: Path) -> None:
    """Gitleaks finds no leaks in no commits; the command fails and gives no count."""
    folder = tmp_path / "tree"
    folder.mkdir()
    environment = os.environ | {"GIT_CEILING_DIRECTORIES": str(tmp_path)}
    command = [sys.executable, str(REPO_ROOT / "tools/security_scan/run_gitleaks_scanners.py")]
    command += ["--repo-root", str(folder), "--output-dir", str(tmp_path / "packet")]

    ended = subprocess.run(command, capture_output=True, text=True, env=environment, check=False)

    summary = json.loads(ended.stdout)
    assert (ended.returncode, summary["returncode"]) == (1, 0), summary
    assert (summary["finding_count"], summary["leak_detected"]) == (None, None)
    assert summary["problem"].startswith("Gitleaks broke off: ")
    assert "not a git repository" in summary["problem"]


@needs_gitleaks
def test_a_scan_that_breaks_off_is_no_clean_scan(tmp_path: Path) -> None:
    """The key lies behind a commit that Git cannot read; Gitleaks ends with zero and no leaks."""
    key = _base62("planted behind a commit that is gone")
    texts = ["a = 1\n", f'api_key = "{key}"\n', *(f"a = {value}\n" for value in range(2, 6))]
    checkout = _checkout(tmp_path / "tree", *texts)
    listed = ["git", "rev-parse", "HEAD~3"]
    gone = subprocess.run(listed, cwd=checkout, check=True, capture_output=True, text=True).stdout
    (checkout / ".git" / "objects" / gone[:2] / gone[2:].strip()).unlink()

    summary = run_gitleaks_scanner(repo_root=checkout, output_dir=tmp_path / "packet")

    assert (summary["returncode"], summary["passed"]) == (0, False), summary
    assert (summary["finding_count"], summary["scanned_commits"]) == (None, None)
    assert summary["leak_detected"] is None
    assert summary["problem"].startswith("Gitleaks broke off: ")


@needs_gitleaks
def test_the_command_passes_on_a_clean_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints the summary and ends with zero."""
    checkout = _checkout(tmp_path / "tree", "threshold = 1.0\n")

    assert main(["--repo-root", str(checkout), "--output-dir", str(tmp_path / "packet")]) == 0
    assert json.loads(capsys.readouterr().out)["scanned_commits"] == 1


def test_an_absent_gitleaks_does_not_pass_on_the_report_of_an_earlier_run(tmp_path: Path) -> None:
    """The former report goes before the run, and the command fails without a count."""
    security = tmp_path / "packet" / "security"
    security.mkdir(parents=True)
    (security / "gitleaks.json").write_text("[]", encoding="utf-8")
    (tmp_path / "bin").mkdir()
    command = [sys.executable, str(REPO_ROOT / "tools/security_scan/run_gitleaks_scanners.py")]
    command += ["--repo-root", str(tmp_path), "--output-dir", str(tmp_path / "packet")]
    environment = os.environ | {"PATH": str(tmp_path / "bin")}

    ended = subprocess.run(command, capture_output=True, text=True, env=environment, check=False)

    summary = json.loads(ended.stdout)
    assert (ended.returncode, summary["returncode"]) == (1, None), summary
    assert summary["finding_count"] is None and "gitleaks" in summary["problem"]
    assert not (security / "gitleaks.json").exists()


def test_the_findings_of_a_report_are_counted(tmp_path: Path) -> None:
    """The count is the length of the list; another document is refused."""
    report = tmp_path / "gitleaks.json"
    report.write_text("[{}, {}]", encoding="utf-8")
    assert count_leaks(report) == 2

    report.write_text('{"leaks": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a list of findings"):
        count_leaks(report)


def test_the_log_names_the_commits_that_were_scanned(tmp_path: Path) -> None:
    """The last count stands; a log without one is no scan."""
    log = tmp_path / "stderr.log"
    log.write_text("6:33AM INF 6414 commits scanned.\n6:33AM INF no leaks found\n", "utf-8")
    assert commits_scanned(log) == 6414
    for text in ("", "6:33AM INF 0 commits scanned.\n", "6:33AM INF no leaks found\n"):
        log.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="scanned no commit"):
            commits_scanned(log)


@pytest.mark.parametrize("level", ["ERR", "FTL"])
def test_an_error_anywhere_in_the_log_takes_the_judgement_away(tmp_path: Path, level: str) -> None:
    """The count behind the error covers only what was read before it; a warning changes nothing."""
    calm = "6:33AM WRN a file was skipped\n" * 40
    calm += "6:33AM INF 1 commits scanned.\n6:33AM INF no leaks found\n"
    log = tmp_path / "stderr.log"
    log.write_text(f"6:33AM {level} [git] fatal: Failed to traverse parents\n{calm}", "utf-8")
    with pytest.raises(ValueError, match="broke off: 6:33AM .* Failed to traverse parents"):
        commits_scanned(log)
    log.write_text(calm, encoding="utf-8")
    assert commits_scanned(log) == 1


def test_gitleaks_configuration_keeps_every_default_rule_and_narrow_allowlists() -> None:
    """Every allowlist names one rule, existing files and anchored value shapes, all required together."""
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["extend"] == {"useDefault": True}
    assert "allowlist" not in config
    assert "rules" not in config
    allowlists = config["allowlists"]
    assert len(allowlists) == 8
    for allowlist in allowlists:
        assert set(allowlist) == {
            "description",
            "targetRules",
            "condition",
            "paths",
            "regexTarget",
            "regexes",
        }
        assert allowlist["targetRules"] == [RULE]
        assert allowlist["condition"] == "AND"
        assert allowlist["regexTarget"] == "secret"
        assert allowlist["paths"] and allowlist["regexes"]
        for pattern in [*allowlist["paths"], *allowlist["regexes"]]:
            assert pattern.startswith("^") and pattern.endswith("$"), pattern
        for pattern in allowlist["paths"]:
            relative = pattern[1:-1].replace("\\.", ".")
            assert (REPO_ROOT / relative).is_file(), relative


def test_gitleaks_allowlists_cover_the_reviewed_values_and_no_planted_key() -> None:
    """The reviewed digests and names are allowed; a key of another shape, file or rule is not."""
    lapicque_bench = "benchmarks/results/bench_lapicque.json"
    vip = "engine/src/neurons/interneurons/vip_neuron.rs"
    browser_test = "studio/frontend/e2e/outdated-results-live.spec.ts"
    submission_test = "tests/test_studio_workspace_review_submission.py"
    sign_in_test = "tests/test_studio_security_csp_and_ws_auth.py"
    reviewed = [
        (RULE, lapicque_bench, _hex64("a reviewed content digest")),
        (RULE, "benchmarks/results/local_python_2026-06-17_lapicque_exact_flow.json", _hex64("b")),
        (RULE, "tests/fixtures/engine_abi_default.json", _hex64("c")),
        (RULE, f"{EQUATION_RECORDS}_graph_proof_call_domain_equation_ir.json", _hex64("d")),
        (RULE, f"{EQUATION_RECORDS}_native_denominator_equation_ir.json", _hex64("e")),
        *((RULE, f"tests/fixtures/{name}.json", _hex64(name)) for name in REPLAY_PACKS),
        (RULE, vip, "irregular/accommodating"),
        (RULE, "tests/test_rust_python_neuron_parity.py", "py_izhikevich2007_simulate"),
        (RULE, "tools/emit_catalogue_formal.py", "sc_lapicque_1907"),
        (RULE, browser_test, "Izhikevich2007Neuron"),
        (RULE, submission_test, "4c1f3f0e-6f0a-4e0c-9d4b-0d5a2f9a7b11"),
        (RULE, sign_in_test, "tok_ABC-123.xyz"),
    ]
    planted = [
        (RULE, lapicque_bench, _base62("planted in an allowlisted JSON file")),
        (RULE, vip, _base62("planted in the allowlisted Rust file")),
        (RULE, browser_test, _base62("planted in the allowlisted browser test")),
        (RULE, submission_test, "4c1f3f0e-6f0a-4e0c-9d4b-0d5a2f9a7b12"),
        (RULE, sign_in_test, _base62("planted in the allowlisted sign-in test")),
        (RULE, "tools/planted_settings.py", _hex64("a digest-shaped key in an unnamed file")),
        (RULE, "tests/fixtures/studio_replay_v9.json", _hex64("a pack nobody reviewed")),
        *((RULE, f"tests/fixtures/{name}.json", _base62(name)) for name in REPLAY_PACKS),
        (RULE, lapicque_bench, _hex64("x").upper()),
        (RULE, vip, "irregular/accommodating-and-more"),
        ("aws-access-token", "tests/fixtures/engine_abi_default.json", _hex64("another rule")),
    ]
    assert all(_allowlisted(*case) for case in reviewed)
    assert not any(_allowlisted(*case) for case in planted)

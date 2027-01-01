# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the complexity ratchet, on real repositories measured by Ruff

"""Each test commits a small repository, changes it and runs the ratchet on it."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools import complexity_ratchet as ratchet
from tools.header_year import settled_text
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
MODULE = "src/sc_neurocore/model.py"


def branches(name: str, complexity: int, indent: str = "") -> str:
    """Write a function with this cyclomatic complexity: one plus one for each ``if``."""
    tests = "".join(
        f"{indent}    if x == {n}:\n{indent}        x += 1\n" for n in range(complexity - 1)
    )
    return f"{indent}def {name}(x):\n{tests}{indent}    return x\n"


def git(root: Path, *arguments: str) -> None:
    """Run git in the repository under an identity of its own."""
    identity = ("-c", "user.name=T", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false")
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def write(root: Path, name: str, text: str) -> None:
    """Write a file of the repository."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Commit a repository whose one complex function, at 12, is in the ledger."""
    write(tmp_path, MODULE, branches("step", 12) + "\n\n" + branches("plain", 10))
    write(tmp_path, "tools/simple.py", branches("simple", 1))
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "--no-verify", "-m", "sources")
    assert ratchet.main(["--root", str(tmp_path), "--update"]) == 0
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "--no-verify", "-m", "ledger")
    return tmp_path


def check(root: Path, *arguments: str) -> int:
    """Run the ratchet on the repository."""
    return ratchet.main(["--root", str(root), *arguments])


def test_the_ledger_lists_the_functions_above_the_limit(repository: Path) -> None:
    """A function at the limit has no ceiling; the one above it has its own figure."""
    text = (repository / ratchet.LEDGER).read_text(encoding="utf-8")
    assert ratchet.parse_ledger(text) == {f"{MODULE}::step": 12}
    assert check(repository) == 0


def test_a_function_above_its_ceiling_is_refused(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One more branch is refused, and ``--update`` does not record it."""
    write(repository, MODULE, branches("step", 13))
    assert check(repository) == 1
    assert f"{MODULE}::step: complexity 13, allowed 12" in capsys.readouterr().err
    assert check(repository, "--update") == 1
    assert "the ceiling rose from 12 to 13" in capsys.readouterr().err
    assert '"src/sc_neurocore/model.py::step" = 12' in (repository / ratchet.LEDGER).read_text(
        encoding="utf-8"
    )


def test_a_new_function_above_the_limit_is_refused(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new function has no ceiling to use, not even with a ``noqa`` comment or an edited ledger."""
    new = branches("other", 11).replace("(x):", "(x):  # noqa: C901")
    write(repository, "tools/new.py", new)
    assert check(repository) == 1
    assert "tools/new.py::other: complexity 11, allowed 10" in capsys.readouterr().err
    ledger = repository / ratchet.LEDGER
    ledger.write_text(
        ledger.read_text(encoding="utf-8") + '"tools/new.py::other" = 11\n', encoding="utf-8"
    )
    assert check(repository) == 1
    assert "complexity 11, a new function may have 10" in capsys.readouterr().err


def test_a_simpler_function_lowers_its_ceiling(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The lower figure is recorded, and the way back up is then refused."""
    write(repository, MODULE, branches("step", 11))
    assert check(repository) == 1
    assert "below its ceiling 12; run --update" in capsys.readouterr().err
    assert check(repository, "--update") == 0
    git(repository, "commit", "-q", "--no-verify", "-am", "simpler")
    write(repository, MODULE, branches("step", 12))
    assert check(repository, "--update") == 1
    assert "the ceiling rose from 11 to 12" in capsys.readouterr().err


def test_a_function_at_the_limit_leaves_the_ledger(repository: Path) -> None:
    """A function that no longer needs a ceiling has none."""
    write(repository, MODULE, branches("step", 10))
    assert check(repository, "--update") == 0
    text = (repository / ratchet.LEDGER).read_text(encoding="utf-8")
    assert ratchet.parse_ledger(text) == {}


def test_a_tracked_file_that_a_local_rule_hides_is_measured(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ignore rule of one clone hides build output, never a file that the repository tracks."""
    (repository / ".git/info/exclude").write_text("*secrets*\n", encoding="utf-8")
    write(repository, "tools/check_secrets.py", branches("scan", 11))
    assert check(repository) == 0
    git(repository, "add", "--force", "tools/check_secrets.py")
    assert check(repository) == 1
    assert "tools/check_secrets.py::scan: complexity 11, allowed 10" in capsys.readouterr().err


def test_a_file_deleted_from_the_working_tree_gives_up_its_ceiling(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Git still lists a deleted file that is not staged; its functions are gone all the same."""
    (repository / MODULE).unlink()
    assert check(repository) == 1
    assert f"{MODULE}::step: below its ceiling 12" in capsys.readouterr().err


def test_a_moved_function_keeps_its_ceiling(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A move to a class of another file is allowed once, at the same figure or below."""
    write(repository, MODULE, branches("plain", 10))
    write(repository, "tools/moved.py", "class Model:\n" + branches("step", 12, "    "))
    assert check(repository, "--update") == 0
    assert '"tools/moved.py::Model.step" = 12' in (repository / ratchet.LEDGER).read_text(
        encoding="utf-8"
    )
    write(repository, "tools/copy.py", branches("step", 12))
    assert check(repository, "--update") == 1
    assert "a new function may have 10" in capsys.readouterr().err


def test_an_earlier_commit_can_be_the_base(repository: Path) -> None:
    """A ceiling committed too high is refused against the commit before it."""
    write(repository, MODULE, branches("step", 13))
    ledger = repository / ratchet.LEDGER
    ledger.write_text(ledger.read_text(encoding="utf-8").replace("= 12", "= 13"), encoding="utf-8")
    git(repository, "commit", "-q", "--no-verify", "-am", "raised")
    assert check(repository) == 0
    assert check(repository, "--base", "HEAD~1") == 1
    # The first commit is older than the ledger, so it sets no ceiling.
    assert check(repository, "--base", "HEAD~2") == 0


@pytest.mark.parametrize(
    ("ledger", "reason"),
    [
        ("max_complexity = 10\n", "needs max_complexity = 10 and a [ceilings] table"),
        ("max_complexity = 99\n[ceilings]\n", "needs max_complexity = 10 and a [ceilings] table"),
        ('max_complexity = 10\n[ceilings]\n"a::b" = 10\n', "needs a whole number above 10"),
        ('max_complexity = 10\n[ceilings]\n"a::b" = true\n', "needs a whole number above 10"),
        ("max_complexity = \n", "is not TOML"),
    ],
)
def test_an_unusable_ledger_gives_no_verdict(
    repository: Path, capsys: pytest.CaptureFixture[str], ledger: str, reason: str
) -> None:
    """A ledger that cannot be read stops the check instead of allowing everything."""
    write(repository, ratchet.LEDGER, ledger)
    assert check(repository) == 2
    assert reason in capsys.readouterr().err


def test_a_measurement_that_fails_gives_no_verdict(
    repository: Path, tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing ledger, an unknown base, a broken module and a missing source stop the check."""
    assert check(repository, "--base", "no-such-commit") == 2
    assert "git ls-tree failed" in capsys.readouterr().err
    write(repository, "tools/broken.py", "def f(:\n")
    assert check(repository) == 2
    assert "tools/broken.py: not a complexity" in capsys.readouterr().err
    (repository / "tools/broken.py").unlink()
    (repository / ratchet.LEDGER).unlink()
    assert check(repository) == 2
    assert "complexity_ceiling.toml" in capsys.readouterr().err
    assert check(tmp_path_factory.mktemp("empty")) == 2
    assert "is a directory of" in capsys.readouterr().err


def test_a_file_ruff_cannot_read_gives_no_verdict(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ruff skips an unreadable file with a warning; the ratchet does not pass what it did not see."""
    (repository / "tools/lost.py").symlink_to("no-such-file.py")
    assert check(repository) == 2
    assert "Failed to lint tools/lost.py" in capsys.readouterr().err


def test_the_command_reports_its_status(repository: Path) -> None:
    """The script itself exits with the verdict."""
    script = str(ROOT / "tools" / "complexity_ratchet.py")
    command = [sys.executable, script, "--root", str(repository)]
    done = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=time_limit(1800)
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert "1 functions above 10, none above its ceiling" in done.stdout


def test_sources_without_a_complex_function_need_no_ceiling(tmp_path: Path) -> None:
    """Simple sources have nothing above the limit; a directory without sources gives no verdict."""
    write(tmp_path, "tools/simple.py", branches("simple", 10))
    with pytest.raises(ratchet.RatchetError, match="git ls-files failed"):
        ratchet.measure(tmp_path)
    git(tmp_path, "init", "-q")
    assert ratchet.measure(tmp_path) == {}
    (tmp_path / "tools/simple.py").unlink()
    with pytest.raises(ratchet.RatchetError, match="no Python file below tools"):
        ratchet.measure(tmp_path)


def test_keys_name_the_place_and_not_the_line() -> None:
    """Functions in classes, functions, branches and handlers have keys; a second one is numbered."""
    source = """
class A:
    @property
    def x(self): ...
    @x.setter
    def x(self, value): ...
def f():
    def inner(): ...
if True:
    async def g(): ...
else:
    def g(): ...
try:
    def h(): ...
except ValueError:
    def h(): ...
finally:
    def last(): ...
match 1:
    case 1:
        def k(): ...
with open("p"):
    def w(): ...
"""
    assert list(ratchet.function_keys(source, "m.py").values()) == [
        "m.py::A.x",
        "m.py::A.x#2",
        "m.py::f",
        "m.py::f.inner",
        "m.py::g",
        "m.py::g#2",
        "m.py::h",
        "m.py::last",
        "m.py::h#2",
        "m.py::k",
        "m.py::w",
    ]


def test_this_repository_holds_its_ceilings() -> None:
    """The committed ledger is what Ruff measures now, written as ``--update`` writes it."""
    ledger = ROOT / ratchet.LEDGER
    text = ledger.read_text(encoding="utf-8")
    scores = ratchet.measure(ROOT)
    assert ratchet.differences(ratchet.parse_ledger(text), scores) == []
    assert settled_text(ratchet.render_ledger(scores), ledger) == text


def test_the_hosted_hook_job_installs_the_ruff_the_hook_runs() -> None:
    """The hook job installs only its own lock, which pins the same Ruff as the lint job's."""
    locks = [ROOT / f"requirements/{name}.txt" for name in ("lint", "pre-commit")]
    pins = [re.findall(r"^ruff==\S+", lock.read_text(encoding="utf-8"), re.M) for lock in locks]
    assert len(pins[0]) == 1
    assert pins[0] == pins[1]

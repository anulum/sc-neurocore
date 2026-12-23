# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Documentation archive of each release

"""Every step of the documentation archive adds one release and changes nothing else.

The tests work on real repositories: a bare one stands for the published repository, and a clone of
it for the checkout of a job. Most of them write the archive with Git itself. The last one lets
``mike`` build a small site; it runs in the documentation job, which has ``mike``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest
import yaml

from tools import docs_release_archive as archive

ROOT = Path(__file__).resolve().parents[2]
_IDENTITY = {
    "GIT_AUTHOR_NAME": "Archive Test",
    "GIT_AUTHOR_EMAIL": "archive@example.org",
    "GIT_COMMITTER_NAME": "Archive Test",
    "GIT_COMMITTER_EMAIL": "archive@example.org",
}


def _pages(versions: list[str], latest: str) -> dict[str, str]:
    """Return the files of an archive with these releases."""
    listing = [
        {"version": v, "title": v, "aliases": ["latest"] if v == latest else []} for v in versions
    ]
    pages = {f"releases/{version}/index.html": f"<h1>{version}</h1>" for version in versions}
    return {
        ".nojekyll": "",
        "releases/versions.json": json.dumps(listing),
        "releases/latest/index.html": f"to {latest}",
        "releases/index.html": "to latest",
        **pages,
    }


def _commit(repo: Path, files: dict[str, str], parent: str | None, link: str | None = None) -> str:
    """Write one commit with exactly these files and return its id."""
    index = {**_IDENTITY, "GIT_INDEX_FILE": str(repo / ".git/archive-test-index")}
    archive.git(repo, "read-tree", "--empty", extra=index)
    blob = repo / ".git/archive-test-blob"
    entries = [(name, text, "100644") for name, text in files.items()]
    if link is not None:
        entries.append((link, "../..", "120000"))
    for name, text, mode in entries:
        blob.write_text(text, "utf-8")
        object_id = archive.git(repo, "hash-object", "-w", str(blob)).strip()
        archive.git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            f"{mode},{object_id},{name}",
            extra=index,
        )
    tree = archive.git(repo, "write-tree", extra=index).strip()
    parents = ["-p", parent] if parent is not None else []
    made = archive.git(repo, "commit-tree", tree, *parents, "-m", "archive", extra=_IDENTITY)
    return made.strip()


def _publish(repo: Path, commit: str) -> None:
    """Set the archive branch of the published repository."""
    archive.git(repo, "push", "-q", "--force", "origin", f"{commit}:refs/heads/gh-pages")


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Return a clone whose published repository has no archive yet."""
    published, repo = tmp_path / "published.git", tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(published)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    archive.git(repo, "remote", "add", "origin", str(published))
    return repo


def test_only_a_release_tag_names_a_version() -> None:
    """Release candidates, leading zeros and other names get no archive."""
    assert archive.version_of("v4.10.0") == "4.10.0"
    for tag in ("4.4.0", "v4.4", "v4.4.0rc1", "v4.4.0-rc.1", "v04.4.0", "v4.4.0\n", "main"):
        with pytest.raises(archive.ArchiveError, match="is not a release tag"):
            archive.version_of(tag)


def test_a_missing_branch_is_an_empty_archive_and_an_unreachable_one_an_error(
    checkout: Path,
) -> None:
    """The site is never deployed without its archive because the network failed."""
    assert archive.fetch(checkout) is None
    assert archive.read_archive(checkout, None) == archive.Archive({}, None)
    unrelated = _commit(checkout, {"README": "nothing yet"}, None)
    assert archive.read_archive(checkout, unrelated) == archive.Archive({}, None)
    archive.git(checkout, "remote", "set-url", "origin", str(checkout / "nowhere"))
    with pytest.raises(archive.ArchiveError, match="ls-remote"):
        archive.fetch(checkout)


def test_the_list_must_describe_the_folders(checkout: Path) -> None:
    """A list that is absent, unreadable, too long or wrong is refused."""
    good = _pages(["4.4.0", "4.10.0"], "4.10.0")
    read = archive.read_archive(checkout, _commit(checkout, good, None))
    assert read.latest == "4.10.0"
    assert read.trees.keys() == {"4.4.0", "4.10.0"}
    listing = "releases/versions.json"
    without = {name: text for name, text in good.items() if name != listing}
    wrong_alias = json.loads(good[listing])
    wrong_alias[0]["aliases"] = ["stable"]
    for files, message in (
        (without, "has no versions.json"),
        ({**good, listing: "{"}, "is not a list of versions"),
        ({**good, listing: '["4.4.0"]'}, "is not a list of versions"),
        ({**good, listing: "[]"}, "the folders are"),
        ({**good, listing: " " * (archive.LARGEST_LIST + 1)}, "is larger than"),
        ({**good, "releases/9.0.0/index.html": "planted"}, "the folders are"),
        ({**good, listing: json.dumps(wrong_alias)}, "the only alias"),
        (_pages(["4.4.0", "4.10.0"], "4.4.0"), "highest version, 4.10.0"),
    ):
        with pytest.raises(archive.ArchiveError, match=message):
            archive.read_archive(checkout, _commit(checkout, files, None))


def test_a_step_adds_one_release_and_touches_nothing_else(checkout: Path) -> None:
    """An older release may follow; a changed page, a link or a foreign file may not."""
    first = _commit(checkout, _pages(["4.4.0"], "4.4.0"), None)
    archive.check_step(checkout, None, first, "4.4.0")
    both = _pages(["4.4.0", "4.5.0"], "4.5.0")
    archive.check_step(checkout, first, _commit(checkout, both, first), "4.5.0")
    patched = _pages(["4.4.0", "4.3.1"], "4.4.0")
    archive.check_step(checkout, first, _commit(checkout, patched, first), "4.3.1")

    page = "releases/4.5.0/index.html"
    changed = {**both, "releases/4.4.0/index.html": "rewritten"}
    foreign = {**both, "index.html": "another start page"}
    unstarted = {name: text for name, text in both.items() if name != page}
    unstarted["releases/4.5.0/other.html"] = "no start page"
    for commit, message in (
        (_commit(checkout, both, None), "merge-base"),
        (_commit(checkout, _pages(["4.4.0"], "4.4.0"), first), "does not add exactly 4.5.0"),
        (_commit(checkout, _pages(["4.5.0"], "4.5.0"), first), "changes the archived releases"),
        (_commit(checkout, changed, first), "changes the archived releases"),
        (_commit(checkout, foreign, first), "holds more than the archive"),
        (_commit(checkout, unstarted, first), "has no start page"),
        (_commit(checkout, both, first, "releases/4.5.0/up"), "links or submodules"),
    ):
        with pytest.raises(archive.ArchiveError, match=message):
            archive.check_step(checkout, first, commit, "4.5.0")


def _pack(repo: Path, folder: Path, before: str | None, after: str, version: str) -> Path:
    """Pack a step as the build job does."""
    folder.mkdir()
    archive.git(repo, "update-ref", "refs/heads/gh-pages", after)
    known = [f"^{before}"] if before is not None else []
    bundle = str(folder / "step.bundle")
    archive.git(repo, "bundle", "create", bundle, "refs/heads/gh-pages", *known)
    step = {"version": version, "before": before, "after": after}
    (folder / "step.json").write_text(json.dumps(step), "utf-8")
    return folder


def test_the_writing_job_accepts_only_the_step_it_can_verify(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bundle must start at the published commit and end at the named one."""
    first = _commit(checkout, _pages(["4.4.0"], "4.4.0"), None)
    second = _commit(checkout, _pages(["4.4.0", "4.5.0"], "4.5.0"), first)
    start = _pack(checkout, tmp_path / "first", None, first, "4.4.0")
    step = _pack(checkout, tmp_path / "second", first, second, "4.5.0")

    writer = tmp_path / "writer"
    published = archive.git(checkout, "remote", "get-url", "origin").strip()
    subprocess.run(["git", "init", "-q", "-b", "main", str(writer)], check=True)
    archive.git(writer, "remote", "add", "origin", published)
    with pytest.raises(archive.ArchiveError, match="gh-pages is at None"):
        archive.accept(writer, step)
    assert archive.main(["--repo", str(writer), "accept", str(start)]) == 0
    assert capsys.readouterr().out == f"accepted={first}\n"
    archive.git(writer, "push", "-q", "origin", f"{archive.ACCEPTED}:refs/heads/gh-pages")

    assert archive.main(["--repo", str(writer), "accept", str(start)]) == 1
    assert "the step was built on None" in capsys.readouterr().err
    assert archive.accept(writer, step) == second
    told = json.loads((step / "step.json").read_text("utf-8"))
    (step / "step.json").write_text(json.dumps({**told, "after": first}), "utf-8")
    with pytest.raises(archive.ArchiveError, match="the bundle holds"):
        archive.accept(writer, step)


def test_the_site_gets_the_whole_archive_or_an_error(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The export adds the archive to a built site and never writes over a page."""
    site = tmp_path / "site"
    site.mkdir()
    assert archive.main(["--repo", str(checkout), "export", str(site)]) == 1
    assert "is not a built site" in capsys.readouterr().err
    (site / "index.html").write_text("main", "utf-8")
    assert archive.main(["--repo", str(checkout), "export", str(site)]) == 0
    assert capsys.readouterr().out == "releases=0\n"
    assert not (site / "releases").exists()

    _publish(checkout, _commit(checkout, _pages(["4.4.0", "4.5.0"], "4.5.0"), None))
    assert archive.export(checkout, site) == 2
    assert (site / "index.html").read_text("utf-8") == "main"
    assert (site / "releases/4.4.0/index.html").read_text("utf-8") == "<h1>4.4.0</h1>"
    with pytest.raises(archive.ArchiveError, match="is not a built site"):
        archive.export(checkout, site)


def _release(repo: Path, version: str, parent: str | None, theme: str = "mkdocs") -> str:
    """Tag a commit with a small documentation and return it."""
    files = {
        "mkdocs.yml": f"site_name: Trial\nsite_url: https://docs.example.org/trial/\ntheme: {theme}\n",
        "docs/index.md": f"# Trial {version}\n",
    }
    commit = _commit(repo, files, parent)
    archive.git(repo, "update-ref", f"refs/tags/v{version}", commit)
    return commit


def test_a_release_that_cannot_be_built_leaves_the_archive_alone(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing tag, an archived release and a site without an address are not built."""
    assert archive.main(["--repo", str(checkout), "build", "v4.4.0", str(tmp_path / "a")]) == 1
    assert "refs/tags/v4.4.0" in capsys.readouterr().err
    first = _release(checkout, "4.4.0", None)
    _publish(checkout, _commit(checkout, _pages(["4.4.0"], "4.4.0"), None))
    assert archive.main(["--repo", str(checkout), "build", "v4.4.0", str(tmp_path / "a")]) == 0
    assert capsys.readouterr().out == "made=false\n"
    nowhere = _commit(checkout, {"mkdocs.yml": "site_name: Trial\n"}, first)
    archive.git(checkout, "update-ref", "refs/tags/v4.5.0", nowhere)
    with pytest.raises(archive.ArchiveError, match="names no https site_url"):
        archive.build(checkout, "v4.5.0", tmp_path / "a")
    assert not (tmp_path / "a").exists()
    assert archive.git(checkout, "worktree", "list").count("\n") == 1


def test_a_checkout_without_mike_says_so(checkout: Path, tmp_path: Path) -> None:
    """With Git alone on PATH the build stops with the name of the missing lock file."""
    _release(checkout, "4.4.0", None)
    found = shutil.which("git")
    assert found is not None
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/git").symlink_to(found)
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/docs_release_archive.py"),
            *("--repo", str(checkout), "build", "v4.4.0", str(tmp_path / "step")),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": str(tmp_path / "bin")},
    )
    assert done.returncode == 1
    assert "mike is not installed; requirements/docs.txt holds it" in done.stderr
    assert archive.git(checkout, "worktree", "list").count("\n") == 1


@pytest.mark.skipif(shutil.which("mike") is None, reason="only the documentation job has mike")
@pytest.mark.parametrize(
    ("theme", "menu"),
    [
        ("mkdocs", "js/version-select.js"),
        pytest.param(
            "material",
            '"provider": "mike"',
            marks=pytest.mark.skipif(
                importlib.util.find_spec("material") is None,
                reason="only the documentation job has the theme of the site",
            ),
        ),
    ],
)
def test_mike_builds_steps_that_the_writing_job_accepts(
    checkout: Path, tmp_path: Path, theme: str, menu: str
) -> None:
    """Three releases, the last one a patch of the first, end in one archive with a version menu."""
    parent = None
    for number, version in enumerate(("4.4.0", "4.5.0", "4.4.1")):
        parent = _release(checkout, version, parent, theme)
        folder = tmp_path / f"step{number}"
        assert archive.build(checkout, f"v{version}", folder)
        accepted = archive.accept(checkout, folder)
        archive.git(checkout, "push", "-q", "origin", f"{accepted}:refs/heads/gh-pages")
    _release(checkout, "4.6.0", parent, "no-such-theme")
    with pytest.raises(archive.ArchiveError, match="mike deploy ended with status"):
        archive.build(checkout, "v4.6.0", tmp_path / "broken")

    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("main", "utf-8")
    assert archive.export(checkout, site) == 3
    assert "Trial 4.4.1" in (site / "releases/4.4.1/index.html").read_text("utf-8")
    page = (site / "releases/4.5.0/index.html").read_text("utf-8")
    assert "https://docs.example.org/trial/releases/4.5.0/" in page
    assert menu in page
    assert "../4.5.0/" in (site / "releases/latest/index.html").read_text("utf-8")
    assert "latest/" in (site / "releases/index.html").read_text("utf-8")


def _jobs(name: str) -> dict[str, Any]:
    """Return the jobs of a workflow."""
    text = (ROOT / ".github/workflows" / name).read_text("utf-8")
    jobs: dict[str, Any] = yaml.safe_load(text)["jobs"]
    return jobs


def _script(job: dict[str, Any]) -> str:
    """Return all commands of a job."""
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_the_job_that_writes_runs_no_foreign_tool() -> None:
    """Only the job without installed packages may write, and it never forces a push."""
    jobs = _jobs("docs.yml")
    assert jobs["build-archive"]["permissions"] == {"contents": "read"}
    assert jobs["write-archive"]["permissions"] == {"contents": "write"}
    writing = _script(jobs["write-archive"])
    assert "pip install" not in writing
    assert "--force" not in writing
    accepted = writing.index("tools/docs_release_archive.py accept")
    assert accepted < writing.index("push origin refs/docs-archive/accepted:refs/heads/gh-pages")
    for job in jobs.values():
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False


def test_the_site_is_deployed_with_its_archive_and_the_real_tool_is_tried() -> None:
    """The archive joins the site after its checks, and the job with mike runs these tests."""
    jobs = _jobs("docs.yml")
    building = _script(jobs["build-docs"])
    assert "tests/test_tools/test_docs_release_archive.py" in building
    assert building.index("mkdocs build") < building.index("docs_release_archive.py export _site")
    assert "mike==" in (ROOT / "requirements/docs.txt").read_text("utf-8")
    assert jobs["build-docs"]["needs"] == ["build-archive", "write-archive"]
    release = _jobs("release.yml")["archive-documentation"]
    assert release["needs"] == ["build-and-verify", "release"]
    assert release["permissions"] == {"actions": "write"}
    assert 'gh workflow run docs.yml --ref main -f release_tag="$RELEASE_TAG"' in _script(release)

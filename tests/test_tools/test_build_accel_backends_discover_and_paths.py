# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (discover_and_paths) from former test_build_accel_backends.py

"""Cover native accelerator discovery, loader paths and source pairing rules."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import pytest

from tests.test_tools.build_accel_backends_support import MOD, _make_tree
from tools.ci_workflow_inventory import ci_job_text


def test_discover_go_pairs_convention_recipe_and_pathlib(tmp_path: Path) -> None:
    """Pair Go libraries with sources named by convention, recipes and pathlib loaders."""
    accel, _ = _make_tree(tmp_path)
    targets = MOD.discover_targets("go", accel_root=accel)
    by_name = {t.name: t for t in targets}
    assert set(by_name) == {"theta", "hindmarsh_rose", "lgssm"}  # ghost skipped (no source)
    assert by_name["theta"].output.name == "libtheta.so"
    assert by_name["hindmarsh_rose"].output.name == "libhr.so"  # recipe-paired
    assert by_name["hindmarsh_rose"].source.name == "hindmarsh_rose.go"
    # LGSSM discovered through a pathlib loader rooted at _PACKAGE_ROOT.
    assert by_name["lgssm"].output == accel / "go" / "lgssm" / "liblgssm.so"
    assert by_name["lgssm"].source == accel / "go" / "lgssm" / "lgssm.go"


def test_discover_mojo_uses_convention_recipe_and_pathlib(tmp_path: Path) -> None:
    """Discover conventional, recipe-paired and pathlib-backed Mojo output/source pairs."""
    accel, _ = _make_tree(tmp_path)
    by_name = {t.name: t for t in MOD.discover_targets("mojo", accel_root=accel)}
    assert set(by_name) == {"theta", "hindmarsh_rose", "lgssm"}
    assert by_name["theta"].output.name == "libtheta.so"
    assert by_name["theta"].source.name == "theta.mojo"
    # hindmarsh_rose mojo is paired only by the recipe in its .mojo header comment.
    assert by_name["hindmarsh_rose"].output.name == "libhr.so"
    assert by_name["hindmarsh_rose"].source.name == "hindmarsh_rose.mojo"
    assert by_name["lgssm"].output == accel / "mojo" / "world_model" / "liblgssm.so"


def test_loader_output_paths_ignores_unrooted_joins(tmp_path: Path) -> None:
    """Find loader outputs under a known root and ignore unrooted joins."""
    accel, models = _make_tree(tmp_path)
    outs = MOD._loader_output_paths("go", sorted(models.glob("*.py")), accel)
    names = {p.name for p in outs}
    assert "libtheta.so" in names and "libhr.so" in names
    assert "here.so" not in names  # the unrooted os.path.join is not a backend


def test_loader_output_paths_skips_unparsable(tmp_path: Path) -> None:
    """Skip an unparsable module while collecting accelerator loader outputs."""
    bad = tmp_path / "broken.py"
    bad.write_text("def f(:\n")  # SyntaxError
    assert MOD._loader_output_paths("go", [bad], tmp_path) == set()


def test_self_contained_cdll_name_matches_only_direct_loader() -> None:
    """Recognise native loader calls with a library beside the defining module."""
    import ast

    def expr(src: str) -> ast.AST:
        return ast.parse(src, mode="eval").body

    direct = 'ctypes.CDLL(str(Path(__file__).with_name("libmodel.so")))'
    assert MOD._self_contained_cdll_name(expr(direct)) == "libmodel.so"
    guarded = 'load_mojo_library(str(Path(__file__).with_name("libmodel.so")))'
    assert MOD._self_contained_cdll_name(expr(guarded)) == "libmodel.so"
    qualified = 'native_library.load_mojo_library(str(Path(__file__).with_name("libmodel.so")))'
    assert MOD._self_contained_cdll_name(expr(qualified)) == "libmodel.so"
    assert (
        MOD._self_contained_cdll_name(expr('open(str(Path(__file__).with_name("libmodel.so")))'))
        is None
    )
    assert (
        MOD._self_contained_cdll_name(
            expr('other.CDLL(str(Path(__file__).with_name("libmodel.so")))')
        )
        is None
    )
    assert MOD._self_contained_cdll_name(expr('Path(__file__).with_name("libmodel.so")')) is None
    assert (
        MOD._self_contained_cdll_name(
            expr('ctypes.CDLL(str(Path(other).with_name("libmodel.so")))')
        )
        is None
    )
    assert (
        MOD._self_contained_cdll_name(
            expr('ctypes.CDLL(str(Path(__file__).with_name("model.txt")))')
        )
        is None
    )


@pytest.mark.parametrize(
    ("language", "source_name"),
    (("go", "benda_herz.go"), ("mojo", "benda_herz_abi.mojo")),
)
def test_model57_self_contained_backend_is_discovered(language: str, source_name: str) -> None:
    """Discover the self-contained Benda-Herz and stochastic-adaptation backends."""
    by_name = {target.name: target for target in MOD.discover_targets(language)}
    assert by_name["benda_herz"].source.name == source_name
    assert by_name["benda_herz"].output.name == "libbenda_herz.so"
    assert "sc_stochastic_rate_adaptation" in by_name


def test_model57_backends_are_required_by_ci() -> None:
    """Require the Benda-Herz and stochastic-adaptation backends in CI builds."""
    workflow = ci_job_text("test")
    required_line = next(
        line.strip() for line in workflow.splitlines() if line.strip().startswith("REQUIRED=")
    )
    required = set(required_line.removeprefix("REQUIRED=").split(","))
    assert {"benda_herz", "sc_stochastic_rate_adaptation"} <= required


_SHARED_OPENERS = {
    "folder": 'open_native_kernel(Path(__file__).resolve().parent / "libunit.so", "unit_c", [])',
    "module": 'native_kernel.open_native_kernel(Path(__file__).with_name("libunit.so"), "unit_c", [])',
}
_OTHER_CALLS = {
    "another folder": 'open_native_kernel(Path(root).resolve().parent / "libunit.so", "unit_c", [])',
    "a computed name": 'open_native_kernel(Path(__file__).resolve().parent / name, "unit_c", [])',
    "another function": 'open_kernel(Path(__file__).resolve().parent / "libunit.so", "unit_c", [])',
    "a variable": 'open_native_kernel(library, "unit_c", [])',
    "no library": 'open_native_kernel(Path(__file__).resolve().parent / "unit.txt", "unit_c", [])',
    "no argument": "open_native_kernel()",
}


def _one_wrapper(accel: Path, call: str, language: str) -> None:
    """Write a package with one source and a wrapper that makes the given call."""
    folder = accel / language / "unit"
    folder.mkdir(parents=True)
    (folder / f"unit.{language}").write_text("source\n")
    (folder / "__init__.py").write_text(f"_KERNEL = {call}\n")


@pytest.mark.parametrize("language", ("go", "mojo"))
@pytest.mark.parametrize("idiom", sorted(_SHARED_OPENERS))
def test_a_library_behind_the_shared_opener_is_built(
    tmp_path: Path, idiom: str, language: str
) -> None:
    """A wrapper that opens its library through the package's opener names a backend to build."""
    accel = tmp_path / "package" / "accel"
    _one_wrapper(accel, _SHARED_OPENERS[idiom], language)
    (target,) = MOD.discover_targets(language, accel_root=accel)
    assert target.name == "unit"
    assert target.source == accel / language / "unit" / f"unit.{language}"
    assert target.output == accel / language / "unit" / "libunit.so"


@pytest.mark.parametrize("call", sorted(_OTHER_CALLS))
def test_a_call_that_names_no_library_beside_its_module_is_no_backend(
    tmp_path: Path, call: str
) -> None:
    """A path that the source does not state in full, or another function, gives nothing to build."""
    accel = tmp_path / "package" / "accel"
    _one_wrapper(accel, _OTHER_CALLS[call], "go")
    assert MOD.discover_targets("go", accel_root=accel) == []


def test_a_mojo_recipe_may_name_its_processor(tmp_path: Path) -> None:
    """A recipe pairs a library with a source of another name, with or without a processor level."""
    accel = tmp_path / "package" / "accel"
    _one_wrapper(accel, _SHARED_OPENERS["folder"], "mojo")
    folder = accel / "mojo" / "unit"
    (folder / "unit.mojo").rename(folder / "unit_abi.mojo")
    assert MOD.discover_targets("mojo", accel_root=accel) == []
    for level in ("", "--target-cpu x86-64-v3 "):
        (folder / "unit_abi.mojo").write_text(
            f"# mojo build --emit shared-lib {level}-o libunit.so unit_abi.mojo\n"
        )
        (target,) = MOD.discover_targets("mojo", accel_root=accel)
        assert target.name == "unit"
        assert target.source == folder / "unit_abi.mojo"


def test_a_mojo_recipe_names_the_folder_of_its_imports(tmp_path: Path) -> None:
    """The build passes the folder on that the recipe in the head of the source names.

    The command of the builder is a program that prints its arguments and fails, so that the
    report of the build holds them.
    """
    accel = tmp_path / "package" / "accel"
    _one_wrapper(accel, _SHARED_OPENERS["folder"], "mojo")
    printer = (sys.executable, "-c", "import sys; sys.exit(' '.join(sys.argv[1:]))")
    arguments = "--emit shared-lib --target-cpu x86-64-v3 -o libunit.so unit.mojo"
    for option in ("", "-I ../kernels "):
        (accel / "mojo" / "unit" / "unit.mojo").write_text(
            f"# Build: mojo build {option}--emit shared-lib -o libunit.so unit.mojo\n"
        )
        (target,) = MOD.discover_targets("mojo", accel_root=accel)
        result = MOD.build_target(target, mojo_command=printer)
        assert not result.ok
        assert result.detail.splitlines()[-1] == f"build {option}{arguments}"


@pytest.mark.parametrize("language", ("go", "mojo"))
def test_every_backend_that_ci_requires_is_discovered(language: str) -> None:
    """The names that the CI step requires are all found, so that no wrapper drops out unseen."""
    line = next(
        line for line in ci_job_text("test").splitlines() if line.strip().startswith("REQUIRED=")
    )
    required = set(line.strip().removeprefix("REQUIRED=").split(","))
    names = {target.name for target in MOD.discover_targets(language)}
    # The Mojo source of one map has the ending that its requirement leaves out.
    assert required - names <= {"ermentrout_kopell_map"}
    assert required - {name.removesuffix("_neuron") for name in names} <= names


@pytest.mark.parametrize("language", ("go", "mojo"))
def test_a_library_is_paired_with_the_source_named_like_its_loader(
    tmp_path: Path, language: str
) -> None:
    """The libraries of the maps have shorter names than their sources, and no recipe names both."""
    accel = tmp_path / "accel"
    folder = accel / language / "neurons" / "tent_map"
    folder.mkdir(parents=True)
    (folder / f"tent_map.{language}").touch()
    models = tmp_path / "neurons" / "models"
    models.mkdir(parents=True)
    (models / "tent_map.py").write_text(
        "import os\n_ACCEL_ROOT = os.path.dirname(__file__)\n"
        f'path = os.path.join(_ACCEL_ROOT, "{language}", "neurons", "tent_map", "libtent.so")\n',
        encoding="utf-8",
    )
    (target,) = MOD.discover_targets(language, accel_root=accel)
    assert (target.source, target.output) == (
        folder / f"tent_map.{language}",
        folder / "libtent.so",
    )


def test_every_library_that_a_neuron_model_opens_is_built() -> None:
    """A lane whose library nobody builds is skipped by its tests, on every host and without a word."""
    models = Path(MOD.__file__).resolve().parents[1] / "src/sc_neurocore/neurons/models"
    opened = {
        name
        for module in models.glob("*.py")
        for name in re.findall(r'"(lib\w+\.so)"', module.read_text(encoding="utf-8"))
    }
    assert {"libadex.so", "libchialvo.so", "libibarz.so", "libmedvedev.so"} <= opened
    built = {
        language: {target.output.name for target in MOD.discover_targets(language)}
        for language in ("go", "mojo")
    }
    assert opened - built["mojo"] == set()
    # These two models have no Go lane.
    assert opened - built["go"] == {"libconnor_stevens.so", "libhodgkin_huxley.so"}


#: Sources with exported functions that the builder leaves out, below ``accel``, and the test that compiles each of them.
COMPILED_BY_A_TEST = {
    "go/conversion/cshared": "tests/test_accel_go_if_abi.py",
    "go/conversion/qcfscshared": "tests/test_conversion_qcfs_native.py",
    "go/fault_injection": "tests/fault_injection_support.py",
    "go/services/loaders/cshared": "tests/test_accel_go_shd_abi.py",
    "mojo/fault_injection/fault": "tests/fault_injection_support.py",
    "mojo/kernels/ann_to_snn_native": "tests/test_accel_mojo_if_abi.py",
    "mojo/kernels/dvs_scalar": "tests/test_accel_mojo_dvs_scalar.py",
    "mojo/kernels/nmnist": "tests/test_accel_event_recordings.py",
    "mojo/kernels/photonic_emitter": "tests/test_optics/test_photonic_crosstalk_backends.py",
    "mojo/kernels/qcfs": "tests/test_conversion_qcfs_native.py",
}
#: Exported kernels that no module opens and nobody compiles.
OPENED_BY_NOBODY = {
    "mojo/kernels/dvs_input",
    "mojo/kernels/l13_source",
    "mojo/kernels/l6_plan",
    "mojo/kernels/l9_mem",
}


def test_every_source_with_exported_functions_is_compiled_by_somebody() -> None:
    """A new library is found by the builder, named in the workflow, or entered here with the test that builds it."""
    root = Path(MOD.__file__).resolve().parents[1]
    accel = root / "src/sc_neurocore/accel"
    built = {
        target.source for target in (*MOD.discover_targets("go"), *MOD.discover_targets("mojo"))
    }
    built_folders = {source.parent for source in built if source.suffix == ".go"}
    exported = {
        str(source.parent.relative_to(accel))
        for source in (accel / "go").rglob("*.go")
        if "\n//export " in source.read_text(encoding="utf-8")
        and source.parent not in built_folders
    } | {
        str(source.relative_to(accel).with_suffix(""))
        for source in (accel / "mojo").rglob("*.mojo")
        if ".pixi" not in source.parts
        and "@export" in source.read_text(encoding="utf-8")
        and source not in built
    }
    step = ci_job_text("test").partition("Build accelerator backends (Go + Mojo)")[2]
    in_workflow = {name for name in exported if re.search(rf"\b{Path(name).name}\b", step)}
    for name, test in COMPILED_BY_A_TEST.items():
        assert Path(name).name in (root / test).read_text(encoding="utf-8"), test
    assert exported - in_workflow == set(COMPILED_BY_A_TEST) | OPENED_BY_NOBODY


def test_iter_files_prunes_vendored_dirs(tmp_path: Path) -> None:
    """Find Python files while pruning vendored accelerator environments."""
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "a.py").write_text("x = 1\n")
    (tmp_path / ".pixi" / "deep").mkdir(parents=True)
    (tmp_path / ".pixi" / "deep" / "skip.py").write_text("y = 2\n")
    found = {p.name for p in MOD._iter_files(tmp_path, ".py")}
    assert found == {"a.py"}


def test_loader_lib_parts_matches_and_rejects() -> None:
    """Resolve literal library paths anchored at an accelerator or package root."""
    import ast

    def expr(src: str) -> ast.AST:
        return ast.parse(src, mode="eval").body

    # os.path.join rooted at *_ROOT
    assert MOD._loader_lib_parts(expr('os.path.join(_ACCEL_ROOT, "go", "x.so")')) == (
        "_ACCEL_ROOT",
        ["go", "x.so"],
    )
    # pathlib chain rooted at *_ROOT
    assert MOD._loader_lib_parts(expr('_PACKAGE_ROOT / "accel" / "go" / "l.so"')) == (
        "_PACKAGE_ROOT",
        ["accel", "go", "l.so"],
    )
    # not a join / not a division -> None
    assert MOD._loader_lib_parts(expr("os.path.dirname(x)")) is None
    # join without a *_ROOT anchor -> None
    assert MOD._loader_lib_parts(expr('os.path.join("a", "b")')) is None
    # join with a *_ROOT anchor but no string parts -> None
    assert MOD._loader_lib_parts(expr("os.path.join(_ACCEL_ROOT, other)")) is None
    # pathlib chain whose right operand is not a string constant -> None
    assert MOD._loader_lib_parts(expr("_PACKAGE_ROOT / other / x")) is None
    # pathlib chain not rooted at a *_ROOT name -> None
    assert MOD._loader_lib_parts(expr('base / "accel" / "x.so"')) is None


def test_conventional_source_name() -> None:
    """Derive a source filename from either form of the library basename."""
    assert MOD._conventional_source_name("libcoba_lif.so", ".go") == "coba_lif.go"
    assert MOD._conventional_source_name("plain.so", ".mojo") == "plain.mojo"


def test_target_name_hides_matching_abi_suffix() -> None:
    """Use the logical model name for a library built from an ABI wrapper."""
    assert MOD._target_name(Path("model_abi.mojo"), Path("libmodel.so"), ".mojo") == "model"
    assert MOD._target_name(Path("hindmarsh_rose.mojo"), Path("libhr.so"), ".mojo") == (
        "hindmarsh_rose"
    )


def test_hint_pairs_and_read_text(tmp_path: Path) -> None:
    """Extract a Go build recipe while ignoring unavailable input files."""
    good = tmp_path / "a.py"
    good.write_text("go build -buildmode=c-shared -o libhr.so hindmarsh_rose.go\n")
    missing = tmp_path / "does_not_exist.py"
    text = MOD._read_text([good, missing])
    pairs = MOD._hint_pairs(text, MOD._GO_HINT)
    assert pairs == {"hindmarsh_rose.go": "libhr.so"}

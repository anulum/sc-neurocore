# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusal paths of the contrastive SSL lane facades
"""The Julia and Mojo facades on hosts that lack a runtime, a source or a fitting library."""

from __future__ import annotations

import ctypes
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.random import mtrand

from sc_neurocore.accel import contrastive_ssl as dispatch
from sc_neurocore.accel.backend_selection import TABLE_RESOURCE, UNRECORDED, current_cpu
from sc_neurocore.accel.finite_vector import C_INT_MAX
from sc_neurocore.accel.mojo import contrastive_ssl as mojo_ssl
from sc_neurocore.accel.mojo.native_library import load_mojo_library, refusal_for_host
from sc_neurocore.accel.native_kernel import open_native_kernel
from tests.bare_host import BareHost, bare_host
from tests.julia_requirement import require_julia
from tests.model_lane_reports import other_source, without_library_afterwards
from tests.native_lane_requirement import require_native_lane
from tests.studio_linked_installation import linked_installation, run_in_installation

_REPORT = """
import json
import numpy as np
from sc_neurocore.accel import contrastive_ssl as dispatch
from sc_neurocore.accel.julia.contrastive import ssl as julia
from sc_neurocore.accel.mojo import contrastive_ssl as mojo

view, row = np.array([[1.0, 2.0], [-0.5, 0.25]]), np.array([0.5, 1.5])
report = {"chosen": dispatch.auto_backend(), "available": [], "results": {}, "refusals": {}, "needs": {}}
for lane in ("python", "julia", "mojo"):
    if dispatch.backend_available(lane):
        report["available"].append(lane)
    try:
        report["results"][lane] = [
            dispatch.infonce_loss(view, view[::-1], backend=lane),
            dispatch.csdp_update(view, row, row, positive=True, backend=lane).tolist(),
            dispatch.goodness(view, backend=lane),
        ]
    except RuntimeError as error:
        report["refusals"][lane] = str(error)
for lane, facade in (("julia", julia), ("mojo", mojo)):
    texts = set()
    for call in (
        lambda: facade.infonce_loss(view, view, 0.5),
        lambda: facade.csdp_update(view, row, row, 0.1, 0.0, positive=True),
        lambda: facade.goodness(view),
    ):
        try:
            call()
        except (ImportError, FileNotFoundError) as error:
            texts.add(f"{type(error).__name__}: {error}")
    report["needs"][lane] = sorted(texts)
print(json.dumps(report))
"""

_WITHOUT_THE_FACADE = """
import json
from sc_neurocore.accel import contrastive_ssl as dispatch

view = [[1.0, 2.0], [-0.5, 0.25]]
report = {"available": dispatch.backend_available("mojo")}
try:
    dispatch.goodness(view, backend="mojo")
except RuntimeError as error:
    report["refusal"] = str(error)
report["goodness"] = dispatch.goodness(view, backend="python")
print(json.dumps(report))
"""


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane for the three kernels, by name and past the dispatcher."""
    return host.run(_REPORT)


def _command(report: dict[str, Any]) -> str:
    """Return the text with which all three Mojo functions refuse."""
    (text,) = report["needs"]["mojo"]
    assert text.startswith("ImportError: ")
    return str(text).removeprefix("ImportError: ")


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out one host without juliacall and without the library."""
    return bare_host(tmp_path_factory.mktemp("bare"), "contrastive_ssl")


@pytest.fixture(scope="module")
def absent(host: BareHost) -> dict[str, Any]:
    """Ask the host before it has a library."""
    return _report(host)


def test_a_bare_host_computes_in_python_and_refuses_the_named_lanes(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """A lane asked for by name is never replaced, and each facade says what it needs."""
    assert absent["available"] == ["python"]
    assert absent["chosen"] == "python"
    assert list(absent["results"]) == ["python"]
    assert absent["refusals"] == {
        lane: f"the {lane} lane of contrastive_ssl is not available on this host"
        for lane in ("julia", "mojo")
    }
    assert absent["needs"]["julia"] == [
        "ImportError: The Julia backend needs juliacall with a started Julia; "
        "install the `julia` extra"
    ]
    host.expect_the_command("mojo", _command(absent))


def test_a_library_that_does_not_fit_is_an_absent_lane(host: BareHost) -> None:
    """A damaged file and a library of other sources name the command and leave Python alone."""
    with without_library_afterwards(host, "mojo") as library:
        library.write_bytes(b"not a shared library")
        damaged = _report(host)
        shutil.copy2(str(mtrand.__file__), library)
        foreign = _report(host)
    refused_unread = refusal_for_host() is not None
    other = "cannot be loaded on this host" if refused_unread else "was built from other sources"
    for report, reason in ((damaged, "cannot be loaded on this host"), (foreign, other)):
        assert report["available"] == ["python"]
        assert report["chosen"] == "python"
        start = f"{library.name} {reason}. Run: cd {library.parent} && mojo build "
        assert _command(report).startswith(start)


def test_the_named_command_builds_the_lane(host: BareHost, absent: dict[str, Any]) -> None:
    """After the command of the refusal the lane answers as Python does and can be chosen."""
    table = host.source / "sc_neurocore/accel" / TABLE_RESOURCE
    shipped = table.read_bytes()
    chosen = {}
    with without_library_afterwards(host, "mojo"):
        host.build("mojo", _command(absent))
        report = _report(host)
        for order in (("julia", "mojo", "python"), ("python", "mojo"), ("other", "mojo")):
            entry = {
                "kernel": dispatch.KERNEL,
                "cpu_model": current_cpu(),
                "isa_level": UNRECORDED,
                "order": list(order),
            }
            table.unlink()
            table.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
            chosen[order] = _report(host)["chosen"]
        table.write_bytes(shipped)
    # The first lane of the measured order that this host has; Python without an order.
    assert (report["chosen"], *chosen.values()) == ("python", "mojo", "python", "mojo")
    assert report["available"] == ["python", "mojo"]
    (loss, weights, goodness), expected = report["results"]["mojo"], report["results"]["python"]
    assert loss == pytest.approx(expected[0], rel=dispatch.LOSS_RTOL["mojo"], abs=0.0)
    np.testing.assert_allclose(weights, expected[1], rtol=1e-14, atol=0.0)
    assert goodness == pytest.approx(expected[2], rel=dispatch.GOODNESS_RTOL["mojo"], abs=0.0)


def test_a_library_with_one_function_less_is_an_absent_lane(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """The lane needs all three functions, and only the missing one refuses."""
    with without_library_afterwards(host, "mojo") as library:
        with other_source(host, "mojo", "contrastive_ssl_goodness_c", "contrastive_ssl_score_c"):
            host.build("mojo", _command(absent))
        report = _report(host)
        assert report["available"] == ["python"]
        assert _command(report).startswith(f"{library.name} was built from other sources. Run: ")


def _julia_report(tmp_path: Path, source_text: str | None) -> tuple[str, dict[str, Any]]:
    """Run the report in an installation whose ``ssl.jl`` is missing or has another text."""
    folder = "accel/julia/contrastive"
    source = linked_installation(
        tmp_path / "installed",
        real_files=[f"{folder}/ssl.py"],
        withheld=[f"{folder}/ssl.jl"],
    )
    kernel = source / "sc_neurocore" / folder / "ssl.jl"
    if source_text is not None:
        kernel.write_text(source_text, encoding="utf-8")
    return str(kernel.parent), run_in_installation(source, _REPORT)


def test_a_package_without_the_julia_source_names_the_missing_file(tmp_path: Path) -> None:
    """The refusal needs no Julia and names the folder."""
    folder, report = _julia_report(tmp_path, None)
    assert "julia" not in report["available"]
    assert report["needs"]["julia"] == [f"FileNotFoundError: ssl.jl is missing at {folder}"]


def test_a_julia_source_that_does_not_load_is_an_absent_lane(tmp_path: Path) -> None:
    """An error while the source is read is an absent lane, not a crash of the choice."""
    require_julia()
    _, report = _julia_report(tmp_path, 'error("not for this Julia")\n')
    assert "julia" not in report["available"]
    assert report["needs"]["julia"] == ["ImportError: ssl.jl does not load in this Julia"]


def test_a_package_without_the_mojo_facade_computes_in_python(tmp_path: Path) -> None:
    """An installation that left the folder of the Mojo lane out has one lane less and no error."""
    source = linked_installation(
        tmp_path / "installed", real_files=[], withheld=["accel/mojo/contrastive_ssl"]
    )
    report = run_in_installation(source, _WITHOUT_THE_FACADE)
    assert report == {
        "available": False,
        "refusal": "the mojo lane of contrastive_ssl is not available on this host",
        "goodness": 5.3125,  # 1 + 4 + 0.25 + 0.0625
    }


def test_the_mojo_facade_refuses_shapes_beyond_the_signed_32_bit_limit() -> None:
    """A dimension that the C function cannot take is refused before the call."""
    one = np.ones(1)
    tall = np.broadcast_to(np.ones((1, 1)), (C_INT_MAX + 1, 1))
    for view in (tall, tall.T):
        with pytest.raises(ValueError, match="^view shape exceeds the signed-32-bit limit"):
            mojo_ssl.infonce_loss(view, view, 0.5)
        with pytest.raises(ValueError, match="^weight shape exceeds the signed-32-bit limit"):
            mojo_ssl.csdp_update(view, one, one, 0.1, 0.0, positive=False)


def test_an_input_that_nobody_validated_is_a_broken_contract() -> None:
    """The kernels look at every value themselves; the error names the kernel and its status."""
    require_native_lane(dispatch, "mojo", subject="contrastive_ssl")
    view, row = np.ones((2, 2)), np.ones(2)
    bad = np.array([[1.0, np.nan], [0.0, 0.0]])
    calls: dict[str, Callable[[], object]] = {
        "InfoNCE": lambda: mojo_ssl.infonce_loss(view, bad, 0.5),
        "CSDP": lambda: mojo_ssl.csdp_update(bad, row, row, 0.1, 0.0, positive=True),
        "goodness": lambda: mojo_ssl.goodness(bad),
    }
    for name, call in calls.items():
        with pytest.raises(RuntimeError, match=f"^Mojo {name} refused .* with status 2$"):
            call()


def _function(name: str, *argtypes: Any) -> Any:
    """Open one C function of the built library with the signature that its source declares."""
    return open_native_kernel(
        Path(mojo_ssl.__file__).parent / "libcontrastive_ssl.so",
        name,
        argtypes,
        build="python tools/build_accel_backends.py",
        load=load_mojo_library,
        restype=ctypes.c_int32,
    ).require()


def test_the_built_kernels_refuse_what_no_facade_lets_through() -> None:
    """A wrong count, phase or number and an output over an input have a status of their own."""
    require_native_lane(dispatch, "mojo", subject="contrastive_ssl")
    count, real, address = ctypes.c_int32, ctypes.c_double, ctypes.c_void_p
    ones, out = np.ones(4), np.full(4, 7.0)
    inputs, result = ones.ctypes.data, out.ctypes.data
    goodness = _function("contrastive_ssl_goodness_c", ctypes.c_int64, address, address)
    assert goodness(-1, inputs, result) == 1
    assert goodness(4, inputs, None) == 1
    assert goodness(4, inputs, inputs) == 1
    infonce = _function("contrastive_ssl_infonce_c", count, count, real, address, address, address)
    assert infonce(2, 2, -1.0, inputs, inputs, result) == 2
    assert infonce(2, 0, 0.5, inputs, inputs, result) == 1
    assert infonce(2, 2, 0.5, inputs, inputs, inputs) == 1
    csdp = _function("contrastive_ssl_csdp_c", count, count, real, real, count, *[address] * 4)
    assert csdp(2, 2, 0.1, 0.0, 2, inputs, inputs, inputs, result) == 1
    assert csdp(2, 2, -0.1, 0.0, 1, inputs, inputs, inputs, result) == 2
    assert out.tolist() == [7.0] * 4

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security tests for SVG export, licence validation and MDL parser

"""Verify XML escaping in SVG export, strict HTTPS licence validation and lazy bounded MDL parsing."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from defusedxml import ElementTree

from sc_neurocore.core.mdl_parser import MindDescriptionLanguage
from sc_neurocore.exceptions import SCDependencyError
from sc_neurocore.license import (
    _post_json_with_httpx,
    reset_license_status,
    validate_license_key,
)
from sc_neurocore.studio.svg_export import traces_to_svg
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]


def teardown_function() -> None:
    """Restore default AGPL licence state after each test."""
    reset_license_status()


def test_traces_to_svg_escapes_xml_injection_in_model_and_variable_names() -> None:
    """SVG export must XML-escape variable names and model names against inline XSS."""
    malicious_var = 'v</text><script>alert("xss")</script><text>'
    malicious_model = 'Model & <svg onload="alert(1)">'
    svg = traces_to_svg(
        time=[0.0, 0.1, 0.2],
        states={malicious_var: [-65.0, -50.0, -65.0]},
        spikes=[1],
        model_name=malicious_model,
    )

    assert "<script>" not in svg
    assert "<svg onload=" not in svg
    root = ElementTree.fromstring(svg)
    tags = {elem.tag.rsplit("}", 1)[-1] for elem in root.iter()}
    assert "script" not in tags
    assert root.tag.endswith("svg")
    text_values = [elem.text or "" for elem in root.iter() if elem.tag.endswith("text")]
    assert malicious_var in text_values
    assert malicious_model in text_values


@pytest.mark.parametrize("name", ["&", "<", ">", '"', "'", "a&b<c>d\"e'f"])
def test_traces_to_svg_escapes_every_xml_special_character(name: str) -> None:
    """Each of the five XML special characters is written as its predefined entity.

    The parsed legend and watermark read back as the exact name, no attribute carries it, and
    the raw text holds no quote, so the escaped form is also safe inside a quoted attribute.
    """
    svg = traces_to_svg(time=[0.0, 0.1], states={name: [0.0, 1.0]}, spikes=[], model_name=name)

    root = ElementTree.fromstring(svg)
    assert [elem.text for elem in root.iter() if elem.text == name] == [name, name]
    assert all(name not in value for elem in root.iter() for value in elem.attrib.values())
    entities = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"}
    escaped = "".join(entities.get(character, character) for character in name)
    assert svg.count(f">{escaped}</text>") == 2
    assert all('"' not in text and "'" not in text for text in re.findall(r">([^<]*)</text>", svg))


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"width": 0, "height": 400},),
        ({"width": 800, "height": 0},),
        ({"width": 80, "height": 400},),
        ({"width": 800, "height": 60},),
        ({"width": 20000, "height": 400},),
        ({"width": 800, "height": 20000},),
        ({"width": True, "height": 400},),
        ({"width": 800, "height": False},),
    ],
)
def test_traces_to_svg_rejects_invalid_dimensions(kwargs: dict[str, Any]) -> None:
    """SVG export must refuse non-positive, boolean, undersized or oversized dimensions."""
    with pytest.raises(ValueError):
        traces_to_svg([0.0, 1.0], {"v": [0.0, 1.0]}, **kwargs)


@pytest.mark.parametrize(
    ("time", "states"),
    [
        ([0.0, float("nan")], {"v": [0.0, 1.0]}),
        ([0.0, float("inf")], {"v": [0.0, 1.0]}),
        ([0.0, 1.0], {"v": [0.0, float("nan")]}),
        ([0.0, 1.0], {"v": [0.0, float("-inf")]}),
        ([0.0, 1.0, 2.0], {"v": [0.0, 1.0]}),
    ],
)
def test_traces_to_svg_rejects_non_finite_or_mismatched_series(
    time: list[float], states: dict[str, list[float]]
) -> None:
    """SVG export must reject non-finite numbers and mismatched series lengths."""
    with pytest.raises(ValueError):
        traces_to_svg(time, states)


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "",
        "http://api.polar.sh/v1/validate",
        "file:///etc/passwd",
        "ftp://api.polar.sh/v1/validate",
        "https://",
        "https://user:secret@api.polar.sh/v1/validate",
        "https://api.polar.sh/v1\r\nX-Injected: 1",
        "https://api.polar.sh/v1 bad",
    ],
)
def test_validate_license_key_rejects_unsafe_endpoints_before_transport(
    bad_endpoint: str,
) -> None:
    """Licence validation must enforce strict HTTPS URLs before invoking any transport."""
    called = False

    def transport(_endpoint: str, _payload: dict[str, str], _timeout: float) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"valid": True}

    with pytest.raises(ValueError):
        validate_license_key("scn_key", endpoint=bad_endpoint, transport=transport)
    assert called is False


@pytest.mark.parametrize("bad_timeout", [0.0, -5.0, float("nan"), float("inf"), True])
def test_validate_license_key_rejects_invalid_timeout(bad_timeout: Any) -> None:
    """Licence validation must refuse non-positive, non-finite or boolean timeouts."""
    with pytest.raises(ValueError):
        validate_license_key("scn_key", timeout=bad_timeout)


def test_validate_license_key_requires_strict_boolean_valid_and_benefit_flags() -> None:
    """String or numeric truthy values like ``'false'`` must never activate commercial mode."""

    def transport(_endpoint: str, _payload: dict[str, str], _timeout: float) -> dict[str, Any]:
        return {
            "valid": "false",
            "status": "active",
            "benefits": {"priority_support": "yes"},
        }

    status = validate_license_key("scn_key", transport=transport)
    assert status.valid is False
    assert status.commercial_enabled is False
    assert status.priority_support is False
    assert status.suppress_agpl_notice is False


def test_post_json_with_httpx_refuses_redirects_and_oversized_responses() -> None:
    """Real ``httpx.Client`` transport must refuse HTTP redirects and oversized bodies."""
    redirect_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            302, headers={"Location": "http://169.254.169.254/latest/meta-data"}
        )
    )
    real_client = httpx.Client

    def make_redirect_client(*args: Any, **kwargs: Any) -> httpx.Client:
        assert kwargs.get("follow_redirects") is False
        kwargs["transport"] = redirect_transport
        return real_client(*args, **kwargs)

    with pytest.raises(ValueError, match="redirect|status"):
        _post_json_with_httpx(
            "https://api.polar.sh/v1/validate",
            {"key": "scn"},
            timeout=time_limit(300),
            client_factory=make_redirect_client,
        )

    oversized_body = b'{"valid": true, "pad": "' + (b"a" * 70_000) + b'"}'
    oversized_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=oversized_body)
    )

    def make_oversized_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = oversized_transport
        return real_client(*args, **kwargs)

    with pytest.raises(ValueError, match="size|limit|bytes"):
        _post_json_with_httpx(
            "https://api.polar.sh/v1/validate",
            {"key": "scn"},
            timeout=time_limit(300),
            client_factory=make_oversized_client,
        )


def test_mdl_parser_imports_without_pyyaml_and_bounds_decode() -> None:
    """``mdl_parser`` must import cleanly without ``yaml`` and fail clearly when YAML is used."""
    script = (
        "import sys; sys.modules['yaml'] = None; "
        "from sc_neurocore.core import mdl_parser; "
        "assert hasattr(mdl_parser, 'MindDescriptionLanguage')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    with pytest.raises(ValueError, match="size|limit|bytes"):
        MindDescriptionLanguage.decode("a: " + ("x" * 1_100_000))
    with pytest.raises(ValueError, match="text string"):
        bad_input: Any = 123
        MindDescriptionLanguage.decode(bad_input)

    class _PlainModule:
        pass

    class _StatelessOrchestrator:
        modules: dict[str, Any] = {"plain": _PlainModule()}

    encoded = MindDescriptionLanguage.encode(_StatelessOrchestrator(), "stateless")
    assert "plain" in encoded


def test_mdl_parser_raises_dependency_error_when_pyyaml_missing() -> None:
    """Encoding or decoding without PyYAML installed must raise ``SCDependencyError``."""
    from sc_neurocore.core.mdl_parser import _require_yaml

    def missing_importer(name: str) -> Any:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    with pytest.raises(SCDependencyError, match="PyYAML|yaml"):
        _require_yaml(importer=missing_importer)

    src_root = str(REPO_ROOT / "src")
    probe = (
        "import sys\n"
        "class _BlockYaml:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'yaml' or name.startswith('yaml.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'yaml'\", name='yaml')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockYaml())\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "from sc_neurocore.core.mdl_parser import MindDescriptionLanguage\n"
        "from sc_neurocore.exceptions import SCDependencyError\n"
        "class _O:\n"
        "    modules = {}\n"
        "for fn in (lambda: MindDescriptionLanguage.encode(_O(), 'a'), lambda: MindDescriptionLanguage.decode('a: 1\\n')):\n"
        "    try:\n"
        "        fn()\n"
        "        sys.exit(2)\n"
        "    except SCDependencyError as exc:\n"
        "        assert 'PyYAML' in str(exc), str(exc)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

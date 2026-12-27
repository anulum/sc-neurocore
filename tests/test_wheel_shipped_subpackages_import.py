# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every shipped subpackage imports without the source-only packages

"""Keep every subpackage the wheel ships importable without the packages it leaves out.

``pyproject.toml`` excludes some research packages from the wheel. A shipped
module that imported one of them at module level made its whole package fail
to import from an installed wheel; ``sc_neurocore.identity`` and
``sc_neurocore.experimental`` did. A subprocess blocks every excluded package,
as an installed wheel lacks them, and imports every shipped top-level
subpackage. Only failures caused by a blocked package count here; a missing
optional third-party dependency is a different, declared boundary. In the same
process every guarded feature that needs a blocked package is called, and its
refusal must name the feature, the package and the reason;
``test_wheel_excluded_imports_are_guarded.py`` holds the rule for every site.

The identity monitors measure spike trains through the shipped
``sc_neurocore.spike_train_statistics``, so they run in the same blocked
process and must agree with the source-checkout ``sc_neurocore.analysis``
functions on the same history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sc_neurocore import analysis
from sc_neurocore._source_checkout import require_source_checkout_package
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import importlib, importlib.abc, json, pkgutil, sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

root = Path(sys.argv[1])
find = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["packages"]["find"]
blocked = sorted({entry.removesuffix(".*") for entry in find["exclude"]})


def _is_blocked(name):
    return any(name == b or name.startswith(b + ".") for b in blocked)


class _WheelLacks(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if _is_blocked(name):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, _WheelLacks())
import sc_neurocore

shipped = sorted(
    m.name for m in pkgutil.iter_modules(sc_neurocore.__path__)
    if m.ispkg and not _is_blocked(f"sc_neurocore.{m.name}")
)
failures = {}
for name in shipped:
    try:
        importlib.import_module(f"sc_neurocore.{name}")
    except ModuleNotFoundError as exc:
        if exc.name and _is_blocked(exc.name):
            failures[name] = str(exc)
    except Exception:
        pass

try:
    importlib.import_module("sc_neurocore.analysis")
    blocker_works = False
except ModuleNotFoundError:
    blocker_works = True

refusals = {}
try:
    from sc_neurocore.experimental import make_heat_cosine_mode_route
    make_heat_cosine_mode_route().baseline(0.3, 0.01)
    refusals["heat"] = None
except ModuleNotFoundError as exc:
    refusals["heat"] = str(exc)

import numpy as np
from sc_neurocore.identity import DirectorController, IdentitySubstrate, StateDecoder

rng = np.random.default_rng(7)
substrate = IdentitySubstrate(n_cortical=8, n_inhibitory=4, n_memory=4, seed=3)
substrate.run(0.3, stimuli_sequence=15.0 * (rng.random((300, 8)) < 0.05))
history = [row.tolist() for row in substrate.spike_history]
director = DirectorController(substrate)
monitor = director.monitor()
health = substrate.health_check()
director_methods = {}
for name in ("diagnose", "report", "correct"):
    try:
        getattr(director, name)()
        director_methods[name] = None
    except ModuleNotFoundError as exc:
        director_methods[name] = str(exc)
from sc_neurocore.network.monitor import SpikeMonitor
from sc_neurocore.spike_codec.predictive_codec import PredictiveSpikeCodec
from sc_neurocore.utils.bitstreams import BitstreamEncoder

for name, call in (
    ("decoder", StateDecoder(substrate).extract_connectivity_signature),
    ("extract_state", substrate.extract_state),
    ("priming", StateDecoder(substrate).generate_priming_context),
    ("photonic_codesign", lambda: importlib.import_module("sc_neurocore.bridges.photonic_codesign")),
    ("monitor", lambda: SpikeMonitor(substrate.cortical).cross_correlation(0, 1)),
    ("chaotic", lambda: BitstreamEncoder(mode="chaotic", seed=3)),
):
    try:
        call()
        refusals[name] = None
    except ModuleNotFoundError as exc:
        refusals[name] = str(exc)

codec = PredictiveSpikeCodec(predictor="world_model", backend="python")
codec_spikes = (np.random.default_rng(42).random((64, 9)) < 0.2).astype(np.int8)
codec_packet, _ = codec.compress(codec_spikes)
codec_decoder = PredictiveSpikeCodec(backend="python")
codec_recovered = codec_decoder.decompress(codec_packet, *codec_spikes.shape)

print(json.dumps({
    "world_model_round_trip": bool(np.array_equal(codec_recovered, codec_spikes)),
    "blocked": blocked,
    "shipped": shipped,
    "failures": failures,
    "blocker_works": blocker_works,
    "refusals": refusals,
    "history": history,
    "monitor": monitor,
    "health": health,
    "director_methods": director_methods,
}, default=lambda value: value.item()))
"""


@pytest.fixture(scope="module")
def probe() -> dict[str, object]:
    """Run the import probe once against this checkout's source tree."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH")])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE, str(REPO_ROOT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(900),
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result: dict[str, object] = json.loads(completed.stdout.strip().splitlines()[-1])
    return result


def test_every_shipped_subpackage_imports_without_the_source_only_packages(
    probe: dict[str, object],
) -> None:
    """No shipped top-level subpackage needs an excluded package to be imported."""
    blocked = probe["blocked"]
    shipped = probe["shipped"]
    assert isinstance(blocked, list) and isinstance(shipped, list)
    assert {"sc_neurocore.analysis", "sc_neurocore.physics"} <= set(blocked)
    assert {"identity", "experimental", "spike_train_statistics"} <= set(shipped)
    assert probe["failures"] == {}


def test_the_probe_really_blocks_the_source_only_packages(probe: dict[str, object]) -> None:
    """Negative control: inside the probe an excluded package cannot be imported."""
    assert probe["blocker_works"] is True


def test_features_that_need_a_source_only_package_refuse_with_the_reason(
    probe: dict[str, object],
) -> None:
    """The heat route and the decoder statistics name the missing package and why."""
    refusals = probe["refusals"]
    assert isinstance(refusals, dict)
    heat, decoder = refusals["heat"], refusals["decoder"]
    assert isinstance(heat, str) and "sc_neurocore.physics.heat" in heat
    assert isinstance(decoder, str) and "StateDecoder.extract_connectivity_signature" in decoder
    for message in (heat, decoder):
        assert "only in a source checkout" in message


def test_identity_features_that_need_pca_or_connectivity_still_refuse(
    probe: dict[str, object],
) -> None:
    """State extraction and priming need PCA or connectivity, so a wheel refuses them."""
    refusals = probe["refusals"]
    assert isinstance(refusals, dict)
    for key, feature in (
        ("extract_state", "IdentitySubstrate.extract_state"),
        ("priming", "StateDecoder.generate_priming_context"),
    ):
        message = refusals[key]
        assert isinstance(message, str) and feature in message
        assert "only in a source checkout" in message


@pytest.mark.parametrize(
    ("key", "feature", "package"),
    [
        ("photonic_codesign", "sc_neurocore.bridges.photonic_codesign", "sc_neurocore.optics"),
        ("monitor", "SpikeMonitor.cross_correlation", "sc_neurocore.analysis.spike_stats"),
        ("chaotic", "BitstreamEncoder(mode='chaotic')", "sc_neurocore.chaos.rng"),
    ],
)
def test_guarded_features_refuse_in_a_wheel_with_the_feature_and_package_named(
    probe: dict[str, object], key: str, feature: str, package: str
) -> None:
    """Each guarded feature refuses with the source-checkout reason, not a bare import error."""
    refusals = probe["refusals"]
    assert isinstance(refusals, dict)
    message = refusals[key]
    assert isinstance(message, str), key
    assert message.startswith(f"{feature} needs {package},"), message
    assert "only in a source checkout" in message


def test_predictive_world_model_round_trips_without_source_packages(
    probe: dict[str, object],
) -> None:
    """The shipped predictor reconstructs binary spikes with research imports blocked."""
    blocked = probe["blocked"]
    assert isinstance(blocked, list) and "sc_neurocore.world_model" in blocked
    assert probe["world_model_round_trip"] is True


def test_identity_monitors_run_without_analysis_and_match_it(probe: dict[str, object]) -> None:
    """The Director and the health check run in the blocked process and agree with analysis."""
    history, monitor, health = probe["history"], probe["monitor"], probe["health"]
    assert isinstance(history, list) and isinstance(monitor, dict) and isinstance(health, dict)
    spikes = np.array(history, dtype=np.int8)
    assert spikes.shape == (300, 8)
    trains, together = spikes.T, spikes.sum(axis=1, dtype=np.int64)
    psd, _ = analysis.power_spectrum(together)
    share = psd[psd > 0] / psd.sum()
    expected = {
        "mean_rate": np.mean([analysis.firing_rate(train) for train in trains]),
        "cv": np.mean([analysis.cv_isi(train) for train in trains]),
        "fano": np.mean([analysis.fano_factor(train, window_ms=50.0) for train in trains]),
    }

    for measured in (monitor, health):
        assert measured["n_steps"] == 300
        assert {name: measured[name] for name in expected} == pytest.approx(expected, rel=1e-12)
    assert monitor["perm_entropy"] == pytest.approx(analysis.permutation_entropy(together))
    assert health["spectral_entropy"] == pytest.approx(-np.sum(share * np.log2(share)))
    assert health["is_healthy"] is True


def test_director_diagnosis_report_and_correction_run_without_analysis(
    probe: dict[str, object],
) -> None:
    """The director's other public methods need nothing that the wheel leaves out."""
    assert probe["director_methods"] == {"diagnose": None, "report": None, "correct": None}


def test_a_present_package_passes() -> None:
    """A package that is installed is imported and no refusal is raised."""
    require_source_checkout_package("sc_neurocore.utils", "Any feature")


def test_an_absent_package_is_refused_with_the_feature_named() -> None:
    """An absent package gives a refusal that names the feature and the package."""
    package = "sc_neurocore_absent_package_for_this_test"
    with pytest.raises(ModuleNotFoundError) as caught:
        require_source_checkout_package(package, "The feature under test")
    assert caught.value.name == package
    assert str(caught.value) == (
        f"The feature under test needs {package}, which ships only in a source checkout "
        "of SC-NeuroCore, not in the wheel."
    )


def test_a_missing_dependency_inside_a_present_package_is_not_masked(tmp_path: Path) -> None:
    """A third-party module missing inside the package is raised unchanged."""
    package = tmp_path / "source_checkout_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import third_party_module_absent_for_this_test\n", encoding="utf-8"
    )
    script = (
        "from sc_neurocore._source_checkout import require_source_checkout_package\n"
        "try:\n"
        "    require_source_checkout_package('source_checkout_probe_pkg', 'The feature')\n"
        "except ModuleNotFoundError as error:\n"
        "    print(error.name, error, sep='\\n')\n"
    )
    path = os.pathsep.join([str(REPO_ROOT / "src"), str(tmp_path)])
    completed = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.splitlines() == [
        "third_party_module_absent_for_this_test",
        "No module named 'third_party_module_absent_for_this_test'",
    ]

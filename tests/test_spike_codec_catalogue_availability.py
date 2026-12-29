# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Actual codec availability and explicit unsupported combinations

"""Probe the installed public implementations without substituting native or optional modules."""

from __future__ import annotations

from importlib import import_module
import subprocess
import sys

import pytest

from sc_neurocore.spike_codec import CodecDescriptor, list_codec_descriptors, probe_codec
from tools.host_limits import time_limit


@pytest.mark.parametrize("policy", ["permission", "runtime", "extension"])
def test_embedding_import_policy_reports_actual_loader_failure(policy: str) -> None:
    """A real audit policy denies native loading while public Python coding remains usable."""
    program = '''
import importlib.util
import sys

import numpy as np

policy = sys.argv[1]
installed = importlib.util.find_spec("sc_neurocore_engine") is not None
attempts: list[str] = []

def enforce(event: str, arguments: tuple[object, ...]) -> None:
    """Apply the host's import policy to the real native extension loader."""
    if event != "import" or str(arguments[0]) != "sc_neurocore_engine.sc_neurocore_engine":
        return
    attempts.append(str(arguments[0]))
    message = "native loading denied by embedding audit policy"
    if policy == "permission":
        raise PermissionError(message)
    if policy == "runtime":
        raise RuntimeError(message)
    raise ImportError(message)

sys.addaudithook(enforce)
from sc_neurocore.spike_codec import (
    WaveformCodec,
    list_codec_descriptors,
    probe_codec,
)

assert len(list_codec_descriptors()) == 8
assert not attempts
assert not any(name.startswith("sc_neurocore_engine") for name in sys.modules)
waveform = probe_codec("waveform", "lossless")
predictive = probe_codec("predictive")
world_model = probe_codec("predictive", "world_model")
assert waveform.python_available
assert not waveform.rust_components_available
assert not predictive.rust_components_available
assert waveform.diagnostics and predictive.diagnostics
catalogue = [probe_codec(item.name) for item in list_codec_descriptors()]
if installed:
    assert attempts
    for result in catalogue:
        assert not result.rust_components_available
        assert "auto" not in result.backend_choices
        assert any("native loading denied" in diagnostic for diagnostic in result.diagnostics)
    try:
        WaveformCodec(backend="auto")
    except (ImportError, PermissionError, RuntimeError) as error:
        assert "native loading denied" in str(error)
    else:
        raise AssertionError("auto must report a real native loader failure")
    if policy == "extension":
        assert waveform.backend_choices == ("python",)
        assert predictive.python_available
        assert any("ImportError" in line for line in waveform.diagnostics)
    else:
        assert waveform.backend_choices == ("python",)
        assert not predictive.python_available
        assert not world_model.python_available and not world_model.backend_choices
        assert world_model.diagnostics
        error_name = "PermissionError" if policy == "permission" else "RuntimeError"
        assert any(error_name in line for line in waveform.diagnostics)
        assert any(error_name in line for line in predictive.diagnostics)
        assert any(error_name in line for line in world_model.diagnostics)
else:
    assert not attempts
    assert all(result.backend_choices == ("auto", "python") for result in catalogue)
    assert waveform.backend_choices == ("auto", "python")
    assert predictive.python_available

if predictive.python_available:
    from sc_neurocore.spike_codec import PredictiveSpikeCodec

    spikes = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    for predictor in ("ema", "lfsr", "context", "world_model"):
        encoder = PredictiveSpikeCodec(predictor=predictor, backend="python")
        packet, result = encoder.compress(spikes)
        assert result.lossless
        np.testing.assert_array_equal(encoder.decompress(packet, *spikes.shape), spikes)

samples = (np.arange(32, dtype=np.int16).reshape(-1, 1) * 7) - 90
encoder = WaveformCodec(mode="lossless", backend="python")
packet, result = encoder.compress(samples)
decoded = WaveformCodec.decompress(packet, backend="python")
assert result.lossless_waveform and decoded.lossless_waveform
np.testing.assert_array_equal(decoded.waveform, samples)

samples = np.random.default_rng(13).integers(-30, 31, (800, 1), dtype=np.int16)
samples[402, 0] = -2500
encoder = WaveformCodec(mode="spike", backend="python")
packet, result = encoder.compress(samples)
decoded = WaveformCodec.decompress(packet, backend="python")
assert result.n_spikes_detected > 0
assert decoded.spike_raster.shape == samples.shape
assert int(decoded.spike_raster.sum()) == result.n_spikes_detected
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, policy],
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_missing_public_export_is_unavailable_until_the_real_class_is_restored() -> None:
    """Detect a damaged public namespace and recover the actual lossless codec afterwards."""
    import numpy as np

    from sc_neurocore.spike_codec import describe_codec

    descriptor = describe_codec("waveform")
    module_name, _, symbol = descriptor.encoder_entrypoint.rpartition(".")
    module = import_module(module_name)
    original = getattr(module, symbol)
    samples = np.arange(64, dtype=np.int16).reshape(-1, 1)
    packet, _ = original(mode="lossless", backend="python").compress(samples)
    delattr(module, symbol)
    try:
        unavailable = probe_codec("waveform", "lossless")
        assert not unavailable.python_available
        assert unavailable.backend_choices == ()
        assert any("missing callable(s): " + symbol in line for line in unavailable.diagnostics)
        assert len(list_codec_descriptors()) == 8
        assert describe_codec("waveform") is descriptor
    finally:
        setattr(module, symbol, original)
    available = probe_codec("waveform", "lossless")
    assert available.python_available and "python" in available.backend_choices
    restored = getattr(module, symbol)
    assert restored is original
    np.testing.assert_array_equal(restored.decompress(packet, backend="python").waveform, samples)


@pytest.mark.parametrize("descriptor", list_codec_descriptors(), ids=lambda entry: entry.name)
def test_all_variants_report_actual_importable_components(descriptor: CodecDescriptor) -> None:
    """Check every advertised direction against the installed components of this family."""
    # Each published family accepts a backend and has both public entry points.
    assert descriptor.backend_parameter and descriptor.variants
    for entrypoint in (descriptor.encoder_entrypoint, descriptor.decoder_entrypoint):
        owner, _, symbol = entrypoint.rpartition(".")
        assert callable(getattr(import_module(owner), symbol))
    for variant in descriptor.variants:
        result = probe_codec(descriptor.name, variant.name)
        assert (result.name, result.variant) == (descriptor.name, variant.name)
        assert result.native_scope == variant.native_scope
        for module in variant.optional_modules:
            assert import_module(module).__name__ == module
        assert result.python_available and "python" in result.backend_choices

        assert variant.native_module and variant.native_symbols
        try:
            native = import_module(variant.native_module)
        except ImportError:
            assert result.diagnostics
            native_available = False
        else:
            native_available = all(
                callable(getattr(native, symbol, None)) for symbol in variant.native_symbols
            )
        if result.decoder_only_backends:
            assert (descriptor.name, variant.name) == ("waveform", "full")
            assert native_available and result.decoder_only_backends == ("rust",)
            assert not result.rust_components_available
        else:
            assert result.rust_components_available == native_available
        assert ("rust" in result.backend_choices) == result.rust_components_available


def test_no_gpu_or_placeholder_backend_is_advertised() -> None:
    """Common selectors apply to both sides; GPU may be available for waveform encoding."""
    for descriptor in list_codec_descriptors():
        result = probe_codec(descriptor.name)
        assert set(result.backend_choices) <= {"python", "rust", "auto"}
        if descriptor.name == "lossless_stream" and result.rust_components_available:
            extension = import_module("sc_neurocore_engine.sc_neurocore_engine")
            expected = (
                ("gpu",) if callable(getattr(extension, "WaveformLosslessGpuEncoder", None)) else ()
            )
            assert result.encoder_only_backends == expected
        else:
            assert result.encoder_only_backends == ()
        assert result.variant == descriptor.variant().name
    for name in ("go", "julia", "mojo", "rust", "gpu", "waveform_stream"):
        with pytest.raises(ValueError, match="Unknown codec"):
            probe_codec(name)
    with pytest.raises(ValueError, match="Unknown variant"):
        probe_codec("waveform", "gpu")


def test_unavailable_explicit_rust_is_refused_by_real_public_constructors() -> None:
    """A base-only installed environment must reject explicit Rust rather than return dummy output."""
    for name in ("waveform", "lossless_stream", "spike_events"):
        result = probe_codec(name)
        if result.rust_components_available:
            assert "rust" in result.backend_choices
            continue
        from sc_neurocore.spike_codec import describe_codec

        descriptor = describe_codec(name)
        module, _, symbol = descriptor.encoder_entrypoint.rpartition(".")
        cls = getattr(import_module(module), symbol)
        kwargs: dict[str, str | int | float] = {"backend": "rust"}
        if name != "waveform":
            kwargs["channels"] = 2
        if name == "spike_events":
            kwargs["sample_rate_hz"] = 19531.0
        with pytest.raises(ValueError, match="[Rr]ust"):
            cls(**kwargs)


def test_blocked_predictor_module_is_unavailable_and_its_import_state_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report a genuine import-system refusal and restore the optional module afterwards."""
    from sc_neurocore.spike_codec import describe_codec

    selected = describe_codec("predictive").variant("world_model")
    module_name = selected.optional_modules[0]
    baseline = probe_codec("predictive", "world_model")
    original = sys.modules.get(module_name)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, module_name, None)
        with pytest.raises(ModuleNotFoundError, match="None in sys.modules"):
            import_module(module_name)
        unavailable = probe_codec("predictive", "world_model")
        assert not unavailable.python_available
        assert unavailable.backend_choices == ()
        assert unavailable.diagnostics
        diagnostic = unavailable.diagnostics[0]
        assert diagnostic.startswith(module_name + ": ModuleNotFoundError:")
        assert "None in sys.modules" in diagnostic
    assert sys.modules.get(module_name) is original
    assert probe_codec("predictive", "world_model").python_available == baseline.python_available


def test_packaged_world_model_codec_does_not_need_experimental_namespace() -> None:
    """Run the same codec installation in a process that denies the experimental package."""
    from sc_neurocore.spike_codec import PredictiveSpikeCodec

    tested_module = import_module(PredictiveSpikeCodec.__module__)
    assert tested_module.__file__ is not None
    script = """
import sys
from pathlib import Path

# The parent may have selected the source tree through pytest's Python path.
expected_module = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(expected_module.parents[2]))

def deny_research_import(event, arguments):
    if event == "import" and str(arguments[0]).startswith("sc_neurocore.world_model"):
        raise ImportError("research namespace is not available")

sys.addaudithook(deny_research_import)
import numpy as np
from sc_neurocore.spike_codec import PredictiveSpikeCodec, probe_codec
from sc_neurocore.spike_codec import predictive_codec

assert Path(predictive_codec.__file__).resolve() == expected_module
assert "sc_neurocore.world_model" not in sys.modules
availability = probe_codec("predictive", "world_model")
assert availability.python_available and "python" in availability.backend_choices
samples = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int8)
encoder = PredictiveSpikeCodec(predictor="world_model", threshold=0.2, backend="python")
packet, stats = encoder.compress(samples)
decoder = PredictiveSpikeCodec(backend="python")
np.testing.assert_array_equal(decoder.decompress(packet, *samples.shape), samples)
assert stats.lossless
assert "sc_neurocore.world_model" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, tested_module.__file__],
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

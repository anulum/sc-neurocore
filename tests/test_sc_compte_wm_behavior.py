# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Compte working-memory behaviour record

"""Focused protocol, ensemble, and source-custody tests."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.network import (
    SC_COMPTE_WM_BEHAVIOR_BACKENDS,
    SC_COMPTE_WM_BEHAVIOR_REFERENCE_SEEDS,
    SCCompteWMBehaviorAcceptance,
    SCCompteWMBehaviorMetrics,
    SCCompteWMBehaviorProtocol,
    SCCompteWMBehaviorTrial,
    SCCompteWMNetwork,
    SCCompteWMNetworkSpec,
    assess_sc_compte_wm_behavior,
    run_sc_compte_wm_behavior_trial,
    run_sc_compte_wm_network,
    summarize_sc_compte_wm_behavior_ensemble,
)
from tests.benchmark_history_support import assert_committed_source_hashes

REPOSITORY = Path(__file__).resolve().parents[1]
BEHAVIOR = REPOSITORY / "src/sc_neurocore/network/sc_compte_wm_behavior.py"
BENCHMARK = REPOSITORY / "benchmarks/bench_sc_compte_wm_behavior_ensemble.py"
RESULT = REPOSITORY / "benchmarks/results/bench_sc_compte_wm_behavior_ensemble.json"

#: Ten windows of one step each. A cue that is strong at its centre and weak at its edge
#: brings other cells to their threshold in every step.
SHORT_PROTOCOL = SCCompteWMBehaviorProtocol(
    window_ms=0.02,
    duration_ms=0.2,
    cue_start_ms=0.0,
    cue_duration_ms=0.2,
    cue_current_pa=2.0e6,
    distractor_start_ms=0.1,
    distractor_duration_ms=0.02,
    distractor_current_pa=1.0,
    response_start_ms=0.14,
    response_duration_ms=0.02,
    response_current_pa=1.0,
)


def test_behavior_protocol_freezes_named_non_overlapping_epochs() -> None:
    """The default protocol states its cue, distractor and response at fixed times."""
    protocol = SCCompteWMBehaviorProtocol()
    assert protocol.duration_ms == 2500.0
    assert protocol.duration_ms / protocol.window_ms == 10
    cue, distractor, response = protocol.stimuli()
    assert (cue.start_ms, cue.center_deg, cue.current_pa) == (250.0, 180.0, 200.0)
    assert (distractor.start_ms, distractor.center_deg, distractor.current_pa) == (
        1000.0,
        270.0,
        200.0,
    )
    assert response.kind == "global_current" and response.center_deg is None
    assert response.start_ms == 1750.0 and response.current_pa == 500.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"window_ms": 200.0}, "ten statistics windows"),
        ({"response_start_ms": 2400.0}, "inside the run"),
        ({"cue_current_pa": 0.0}, "must be positive"),
        ({"cue_center_deg": math.nan}, "must be finite"),
        ({"cue_start_ms": -1.0}, "must be non-negative"),
    ],
)
def test_behavior_protocol_rejects_ambiguous_or_out_of_run_variants(
    change: dict[str, float], message: str
) -> None:
    """A protocol whose windows, times or currents do not fit is refused."""
    with pytest.raises(ValueError, match=message):
        replace(SCCompteWMBehaviorProtocol(), **change)


def test_committed_behavior_ensemble_closes_every_predeclared_check() -> None:
    """The committed record passed every check on all runtimes and claims no more than that."""
    payload = json.loads(RESULT.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "sc-neurocore.sc-compte-wm-behavior-ensemble.v1"
    assert payload["model"] == "SC-COMPTE-WM-NETWORK"
    assert payload["evidence_class"] == "deterministic_simulator_behavior_ensemble"
    assert payload["source_reproduction_claimed"] is False
    assert payload["hardware_measurement_claimed"] is False
    assert payload["production_speed_claimed"] is False
    assert payload["persistent_bump_claimed"] is True
    assert payload["distractor_resistance_claimed"] is True
    assert payload["response_reset_claimed"] is True
    assert payload["reference"] == {
        "backend": "rust",
        "seeds": list(SC_COMPTE_WM_BEHAVIOR_REFERENCE_SEEDS),
    }
    assert payload["ensemble"]["represented_backends"] == list(SC_COMPTE_WM_BEHAVIOR_BACKENDS)
    assert payload["ensemble"]["anchor_seed"] == 42
    assert payload["ensemble"]["all_runtime_input_spike_count_exact"] is True
    assert payload["ensemble"]["bidirectional_seed_drift"] is True
    assert payload["ensemble"]["all_trials_passed"] is True
    assert payload["passed"] is True
    assert len(payload["trials"]) == 7
    assert all(trial["passed"] and all(trial["checks"].values()) for trial in payload["trials"])


def test_behavior_receipt_is_bound_to_protocol_and_all_runtime_sources() -> None:
    """The committed record names the sources of the commit that wrote it."""
    payload = json.loads(RESULT.read_text(encoding="utf-8"))
    required = {
        BEHAVIOR,
        BENCHMARK,
        REPOSITORY / "src/sc_neurocore/network/sc_compte_wm_backends.py",
        REPOSITORY / "engine/src/sc_compte_wm_network.rs",
        REPOSITORY / "src/sc_neurocore/accel/julia/sc_compte_wm_network/SCCompteWMNetwork.jl",
        REPOSITORY / "src/sc_neurocore/accel/go/sc_compte_wm_network/network.go",
    }
    assert {path.relative_to(REPOSITORY).as_posix() for path in required} <= set(
        payload["source_sha256"]
    )
    assert_committed_source_hashes(
        RESULT, repo_root=REPOSITORY, source_hashes=payload["source_sha256"]
    )


def test_behavior_public_api_is_documented_and_explicitly_scoped() -> None:
    """The module states its scope and exports every public name."""
    source = BEHAVIOR.read_text(encoding="utf-8")
    assert "Ensemble behaviour contract" in source
    assert "without\naltering or relabelling" in source
    for symbol in (
        "SCCompteWMBehaviorProtocol",
        "SCCompteWMBehaviorAcceptance",
        "SCCompteWMBehaviorMetrics",
        "SCCompteWMBehaviorTrial",
        "SCCompteWMBehaviorEnsemble",
        "assess_sc_compte_wm_behavior",
        "run_sc_compte_wm_behavior_trial",
        "summarize_sc_compte_wm_behavior_ensemble",
    ):
        assert f'"{symbol}"' in source


def _committed_trials() -> tuple[SCCompteWMBehaviorTrial, ...]:
    """Read the seven trials of the committed record."""
    return tuple(
        SCCompteWMBehaviorTrial(
            **{
                **trial,
                "metrics": SCCompteWMBehaviorMetrics(**trial["metrics"]),
                "checks": tuple(trial["checks"].items()),
            }
        )
        for trial in json.loads(RESULT.read_text(encoding="utf-8"))["trials"]
    )


def _windows_step_by_step(seed: int) -> list[tuple[float, float, float]]:
    """Step through the short protocol; give the rate, resultant and angle of each step."""
    spec = SCCompteWMNetworkSpec(seed=seed, modulated=True)
    network = SCCompteWMNetwork(spec)
    ring = spec.preferred_angles_deg("excitatory")
    observables = []
    for step in range(10):
        current = np.zeros(2048)
        for epoch in SHORT_PROTOCOL.stimuli():
            if epoch.start_ms <= step * 0.02 < epoch.start_ms + epoch.duration_ms:
                current += (
                    epoch.current_pa
                    if epoch.center_deg is None
                    else spec.cue_current_pa(epoch.center_deg, ring, peak_pa=epoch.current_pa)
                )
        cells = np.flatnonzero(network.step(current).excitatory_spikes)
        east = math.fsum(math.cos(2.0 * math.pi * cell / 2048) for cell in cells)
        north = math.fsum(math.sin(2.0 * math.pi * cell / 2048) for cell in cells)
        observables.append(
            (
                len(cells) / (2048 * 0.02e-3),
                math.hypot(east, north) / len(cells),
                math.degrees(math.atan2(north, east)) % 360.0,
            )
        )
    return observables


def test_a_trial_measures_and_classifies_its_own_run() -> None:
    """The observables are those of a run step by step, and each check compares its own."""
    trial = run_sc_compte_wm_behavior_trial(backend="python", seed=43, protocol=SHORT_PROTOCOL)
    windows = _windows_step_by_step(43)
    metrics = trial.metrics
    assert (trial.backend, trial.seed) == ("python", 43)
    assert trial.excitatory_spikes == round(sum(rate for rate, _, _ in windows) * 2048 * 0.02e-3)
    assert [
        metrics.baseline_rate_hz,
        metrics.cue_rate_hz,
        metrics.minimum_delay_rate_hz,
        metrics.recovery_rate_hz,
        metrics.response_rate_hz,
        metrics.reset_rate_hz,
    ] == pytest.approx(
        [
            windows[0][0],
            windows[1][0],
            min(windows[2][0], windows[3][0]),
            windows[6][0],
            windows[7][0],
            windows[9][0],
        ]
    )
    assert [
        metrics.cue_resultant,
        metrics.minimum_delay_resultant,
        metrics.recovery_resultant,
        metrics.response_resultant,
        metrics.reset_resultant,
    ] == pytest.approx(
        [
            windows[1][1],
            min(windows[2][1], windows[3][1]),
            windows[6][1],
            windows[7][1],
            windows[9][1],
        ]
    )
    recovery = windows[6][2]
    assert [
        metrics.cue_error_deg,
        metrics.maximum_delay_cue_error_deg,
        metrics.signed_delay_drift_deg,
        metrics.recovery_cue_error_deg,
        metrics.recovery_distractor_error_deg,
        metrics.distractor_resistance_margin_deg,
    ] == pytest.approx(
        [
            abs(windows[1][2] - 180.0),
            max(abs(windows[2][2] - 180.0), abs(windows[3][2] - 180.0)),
            windows[3][2] - windows[2][2],
            abs(recovery - 180.0),
            270.0 - recovery,
            270.0 - recovery - abs(recovery - 180.0),
        ],
        abs=1.0e-9,
    )
    # The cue is on in every window, so there is no quiet baseline, uniform response or reset.
    assert dict(trial.checks) == {
        "spontaneous_baseline": False,
        "cue_formation": True,
        "delay_persistence": True,
        "bounded_delay_drift": True,
        "distractor_resistance": True,
        "global_response": False,
        "response_reset": False,
    }
    assert trial.passed is False


def test_the_acceptance_decides_whether_a_trial_passes() -> None:
    """The same run passes with bounds that it meets."""
    acceptance = SCCompteWMBehaviorAcceptance(
        maximum_baseline_rate_hz=1.0e6,
        minimum_response_rate_hz=1.0,
        maximum_response_resultant=1.0,
        maximum_reset_rate_hz=1.0e6,
        maximum_reset_resultant=1.0,
    )
    trial = run_sc_compte_wm_behavior_trial(
        backend="python", seed=42, protocol=SHORT_PROTOCOL, acceptance=acceptance
    )
    assert all(passed for _, passed in trial.checks)
    assert trial.passed is True


def test_a_run_of_another_protocol_is_refused() -> None:
    """A run of another length or number of windows, or with a silent window, has no class."""
    for duration, window in ((0.1, 0.02), (0.2, 0.04)):
        other = run_sc_compte_wm_network(duration, backend="python", statistics_window_ms=window)
        with pytest.raises(ValueError, match="^behavior receipt must contain the frozen ten-win"):
            assess_sc_compte_wm_behavior(other, protocol=SHORT_PROTOCOL)
    silent = run_sc_compte_wm_network(0.2, backend="python", statistics_window_ms=0.02)
    with pytest.raises(ValueError, match="^every behavior window must contain excitatory stat"):
        assess_sc_compte_wm_behavior(silent, protocol=SHORT_PROTOCOL)


def test_the_committed_trials_give_the_committed_ensemble() -> None:
    """Metrics, checks and trials of the record are consistent with the bounds and the summary."""
    payload = json.loads(RESULT.read_text(encoding="utf-8"))
    ensemble = asdict(summarize_sc_compte_wm_behavior_ensemble(_committed_trials()))
    assert json.loads(json.dumps(ensemble)) == payload["ensemble"]


def test_an_ensemble_without_its_trials_is_refused() -> None:
    """A summary needs trials, and every reference seed on the reference runtime."""
    trials = _committed_trials()
    with pytest.raises(ValueError, match="^behavior ensemble requires at least one trial$"):
        summarize_sc_compte_wm_behavior_ensemble(())
    for seed in SC_COMPTE_WM_BEHAVIOR_REFERENCE_SEEDS:
        rest = tuple(trial for trial in trials if (trial.backend, trial.seed) != ("rust", seed))
        with pytest.raises(ValueError, match="is missing a required reference seed$"):
            summarize_sc_compte_wm_behavior_ensemble(rest)


@pytest.mark.parametrize(
    ("backend", "seed", "change", "failing"),
    [
        ("go", 42, {"spike_sha256": "0" * 64}, "all_runtime_input_spike_count_exact"),
        ("julia", 42, {"input_sha256": "0" * 64}, "all_runtime_input_spike_count_exact"),
        ("mojo", 42, {"excitatory_spikes": 0}, "all_runtime_input_spike_count_exact"),
        ("python", 42, {"inhibitory_spikes": 0}, "all_runtime_input_spike_count_exact"),
        ("rust", 41, {"passed": False}, "all_trials_passed"),
        ("rust", 43, {"drift": 1.0}, "bidirectional_seed_drift"),
    ],
)
def test_one_deviation_fails_the_ensemble(
    backend: str, seed: int, change: dict[str, Any], failing: str
) -> None:
    """Another input, spike train or count of one runtime, a failed trial or a drift to one side."""
    trials = []
    for trial in _committed_trials():
        if (trial.backend, trial.seed) == (backend, seed):
            if "drift" in change:
                metrics = replace(trial.metrics, signed_delay_drift_deg=change["drift"])
                trial = replace(trial, metrics=metrics)
            else:
                trial = replace(trial, **change)
        trials.append(trial)
    ensemble = summarize_sc_compte_wm_behavior_ensemble(tuple(trials))
    conditions = {
        "all_runtime_input_spike_count_exact": ensemble.all_runtime_input_spike_count_exact,
        "all_trials_passed": ensemble.all_trials_passed,
        "bidirectional_seed_drift": ensemble.bidirectional_seed_drift,
    }
    assert [name for name, holds in conditions.items() if not holds] == [failing]
    assert ensemble.passed is False


def test_an_absent_runtime_or_a_large_mean_drift_fails_the_ensemble() -> None:
    """Every runtime has an anchor, and the drifts of the seeds nearly cancel."""
    trials = _committed_trials()
    absent = summarize_sc_compte_wm_behavior_ensemble(
        tuple(trial for trial in trials if trial.backend != "mojo")
    )
    assert absent.represented_backends == ("python", "rust", "julia", "go")
    assert absent.all_runtime_input_spike_count_exact is False
    assert absent.passed is False
    strict = SCCompteWMBehaviorAcceptance(maximum_ensemble_mean_drift_deg=0.4)
    drifting = summarize_sc_compte_wm_behavior_ensemble(trials, acceptance=strict)
    assert drifting.mean_signed_delay_drift_deg > 0.4
    assert drifting.bidirectional_seed_drift is True
    assert drifting.all_runtime_input_spike_count_exact is True
    assert drifting.passed is False

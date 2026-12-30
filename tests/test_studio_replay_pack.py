# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio replay pack contract

"""The replay pack must reproduce an experiment, and refuse when it cannot.

The cases here are the ones that used to pass silently: a request whose time
step the export dropped, a drive protocol it never carried, a model whose step
signature it guessed wrong, and a stochastic run whose seed it never pinned.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    resolve_experiment,
    run_experiment,
)
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.replay_pack import (
    MAX_PACK_BYTES,
    REPLAY_PACK_SCHEMA_VERSION,
    ReplayRejected,
    build_replay_pack,
    compare_to_expectation,
    experiment_identity,
    experiment_identity_sha256,
    load_replay_pack,
    main,
    pinned_request,
    replay_expectation,
    replay_pack,
    verify_replay_pack,
)
from tests.studio_linked_installation import REPOSITORY
from tools.host_limits import time_limit

# A model whose public step takes ``drive``, not ``current``: the old export
# wrote ``neuron.step(current=…)`` and this model's script died on it.
LAPICQUE = {
    "name": "SCLapicqueLIFNeuron",
    "dt": 0.25,
    "duration": 60.0,
    "current": 1.5,
    "protocol": "ramp",
}
# Nondefault dt (the model's own default is 0.1) and a non-constant drive:
# the old export ran the model at its default step and a constant current.
# AdEx steps once per dt; Hodgkin-Huxley, the vehicle before, steps in fixed
# 1 ms macro steps that its profile times only at its own 0.01 ms sub-step.
ADEX = {
    "name": "AdExNeuron",
    "dt": 0.05,
    "duration": 50.0,
    "current": 1000.0,
    "protocol": "step",
}
STOCHASTIC_EQUATIONS = {
    "equations": ["dv/dt = (-(v) + I)/tau + 0.4*xi"],
    "threshold": "v > 1",
    "reset": "v = 0",
    "params": {"tau": 10.0},
    "init": {"v": 0.0},
    "dt": 0.1,
    "duration": 100.0,
    "current": 1.2,
}


# A growing state: from 2**53 on every double is whole, so its trace and its
# drive leave a browser with other integer digits than Python would write.
DIVERGING_EQUATIONS: dict[str, Any] = {
    "equations": ["dv/dt = v + I"],
    "threshold": "v > ceiling",
    "reset": "v = 0",
    "params": {"ceiling": 1e40},
    "init": {"v": 0.0},
    "dt": 0.1,
    "duration": 5.0,
    "current": 7.505264196629404e18,
}


def _run(request: dict[str, Any]) -> dict[str, Any]:
    """Resolve and run a request the way the Studio does."""
    return run_experiment(resolve_experiment(request))


def _reseal_model(pack: dict[str, Any], **changes: str | None) -> None:
    """Seal a pack as an installation would whose model block had other digests."""
    model = pack["experiment"]["model"]
    for name, digest in changes.items():
        if digest is None:
            del model[name]
        else:
            model[name] = digest
    pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])


@pytest.mark.parametrize(
    ("request_that_ran", "change", "reason", "cause"),
    [
        pytest.param(
            {"name": "AdaptiveThresholdIFNeuron", "params": {"tau_m": 7.0}, "duration": 2.0},
            {"params": {"tau_m": 0.0}},
            "constructor: model constructor rejected the supplied parameters",
            ModelInputError,
            id="the constructor of a model",
        ),
        pytest.param(
            {"equations": ["dv/dt = v * v"], "init": {"v": 10.0}, "dt": 1.0, "duration": 2.0},
            {"duration": 40.0},
            "ode (python) failed at step 8: 'v' became non-finite (inf) after a euler step",
            ModelSimulationFailure,
            id="a step of the equations",
        ),
    ],
)
def test_a_refusal_of_the_run_keeps_its_own_sentence(
    request_that_ran: dict[str, Any],
    change: dict[str, Any],
    reason: str,
    cause: type[Exception],
) -> None:
    """A pack may seal a run that the sealing package finished and this one refuses."""
    pack = build_replay_pack(request_that_ran)
    pack["request"].update(change)
    pack["experiment"] = resolve_experiment(pack["request"]).public
    pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])
    assert verify_replay_pack(pack).runtime_differences == ()
    with pytest.raises(ReplayRejected) as refused:
        replay_pack(pack)
    assert (refused.value.stage, refused.value.reason) == ("run", reason)
    assert isinstance(refused.value.__cause__, cause)


#: Replay a pack in a fresh process and report the outcome and whether the model
#: simulator, which only an experiment run loads, was loaded.
_REPLAY_IN_A_FRESH_PROCESS = """
import json
import sys

from sc_neurocore.studio.replay_pack import ReplayRejected, replay_pack

with open(sys.argv[1], encoding="utf-8") as handle:
    pack = json.load(handle)
try:
    replay_pack(pack, tolerance=float(sys.argv[2]))
    outcome = "replayed"
except ReplayRejected as refusal:
    outcome = "refused: " + refusal.reason
loaded = "sc_neurocore.studio.model_simulate" in sys.modules
print(json.dumps({"outcome": outcome, "model_simulator_loaded": loaded}))
"""


def _replay_in_a_fresh_process(
    folder: Path, pack: dict[str, Any], tolerance: str
) -> dict[str, Any]:
    """Replay ``pack`` in a fresh process and report what it did.

    Parameters
    ----------
    folder : Path
        An absent folder for the pack file.
    pack : dict
        The replay pack.
    tolerance : str
        The tolerance to replay with, as ``float`` reads it.

    Returns
    -------
    dict
        The outcome and whether the model simulator was loaded.
    """
    folder.mkdir()
    path = folder / "pack.json"
    path.write_text(json.dumps(pack), encoding="utf-8")
    child = subprocess.run(
        [sys.executable, "-c", _REPLAY_IN_A_FRESH_PROCESS, str(path), tolerance],
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
        timeout=time_limit(1800),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    reported: dict[str, Any] = json.loads(child.stdout.strip().splitlines()[-1])
    return reported


def _as_version_3(pack: dict[str, Any], limit: int) -> dict[str, Any]:
    """Return a pack as version 3 sealed it, with the step limit of its route."""
    public = pack["experiment"]
    experiment = {
        **public,
        "schema_version": "studio.experiment-spec.v1",
        "steps": {**public["steps"], "synchronous_limit": limit},
    }
    return {
        **pack,
        "schema_version": "studio.replay-pack.v3",
        "experiment": experiment,
        "experiment_identity_sha256": experiment_identity_sha256(experiment),
    }


class TestPinning:
    """Requests sealed into a pack pin exactly what replay needs, and nothing else."""

    @pytest.mark.parametrize("params", [{"seed": 77}, {"seed": 77, "rate_hz": 150}])
    def test_model_parameter_seed_is_pinned_without_duplicate_declaration(
        self, params: dict[str, int]
    ) -> None:
        """Seeded catalogue replay retains other parameters but declares its seed once."""
        pack = build_replay_pack({"name": "PoissonNeuron", "params": params, "duration": 10.0})
        assert pack["request"]["seed"] == 77
        assert "seed" not in pack["request"].get("params", {})
        if "rate_hz" in params:
            assert pack["request"]["params"]["rate_hz"] == 150
        assert replay_pack(pack)["verdict"] == "match"

    def test_a_fresh_trial_is_sealed_as_the_replay_of_its_drawn_seed(self) -> None:
        """A fresh stochastic trial is sealed as a replay of the seed it drew."""
        request = dict(STOCHASTIC_EQUATIONS, trial="fresh")
        spec = resolve_experiment(request)
        drawn = spec.public["randomness"]["seed"]
        assert spec.public["randomness"]["effective_trial"] == "fresh"

        sealed = pinned_request(request, spec)

        assert sealed["seed"] == drawn
        assert sealed["trial"] == "replay"
        replayed = resolve_experiment(sealed)
        assert replayed.public["randomness"]["seed"] == drawn
        assert replayed.public["randomness"]["effective_trial"] == "replay"
        assert replayed.cacheable is True

    def test_a_deterministic_experiment_is_not_given_a_seed(self) -> None:
        """A deterministic experiment is sealed without a seed, which its contract would refuse."""
        spec = resolve_experiment(ADEX)
        sealed = pinned_request(ADEX, spec)
        assert "seed" not in sealed
        # The contract refuses a seed here, so pinning one would break replay.
        resolve_experiment(sealed)

    def test_unknown_request_keys_never_enter_the_pack(self) -> None:
        """Request keys the contract does not know never enter the sealed request."""
        spec = resolve_experiment(ADEX)
        sealed = pinned_request({**ADEX, "mode": "model", "nonsense": 1}, spec)
        assert "mode" not in sealed
        assert "nonsense" not in sealed


class TestIdentity:
    """The experiment identity a pack seals, and what may and may not change it."""

    def test_invalid_parameter_conversion_has_only_an_authored_replay_refusal(self) -> None:
        """A malformed sealed request must not echo the float conversion exception."""
        pack = build_replay_pack(ADEX)
        pack["request"]["dt"] = "caller-text-xyz"
        with pytest.raises(ReplayRejected) as caught:
            replay_pack(pack)
        assert caught.value.stage == "identity"
        assert caught.value.reason == "the sealed request no longer resolves here"
        assert caught.value.__cause__ is not None
        assert "caller-text-xyz" not in str(caught.value)

    @pytest.mark.parametrize("content", [b"{caller-text-xyz", b"\xffcaller-text-xyz"])
    def test_unreadable_json_has_only_an_authored_cli_refusal(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes
    ) -> None:
        """Real JSON and Unicode decoder failures are refused by the public CLI."""
        path = tmp_path / "pack.json"
        path.write_bytes(content)
        assert main([str(path)]) == 2
        captured = capsys.readouterr()
        assert "the replay pack is not valid JSON" in captured.err + captured.out
        assert "caller-text-xyz" not in captured.err + captured.out
        assert "decode" not in captured.err + captured.out

    def test_identity_excludes_the_runtime_and_the_cache_key(self) -> None:
        """The identity carries the model and protocol, not the runtime or the cache key."""
        public = resolve_experiment(ADEX).public
        identity = experiment_identity(public)
        assert "runtime" not in identity
        assert "cache" not in identity
        assert "experiment_sha256" not in identity
        assert identity["model"] == public["model"]
        assert identity["protocol"] == public["protocol"]

    def test_a_different_timestep_is_a_different_identity(self) -> None:
        """Changing the timestep changes the identity digest."""
        one = experiment_identity_sha256(resolve_experiment(ADEX).public)
        other = experiment_identity_sha256(resolve_experiment({**ADEX, "dt": 0.02}).public)
        assert one != other

    def test_a_different_protocol_is_a_different_identity(self) -> None:
        """Changing the stimulus protocol changes the identity digest."""
        one = experiment_identity_sha256(resolve_experiment(ADEX).public)
        other = experiment_identity_sha256(
            resolve_experiment({**ADEX, "protocol": "constant"}).public
        )
        assert one != other


class TestBuildAndReplay:
    """Packs built from real runs replay the experiment they sealed."""

    def test_vector_trajectory_and_snapshots_replay_in_full(self) -> None:
        """The real neural-field result carries every vector component at each step."""
        pack = build_replay_pack(
            {"name": "AmariNeuralField", "duration": 2.0, "dt": 0.1, "current": 1.0}
        )
        assert len(pack["expectation"]["vector_states"]["u"]["samples"]) == 20
        assert replay_pack(pack)["verdict"] == "match"
        changed = _run(pack["request"])
        changed["raw"]["vector_states"]["u"][10][3] += 0.1
        outcome = compare_to_expectation(pack["expectation"], changed, tolerance=1e-6)
        assert outcome["verdict"] == "mismatch"
        assert outcome["worst_state_deviation"] == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "request_body",
        [LAPICQUE, ADEX, dict(STOCHASTIC_EQUATIONS, seed=4242)],
        ids=["step-signature", "nondefault-dt-and-protocol", "seeded-stochastic"],
    )
    def test_a_pack_replays_the_experiment_it_sealed(self, request_body: dict[str, Any]) -> None:
        """Each sealed experiment replays to a match with no differences and the same identity."""
        pack = build_replay_pack(request_body)
        assert pack["schema_version"] == REPLAY_PACK_SCHEMA_VERSION

        outcome = replay_pack(pack)

        assert outcome["verdict"] == "match"
        assert outcome["differences"] == []
        assert outcome["experiment_identity_sha256"] == pack["experiment_identity_sha256"]

    def test_the_pack_records_the_experiment_the_studio_would_run(self) -> None:
        """The pack's expectation is the run the Studio itself produces."""
        pack = build_replay_pack(ADEX)
        direct = _run(ADEX)

        assert pack["expectation"]["n_steps"] == direct["n_steps"] == 1000
        assert pack["expectation"]["dt"] == direct["dt"] == 0.05
        assert pack["expectation"]["spikes"] == list(direct["spikes"])
        assert pack["experiment"]["protocol"]["kind"] == "step"

    def test_the_expectation_covers_every_state_not_only_the_spike_count(self) -> None:
        """The expectation seals every state trace from raw evidence, not only the spike count."""
        pack = build_replay_pack(ADEX)
        states = pack["expectation"]["states"]
        # AdEx carries its adaptation current, not just a voltage.
        assert set(states) >= {"v", "w"}
        for block in states.values():
            assert block["n_samples"] == 1000
            assert block["sha256"]
        assert pack["expectation"]["trace_source"] == "raw"

    def test_a_seeded_trial_replays_to_the_same_spike_train(self) -> None:
        """A seeded stochastic trial replays to the same spike train."""
        pack = build_replay_pack(dict(STOCHASTIC_EQUATIONS, seed=4242))
        assert pack["request"]["seed"] == 4242
        assert pack["expectation"]["spike_count"] > 0
        assert replay_pack(pack)["verdict"] == "match"

    def test_a_different_seed_produces_a_different_experiment(self) -> None:
        """Different seeds give different identities and different spike trains."""
        one = build_replay_pack(dict(STOCHASTIC_EQUATIONS, seed=1))
        other = build_replay_pack(dict(STOCHASTIC_EQUATIONS, seed=2))
        assert one["experiment_identity_sha256"] != other["experiment_identity_sha256"]
        assert one["expectation"]["spikes"] != other["expectation"]["spikes"]


class TestComparisonCatchesRealDivergence:
    """Controlled mutations of the sealed expectation, not of the run."""

    def test_a_changed_spike_train_is_a_mismatch(self) -> None:
        """A changed spike train in the expectation is reported as diverging spike events."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["spikes"] = [index + 1 for index in mutated["spikes"]]
        mutated["spikes_sha256"] = replay_expectation(
            {**result, "spikes": mutated["spikes"], "spike_count": len(mutated["spikes"])}
        )["spikes_sha256"]

        outcome = compare_to_expectation(mutated, result)

        assert outcome["verdict"] == "mismatch"
        assert any("spike events diverge" in difference for difference in outcome["differences"])

    def test_a_changed_final_state_is_a_mismatch(self) -> None:
        """A changed final state in the expectation is reported by its variable."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["final_state"]["v"] = float(mutated["final_state"]["v"]) + 1.0

        outcome = compare_to_expectation(mutated, result)

        assert outcome["verdict"] == "mismatch"
        assert any("final_state.v" in difference for difference in outcome["differences"])

    def test_a_changed_drive_is_a_mismatch(self) -> None:
        """A changed drive digest is reported as a drive that differs from the sealed protocol."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["drive_sha256"] = "0" * 64

        outcome = compare_to_expectation(mutated, result)

        assert outcome["verdict"] == "mismatch"
        assert "the drive samples differ from the sealed protocol" in outcome["differences"]

    def test_a_state_within_tolerance_is_not_called_exact(self) -> None:
        """A deviation inside the tolerance is a match within tolerance, never an exact match."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        changed = copy.deepcopy(result)
        changed["raw"]["states"]["v"][10] += 1e-9
        mutated = replay_expectation(changed)

        outcome = compare_to_expectation(mutated, result, tolerance=1e-6)

        assert outcome["verdict"] == "match-within-tolerance"
        assert outcome["worst_state_deviation"] <= 1e-6
        assert compare_to_expectation(mutated, result, tolerance=0.0)["verdict"] == "mismatch"

    @pytest.mark.parametrize("tolerance", [0.0, 1e-12])
    def test_interior_permutation_is_not_hidden_by_equal_extrema(self, tolerance: float) -> None:
        """Pointwise divergence must fail even when every stored summary agrees."""
        result = _run(dict(ADEX, duration=5.0))
        expected = replay_expectation(result)
        changed = copy.deepcopy(result)
        trace = changed["raw"]["states"]["v"]
        trace[10], trace[11] = trace[11], trace[10]
        outcome = compare_to_expectation(expected, changed, tolerance=tolerance)
        assert outcome["verdict"] == "mismatch"
        assert outcome["worst_state_deviation"] == abs(trace[10] - trace[11])

    def test_legacy_trace_digests_cannot_prove_a_tolerance_bound(self) -> None:
        """Old packs remain exact-only when they lack full sealed samples."""
        result = _run(LAPICQUE)
        expected = replay_expectation(result)
        for state in expected["states"].values():
            del state["samples"]
        assert compare_to_expectation(expected, result)["verdict"] == "match"
        changed = copy.deepcopy(result)
        changed["raw"]["states"]["v"][10] += 1e-9
        assert compare_to_expectation(expected, changed, tolerance=1)["verdict"] == "mismatch"

    @pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
    def test_invalid_tolerance_is_refused(self, tolerance: float) -> None:
        """A nonfinite or negative threshold cannot turn divergence into success."""
        result = _run(LAPICQUE)
        with pytest.raises(ReplayRejected, match="finite and non-negative"):
            compare_to_expectation(replay_expectation(result), result, tolerance=tolerance)


def _through_a_browser(value: Any) -> Any:
    """Narrow integral floats the way ``JSON.stringify`` does.

    A pack that the browser saved and a person handed to the replay runner has
    been through JavaScript's single number type. The identity must survive it.
    Below ``1e21`` a whole number is written as its shortest digits and zeros.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        whole = value.is_integer() and abs(value) < 1e21
        return int(Decimal(repr(value))) if whole else value
    if isinstance(value, dict):
        return {key: _through_a_browser(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_through_a_browser(item) for item in value]
    return value


class TestSurvivesTheBrowser:
    """A pack keeps its identity after a browser saved it as JSON."""

    def test_a_pack_saved_by_a_browser_still_replays(self) -> None:
        """A pack whose integral floats a browser narrowed to integers still replays."""
        pack = build_replay_pack(ADEX)
        saved = json.loads(json.dumps(_through_a_browser(pack)))

        # The narrowing really happened, so the test is not vacuous.
        assert isinstance(pack["expectation"]["dt"], float)
        assert saved["experiment"]["steps"]["duration_requested_ms"] == 50
        assert isinstance(saved["experiment"]["steps"]["duration_requested_ms"], int)

        assert replay_pack(saved)["verdict"] == "match"

    def test_a_diverging_run_saved_by_a_browser_still_replays(self) -> None:
        """A browser's digits of doubles beyond 2**53 are read as those doubles."""
        pack = build_replay_pack(DIVERGING_EQUATIONS)
        saved = json.loads(json.dumps(_through_a_browser(pack)))

        # The digits really changed, so the test is not vacuous.
        drive = saved["request"]["current"]
        assert isinstance(drive, int)
        assert drive == 7505264196629404000 != int(DIVERGING_EQUATIONS["current"])
        assert replay_pack(saved)["verdict"] == "match"

    def test_a_seed_is_never_rounded_to_a_double(self) -> None:
        """Two seeds that share their nearest double stay two experiments."""
        public = resolve_experiment({**STOCHASTIC_EQUATIONS, "seed": 1152921504606847000}).public
        other = resolve_experiment({**STOCHASTIC_EQUATIONS, "seed": 2**60}).public

        assert experiment_identity_sha256(public) != experiment_identity_sha256(other)

    def test_the_identity_digest_describes_the_json_value_not_the_python_type(self) -> None:
        """The identity digest is the same for the browser-narrowed JSON value."""
        public = resolve_experiment(ADEX).public
        assert experiment_identity_sha256(public) == experiment_identity_sha256(
            _through_a_browser(public)
        )


class TestRefusalsBeforeExecution:
    """Admission refuses a damaged or foreign pack before any experiment runs."""

    @pytest.mark.parametrize(
        "field,value", [("trace_source", "display"), ("states", None), ("vector_states", [])]
    )
    def test_invalid_v2_evidence_structure_is_refused(self, field: str, value: object) -> None:
        """The versioned admission boundary rejects absent or downgraded trace groups."""
        pack = build_replay_pack(LAPICQUE)
        pack["expectation"][field] = value
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "schema"

    def test_nonnumeric_samples_are_a_structured_refusal(self) -> None:
        """Malformed JSON sample values must not escape as an array conversion error."""
        pack = build_replay_pack(LAPICQUE)
        pack["expectation"]["states"]["v"]["samples"] = ["invalid"]
        with pytest.raises(ReplayRejected, match="invalid sample evidence"):
            verify_replay_pack(pack)

    def test_missing_identity_digest_is_refused(self) -> None:
        """A pack needs its scientific identity independently of valid sample hashes."""
        pack = build_replay_pack(LAPICQUE)
        del pack["experiment_identity_sha256"]
        with pytest.raises(ReplayRejected, match="experiment_identity_sha256"):
            verify_replay_pack(pack)

    @pytest.mark.parametrize("equations", [False, True])
    def test_missing_request_source_is_refused(self, equations: bool) -> None:
        """Neither a catalogue name nor an equation program may disappear from replay."""
        pack = build_replay_pack(dict(STOCHASTIC_EQUATIONS, seed=42) if equations else LAPICQUE)
        del pack["request"]["equations" if equations else "name"]
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "request"

    def test_newly_invalid_seed_is_refused_by_resolution(self) -> None:
        """A deterministic model cannot acquire an ignored stochastic seed in transit."""
        pack = build_replay_pack(LAPICQUE)
        pack["request"]["seed"] = 42
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "identity"
        assert "seed" in refusal.value.differences

    def test_boolean_cannot_replace_a_numeric_identity_field(self) -> None:
        """JSON booleans and numbers retain distinct identity despite Python equality."""
        pack = build_replay_pack(LAPICQUE)
        pack["experiment"]["numerical"]["substeps"] = True
        pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "identity"

    @pytest.mark.parametrize("missing", ["raw", "vector"])
    def test_omitted_raw_evidence_is_not_replaced_by_display(self, missing: str) -> None:
        """A display projection cannot certify the omitted full trajectory."""
        result = _run(LAPICQUE)
        if missing == "raw":
            result["raw"]["included"] = False
        else:
            result["raw"]["vector_snapshots_only"] = ["u"]
        with pytest.raises(ReplayRejected):
            replay_expectation(result)

    def test_a_run_above_the_limit_is_not_referred_to_a_job(self) -> None:
        """No job builds a pack, so the limit of the caller is the last word."""
        request = {"name": "SCLapicqueLIFNeuron", "dt": 0.25, "duration": 1.0}
        assert build_replay_pack(request, max_steps=4)["experiment"]["steps"]["n_steps"] == 4
        with pytest.raises(ExperimentRejected) as oversized:
            build_replay_pack(request, max_steps=3)
        assert oversized.value.execution_mode == "refused"
        assert oversized.value.reason == (
            "4 steps exceed the limit of 3 for this request, which no job runs; "
            "the run is not shortened, reduce duration or increase dt"
        )

    def test_export_refuses_a_pack_its_reader_cannot_load(self) -> None:
        """The writer enforces the same byte ceiling as the standalone reader.

        Eighteen equations over the longest synchronous run, 100 000 steps,
        keep every raw trace complete, and their pack is larger than the real
        32 MiB limit.
        """
        with pytest.raises(ReplayRejected, match="file size limit"):
            build_replay_pack(
                {
                    "equations": [f"dv{index}/dt = -v{index} + I" for index in range(18)],
                    "duration": 10_000,
                    "dt": 0.1,
                    "current": 10,
                }
            )

    def test_invalid_tolerance_is_refused_before_execution(self, tmp_path: Path) -> None:
        """Invalid numerical policy must not spend compute before rejection.

        A fresh process loads the model simulator only when an experiment
        runs: after the refusal it is not loaded, and after a valid replay of
        the same pack it is.
        """
        pack = build_replay_pack(LAPICQUE)

        refused = _replay_in_a_fresh_process(tmp_path / "refused", pack, "nan")
        replayed = _replay_in_a_fresh_process(tmp_path / "replayed", pack, "0")

        assert refused == {
            "outcome": "refused: tolerance must be finite and non-negative",
            "model_simulator_loaded": False,
        }
        assert replayed == {"outcome": "replayed", "model_simulator_loaded": True}

    def test_missing_full_samples_in_v2_are_refused(self) -> None:
        """v2 cannot silently downgrade its trace contract to summary-only evidence."""
        pack = build_replay_pack(LAPICQUE)
        del pack["expectation"]["states"]["v"]["samples"]
        with pytest.raises(ReplayRejected, match="missing samples"):
            verify_replay_pack(pack)

    def test_samples_must_match_their_declared_digest(self) -> None:
        """Admission refuses edited samples even if the summary fields look plausible."""
        pack = build_replay_pack(LAPICQUE)
        pack["expectation"]["states"]["v"]["samples"][10] += 0.1
        with pytest.raises(ReplayRejected, match="invalid sample evidence"):
            verify_replay_pack(pack)

    def test_legacy_pack_can_still_prove_exact_replay(self) -> None:
        """Retained v1 digests remain usable without inventing unavailable samples."""
        pack = build_replay_pack(LAPICQUE)
        pack["schema_version"] = "studio.replay-pack.v1"
        for block in pack["expectation"]["states"].values():
            del block["samples"]
        del pack["expectation"]["vector_states"]
        assert replay_pack(pack)["verdict"] == "match"

    @pytest.mark.parametrize("sealed_limit", [100_000, 2_000_000])
    @pytest.mark.parametrize("current_limit", [240, 100_000, 2_000_000])
    def test_a_version_3_pack_replays_whatever_limit_it_was_sealed_under(
        self, sealed_limit: int, current_limit: int
    ) -> None:
        """The limit in an earlier pack describes its route, and the run has 240 steps."""
        pack = _as_version_3(build_replay_pack(LAPICQUE), sealed_limit)
        outcome = replay_pack(pack, max_steps=current_limit)
        assert outcome["verdict"] == "match"
        sealed = pack["experiment_identity_sha256"]
        assert outcome["experiment_identity_sha256"] == sealed
        assert outcome["installed_experiment_identity_sha256"] == sealed

    def test_a_replay_with_too_small_a_limit_is_refused(self) -> None:
        """A pack of either form needs a limit that admits its 240 steps."""
        pack = build_replay_pack(LAPICQUE)
        assert "synchronous_limit" not in pack["experiment"]["steps"]
        for version in (pack, _as_version_3(pack, 100_000)):
            with pytest.raises(ReplayRejected, match="240 steps") as refusal:
                replay_pack(version, max_steps=239)
            assert refusal.value.differences == ("duration",)

    def test_a_version_3_pack_with_other_steps_is_another_experiment(self) -> None:
        """Only the limit is set aside; the number of steps and the timing are compared."""
        pack = _as_version_3(build_replay_pack(LAPICQUE), 2_000_000)
        pack["experiment"]["steps"]["duration_requested_ms"] = 61.0
        pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.differences == ("steps",)

    def test_a_version_4_pack_with_a_limit_is_refused(self) -> None:
        """The present form has no such field, so a relabelled document does not pass."""
        pack = _as_version_3(build_replay_pack(LAPICQUE), 100_000)
        pack["schema_version"] = REPLAY_PACK_SCHEMA_VERSION
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.differences == ("schema_version", "steps")

    def test_a_pack_whose_steps_are_no_table_is_refused(self) -> None:
        """A damaged block is named like any other difference."""
        pack = _as_version_3(build_replay_pack(LAPICQUE), 100_000)
        pack["experiment"]["steps"] = [240]
        pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.differences == ("schema_version", "steps")

    def test_an_unsupported_schema_is_refused(self) -> None:
        """An unknown schema version is refused at the schema stage, by name."""
        pack = build_replay_pack(ADEX)
        pack["schema_version"] = "studio.replay-pack.v99"

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)

        assert refusal.value.stage == "schema"
        assert "studio.replay-pack.v99" in refusal.value.reason

    def test_a_corrupted_pack_is_refused_by_its_own_digest(self) -> None:
        """A specification edited after sealing no longer matches its own digest."""
        pack = build_replay_pack(ADEX)
        pack["experiment"]["protocol"]["current"] = 999.0

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)

        assert refusal.value.stage == "schema"
        assert "does not describe its own specification" in refusal.value.reason

    def test_an_experiment_that_resolves_differently_here_is_refused(self) -> None:
        """A sealed specification that resolves differently in this installation is refused."""
        pack = build_replay_pack(ADEX)
        # Seal a specification for a different timestep, consistently digested:
        # this is what a package whose defaults changed would look like.
        other = resolve_experiment({**ADEX, "dt": 0.02}).public
        pack["experiment"] = other
        pack["experiment_identity_sha256"] = experiment_identity_sha256(other)

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)

        assert refusal.value.stage in {"identity", "revision"}
        assert "numerical" in refusal.value.differences or "steps" in refusal.value.differences

    def test_a_model_that_is_not_installed_is_refused(self) -> None:
        """A pack naming a model this installation lacks is refused at the identity stage."""
        pack = build_replay_pack(ADEX)
        pack["request"]["name"] = "NoSuchNeuronExistsHere"

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)

        assert refusal.value.stage == "identity"
        assert "no longer resolves here" in refusal.value.reason

    def test_a_request_field_this_contract_does_not_execute_is_refused(self) -> None:
        """A request field the replay contract does not execute is refused and named."""
        pack = build_replay_pack(ADEX)
        pack["request"]["backend"] = "rust"

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)

        assert refusal.value.stage == "request"
        assert refusal.value.differences == ("backend",)

    def test_runtime_drift_is_refused_unless_it_is_admitted(self) -> None:
        """Runtime drift is refused by default and reported when the caller admits it."""
        pack = build_replay_pack(ADEX)
        pack["environment"]["package_version"] = "0.0.1-not-this-one"

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "runtime"
        assert refusal.value.differences == ("package_version",)

        admitted = replay_pack(pack, allow_runtime_drift=True)
        assert admitted["verdict"] == "match"
        assert admitted["runtime_differences"] == ["package_version"]

    def test_a_revised_descriptor_is_refused_unless_drift_is_admitted(self) -> None:
        """New tags in a descriptor are drift: refused by default, reported when admitted."""
        pack = build_replay_pack(ADEX)
        installed = pack["experiment"]["model"]["descriptor_sha256"]
        here = pack["experiment_identity_sha256"]
        _reseal_model(pack, descriptor_sha256="0" * 64)

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack)
        assert refusal.value.stage == "revision"
        assert refusal.value.differences == ("model.descriptor_sha256",)
        assert "although its state, parameters, integration and dynamics are the same" in (
            refusal.value.reason
        )

        admitted = replay_pack(pack, allow_runtime_drift=True)
        assert admitted["verdict"] == "match"
        assert admitted["runtime_differences"] == ["model.descriptor_sha256"]
        assert admitted["descriptor_revision"] == {"sealed": "0" * 64, "installed": installed}
        assert admitted["experiment_identity_sha256"] == pack["experiment_identity_sha256"]
        assert (
            admitted["installed_experiment_identity_sha256"]
            == here
            != pack["experiment_identity_sha256"]
        )

    def test_a_revised_descriptor_is_reported_beside_another_package(self) -> None:
        """A new release that also has new tags is reported with both differences."""
        pack = build_replay_pack(ADEX)
        pack["environment"]["package_version"] = "0.0.1-not-this-one"
        _reseal_model(pack, descriptor_sha256="0" * 64)

        admission = verify_replay_pack(pack, allow_runtime_drift=True)

        assert admission.runtime_differences == ("package_version", "model.descriptor_sha256")

    def test_an_unchanged_descriptor_is_no_revision(self) -> None:
        """Both identities are the same where nothing was revised."""
        pack = build_replay_pack(ADEX)
        outcome = replay_pack(pack)
        assert outcome["descriptor_revision"] is None
        assert outcome["module_revision"] is None
        assert outcome["runtime_differences"] == []
        assert (
            outcome["installed_experiment_identity_sha256"]
            == outcome["experiment_identity_sha256"]
            == pack["experiment_identity_sha256"]
        )

    @pytest.mark.parametrize(
        "changes",
        [
            {"descriptor_contract_digest": "0" * 64},
            {"descriptor_contract_digest": None},
            {"module_sha256": "0" * 64},
            {"schema_sha256": "0" * 64},
        ],
        ids=["contract", "no-contract", "module", "schema"],
    )
    def test_no_drift_admits_another_model(self, changes: dict[str, str | None]) -> None:
        """A descriptor revision covers no change of the contract, the code or the schema."""
        pack = build_replay_pack(ADEX)
        _reseal_model(pack, descriptor_sha256="0" * 64, **changes)

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack, allow_runtime_drift=True)

        assert refusal.value.stage == "revision"
        assert refusal.value.differences == ("model",)

    def test_a_revised_descriptor_excuses_no_other_block(self) -> None:
        """Another time step stays another experiment beside a revised descriptor."""
        pack = build_replay_pack(ADEX)
        pack["experiment"] = resolve_experiment({**ADEX, "dt": 0.02}).public
        _reseal_model(pack, descriptor_sha256="0" * 64)

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack, allow_runtime_drift=True)

        assert refusal.value.stage == "revision"
        assert {"model", "numerical", "steps"} <= set(refusal.value.differences)

    @pytest.mark.parametrize(
        ("sealed_request", "model"),
        [
            (ADEX, "AdExNeuron"),
            ({**STOCHASTIC_EQUATIONS, "seed": 7}, {"descriptor_sha256": "0" * 64}),
        ],
        ids=["text-for-a-model", "model-of-equations"],
    )
    def test_a_foreign_model_block_is_no_revision(
        self, sealed_request: dict[str, Any], model: object
    ) -> None:
        """Text in place of the model, or a model beside equations, is refused."""
        pack = build_replay_pack(sealed_request)
        pack["experiment"]["model"] = model
        pack["experiment_identity_sha256"] = experiment_identity_sha256(pack["experiment"])

        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack(pack, allow_runtime_drift=True)

        assert refusal.value.stage == "revision"
        assert refusal.value.differences == ("model",)

    def test_a_malformed_document_is_refused(self) -> None:
        """A document that is not a complete pack object is refused at the schema stage."""
        with pytest.raises(ReplayRejected) as refusal:
            verify_replay_pack({"schema_version": REPLAY_PACK_SCHEMA_VERSION})
        assert refusal.value.stage == "schema"

        with pytest.raises(ReplayRejected):
            verify_replay_pack(cast(Any, ["not", "an", "object"]))

    def test_refusal_happens_before_the_experiment_runs(self, tmp_path: Path) -> None:
        """A pack sealed by another runtime is refused before its experiment runs.

        In a fresh process the refusal leaves the model simulator unloaded,
        which an experiment run would have loaded.
        """
        pack = build_replay_pack(ADEX)
        pack["environment"]["python"] = "1.0.0"

        refused = _replay_in_a_fresh_process(tmp_path / "refused", pack, "0")

        assert refused["outcome"].startswith(
            "refused: the runtime that sealed this pack is not the runtime replaying it"
        )
        assert refused["model_simulator_loaded"] is False


class TestComparisonReportsStructuralDifference:
    """Branches a digest comparison alone would never reach."""

    @pytest.mark.parametrize("samples", [["invalid"], [[1.0]], [float("nan")]])
    def test_malformed_sealed_samples_are_not_a_tolerance_match(self, samples: list[Any]) -> None:
        """The comparison API rejects nonnumeric, differently shaped and nonfinite evidence."""
        result = _run(LAPICQUE)
        expected = replay_expectation(result)
        expected["states"]["v"]["samples"] = samples
        assert compare_to_expectation(expected, result, tolerance=1)["verdict"] == "mismatch"

    def test_edited_samples_cannot_reuse_an_unchanged_digest(self) -> None:
        """Digest equality cannot bypass verification of the sealed sample payload."""
        result = _run(LAPICQUE)
        expected = replay_expectation(result)
        expected["states"]["v"]["samples"][10] += 0.1
        outcome = compare_to_expectation(expected, result)
        assert outcome["verdict"] == "mismatch"
        assert "sealed samples do not match" in outcome["differences"][0]

    @pytest.mark.parametrize("value", [[1.0], float("nan")])
    def test_snapshot_shape_and_finiteness_are_part_of_replay(self, value: object) -> None:
        """A scalar snapshot cannot silently accept a vector or nonfinite value."""
        result = _run(LAPICQUE)
        expected = replay_expectation(result)
        expected["initial_state"]["v"] = value
        outcome = compare_to_expectation(expected, result)
        assert outcome["verdict"] == "mismatch"
        assert "initial_state.v: invalid shape" in outcome["differences"][0]

    def test_a_state_the_replay_does_not_produce_is_named(self) -> None:
        """A sealed state the replay does not produce is named as absent."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["states"]["not_a_variable"] = dict(mutated["states"]["v"])

        outcome = compare_to_expectation(mutated, result)

        assert outcome["verdict"] == "mismatch"
        assert "state not_a_variable absent from the replay" in outcome["differences"]

    def test_a_state_the_pack_does_not_carry_is_named(self) -> None:
        """A replayed state the pack does not seal is named as not in the pack."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        del mutated["states"]["w"]

        outcome = compare_to_expectation(mutated, result)

        assert outcome["verdict"] == "mismatch"
        assert "state w not in the pack" in outcome["differences"]

    def test_a_trace_of_a_different_length_is_reported_by_length(self) -> None:
        """A trace sealed with a different length is reported by its sealed length."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["states"]["v"]["sha256"] = "0" * 64
        mutated["states"]["v"]["n_samples"] = 7

        outcome = compare_to_expectation(mutated, result)

        assert any("7 sealed" in difference for difference in outcome["differences"])

    def test_a_state_variable_present_on_one_side_only_is_reported(self) -> None:
        """A snapshot variable present on one side only is reported by name."""
        pack = build_replay_pack(ADEX)
        result = _run(pack["request"])
        mutated = copy.deepcopy(pack["expectation"])
        mutated["initial_state"]["ghost"] = 0.0

        outcome = compare_to_expectation(mutated, result)

        assert "initial_state: variable ghost present on one side only" in outcome["differences"]


class TestFileHandling:
    """Packs read from files: regular files only, JSON objects only, within the size limit."""

    def test_a_pack_round_trips_through_a_file(self, tmp_path: Path) -> None:
        """A pack written to a file and read back still replays to a match."""
        pack = build_replay_pack(LAPICQUE)
        path = tmp_path / "pack.json"
        path.write_text(json.dumps(pack), encoding="utf-8")

        assert replay_pack(load_replay_pack(path))["verdict"] == "match"

    def test_a_directory_is_not_a_pack(self, tmp_path: Path) -> None:
        """A directory path is refused as not a regular file."""
        with pytest.raises(ReplayRejected) as refusal:
            load_replay_pack(tmp_path)
        assert "not a regular file" in refusal.value.reason

    def test_a_missing_file_is_refused_without_a_traceback(self, tmp_path: Path) -> None:
        """A missing file is a structured refusal, not a traceback."""
        with pytest.raises(ReplayRejected):
            load_replay_pack(tmp_path / "absent.json")

    def test_a_json_array_is_not_a_pack(self, tmp_path: Path) -> None:
        """A JSON array is refused as not a JSON object."""
        path = tmp_path / "pack.json"
        path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        with pytest.raises(ReplayRejected) as refusal:
            load_replay_pack(path)
        assert "must be a JSON object" in refusal.value.reason

    def test_invalid_json_is_refused(self, tmp_path: Path) -> None:
        """Text that is not JSON is refused as not valid JSON."""
        path = tmp_path / "pack.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ReplayRejected) as refusal:
            load_replay_pack(path)
        assert "not valid JSON" in refusal.value.reason

    def test_an_oversized_file_is_refused_before_it_is_parsed(self, tmp_path: Path) -> None:
        """A file over the real size limit is refused by its size, before it is parsed.

        It holds a valid pack followed by whitespace, so it would parse; it is
        one byte over the limit.
        """
        path = tmp_path / "pack.json"
        text = json.dumps(build_replay_pack(LAPICQUE))
        padding = MAX_PACK_BYTES + 1 - len(text.encode("utf-8"))
        path.write_text(text + " " * padding, encoding="utf-8")
        assert path.stat().st_size == MAX_PACK_BYTES + 1
        with pytest.raises(ReplayRejected) as refusal:
            load_replay_pack(path)
        assert f"the limit is {MAX_PACK_BYTES}" in refusal.value.reason


class TestPublicRunner:
    """Public CLI entrypoint and separate processes outside the checkout."""

    @pytest.mark.parametrize("mode", ["json", "mismatch", "refusal", "drift", "tolerance"])
    def test_public_cli_entrypoint_reports_its_actual_file_result(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str
    ) -> None:
        """Exercise CLI file parsing, exit status and diagnostics in the measured process."""
        pack = build_replay_pack(LAPICQUE)
        args: list[str] = []
        if mode == "json":
            args.append("--json")
        elif mode == "mismatch":
            pack["expectation"]["drive_sha256"] = "0" * 64
        elif mode in {"refusal", "drift"}:
            pack["environment"]["platform"] = "different-platform"
            if mode == "drift":
                args.append("--allow-runtime-drift")
        else:
            pack["expectation"]["final_state"]["v"] += 1e-9
            args.extend(["--tolerance", "1e-6"])
        path = tmp_path / "cli-pack.json"
        path.write_text(json.dumps(pack), encoding="utf-8")
        status = main([str(path), *args])
        captured = capsys.readouterr()
        if mode == "json":
            assert status == 0
            assert json.loads(captured.out)["verdict"] == "match"
        elif mode == "refusal":
            assert status == 2
            assert json.loads(captured.err)["stage"] == "runtime"
        elif mode == "mismatch":
            assert status == 1
            assert "the drive samples differ" in captured.out
        else:
            assert status == 0
            assert (
                "runtime drift admitted: platform" if mode == "drift" else "match-within-tolerance"
            ) in captured.out

    def test_the_command_names_both_descriptors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An admitted descriptor revision is printed with both digests."""
        pack = build_replay_pack(LAPICQUE)
        installed = pack["experiment"]["model"]["descriptor_sha256"]
        _reseal_model(pack, descriptor_sha256="0" * 64)
        path = tmp_path / "revised.json"
        path.write_text(json.dumps(pack), encoding="utf-8")

        assert main([str(path), "--allow-runtime-drift"]) == 0

        printed = capsys.readouterr().out
        assert "runtime drift admitted: model.descriptor_sha256" in printed
        assert f"descriptor: sealed {'0' * 64}, here {installed}" in printed

    def _run_runner(
        self, tmp_path: Path, pack: dict[str, Any], *args: str
    ) -> subprocess.CompletedProcess[str]:
        """Run the replay module as its own program outside the checkout, without PYTHONPATH."""
        path = tmp_path / "pack.json"
        path.write_text(json.dumps(pack), encoding="utf-8")
        # Outside the checkout, with no PYTHONPATH: the runner must be reachable
        # through the installed package, not through this test's import path.
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        # A fixed argument vector, without a shell.
        return subprocess.run(
            [sys.executable, "-m", "sc_neurocore.studio.replay_pack", str(path), *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=environment,
            timeout=time_limit(1800),
            check=False,
        )

    def test_the_module_replays_a_pack_and_exits_zero(self, tmp_path: Path) -> None:
        """The module run as a program replays a pack and exits 0."""
        completed = self._run_runner(tmp_path, build_replay_pack(LAPICQUE))
        assert completed.returncode == 0, completed.stderr
        assert "verdict: match" in completed.stdout

    def test_a_mismatch_exits_one_and_names_the_difference(self, tmp_path: Path) -> None:
        """A mismatch exits 1 and names the differing field."""
        pack = build_replay_pack(LAPICQUE)
        pack["expectation"]["drive_sha256"] = "0" * 64

        completed = self._run_runner(tmp_path, pack)

        assert completed.returncode == 1
        assert "verdict: mismatch" in completed.stdout
        assert "the drive samples differ" in completed.stdout

    def test_a_refusal_exits_two_with_a_structured_reason(self, tmp_path: Path) -> None:
        """A refusal exits 2 with a structured JSON reason on stderr."""
        pack = build_replay_pack(LAPICQUE)
        pack["environment"]["numpy"] = "0.0.0"

        completed = self._run_runner(tmp_path, pack)

        assert completed.returncode == 2
        detail = json.loads(completed.stderr)
        assert detail["error"] == "replay_refused"
        assert detail["stage"] == "runtime"
        assert detail["differences"] == ["numpy"]

    def test_the_runtime_drift_flag_admits_and_reports_it(self, tmp_path: Path) -> None:
        """Runtime drift is refused, then admitted and reported with the drift flag."""
        pack = build_replay_pack(LAPICQUE)
        pack["environment"]["platform"] = "NotThisPlatform"

        refused = self._run_runner(tmp_path, pack)
        assert refused.returncode == 2

        admitted = self._run_runner(tmp_path, pack, "--allow-runtime-drift")

        assert admitted.returncode == 0, admitted.stderr
        assert "verdict: match" in admitted.stdout
        assert "runtime drift admitted: platform" in admitted.stdout
        assert "descriptor: sealed" not in admitted.stdout

    def test_a_tolerance_is_honoured_from_the_command_line(self, tmp_path: Path) -> None:
        """A tolerance given on the command line turns a tiny deviation into a match within tolerance."""
        pack = build_replay_pack(LAPICQUE)
        pack["expectation"]["final_state"]["v"] += 1e-9

        exact = self._run_runner(tmp_path, pack)
        assert exact.returncode == 1

        tolerated = self._run_runner(tmp_path, pack, "--tolerance", "1e-6")

        assert tolerated.returncode == 0, tolerated.stderr
        assert "match-within-tolerance" in tolerated.stdout

    def test_json_output_carries_the_full_outcome(self, tmp_path: Path) -> None:
        """JSON output carries the full outcome, including the observed run."""
        completed = self._run_runner(tmp_path, build_replay_pack(LAPICQUE), "--json")
        assert completed.returncode == 0, completed.stderr
        outcome = json.loads(completed.stdout)
        assert outcome["verdict"] == "match"
        assert outcome["observed"]["spike_count"] >= 0

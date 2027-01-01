# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Complete rounds of federated learning

"""Complete federated rounds: result, refusal, clipping, privacy budget and audit log."""

from __future__ import annotations

import signal
import sys
from types import FrameType, FunctionType
from typing import Any

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    AuditLog,
    DPCertificate,
    DPMechanism,
    FederatedAggregator,
    FederatedClient,
    FederatedRound,
    PrivacyAccountant,
    SCGradientEncoder,
    poisson_subsample,
)


class _InPlaceClient(FederatedClient):
    """A client that takes its step within the array of its weights."""

    def local_train(
        self, data: np.ndarray[Any, Any], labels: np.ndarray[Any, Any], lr: float = 0.01
    ) -> np.ndarray[Any, Any]:
        """Train as the library's client does and keep the array."""
        weights = self.local_weights
        assert weights is not None
        gradients = super().local_train(data, labels, lr)
        weights[:] = self.local_weights
        self.local_weights = weights
        return gradients


class TestFederatedRound:
    """Running complete federated learning rounds."""

    def _make_round(
        self,
        num_clients: int = 3,
        epsilon: float = 10.0,
        target_eps: float = 1e6,
        clip_norm: float = 0.0,
        sampling_rate: float = 1.0,
        audit_log: AuditLog | None = None,
        rng: np.random.Generator | None = None,
    ) -> FederatedRound:
        enc = SCGradientEncoder(bitstream_length=128, dp=DPMechanism(epsilon=epsilon))
        clients = [FederatedClient(client_id=i, encoder=enc) for i in range(num_clients)]
        agg = FederatedAggregator(num_clients=num_clients, bitstream_length=128)
        acc = PrivacyAccountant(target_epsilon=target_eps)
        return FederatedRound(
            clients=clients,
            aggregator=agg,
            accountant=acc,
            clip_norm=clip_norm,
            sampling_rate=sampling_rate,
            audit_log=audit_log,
            rng=rng,
        )

    def _assert_same_clients(self, first: FederatedRound, second: FederatedRound) -> None:
        """Compare the weights, the noise and the state of commitment of every client."""
        for client, other in zip(first.clients, second.clients, strict=True):
            np.testing.assert_array_equal(client.local_weights, other.local_weights)
            assert client.rng.bit_generator.state == other.rng.bit_generator.state
            assert (client.commitment is None) == (other.commitment is None)
            assert (client.nonce is None) == (other.nonce is None)

    def test_single_round(self) -> None:
        """One round returns an update per client."""
        rng = np.random.default_rng(42)
        fr = self._make_round()
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        result = fr.run(data, labels)
        assert result is not None
        assert len(result) == 3

    def test_multiple_rounds(self) -> None:
        """Five rounds advance the round number to 5."""
        rng = np.random.default_rng(42)
        fr = self._make_round()
        for _ in range(5):
            data = [rng.standard_normal((10, 3)) for _ in range(3)]
            labels = [rng.standard_normal(10) for _ in range(3)]
            fr.run(data, labels)
        assert fr.round_number == 5

    def test_a_round_that_would_pass_the_target_does_not_start(self) -> None:
        """Rounds run while they fit; the first that does not fit trains and sends nothing."""
        fr = self._make_round(epsilon=0.1, target_eps=30.0, clip_norm=1.0)
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        cost = 3 * 128 * DPMechanism(epsilon=0.1).renyi_per_bit(2.0)
        fitting = int((30.0 - np.log(1e5)) / cost)
        assert fitting > 1
        for _ in range(fitting):
            assert fr.run(data, labels) is not None
        weights = [client.local_weights for client in fr.clients]
        assert fr.run(data, labels) is None
        assert fr.round_number == fr.accountant.rounds_consumed == fitting
        assert all(client.local_weights is old for client, old in zip(fr.clients, weights))
        assert 30.0 - cost < fr.accountant.current_epsilon() <= 30.0

    def test_status(self) -> None:
        """The status names the round and the budget state."""
        fr = self._make_round()
        status = fr.status()
        assert "round" in status
        assert "epsilon_consumed" in status
        assert "epsilon_remaining" in status
        assert "budget_exhausted" in status
        assert "converged" in status
        assert "trend" in status

    def test_convergence_tracking(self) -> None:
        """A round records one gradient norm."""
        rng = np.random.default_rng(42)
        fr = self._make_round()
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        fr.run(data, labels)
        assert len(fr.convergence.grad_norms) == 1

    def test_gradient_clipping_active(self) -> None:
        """Clipping bounds the decoded aggregated gradient coordinates within the clip norm."""
        rng = np.random.default_rng(42)
        clip_norm = 0.01
        fr = self._make_round(clip_norm=clip_norm)
        data = [rng.standard_normal((10, 3)) * 5.0 for _ in range(3)]
        labels = [rng.standard_normal(10) * 5.0 for _ in range(3)]
        result = fr.run(data, labels)
        assert result is not None
        assert result.shape == (3,)
        assert np.all(np.isfinite(result))
        assert np.all(np.abs(result) <= clip_norm + 1e-9)

    def test_subsampling_round(self) -> None:
        """Subsampling activates a strict subset of clients and records the active count."""
        rng = np.random.default_rng(42)
        audit_log = AuditLog()
        fr = self._make_round(num_clients=10, sampling_rate=0.5, audit_log=audit_log)
        data = [rng.standard_normal((10, 3)) for _ in range(10)]
        labels = [rng.standard_normal(10) for _ in range(10)]
        result = fr.run(data, labels)
        assert result is not None
        assert result.shape == (3,)
        assert np.all(np.isfinite(result))
        assert fr.round_number == 1
        assert len(audit_log.entries) == 1
        assert 1 <= audit_log.entries[0].num_active_clients < 10

    def test_weighted_round(self) -> None:
        """A weighted round returns an update per client."""
        rng = np.random.default_rng(42)
        fr = self._make_round(num_clients=3)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        result = fr.run(data, labels, client_weights=[0.5, 0.3, 0.2])
        assert result is not None
        assert len(result) == 3

    def test_the_weights_of_a_subsampled_round_are_those_of_its_clients(self) -> None:
        """A round over a sample gives what a round over just these clients gives."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(10)]
        labels = [rng.standard_normal(10) for _ in range(10)]
        weights = [float(2 ** (7 * i % 10)) for i in range(10)]
        fr = self._make_round(num_clients=10, sampling_rate=0.5, clip_norm=1.0)
        chosen = [
            client.client_id
            for client in poisson_subsample(fr.clients, 0.5, np.random.default_rng(1))
        ]
        assert chosen != list(range(len(chosen)))
        alone = self._make_round(num_clients=10, clip_norm=1.0)
        alone.clients = [alone.clients[i] for i in chosen]
        expected = alone.run(
            [data[i] for i in chosen],
            [labels[i] for i in chosen],
            client_weights=[weights[i] for i in chosen],
        )
        assert expected is not None
        np.testing.assert_array_equal(fr.run(data, labels, client_weights=weights), expected)

    @pytest.mark.parametrize("own_generator", [False, True])
    def test_a_round_for_which_nobody_was_drawn_changes_only_its_number(
        self, own_generator: bool
    ) -> None:
        """It gives zeros, costs nothing and stands in the audit log without a gradient."""
        rng = np.random.default_rng(42)
        log = AuditLog()
        draw = np.random.default_rng(1) if own_generator else None
        fr = self._make_round(sampling_rate=1e-9, clip_norm=1.0, audit_log=log, rng=draw)
        data = [rng.standard_normal((10, 4)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        for number in (1, 2):
            result = fr.run(data, labels)
            assert result is not None
            np.testing.assert_array_equal(result, np.zeros(4))
            assert fr.round_number == number
        if draw is not None:
            # The round counts, so the next one takes the next draw and not the same one for ever.
            twice = np.random.default_rng(1)
            for _ in range(2):
                poisson_subsample(fr.clients, 1e-9, twice)
            assert draw.bit_generator.state == twice.bit_generator.state
        assert (fr.accountant.rounds_consumed, fr.accountant.current_epsilon()) == (0, 0.0)
        assert fr.convergence.grad_norms == []
        assert [(entry.num_active_clients, entry.grad_norm) for entry in log.entries] == [
            (0, None),
            (0, None),
        ]
        self._assert_same_clients(fr, self._make_round(clip_norm=1.0))

    def test_an_empty_round_without_an_audit_log(self) -> None:
        """The log is optional here as in every other round."""
        fr = self._make_round(sampling_rate=1e-9)
        result = fr.run([np.ones((2, 5))] * 3, [np.ones(2)] * 3)
        assert result is not None and result.shape == (5,)

    def test_the_generator_of_the_caller_draws_the_clients(self) -> None:
        """Each round takes the next draw of that generator, whatever the number of the round."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(10)]
        labels = [rng.standard_normal(10) for _ in range(10)]
        log = AuditLog()
        fr = self._make_round(
            num_clients=10, sampling_rate=0.5, audit_log=log, rng=np.random.default_rng(77)
        )
        same = np.random.default_rng(77)
        expected = [len(poisson_subsample(fr.clients, 0.5, same)) for _ in range(6)]
        for _ in range(6):
            assert fr.run(data, labels) is not None
        assert [entry.num_active_clients for entry in log.entries] == expected
        numbered = [
            len(poisson_subsample(fr.clients, 0.5, np.random.default_rng(number + 1)))
            for number in range(6)
        ]
        assert expected != numbered

    @pytest.mark.parametrize("reason", ["data", "budget"])
    def test_a_round_that_does_not_count_gives_its_draw_back(self, reason: str) -> None:
        """The next round has the clients of the refused one, as without a generator of one's own."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(10)]
        labels = [rng.standard_normal(10) for _ in range(10)]
        draw = np.random.default_rng(77)
        target = 1e6 if reason == "data" else 1e-3
        fr = self._make_round(num_clients=10, sampling_rate=0.5, target_eps=target, rng=draw)
        before = draw.bit_generator.state
        if reason == "data":
            with pytest.raises(ValueError, match="is not finite"):
                fr.run([np.full((10, 3), np.nan)] * 10, labels)
        else:
            assert fr.run(data, labels) is None
        assert draw.bit_generator.state == before
        assert fr.round_number == 0

    @pytest.mark.parametrize(
        ("rate", "data", "error"),
        [
            (0.99, [np.ones((10, 3))], IndexError),
            (0.99, [np.ones(10)] * 10, IndexError),
            (1e-9, [], IndexError),
        ],
        ids=["too-few-clients", "no-columns", "nobody-drawn"],
    )
    def test_data_that_no_round_can_take_gives_the_draw_back(
        self, rate: float, data: list[np.ndarray], error: type[Exception]
    ) -> None:
        """An error right after the draw leaves the round and its generator where they were."""
        draw = np.random.default_rng(77)
        before = draw.bit_generator.state
        fr = self._make_round(num_clients=10, sampling_rate=rate, rng=draw)
        with pytest.raises(error):
            fr.run(data, [np.ones(10)] * 10)
        assert draw.bit_generator.state == before
        assert (fr.round_number, fr.accountant.rounds_consumed) == (0, 0)

    def test_a_generator_shared_with_the_clients_goes_back_before_the_draw(self) -> None:
        """The states of the clients lie behind the draw, so the draw is taken back last."""
        draw = np.random.default_rng(77)
        before = draw.bit_generator.state
        fr = self._make_round(num_clients=10, sampling_rate=0.5, rng=draw)
        for client in fr.clients:
            client.rng = draw
        with pytest.raises(ValueError, match="is not finite"):
            fr.run([np.full((10, 3), np.nan)] * 10, [np.ones(10)] * 10)
        assert draw.bit_generator.state == before

    @pytest.mark.parametrize("sampling_rate", [0.5, 1.0])
    def test_a_client_that_stands_twice_is_refused(self, sampling_rate: float) -> None:
        """It would release two updates, and the budget would charge one."""
        fr = self._make_round(num_clients=4, sampling_rate=sampling_rate)
        fr.clients[3] = fr.clients[1]
        with pytest.raises(ValueError, match="^more than one client has the client_id 1$"):
            fr.run([np.ones((10, 3))] * 4, [np.ones(10)] * 4)
        assert (fr.round_number, fr.accountant.rounds_consumed) == (0, 0)

    @pytest.mark.parametrize("rate", [0.0, -0.5, 1.5, float("nan")])
    def test_a_rate_that_is_no_probability_of_taking_part_is_refused(self, rate: float) -> None:
        """A rate of 0 would never have a client, and one above 1 means nothing."""
        with pytest.raises(ValueError, match="sampling_rate must be above 0 and at most 1"):
            self._make_round(sampling_rate=rate)

    def test_a_client_without_a_finite_gradient_is_named_before_anything_is_sent(self) -> None:
        """The round does not count, costs nothing and runs when the client repairs its data."""
        rng = np.random.default_rng(42)
        log = AuditLog()
        fr = self._make_round(clip_norm=1.0, audit_log=log)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        broken = [data[0], data[1].copy(), data[2]]
        broken[1][4, 2] = np.nan
        with pytest.raises(ValueError, match="the gradient of client 1 is not finite"):
            fr.run(broken, labels)
        assert (fr.round_number, fr.accountant.rounds_consumed, log.total_rounds) == (0, 0, 0)
        assert fr.accountant.current_epsilon() == 0.0
        assert fr.run(data, labels) is not None
        assert (fr.round_number, fr.accountant.rounds_consumed, log.total_rounds) == (1, 1, 1)

    @pytest.mark.parametrize("trained_before", [0, 1])
    def test_a_refused_round_leaves_no_trace_in_the_clients(self, trained_before: int) -> None:
        """The clients before the broken one take their step back, and training goes on as without it."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        refused, undisturbed = (self._make_round(clip_norm=1.0) for _ in range(2))
        for training in (refused, undisturbed):
            for _ in range(trained_before):
                assert training.run(data, labels) is not None
        broken = [*data[:2], np.full((10, 3), np.nan)]
        with pytest.raises(ValueError, match="the gradient of client 2 is not finite"):
            refused.run(broken, labels)
        for client, other in zip(refused.clients, undisturbed.clients, strict=True):
            np.testing.assert_array_equal(client.local_weights, other.local_weights)
            assert client.rng.bit_generator.state == other.rng.bit_generator.state
        after, expected = refused.run(data, labels), undisturbed.run(data, labels)
        assert expected is not None
        np.testing.assert_array_equal(after, expected)

    @pytest.mark.parametrize(
        ("step", "which", "counts"),
        [
            (FederatedClient.local_train, 2, 0),
            (FederatedClient.encode_gradients, 1, 0),
            (DPMechanism.privatise, 5, 0),
            (PrivacyAccountant.consume_round, 1, 0),
            (PrivacyAccountant.is_exhausted, 1, 1),
        ],
    )
    def test_an_interrupted_round_counts_when_it_is_charged(
        self, step: FunctionType, which: int, counts: int
    ) -> None:
        """Whoever stops a round with the keyboard before that can run it as if it had not begun."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        stopped, undisturbed = (self._make_round() for _ in range(2))
        calls = 0

        def interrupt(frame: FrameType, event: str, argument: object) -> None:
            """Send this process the signal of Ctrl+C when the named call of the step begins."""
            nonlocal calls
            if event == "call" and frame.f_code is step.__code__:
                calls += 1
                if calls == which:
                    signal.raise_signal(signal.SIGINT)

        former = signal.signal(signal.SIGINT, signal.default_int_handler)
        sys.setprofile(interrupt)
        try:
            with pytest.raises(KeyboardInterrupt):
                stopped.run(data, labels)
        finally:
            sys.setprofile(None)
            signal.signal(signal.SIGINT, former)
        assert calls == which
        assert (stopped.round_number, stopped.accountant.rounds_consumed) == (counts, counts)
        assert stopped.accountant.range_disclosed == bool(counts)
        for _ in range(counts):
            assert undisturbed.run(data, labels) is not None
        self._assert_same_clients(stopped, undisturbed)
        after, expected = stopped.run(data, labels), undisturbed.run(data, labels)
        assert expected is not None
        np.testing.assert_array_equal(after, expected)

    def test_a_client_that_cannot_store_its_streams_leaves_no_trace(self) -> None:
        """The clients have trained when the memory fails, and nothing was sent."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        failing, undisturbed = (self._make_round(target_eps=1e30) for _ in range(2))
        whole = failing.clients[2].encoder
        failing.clients[2].encoder = SCGradientEncoder(bitstream_length=2**60, dp=whole.dp)
        with pytest.raises(MemoryError):
            failing.run(data, labels)
        assert (failing.round_number, failing.accountant.rounds_consumed) == (0, 0)
        assert not failing.accountant.range_disclosed
        self._assert_same_clients(failing, undisturbed)
        failing.clients[2].encoder = whole
        after, expected = failing.run(data, labels), undisturbed.run(data, labels)
        assert expected is not None
        np.testing.assert_array_equal(after, expected)

    def test_a_refused_round_restores_a_client_that_trains_in_place(self) -> None:
        """A client of one's own may write into its weights, and gets their old values back too."""
        rng = np.random.default_rng(42)
        fr = self._make_round(clip_norm=1.0)
        start = np.array([0.5, -0.25, 0.125])
        fr.clients[0] = _InPlaceClient(0, fr.clients[0].encoder, local_weights=start.copy())
        data = [rng.standard_normal((10, 3)) for _ in range(2)] + [np.full((10, 3), np.nan)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        with pytest.raises(ValueError, match="the gradient of client 2 is not finite"):
            fr.run(data, labels)
        np.testing.assert_array_equal(fr.clients[0].local_weights, start)
        fr.clients[0].local_train(data[0], labels[0])
        trained = fr.clients[0].local_weights
        assert trained is not None
        assert not np.array_equal(trained, start)

    def test_a_clipped_update_is_shorter_and_keeps_its_direction(self) -> None:
        """The round shortens the gradient (6, 4, 1) to length one and cuts no single value off."""
        length = 65535
        encoder = SCGradientEncoder(bitstream_length=length, dp=DPMechanism(epsilon=50.0))
        training = FederatedRound(
            [FederatedClient(0, encoder, local_weights=np.zeros(3))],
            FederatedAggregator(num_clients=1, bitstream_length=length),
            PrivacyAccountant(target_epsilon=1e9),
            clip_norm=1.0,
        )
        gradient = np.array([6.0, 4.0, 1.0])
        # With weights 0 and the identity as data, the gradient is -2 / 3 of the labels.
        update = training.run([np.eye(3)], [-1.5 * gradient])
        assert update is not None
        # One bit of the stream stands for 2 / length of the range from -1 to 1.
        np.testing.assert_allclose(
            update, gradient / np.linalg.norm(gradient), rtol=0, atol=4 / length
        )

    def test_audit_log_integration(self) -> None:
        """Two rounds are written to the audit log in order."""
        log = AuditLog()
        rng = np.random.default_rng(42)
        fr = self._make_round(audit_log=log)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        fr.run(data, labels)
        fr.run(data, labels)
        assert log.total_rounds == 2
        entries = log.to_list()
        assert entries[0]["round"] == 1
        assert entries[1]["round"] == 2

    def test_an_update_altered_after_its_commitment_stops_the_round(self) -> None:
        """A participant who commits to one update and sends another is named, and nothing is used."""

        class Cheat(FederatedClient):
            """A participant who flips one bit of its honest update after committing to it."""

            def encode_gradients(
                self, gradients: np.ndarray, bounds: tuple[float, float] | None = None
            ) -> tuple[list[np.ndarray], str, float, float]:
                """Commit like every client and then send another first bit."""
                streams, commitment, low, high = super().encode_gradients(gradients, bounds)
                streams[0][0] ^= 1
                return streams, commitment, low, high

        log = AuditLog()
        fr = self._make_round(audit_log=log)
        fr.clients[1] = Cheat(client_id=7, encoder=fr.clients[1].encoder)
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        with pytest.raises(ValueError, match=r"clients \[7\] do not match their commitments"):
            fr.run(data, labels)
        assert fr.accountant.rounds_consumed == 1
        assert fr.convergence.grad_norms == []
        (entry,) = log.to_list()
        assert entry["refused_clients"] == [7]
        assert entry["grad_norm"] is None
        assert (entry["round"], entry["active_clients"]) == (1, 3)
        assert entry["epsilon"] == fr.accountant.current_epsilon()

    def test_a_round_without_an_audit_log_stops_for_an_altered_update_too(self) -> None:
        """The log only records the refusal; it does not decide it."""

        class Silent(FederatedClient):
            """A participant whose commitment belongs to no update."""

            def encode_gradients(
                self, gradients: np.ndarray, bounds: tuple[float, float] | None = None
            ) -> tuple[list[np.ndarray], str, float, float]:
                """Send the honest update with an empty commitment."""
                streams, _, low, high = super().encode_gradients(gradients, bounds)
                return streams, "", low, high

        fr = self._make_round(num_clients=1)
        fr.clients[0] = Silent(client_id=4, encoder=fr.clients[0].encoder)
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match=r"clients \[4\] do not match their commitments"):
            fr.run([rng.standard_normal((10, 3))], [rng.standard_normal(10)])
        assert fr.accountant.rounds_consumed == 1

    def test_the_round_costs_every_bit_of_its_most_exposed_client(self) -> None:
        """Three gradients of 128 bits each are charged, by the noise of the client that adds least."""
        fr = self._make_round(epsilon=1.0)
        loud = DPMechanism(epsilon=3.0)
        fr.clients[2].encoder = SCGradientEncoder(bitstream_length=128, dp=loud)
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        fr.run(data, [rng.standard_normal(10) for _ in range(3)])
        expected = PrivacyAccountant()
        expected.consume_round(loud, 3 * 128)
        assert fr.accountant.rdp_budget == expected.rdp_budget

    @pytest.mark.parametrize("clip_norm", [0.0, 500.0])
    def test_the_result_has_the_scale_of_the_update_it_comes_from(self, clip_norm: float) -> None:
        """A client with all the weight decides the result, whatever the range of the other one is."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)), rng.standard_normal((10, 3)) * 20]
        labels = [rng.standard_normal(10) for _ in range(2)]
        encoder = SCGradientEncoder(bitstream_length=65_535, dp=DPMechanism(epsilon=30.0))
        clients = [FederatedClient(client_id=i, encoder=encoder) for i in range(2)]
        updates = [
            FederatedClient(client_id=i, encoder=encoder).local_train(data[i], labels[i])
            for i in range(2)
        ]
        assert np.ptp(updates[1]) > 10 * np.ptp(updates[0])
        fr = FederatedRound(
            clients,
            FederatedAggregator(2),
            PrivacyAccountant(target_epsilon=1e9),
            clip_norm=clip_norm,
        )
        result = fr.run(data, labels, client_weights=[1.0, 0.0])
        assert result is not None
        np.testing.assert_allclose(result, updates[0], atol=0.05)

    def test_noise_that_others_can_draw_is_never_certified(self) -> None:
        """Whoever knows the number of a client takes its noise away, so no epsilon holds."""
        encoder = SCGradientEncoder(bitstream_length=512, dp=DPMechanism(epsilon=0.05))
        client = FederatedClient(client_id=7, encoder=encoder)
        gradients = np.array([0.21, -0.47, 0.9, -0.8])
        streams, _, low, high = client.encode_gradients(gradients, (-1.0, 1.0))
        copied = np.random.default_rng(7 * 7919 + 1)
        copied.integers(1, 65535, size=len(gradients), dtype=np.int64)
        flipped = encoder.dp.flip_probability
        clean = [np.where(copied.random(len(bits)) < flipped, 1 - bits, bits) for bits in streams]
        np.testing.assert_allclose(encoder.decode(clean, low, high), gradients, atol=0.15)
        assert np.abs(encoder.decode(streams, low, high) - gradients).max() > 0.5

        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        fr = self._make_round(clip_norm=1.0)
        fr.clients[1:] = [
            FederatedClient(i, fr.clients[0].encoder, np.random.default_rng()) for i in (1, 2)
        ]
        assert not fr.status()["noise_repeatable"]
        assert fr.run(data, labels) is not None
        assert fr.status()["noise_repeatable"] and not fr.status()["range_disclosed"]
        certificate = DPCertificate.from_accountant(
            fr.accountant, fr.clients[0].encoder.dp, bitstream_length=128
        )
        assert certificate.epsilon < fr.accountant.target_epsilon
        assert certificate.to_dict()["compliant"] is False

    def test_a_range_stated_after_the_commitment_changes_nothing(self) -> None:
        """The commitment does not cover a range, so the round decodes with its own."""

        class Stretch(FederatedClient):
            """A participant who sends its honest bitstreams and claims a wider range for them."""

            def encode_gradients(
                self, gradients: np.ndarray, bounds: tuple[float, float] | None = None
            ) -> tuple[list[np.ndarray], str, float, float]:
                """Commit like every client and then multiply the ends of the range by 100."""
                streams, commitment, low, high = super().encode_gradients(gradients, bounds)
                return streams, commitment, 100 * low, 100 * high

        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        results = []
        for participant in (FederatedClient, Stretch):
            fr = self._make_round()
            fr.clients[0] = participant(client_id=0, encoder=fr.clients[0].encoder)
            results.append(fr.run(data, labels))
        assert results[0] is not None and results[1] is not None
        np.testing.assert_array_equal(results[1], results[0])

    def test_only_a_clipped_round_can_be_certified(self) -> None:
        """Without a clipping bound the true range is sent, which no epsilon covers."""
        rng = np.random.default_rng(42)
        data = [rng.standard_normal((10, 3)) for _ in range(3)]
        labels = [rng.standard_normal(10) for _ in range(3)]
        for clip_norm, certified in ((1.0, True), (0.0, False)):
            fr = self._make_round(clip_norm=clip_norm)
            encoder = fr.clients[0].encoder
            fr.clients = [FederatedClient(i, encoder, np.random.default_rng()) for i in range(3)]
            assert fr.run(data, labels) is not None
            assert fr.status()["range_disclosed"] is not certified
            mechanism = fr.clients[0].encoder.dp
            certificate = DPCertificate.from_accountant(fr.accountant, mechanism, 128)
            assert certificate.epsilon < fr.accountant.target_epsilon
            assert certificate.is_compliant is certified
            assert certificate.to_dict()["compliant"] is certified

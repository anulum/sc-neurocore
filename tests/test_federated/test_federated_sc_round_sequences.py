# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Any sequence of federated rounds keeps its budget and its record

"""Whatever rounds follow each other, the budget holds and every round that ran is accounted for."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from sc_neurocore.federated.federated_sc import (
    AuditLog,
    DPMechanism,
    FederatedAggregator,
    FederatedClient,
    FederatedRound,
    PrivacyAccountant,
    SCGradientEncoder,
)

Array = np.ndarray[Any, Any]
BITS = 16


class WaveringClient(FederatedClient):
    """A participant that is honest until it is told to alter its update after committing to it."""

    cheats = False

    def encode_gradients(
        self, gradients: Array, bounds: tuple[float, float] | None = None
    ) -> tuple[list[Array], str, float, float]:
        """Commit like every client; when cheating, send another first bit."""
        streams, commitment, low, high = super().encode_gradients(gradients, bounds)
        if self.cheats:
            streams[0][0] ^= 1
        return streams, commitment, low, high


class FederatedRounds(RuleBasedStateMachine):
    """Rounds on changing data, honest or not, clipped or not, under one privacy target."""

    @initialize(
        clients=st.integers(1, 3),
        epsilon=st.sampled_from([0.05, 0.2, 1.0]),
        limit=st.floats(12.0, 40.0),
        columns=st.integers(1, 6),
    )
    def begin(self, clients: int, epsilon: float, limit: float, columns: int) -> None:
        """Set up a round object with its own accountant and audit log."""
        encoder = SCGradientEncoder(bitstream_length=BITS, dp=DPMechanism(epsilon=epsilon))
        self.members = [WaveringClient(client_id=i, encoder=encoder) for i in range(clients)]
        self.log = AuditLog()
        self.accountant = PrivacyAccountant(target_epsilon=limit)
        self.training = FederatedRound(
            clients=list(self.members),
            aggregator=FederatedAggregator(num_clients=clients, bitstream_length=BITS),
            accountant=self.accountant,
            audit_log=self.log,
        )
        self.data = np.random.default_rng(5)
        self.columns = columns
        self.good = 0
        self.stopped = 0
        self.unclipped = 0

    def state(self) -> tuple[Any, ...]:
        """Return everything a round may change."""
        return (
            self.training.status(),
            self.log.to_list(),
            list(self.training.convergence.grad_norms),
        )

    def inputs(self, rows: int) -> tuple[list[Array], list[Array]]:
        """Return this many new examples and labels for every client."""
        features = [self.data.standard_normal((rows, self.columns)) for _ in self.members]
        return features, [self.data.standard_normal(rows) for _ in self.members]

    @rule(norm=st.sampled_from([0.0, 0.5, 1.0]))
    def choose_the_clipping(self, norm: float) -> None:
        """Change the clipping between two rounds; this alone costs nothing."""
        before = self.state()
        self.training.clip_norm = norm
        assert self.state() == before

    @rule(rows=st.integers(1, 6))
    def honest_round(self, rows: int) -> None:
        """Run a round that fits into the budget and gives a gradient, or that changes nothing."""
        before = self.state()
        fits = self.accountant.allows(self.members[0].encoder.dp, self.columns * BITS)
        gradient = self.training.run(*self.inputs(rows))
        if fits:
            assert gradient is not None and gradient.shape == (self.columns,)
            assert np.isfinite(gradient).all()
            self.good += 1
            self.unclipped += self.training.clip_norm == 0.0
        else:
            assert gradient is None
            assert self.state() == before

    @rule(rows=st.integers(1, 6), who=st.integers(0, 2))
    def altered_round(self, rows: int, who: int) -> None:
        """Run a round with one altered update: its client is named and the budget is spent."""
        cheat = self.members[who % len(self.members)]
        mechanism = cheat.encoder.dp
        fits = self.accountant.allows(mechanism, self.columns * BITS)
        spent = self.accountant.rdp_budget
        cheat.cheats = True
        try:
            if not fits:
                assert self.training.run(*self.inputs(rows)) is None
                return
            with pytest.raises(ValueError, match=rf"clients \[{cheat.client_id}\] do not match"):
                self.training.run(*self.inputs(rows))
        finally:
            cheat.cheats = False
        cost = mechanism.renyi_per_bit(self.accountant.alpha) * self.columns * BITS
        assert self.accountant.rdp_budget == pytest.approx(spent + cost)
        assert self.log.entries[-1].refused_clients == (cheat.client_id,)
        self.stopped += 1
        self.unclipped += self.training.clip_norm == 0.0

    @invariant()
    def the_target_is_never_passed(self) -> None:
        """Check that no sequence of rounds spends more than the target."""
        assert self.accountant.current_epsilon() <= self.accountant.target_epsilon

    @invariant()
    def every_round_that_ran_is_counted_once_everywhere(self) -> None:
        """Check that the round, the accountant and the audit log count alike."""
        ran = self.good + self.stopped
        assert self.training.round_number == self.accountant.rounds_consumed == ran
        assert [entry.round_number for entry in self.log.entries] == list(range(1, ran + 1))
        assert sum(entry.grad_norm is None for entry in self.log.entries) == self.stopped
        assert len(self.training.convergence.grad_norms) == self.good

    @invariant()
    def the_recorded_cost_only_grows(self) -> None:
        """Check that the audit log holds the budget as it was after each round."""
        spent = [entry.epsilon_consumed for entry in self.log.entries]
        assert spent == sorted(spent)
        assert self.log.max_epsilon == self.accountant.current_epsilon()

    @invariant()
    def only_a_clipped_round_keeps_the_range_to_itself(self) -> None:
        """Check that the status names a disclosed range as soon as an unclipped round ran."""
        assert self.accountant.range_disclosed is (self.unclipped > 0)


TestFederatedRounds = FederatedRounds.TestCase
TestFederatedRounds.settings = settings(max_examples=60, stateful_step_count=20, deadline=None)

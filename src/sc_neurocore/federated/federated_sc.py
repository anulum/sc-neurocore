# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Federated SC Learning with Bitstream-Level Differential Privacy

"""Federated learning with gradients sent as noisy stochastic bitstreams.

A client encodes each gradient as a bitstream and flips every bit with a fixed probability before it
sends the stream. This is randomised response, so the privacy cost of a round follows from the flip
probability and the number of bits; ``PrivacyAccountant`` adds it up. The bound assumes noise that
nobody else can repeat and a clipping bound, as the pages of this module explain.

A client commits to its bitstreams, and the server checks them against the commitment before it takes
their majority. The server sees the noisy bitstreams of every single client: this is no secure
aggregation, and a commitment is no proof that the client computed its update honestly.

Components of a round:

- ``DPMechanism``: the noise, flipping bits with a probability that follows from ε
- ``PrivacyAccountant``: the Rényi cost of all rounds and its conversion to (ε, δ)
- ``CommitmentScheme``: the SHA-256 commitment to the bitstreams of a client
- ``FederatedClient``: the local training step and the encoding of its gradient
- ``FederatedAggregator``: the majority of the bitstreams, outliers and the check of commitments
- ``FederatedRound``: one round from training to the aggregated gradient

``SecretShare`` divides a bitstream into shares whose XOR restores it. Like the other separate building
blocks further down, no round uses it.
"""

from __future__ import annotations

import math
import secrets
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sc_neurocore.core.bit_input import as_bit_array
from sc_neurocore.security.commitment import array_commitment


# ── LFSR-16 (bit-compatible with core_engine) ────────────────────────


def _lfsr16_step(reg: int) -> int:
    """Single step of LFSR-16 (polynomial x^16+x^14+x^13+x^11+1)."""
    feedback = ((reg >> 15) ^ (reg >> 13) ^ (reg >> 12) ^ (reg >> 10)) & 1
    return ((reg << 1) | feedback) & 0xFFFF


def lfsr_encode(value: float, seed: int, length: int) -> np.ndarray[Any, Any]:
    """Encode a probability [0,1] into a packed bitstream using LFSR-16."""
    threshold = int(np.clip(value, 0.0, 1.0) * 65535)
    reg = seed & 0xFFFF
    if reg == 0:
        reg = 1
    bits = np.zeros(length, dtype=np.uint8)
    for i in range(length):
        bits[i] = 1 if reg < threshold else 0
        reg = _lfsr16_step(reg)
    return bits


def bitstream_probability(bits: np.ndarray[Any, Any]) -> float:
    """Estimate probability from a bitstream."""
    n = len(bits)
    return float(np.sum(bits)) / n if n > 0 else 0.0


# ── Differential Privacy Mechanism ───────────────────────────────────


@dataclass
class DPMechanism:
    """Bitstream-level differential privacy via calibrated bit-flipping.

    Instead of adding Gaussian/Laplace noise to real-valued gradients,
    we flip bits in the SC bitstream with probability p. This achieves
    (ε,0)-differential privacy where ε = ln((1-p)/p) per bit.

    The costs of the bits of a stream add up; ``PrivacyAccountant`` keeps the sum.
    """

    epsilon: float = 1.0
    sensitivity: float = 1.0

    @property
    def flip_probability(self) -> float:
        """Calibrated bit-flip probability for the target ε."""
        e = self.epsilon / self.sensitivity
        return 1.0 / (1.0 + math.exp(e))

    def privatise(
        self, bitstream: np.ndarray[Any, Any], rng: np.random.Generator
    ) -> np.ndarray[Any, Any]:
        """Apply DP noise by flipping bits with calibrated probability."""
        p = self.flip_probability
        flip_mask = rng.random(len(bitstream)) < p
        noisy = bitstream.copy()
        noisy[flip_mask] = 1 - noisy[flip_mask]
        return noisy

    def per_bit_epsilon(self) -> float:
        """Privacy cost per individual bit."""
        p = self.flip_probability
        if p <= 0 or p >= 1:
            return float("inf")
        return abs(math.log((1 - p) / p))

    def renyi_per_bit(self, alpha: float) -> float:
        """Privacy cost of one bit as a Rényi divergence.

        The divergence of order ``alpha`` between the outputs for a 0 and for a 1 (Mironov,
        "Rényi Differential Privacy", 2017, Proposition 5). It is 0 when the output
        does not depend on the bit and infinite when no bit is flipped.

        Parameters
        ----------
        alpha : float
            Order of the divergence, larger than 1.

        Returns
        -------
        float
            The divergence. The costs of several bits add up at the same order.
        """
        eps = self.per_bit_epsilon()
        joined = float(np.logaddexp((alpha - 1) * eps, -alpha * eps))
        return (joined - math.log1p(math.exp(-eps))) / (alpha - 1)

    def total_epsilon(self, bitstream_length: int, delta: float = 1e-5) -> float:
        """Total ε of a stream at failure probability ``delta``.

        The smaller of two bounds that hold for every ε: the sum over the bits, and advanced
        composition (Dwork and Roth, "The Algorithmic Foundations of Differential Privacy", 2014,
        Theorem 3.20), ε·√(2L·ln(1/δ)) + L·ε·(e^ε − 1).

        Parameters
        ----------
        bitstream_length : int
            Number L of released bits.
        delta : float, default=1e-05
            Probability δ with which the bound may fail, between 0 and 1.

        Returns
        -------
        float
            The smaller bound.
        """
        eps_1 = self.per_bit_epsilon()
        basic = bitstream_length * eps_1
        if eps_1 >= 1:
            return basic  # The second term alone is larger then.
        spread = eps_1 * math.sqrt(2 * bitstream_length * math.log(1 / delta))
        return min(basic, spread + basic * math.expm1(eps_1))


# ── Gradient Clipping ────────────────────────────────────────────────


def clip_gradients(gradients: np.ndarray[Any, Any], max_norm: float) -> np.ndarray[Any, Any]:
    """L2 gradient clipping for formal DP sensitivity bounds.

    Clips the gradient vector so its L2 norm ≤ max_norm.
    This is required for provable (ε,δ)-DP guarantees.
    """
    l2 = float(np.linalg.norm(gradients))
    if l2 > max_norm and l2 > 0:
        clipped: np.ndarray[Any, Any] = gradients * (max_norm / l2)
        return clipped
    return gradients.copy()


# ── Gradient Sparsification ──────────────────────────────────────────


def sparsify_topk(
    gradients: np.ndarray[Any, Any], k: int
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Keep the ``k`` entries of a gradient with the largest magnitude.

    Parameters
    ----------
    gradients : np.ndarray[Any, Any]
        The gradient, one value for each parameter.
    k : int
        Number of entries to keep; more than there are keeps all.

    Returns
    -------
    Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        The gradient with zeros in the other places, and a mask with 1 where an entry was kept.

    Raises
    ------
    ValueError
        If ``k`` is negative.
    """
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    indices = np.argsort(np.abs(gradients))[max(len(gradients) - k, 0) :]
    mask = np.zeros(len(gradients), dtype=np.uint8)
    mask[indices] = 1
    sparse = np.zeros_like(gradients)
    sparse[indices] = gradients[indices]
    return sparse, mask


# ── Privacy Accountant ───────────────────────────────────────────────


@dataclass
class PrivacyAccountant:
    """Rényi Differential Privacy (RDP) composition tracker.

    Adds up the cost of every released bit at the one order ``alpha`` and converts the sum to
    (ε, δ) (Mironov 2017, Propositions 1 and 3). The result is an upper bound for that order; no
    search for a better order takes place.

    ``range_disclosed`` says that a round sent the true range of the gradients. No ε covers that.
    ``noise_repeatable`` says that a client drew its noise from the generator of its number. Others
    can draw the same noise and take it away, so the ε of the run protects nobody.
    """

    target_epsilon: float = 10.0
    target_delta: float = 1e-5
    alpha: float = 2.0
    rdp_budget: float = 0.0
    rounds_consumed: int = 0
    range_disclosed: bool = False
    noise_repeatable: bool = False

    def consume_round(self, mechanism: DPMechanism, bitstream_length: int) -> bool:
        """Account for one round.

        Parameters
        ----------
        mechanism : DPMechanism
            The randomised response that the round used.
        bitstream_length : int
            The number of all bits that one client sent in the round. A client that sends several
            streams counts their lengths together.

        Returns
        -------
        bool
            Whether budget remains.
        """
        self.rdp_budget += mechanism.renyi_per_bit(self.alpha) * bitstream_length
        self.rounds_consumed += 1
        return not self.is_exhausted()

    def allows(self, mechanism: DPMechanism, released_bits: int) -> bool:
        """Return whether a round of this size would keep ε within the target.

        Parameters
        ----------
        mechanism : DPMechanism
            The randomised response that the round would use.
        released_bits : int
            The number of all bits that one client would send in the round.

        Returns
        -------
        bool
            Whether the round fits. Nothing is charged; ``consume_round`` does that.
        """
        planned = self.rdp_budget + mechanism.renyi_per_bit(self.alpha) * released_bits
        return self._epsilon(planned) <= self.target_epsilon

    def current_epsilon(self) -> float:
        """Convert accumulated RDP to (ε,δ)-DP."""
        return self._epsilon(self.rdp_budget)

    def _epsilon(self, rdp: float) -> float:
        """Convert an RDP cost at order ``alpha`` to the ε at ``target_delta``."""
        if rdp <= 0:
            return 0.0
        return rdp + math.log(1 / self.target_delta) / (self.alpha - 1)

    def remaining_epsilon(self) -> float:
        """How much budget is left."""
        return max(0.0, self.target_epsilon - self.current_epsilon())

    def is_exhausted(self) -> bool:
        """Return whether the privacy budget is exhausted."""
        return self.current_epsilon() >= self.target_epsilon


# ── Secret Sharing (GF(2) additive) ──────────────────────────────────


@dataclass
class SecretShare:
    """Additive secret sharing over GF(2) for a bitstream.

    Splits a bitstream into N shares such that XOR of all shares recovers the original. Fewer than
    all shares reveal nothing, if ``rng`` is unpredictable. ``FederatedRound`` does not use it.
    """

    num_parties: int = 3

    def __post_init__(self) -> None:
        """Refuse a single party, whose one share would be the secret itself."""
        if self.num_parties < 2:
            raise ValueError(f"num_parties must be at least 2, got {self.num_parties}")

    def split(
        self, bitstream: np.ndarray[Any, Any], rng: np.random.Generator
    ) -> List[np.ndarray[Any, Any]]:
        """Split bitstream into additive GF(2) shares; ``ValueError`` if it holds no bits."""
        bitstream_u8 = as_bit_array(bitstream, "bitstream", allow_empty=True)
        shares: List[np.ndarray[Any, Any]] = []
        accumulated = np.zeros_like(bitstream_u8)
        for i in range(self.num_parties - 1):
            share = rng.integers(0, 2, size=len(bitstream_u8), dtype=np.uint8)
            shares.append(share)
            accumulated ^= share
        # Last share ensures XOR of all shares == original
        shares.append(bitstream_u8 ^ accumulated)
        return shares

    @staticmethod
    def reconstruct(shares: List[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        """Reconstruct bitstream from all shares (XOR)."""
        result = np.zeros_like(shares[0])
        for share in shares:
            result ^= share
        return result

    @staticmethod
    def verify_reconstruction(
        original: np.ndarray[Any, Any], shares: List[np.ndarray[Any, Any]]
    ) -> bool:
        """Verify that shares reconstruct correctly."""
        return np.array_equal(original, SecretShare.reconstruct(shares))


# ── Commitment Scheme ────────────────────────────────────────────────


@dataclass
class CommitmentScheme:
    """SHA-256 commitment to the bitstreams of a client.

    Without a nonce it gives the same commitment as ``ZKPVerifier`` in ``security/zkp.py``. Neither is
    a zero-knowledge proof: whoever checks a commitment receives the array.
    """

    @staticmethod
    def commit(data: np.ndarray[Any, Any], nonce: Optional[bytes] = None) -> str:
        """Commit to the values, the element type and the shape of an array.

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            Numbers or truth values.
        nonce : Optional[bytes], default=None
            Random bytes that keep a guessable array from being found by trying.

        Returns
        -------
        str
            The digest in hexadecimal.

        Notes
        -----
        An element type that ``array_commitment`` cannot commit to is a ``ValueError``.
        """
        return array_commitment(data, nonce or b"")

    @staticmethod
    def verify(data: np.ndarray[Any, Any], commitment: str, nonce: Optional[bytes] = None) -> bool:
        """Tell whether an array and a nonce belong to a commitment."""
        return CommitmentScheme.commit(data, nonce) == commitment

    @staticmethod
    def generate_nonce(rng: Optional[np.random.Generator] = None) -> bytes:
        """Return 32 random bytes from the operating system.

        A nonce from ``rng`` can be repeated by whoever knows its seed. Use that in tests only.

        Parameters
        ----------
        rng : Optional[np.random.Generator], default=None
            Source of the bytes in place of the operating system.

        Returns
        -------
        bytes
            The nonce.
        """
        return secrets.token_bytes(32) if rng is None else rng.bytes(32)


# ── SC Gradient Encoder ──────────────────────────────────────────────


@dataclass
class SCGradientEncoder:
    """Encodes real-valued gradients as SC bitstreams with DP noise."""

    bitstream_length: int = 256
    dp: DPMechanism = field(default_factory=DPMechanism)

    def encode(
        self,
        gradients: np.ndarray[Any, Any],
        seeds: np.ndarray[Any, Any],
        rng: np.random.Generator,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> List[np.ndarray[Any, Any]]:
        """Encode gradient vector as privatised SC bitstreams.

        1. Normalise gradients from ``bounds``, or from their own range, to [0, 1]
        2. LFSR-encode each element
        3. Apply DP bit-flip noise

        Parameters
        ----------
        gradients : np.ndarray[Any, Any]
            One finite value for each stream.
        seeds : np.ndarray[Any, Any]
            Seeds of the shift registers, taken in turn; of each the lower 16 bits count.
        rng : np.random.Generator
            Source of the noise.
        bounds : Optional[Tuple[float, float]], default=None
            The range that becomes [0, 1]; without it the range of the gradients.

        Returns
        -------
        List[np.ndarray[Any, Any]]
            One stream of ``bitstream_length`` bits for each gradient.
        """
        g_min, g_max = bounds or (gradients.min(), gradients.max())
        span = g_max - g_min
        if span < 1e-12:
            normalised = np.full_like(gradients, 0.5)
        else:
            normalised = (gradients - g_min) / span

        bitstreams = []
        for i, val in enumerate(normalised):
            seed = int(seeds[i % len(seeds)]) & 0xFFFF
            if seed == 0:
                seed = 1
            bs = lfsr_encode(val, seed, self.bitstream_length)
            bs = self.dp.privatise(bs, rng)
            bitstreams.append(bs)
        return bitstreams

    def decode(
        self, bitstreams: List[np.ndarray[Any, Any]], g_min: float, g_max: float
    ) -> np.ndarray[Any, Any]:
        """Decode SC bitstreams back to gradient values."""
        probs = np.array([bitstream_probability(bs) for bs in bitstreams])
        span = g_max - g_min
        gradients: np.ndarray[Any, Any] = probs * span + g_min
        return gradients


# ── Federated Client ─────────────────────────────────────────────────


@dataclass
class FederatedClient:
    """One participant in federated SC learning.

    ``rng`` draws the noise and the encoder seeds. Without one the client makes a generator from its
    number, which repeats a simulation exactly and protects nothing: whoever knows the number can
    draw the same noise and take it away. Give a real participant a generator that nobody else can
    repeat, such as ``np.random.default_rng()``. An unused ``np.random.default_rng(42)``, the
    default, counts as none. ``noise_repeatable`` tells whether the client made its own, and a round
    with such a client gets no certificate. The nonce of a commitment never comes from ``rng``, because whoever
    checks the commitment receives it.
    """

    client_id: int
    encoder: SCGradientEncoder
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    local_weights: Optional[np.ndarray[Any, Any]] = None
    commitment: Optional[str] = None
    nonce: Optional[bytes] = None
    noise_repeatable: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """Replace the default generator, which every client would share, by one of its own."""
        given = self.rng.bit_generator
        default = np.random.default_rng(42).bit_generator
        if type(given) is type(default) and given.state == default.state:
            self.rng = np.random.default_rng(self.client_id * 7919 + 1)
            self.noise_repeatable = True

    def local_train(
        self, data: np.ndarray[Any, Any], labels: np.ndarray[Any, Any], lr: float = 0.01
    ) -> np.ndarray[Any, Any]:
        """Simulate one local training step (gradient computation).

        Uses a simple linear model for demonstration:
        loss = MSE(X @ w - y), grad = 2/n * X^T @ (X @ w - y)

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            The features, one row for each example.
        labels : np.ndarray[Any, Any]
            The label of each example.
        lr : float, default=0.01
            The step size.

        Returns
        -------
        np.ndarray[Any, Any]
            The gradient, one value for each feature.

        Raises
        ------
        ValueError
            If the gradient is not finite, as with data that are not a number. The weights then stay
            as they were.
        """
        if self.local_weights is None:
            weights = np.asarray(self.rng.standard_normal(data.shape[1]) * 0.01, dtype=float)
            self.local_weights = weights
        else:
            weights = self.local_weights

        predictions = data @ weights
        errors = predictions - labels
        gradients = 2.0 / len(labels) * (data.T @ errors)
        if not np.isfinite(gradients).all():
            raise ValueError(f"the gradient of client {self.client_id} is not finite")
        self.local_weights = weights - lr * gradients
        accumulated: np.ndarray[Any, Any] = gradients
        return accumulated

    def encode_gradients(
        self, gradients: np.ndarray[Any, Any], bounds: Optional[Tuple[float, float]] = None
    ) -> Tuple[List[np.ndarray[Any, Any]], str, float, float]:
        """Encode gradients as noisy bitstreams and commit to them.

        The nonce of the commitment stays in ``nonce``: whoever checks the bitstreams against the
        commitment needs it.

        Parameters
        ----------
        gradients : np.ndarray[Any, Any]
            One value for each bitstream.
        bounds : Optional[Tuple[float, float]], default=None
            The range the streams refer to; without it the gradients' own range, which the last two
            results then disclose.

        Returns
        -------
        Tuple[List[np.ndarray[Any, Any]], str, float, float]
            The bitstreams, the commitment, and the lower and upper end of the range.
        """
        seeds = self.rng.integers(1, 65535, size=len(gradients), dtype=np.int64)
        low, high = bounds or (float(gradients.min()), float(gradients.max()))
        bitstreams = self.encoder.encode(gradients, seeds, self.rng, (low, high))

        # Commit to the privatised bitstreams and to where each of them begins
        self.nonce = CommitmentScheme.generate_nonce()
        self.commitment = CommitmentScheme.commit(np.stack(bitstreams), self.nonce)

        return bitstreams, self.commitment, low, high


# ── Federated Aggregator ─────────────────────────────────────────────


@dataclass
class FederatedAggregator:
    """The server that combines the noisy bitstreams of the clients.

    It receives the bitstreams of each client as they are; only the noise protects them.
    """

    num_clients: int
    bitstream_length: int = 256

    def aggregate_bitstreams(
        self,
        client_bitstreams: List[List[np.ndarray[Any, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[np.ndarray[Any, Any]]:
        """Weighted majority-vote aggregation of SC bitstreams.

        For each gradient dimension, compute the weighted majority bit across
        all clients. If weights=None, uses uniform weights (standard FedAvg).
        """
        num_dims = len(client_bitstreams[0])
        n_clients = len(client_bitstreams)
        if weights is None:
            w = np.ones(n_clients) / n_clients
        else:
            w = np.array(weights)
            w = w / w.sum()

        aggregated = []
        for dim in range(num_dims):
            stacked = np.stack([c[dim] for c in client_bitstreams]).astype(np.float64)
            weighted_sum = w @ stacked
            agg_bs = (weighted_sum > 0.5).astype(np.uint8)
            aggregated.append(agg_bs)
        return aggregated

    def detect_outliers(
        self,
        client_bitstreams: List[List[np.ndarray[Any, Any]]],
        threshold: float = 0.3,
    ) -> List[bool]:
        """Detect malicious/outlier clients via cosine similarity.

        For each client, compute mean cosine similarity to all others.
        Clients with mean similarity < threshold are flagged.
        """
        n = len(client_bitstreams)
        if n < 2:
            return [False] * n

        # Flatten each client's update to a single vector
        flat = []
        for cbs in client_bitstreams:
            flat.append(np.concatenate(cbs).astype(np.float64))

        is_outlier = []
        for i in range(n):
            sims = []
            for j in range(n):
                if i == j:
                    continue
                dot = np.dot(flat[i], flat[j])
                na = np.linalg.norm(flat[i])
                nb = np.linalg.norm(flat[j])
                if na > 0 and nb > 0:
                    sims.append(dot / (na * nb))
                else:
                    sims.append(0.0)
            mean_sim = float(np.mean(sims))
            is_outlier.append(mean_sim < threshold)
        return is_outlier

    def verify_commitments(
        self,
        client_bitstreams: List[List[np.ndarray[Any, Any]]],
        commitments: List[str],
        nonces: Optional[List[bytes]] = None,
    ) -> List[bool]:
        """Verify that submitted bitstreams match commitments.

        Parameters
        ----------
        client_bitstreams : List[List[np.ndarray[Any, Any]]]
            The bitstreams of each client. A commitment covers the matrix with one stream in each row.
        commitments : List[str]
            The commitment of each client.
        nonces : Optional[List[bytes]], default=None
            The nonce of each client; None if no commitment has one.

        Returns
        -------
        List[bool]
            One result for each client. It is False for streams of different lengths or of another
            type than numbers, which no honest client sends.

        Raises
        ------
        ValueError
            If the clients, the commitments and the nonces are not equally many, because a client
            would then go unchecked.
        """
        counts = [len(client_bitstreams), len(commitments)]
        if nonces is not None:
            counts.append(len(nonces))
        if len(set(counts)) != 1:
            raise ValueError(f"updates, commitments and nonces differ in number: {counts}")
        salts = [None] * len(commitments) if nonces is None else nonces
        results = []
        for streams, commitment, nonce in zip(client_bitstreams, commitments, salts):
            try:
                results.append(CommitmentScheme.verify(np.stack(streams), commitment, nonce))
            except ValueError:
                results.append(False)
        return results


# ── Client Subsampling ───────────────────────────────────────────────


def poisson_subsample(
    clients: List[FederatedClient],
    sampling_rate: float,
    rng: np.random.Generator,
) -> List[FederatedClient]:
    """Draw the clients of a round, each with the probability ``sampling_rate``.

    Parameters
    ----------
    clients : List[FederatedClient]
        The clients to draw from.
    sampling_rate : float
        Probability with which each client takes part.
    rng : np.random.Generator
        The generator of the draw.

    Returns
    -------
    List[FederatedClient]
        The drawn clients in their order. The draw can be empty.

    Notes
    -----
    A draw makes a round more private only for those who cannot tell who was drawn. The aggregator
    of a :class:`FederatedRound` can, because every drawn client sends it bitstreams: do not use
    :func:`amplified_epsilon` for its rounds.
    """
    return [client for client in clients if rng.random() < sampling_rate]


# ── Convergence Tracker ──────────────────────────────────────────────


@dataclass
class ConvergenceTracker:
    """Tracks loss/gradient-norm across federated rounds."""

    grad_norms: List[float] = field(default_factory=list)
    round_losses: List[float] = field(default_factory=list)

    def record(self, aggregated_gradient: np.ndarray[Any, Any]) -> None:
        """Record one round's gradient norm."""
        self.grad_norms.append(float(np.linalg.norm(aggregated_gradient)))

    def record_loss(self, loss: float) -> None:
        """Append a per-round loss value to the client history."""
        self.round_losses.append(loss)

    @property
    def converged(self) -> bool:
        """Simple heuristic: converged if last 5 grad norms < 0.01."""
        if len(self.grad_norms) < 5:
            return False
        return all(g < 0.01 for g in self.grad_norms[-5:])

    @property
    def trend(self) -> str:
        """Return trend direction."""
        if len(self.grad_norms) < 2:
            return "insufficient_data"
        if self.grad_norms[-1] < self.grad_norms[-2]:
            return "decreasing"
        elif self.grad_norms[-1] > self.grad_norms[-2]:
            return "increasing"
        return "stable"


# ── Federated Round ──────────────────────────────────────────────────


@dataclass(frozen=True)
class _ClientState:
    """What a round changes in a client, kept until the budget of the round is charged."""

    weights: Optional[np.ndarray[Any, Any]]
    noise: Any
    commitment: Optional[str]
    nonce: Optional[bytes]

    @classmethod
    def of(cls, client: FederatedClient) -> _ClientState:
        """Copy the state of a client, which may train within the array of its weights."""
        weights = None if client.local_weights is None else client.local_weights.copy()
        return cls(weights, client.rng.bit_generator.state, client.commitment, client.nonce)

    def give_back(self, client: FederatedClient) -> None:
        """Undo what the client has done since."""
        client.local_weights = self.weights
        client.rng.bit_generator.state = self.noise
        client.commitment, client.nonce = self.commitment, self.nonce


@dataclass
class FederatedRound:
    """Orchestrates one complete round of federated SC learning."""

    clients: List[FederatedClient]
    aggregator: FederatedAggregator
    accountant: PrivacyAccountant
    round_number: int = 0
    convergence: ConvergenceTracker = field(default_factory=ConvergenceTracker)
    #: Largest L2 norm of an update; 0 switches clipping off, and the true range is then disclosed.
    clip_norm: float = 0.0
    #: Probability with which a client takes part in a round.
    sampling_rate: float = 1.0
    audit_log: Any = None
    #: The generator that draws the clients. Without one the draw follows from the number of the
    #: round: a simulation repeats it exactly, and so can anybody who knows the number.
    rng: Optional[np.random.Generator] = None

    def __post_init__(self) -> None:
        """Refuse a sampling rate that is no probability of taking part."""
        if not 0.0 < self.sampling_rate <= 1.0:
            raise ValueError(
                f"sampling_rate must be above 0 and at most 1, got {self.sampling_rate}"
            )

    def run(
        self,
        data_per_client: List[np.ndarray[Any, Any]],
        labels_per_client: List[np.ndarray[Any, Any]],
        client_weights: Optional[List[float]] = None,
    ) -> Optional[np.ndarray[Any, Any]]:
        """Execute one federated round.

        Parameters
        ----------
        data_per_client : List[np.ndarray[Any, Any]]
            The features of each client, one row for each example.
        labels_per_client : List[np.ndarray[Any, Any]]
            The labels of each client.
        client_weights : Optional[List[float]], default=None
            The weight of each client's bits in the majority; equal weights by default.

        Returns
        -------
        Optional[np.ndarray[Any, Any]]
            The aggregated gradient, or None for a round that would pass the target of the
            accountant. Such a round does not start: no client trains and nothing is sent. A round
            for which no client was drawn gives zeros. It counts, but it costs nothing, because
            nobody sends anything.

        Raises
        ------
        ValueError
            If the bitstreams of a client do not match its commitment. The round then aggregates
            nothing, but its privacy budget is spent, because the bitstreams have left the clients.
            If two clients have one ``client_id``: the budget holds for each participant, and one
            that stands twice would release twice what is charged.

        Notes
        -----
        A gradient that is not finite ends the round with a ``ValueError`` too, and any other error
        or an interrupt may end it before its budget is charged. Nothing has left the clients then,
        so the round does not count and costs nothing, and every client is as it was before. The
        next round then draws the same clients again.
        """
        self._refuse_double_clients()
        draw = None if self.rng is None else self.rng.bit_generator.state
        before: List[Tuple[FederatedClient, _ClientState]] = []
        number, charged = self.round_number, self.accountant.rounds_consumed
        try:
            active_indices = self._draw()
            active = [self.clients[idx] for idx in active_indices]
            if not active:
                return self._without_clients(data_per_client[0].shape[1])

            # A client sends one stream for each column of its data.
            plan = [
                (client.encoder.dp, data_per_client[idx].shape[1] * client.encoder.bitstream_length)
                for idx, client in zip(active_indices, active)
            ]
            if not self.accountant.allows(*self._costliest(plan)):
                return None

            before = [(client, _ClientState.of(client)) for client in active]
            low, high, all_bitstreams, all_commitments, all_nonces = self._prepare(
                active,
                [data_per_client[idx] for idx in active_indices],
                [labels_per_client[idx] for idx in active_indices],
            )
            # The budget holds for each client, so the round costs what its most exposed client
            # released.
            sent = [
                (client.encoder.dp, sum(len(stream) for stream in streams))
                for client, streams in zip(active, all_bitstreams)
            ]
            self.accountant.consume_round(*self._costliest(sent))
        finally:
            self._settle(number, charged, before, draw)

        verified = self.aggregator.verify_commitments(all_bitstreams, all_commitments, all_nonces)
        self._refuse_altered(active, verified)

        # Select weights for active clients
        if client_weights is not None:
            active_weights = [client_weights[i] for i in active_indices]
        else:
            active_weights = None

        # Aggregate
        aggregated_bs = self.aggregator.aggregate_bitstreams(all_bitstreams, weights=active_weights)

        aggregated_grads = active[0].encoder.decode(aggregated_bs, low, high)

        # Track convergence
        self.convergence.record(aggregated_grads)

        # Audit log
        if self.audit_log is not None:
            self.audit_log.log_round(
                round_number=self.round_number,
                num_active=len(active),
                epsilon_consumed=self.accountant.current_epsilon(),
                grad_norm=float(np.linalg.norm(aggregated_grads)),
            )

        return aggregated_grads

    def _refuse_double_clients(self) -> None:
        """Refuse two clients of one ``client_id``."""
        named = Counter(client.client_id for client in self.clients)
        twice = sorted(name for name, count in named.items() if count > 1)
        if twice:
            raise ValueError(f"more than one client has the client_id {twice[0]}")

    def _refuse_altered(self, active: List[FederatedClient], verified: List[bool]) -> None:
        """Log and refuse a round in which bitstreams do not match their commitment."""
        altered = [client.client_id for client, matches in zip(active, verified) if not matches]
        if not altered:
            return
        if self.audit_log is not None:
            self.audit_log.log_round(
                round_number=self.round_number,
                num_active=len(active),
                epsilon_consumed=self.accountant.current_epsilon(),
                grad_norm=None,
                refused_clients=altered,
            )
        raise ValueError(f"the bitstreams of clients {altered} do not match their commitments")

    def _draw(self) -> List[int]:
        """Return the places of the clients that take part in the coming round."""
        if self.sampling_rate >= 1.0:
            return list(range(len(self.clients)))
        rng = np.random.default_rng(self.round_number + 1) if self.rng is None else self.rng
        drawn = {
            client.client_id for client in poisson_subsample(self.clients, self.sampling_rate, rng)
        }
        return [idx for idx, client in enumerate(self.clients) if client.client_id in drawn]

    def _take_back(self, draw: Any) -> None:
        """Put the generator of the caller where it was before the draw of a round that did not count."""
        if self.rng is not None:
            self.rng.bit_generator.state = draw

    def _settle(
        self,
        number: int,
        charged: int,
        before: List[Tuple[FederatedClient, _ClientState]],
        draw: Any,
    ) -> None:
        """Count the round if its budget was charged, else give the clients and the draw back.

        The charge decides whether there was a round, also when an error or the keyboard ends it:
        before it nothing has left the clients. A round without clients has none and is the only
        one that has its number by now.
        """
        if self.accountant.rounds_consumed > charged:
            self.round_number += 1
            if not self.clip_norm > 0:
                self.accountant.range_disclosed = True
            if any(client.noise_repeatable for client, _ in before):
                self.accountant.noise_repeatable = True
        elif self.round_number == number:
            # A generator that the clients share with the round stands behind the draw in their
            # states, so the draw is taken back after them.
            for client, state in before:
                state.give_back(client)
            self._take_back(draw)

    def _without_clients(self, features: int) -> np.ndarray[Any, Any]:
        """Count a round for which nobody was drawn, and return its gradient of zeros."""
        self.round_number += 1
        if self.audit_log is not None:
            self.audit_log.log_round(
                round_number=self.round_number,
                num_active=0,
                epsilon_consumed=self.accountant.current_epsilon(),
                grad_norm=None,
            )
        return np.zeros(features)

    def _prepare(
        self,
        clients: List[FederatedClient],
        data: List[np.ndarray[Any, Any]],
        labels: List[np.ndarray[Any, Any]],
    ) -> Tuple[float, float, List[List[np.ndarray[Any, Any]]], List[str], List[bytes]]:
        """Train the clients; return the range, their streams, the commitments and the nonces."""
        updates = [client.local_train(x, y) for client, x, y in zip(clients, data, labels)]
        # A stream gives a position within a range, so all clients must encode over the same one.
        if self.clip_norm > 0:
            updates = [clip_gradients(update, self.clip_norm) for update in updates]
            low, high = -self.clip_norm, self.clip_norm
        else:
            low = min(float(gradients.min()) for gradients in updates)
            high = max(float(gradients.max()) for gradients in updates)
        streams, commitments, nonces = [], [], []
        for client, gradients in zip(clients, updates):
            bitstreams, commitment, _, _ = client.encode_gradients(gradients, (low, high))
            streams.append(bitstreams)
            commitments.append(commitment)
            nonces.append(client.nonce or b"")
        return low, high, streams, commitments, nonces

    def _costliest(self, releases: List[Tuple[DPMechanism, int]]) -> Tuple[DPMechanism, int]:
        """Return the mechanism and the number of bits of the client with the largest cost."""
        alpha = self.accountant.alpha
        return max(releases, key=lambda release: release[0].renyi_per_bit(alpha) * release[1])

    def status(self) -> Dict[str, Any]:
        """Return current federated learning status."""
        return {
            "round": self.round_number,
            "epsilon_consumed": self.accountant.current_epsilon(),
            "epsilon_remaining": self.accountant.remaining_epsilon(),
            "rounds_consumed": self.accountant.rounds_consumed,
            "budget_exhausted": self.accountant.is_exhausted(),
            "range_disclosed": self.accountant.range_disclosed,
            "noise_repeatable": self.accountant.noise_repeatable,
            "converged": self.convergence.converged,
            "trend": self.convergence.trend,
        }


# ── DP Certificate ───────────────────────────────────────────────────


@dataclass
class DPCertificate:
    """Statement of the privacy cost of a run and of whether it stayed within its target.

    It repeats what the accountant holds. It proves nothing about the random numbers of the clients
    or about data that left them in another way.
    """

    mechanism: str
    epsilon: float
    delta: float
    rounds: int
    bitstream_length: int
    composition_method: str
    accountant_state: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_accountant(
        cls,
        accountant: PrivacyAccountant,
        mechanism: DPMechanism,
        bitstream_length: int,
    ) -> DPCertificate:
        """Build a differential-privacy certificate from an accountant."""
        return cls(
            mechanism="bitstream_flip_rr",
            epsilon=accountant.current_epsilon(),
            delta=accountant.target_delta,
            rounds=accountant.rounds_consumed,
            bitstream_length=bitstream_length,
            composition_method="renyi_dp",
            accountant_state={
                "rdp_budget": accountant.rdp_budget,
                "alpha": accountant.alpha,
                "target_epsilon": accountant.target_epsilon,
                "range_disclosed": accountant.range_disclosed,
                "noise_repeatable": accountant.noise_repeatable,
                "flip_probability": mechanism.flip_probability,
            },
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the certificate as a serialisable dictionary."""
        return {
            "mechanism": self.mechanism,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "rounds": self.rounds,
            "bitstream_length": self.bitstream_length,
            "composition_method": self.composition_method,
            "accountant_state": self.accountant_state,
            "compliant": self.is_compliant,
        }

    @property
    def is_compliant(self) -> bool:
        """Return whether epsilon is within the target and protects everything the clients sent."""
        if any(self.accountant_state.get(k) for k in ("range_disclosed", "noise_repeatable")):
            return False
        return bool(self.epsilon <= self.accountant_state.get("target_epsilon", float("inf")))


# ── Gradient Compression ─────────────────────────────────────────────


def stochastic_quantize(
    gradients: np.ndarray[Any, Any],
    levels: int,
    rng: np.random.Generator,
) -> np.ndarray[Any, Any]:
    """Round each gradient at random to one of its two neighbouring levels, unbiased.

    Parameters
    ----------
    gradients : np.ndarray[Any, Any]
        The gradient, one value for each parameter.
    levels : int
        Number of levels from the smallest to the largest gradient, both included.
    rng : np.random.Generator
        Source of the rounding.

    Returns
    -------
    np.ndarray[Any, Any]
        The levels chosen, in the unit of the gradient. Their expected value is the gradient.

    Raises
    ------
    ValueError
        If there are fewer than two levels.
    """
    if levels < 2:
        raise ValueError(f"levels must be at least 2, the two ends of the range, got {levels}")
    g_min, g_max = gradients.min(), gradients.max()
    span = g_max - g_min
    if span < 1e-12:
        return gradients.copy()
    normalised = (gradients - g_min) / span * (levels - 1)
    lower = np.floor(normalised).astype(np.int32)
    prob = normalised - lower
    upper = lower + (rng.random(len(gradients)) < prob).astype(np.int32)
    upper = np.clip(upper, 0, levels - 1)
    restored: np.ndarray[Any, Any] = upper.astype(np.float64) / (levels - 1) * span + g_min
    return restored


# ── Adaptive Epsilon Scheduling ──────────────────────────────────────


@dataclass
class AdaptiveEpsilonScheduler:
    """Dynamically adjust ε per round based on convergence state."""

    base_epsilon: float = 1.0
    decay_rate: float = 0.95
    min_epsilon: float = 0.1
    current_epsilon: float = 0.0

    def __post_init__(self) -> None:
        """Initialise the current epsilon to the base privacy budget."""
        self.current_epsilon = self.base_epsilon

    def step(self, converging: bool) -> float:
        """Compute ε for the next round.

        If converging: tighten privacy (reduce ε → more noise).
        If diverging: loosen privacy (increase ε → less noise).
        """
        if converging:
            self.current_epsilon = max(
                self.min_epsilon,
                self.current_epsilon * self.decay_rate,
            )
        else:
            self.current_epsilon = min(
                self.base_epsilon,
                self.current_epsilon / self.decay_rate,
            )
        return self.current_epsilon


# ── Byzantine-Robust Aggregation ─────────────────────────────────────


def krum_select(
    client_vectors: List[np.ndarray[Any, Any]],
    num_byzantine: int = 1,
) -> int:
    """Krum selection (Blanchard et al. 2017): the vector closest to most others.

    Parameters
    ----------
    client_vectors : List[np.ndarray[Any, Any]]
        One update for each client.
    num_byzantine : int, default=1
        Number ``f`` of clients that may be malicious.

    Returns
    -------
    int
        Place of the update whose ``n - f - 2`` nearest others are closest to it. The published
        guarantee needs ``n >= 2 f + 3`` clients; with fewer one nearest other decides, and a
        malicious client can win.
    """
    n = len(client_vectors)
    k = n - num_byzantine - 2
    if k < 1:
        k = 1

    scores = []
    for i in range(n):
        dists = []
        for j in range(n):
            if i == j:
                continue
            dists.append(float(np.linalg.norm(client_vectors[i] - client_vectors[j]) ** 2))
        dists.sort()
        scores.append(sum(dists[:k]))

    return int(np.argmin(scores))


def trimmed_mean(
    client_vectors: List[np.ndarray[Any, Any]],
    trim_fraction: float = 0.1,
) -> np.ndarray[Any, Any]:
    """Average each coordinate without its smallest and largest values.

    Parameters
    ----------
    client_vectors : List[np.ndarray[Any, Any]]
        One update for each client.
    trim_fraction : float, default=0.1
        Share of the clients left out at each end, rounded down, but one at least. 0 leaves none
        out and gives the plain mean.

    Returns
    -------
    np.ndarray[Any, Any]
        The mean of what is left. It withstands as many malicious clients as are left out at one
        end. Where nothing is left, as with two clients, it is the plain mean and withstands none.

    Raises
    ------
    ValueError
        If the fraction is not in ``[0, 0.5)``.
    """
    if not 0.0 <= trim_fraction < 0.5:
        raise ValueError(f"trim_fraction must be at least 0 and below 0.5, got {trim_fraction}")
    stacked = np.stack(client_vectors)
    n = stacked.shape[0]
    trim_count = max(1, int(n * trim_fraction)) if trim_fraction > 0 else 0

    sorted_vals = np.sort(stacked, axis=0)
    trimmed = sorted_vals[trim_count : n - trim_count, :]
    if trimmed.shape[0] == 0:
        full_mean: np.ndarray[Any, Any] = np.mean(stacked, axis=0)
        return full_mean
    trimmed_mean: np.ndarray[Any, Any] = np.mean(trimmed, axis=0)
    return trimmed_mean


# ── FedProx Proximal Term ────────────────────────────────────────────


def fedprox_gradient(
    gradients: np.ndarray[Any, Any],
    local_weights: np.ndarray[Any, Any],
    global_weights: np.ndarray[Any, Any],
    mu: float = 0.01,
) -> np.ndarray[Any, Any]:
    """Add FedProx proximal term for non-IID robustness.

    grad_proximal = grad + μ * (w_local - w_global)
    """
    corrected: np.ndarray[Any, Any] = gradients + mu * (local_weights - global_weights)
    return corrected


# ── Momentum / Error Feedback ────────────────────────────────────────


@dataclass
class ErrorFeedback:
    """Error feedback for gradient sparsification.

    Accumulates the residual from sparsification to avoid information
    loss over rounds.
    """

    residual: Optional[np.ndarray[Any, Any]] = None

    def accumulate(self, gradients: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Add residual from previous round."""
        if self.residual is not None:
            compensated: np.ndarray[Any, Any] = gradients + self.residual
            return compensated
        return gradients.copy()

    def update(self, original: np.ndarray[Any, Any], sparse: np.ndarray[Any, Any]) -> None:
        """Store the residual (what was lost to sparsification)."""
        self.residual = original - sparse


# ── Privacy Amplification by Subsampling ─────────────────────────────


def amplified_epsilon(
    base_epsilon: float,
    sampling_rate: float,
) -> float:
    """Compute the epsilon of a mechanism that runs on a secret Poisson sample.

    Parameters
    ----------
    base_epsilon : float
        Epsilon of the mechanism on the sample.
    sampling_rate : float
        Probability with which each participant is in the sample.

    Returns
    -------
    float
        ``log(1 + q (e^ε - 1))`` for the sampling rate ``q``, the bound of Balle et al. (2018).

    Notes
    -----
    The bound needs a sample that stays secret. The aggregator of a :class:`FederatedRound`
    receives the bitstreams of each drawn client and so knows the sample. Its rounds therefore cost
    what their accountant says.
    """
    if sampling_rate >= 1.0:
        return base_epsilon
    if sampling_rate <= 0.0:
        return 0.0
    return math.log(1 + sampling_rate * (math.exp(base_epsilon) - 1))


# ── Audit Log ────────────────────────────────────────────────────────


@dataclass
class AuditEntry:
    """Single audit log entry for one federated round.

    ``refused_clients`` numbers the clients whose bitstreams did not match their commitments. They
    stop a round after it has cost privacy, so such a round has an entry too, without a gradient
    norm because nothing was aggregated.
    """

    round_number: int
    num_active_clients: int
    epsilon_consumed: float
    grad_norm: Optional[float]
    timestamp: float = 0.0
    refused_clients: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Stamp the audit entry with the current wall-clock time."""
        import time

        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class AuditLog:
    """Per-round provenance record for regulatory compliance."""

    entries: List[AuditEntry] = field(default_factory=list)

    def log_round(
        self,
        round_number: int,
        num_active: int,
        epsilon_consumed: float,
        grad_norm: Optional[float],
        refused_clients: Sequence[int] = (),
    ) -> None:
        """Record one federated round in the audit log.

        Parameters
        ----------
        round_number : int
            Number of the round.
        num_active : int
            Number of clients that took part.
        epsilon_consumed : float
            The ε that all rounds together have cost.
        grad_norm : Optional[float]
            Length of the aggregated gradient; None for a round that aggregated nothing.
        refused_clients : Sequence[int], default=()
            Numbers of the clients whose bitstreams did not match their commitments.
        """
        self.entries.append(
            AuditEntry(
                round_number=round_number,
                num_active_clients=num_active,
                epsilon_consumed=epsilon_consumed,
                grad_norm=grad_norm,
                refused_clients=tuple(refused_clients),
            )
        )

    def to_list(self) -> List[Dict[str, Any]]:
        """Return the audit log as a list of serialisable dictionaries."""
        return [
            {
                "round": e.round_number,
                "active_clients": e.num_active_clients,
                "epsilon": e.epsilon_consumed,
                "grad_norm": e.grad_norm,
                "timestamp": e.timestamp,
                "refused_clients": list(e.refused_clients),
            }
            for e in self.entries
        ]

    @property
    def total_rounds(self) -> int:
        """Return the number of logged federated rounds."""
        return len(self.entries)

    @property
    def max_epsilon(self) -> float:
        """Return the maximum epsilon recorded across all rounds."""
        if not self.entries:
            return 0.0
        return max(e.epsilon_consumed for e in self.entries)

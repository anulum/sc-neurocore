# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Small NumPy models after four neural population decoders

"""Small NumPy models that share an idea with four published neural population decoders.

None of them is the model of its paper, and none reaches the accuracy that a paper reports. The
three decoders have fixed random weights and no training, so their output is a random feature map of
the spikes and says nothing about behaviour until a readout is fitted to it. The encoder is trained.

- ``POYODecoder``: spikes as tokens and cross-attention, after Azabou et al. (2023),
  arXiv:2310.16046.
- ``POSSMDecoder``: a recurrent state-space model, after Ryoo et al. (2025), arXiv:2506.05320.
- ``NDT3Decoder``: causal attention over time bins, after Ye et al. (2025),
  doi:10.1101/2025.02.02.634313.
- ``CEBRAEncoder``: a contrastive embedding, after Schneider et al. (2023),
  doi:10.1038/s41586-023-06031-6.

Each class says which parts of the paper it has and which it lacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp, softmax

from sc_neurocore.utils.steps import steps_within


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def tokenise_spikes(
    spike_trains: list[np.ndarray[Any, Any]],
    dt: float = 1.0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Turn spike trains into one token of unit and time per spike.

    This is the token of POYO (Azabou et al. 2023, section 2.1), which POSSM shares.

    Parameters
    ----------
    spike_trains : list[np.ndarray[Any, Any]]
        One train per unit; a sample other than 0 is a spike.
    dt : float, default=1.0
        Time step (ms).

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Unit and time (ms) of each spike, in order of time and then of unit.
    """
    uids: list[int] = []
    times: list[float] = []
    for uid, train in enumerate(spike_trains):
        indices = np.flatnonzero(train)
        for idx in indices:
            uids.append(uid)
            times.append(idx * dt)
    unit_ids = np.array(uids, dtype=np.int64)
    timestamps = np.array(times, dtype=np.float64)
    order = np.argsort(timestamps, kind="stable")
    return unit_ids[order], timestamps[order]


def sinusoidal_position_encode(
    timestamps: np.ndarray[Any, Any],
    d_model: int,
) -> np.ndarray[Any, Any]:
    """Encode times as sines and cosines (Vaswani et al. 2017, arXiv:1706.03762).

    ``PE(t, 2i) = sin(t / 10000^(2i/d))`` and ``PE(t, 2i+1) = cos(t / 10000^(2i/d))``.

    Parameters
    ----------
    timestamps : np.ndarray[Any, Any]
        Times or positions.
    d_model : int
        Length ``d`` of each code.

    Returns
    -------
    np.ndarray[Any, Any]
        One row of length ``d_model`` per time.
    """
    n = len(timestamps)
    pe = np.zeros((n, d_model), dtype=np.float64)
    indices = np.arange(0, d_model, 2, dtype=np.float64)
    divisors = 10000.0 ** (indices / d_model)
    for k, div in enumerate(divisors):
        pe[:, 2 * k] = np.sin(timestamps / div)
        if 2 * k + 1 < d_model:
            pe[:, 2 * k + 1] = np.cos(timestamps / div)
    return pe


def scaled_dot_product_attention(
    queries: np.ndarray[Any, Any],
    keys: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Average values with the weights ``softmax(Q K^T / sqrt(d_k))`` (Vaswani et al. 2017).

    Parameters
    ----------
    queries : np.ndarray[Any, Any]
        Queries, shape ``(n_queries, d_k)``.
    keys : np.ndarray[Any, Any]
        One or more keys, shape ``(n_keys, d_k)``.
    values : np.ndarray[Any, Any]
        One value per key, shape ``(n_keys, d_v)``.

    Returns
    -------
    np.ndarray[Any, Any]
        One row of length ``d_v`` per query.
    """
    d_k = keys.shape[-1]
    scores = queries @ keys.T / np.sqrt(d_k)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True) + 1e-30
    pooled: np.ndarray[Any, Any] = weights @ values
    return pooled


# ---------------------------------------------------------------------------
# After POYO — Azabou et al. (2023), NeurIPS. arXiv:2310.16046
# ---------------------------------------------------------------------------


@dataclass
class POYODecoder:
    """Read a population through cross-attention over spike tokens, with fixed random weights.

    A spike of unit ``u`` at time ``t`` is the vector ``e = U[u] + PE(t)`` with a random row
    ``U[u]`` and the code of :func:`sinusoidal_position_encode`. The latent vectors are
    ``softmax(L E^T / sqrt(d)) E`` for random latent queries ``L``, and a second attention reads
    them with the queries of the caller. A single spike therefore gives ``e`` in every latent row.

    Parts of POYO (Azabou et al. 2023) that are here: one token per spike, one embedding per unit,
    and the two cross-attentions in and out of a small set of latents (equations 1 and 3). Parts
    that are not: learnt weights; the projections of queries, keys and values; the self-attention
    layers between the latents (equation 2); feed-forward blocks and normalisation; rotary time
    codes, which turn queries and keys and leave the time out of the values; times of the latents;
    session embeddings; and the final network that gives the behaviour.

    Attributes
    ----------
    d_model : int, default=64
        Length of tokens and latents.
    n_latents : int, default=32
        Number of latent queries.
    seed : int, default=42
        Seed of the random weights.

    References
    ----------
    Azabou M. et al., "A unified, scalable framework for neural population decoding", NeurIPS 2023,
    arXiv:2310.16046.
    """

    d_model: int = 64
    n_latents: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        """Draw the latent queries from the seed."""
        rng = np.random.default_rng(self.seed)
        self._latent_queries = rng.normal(0.0, 0.02, (self.n_latents, self.d_model))
        self._unit_embeddings: dict[int, np.ndarray[Any, Any]] = {}

    def _unit_embedding(self, unit_id: int) -> np.ndarray[Any, Any]:
        if unit_id not in self._unit_embeddings:
            rng = np.random.default_rng(self.seed + unit_id + 1)
            self._unit_embeddings[unit_id] = rng.normal(0.0, 0.02, self.d_model)
        return self._unit_embeddings[unit_id]

    def encode(
        self,
        spike_trains: list[np.ndarray[Any, Any]],
        dt: float = 1.0,
    ) -> np.ndarray[Any, Any]:
        """Compute the latent vectors of a recording.

        Parameters
        ----------
        spike_trains : list[np.ndarray[Any, Any]]
            One train per unit.
        dt : float, default=1.0
            Time step (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            Latents, shape ``(n_latents, d_model)``; zeros without spikes.
        """
        unit_ids, timestamps = tokenise_spikes(spike_trains, dt)
        if len(unit_ids) == 0:
            return np.zeros((self.n_latents, self.d_model))
        pe = sinusoidal_position_encode(timestamps, self.d_model)
        token_embs = np.array([self._unit_embedding(u) for u in unit_ids])
        kv = token_embs + pe
        return scaled_dot_product_attention(self._latent_queries, kv, kv)

    def decode(
        self,
        latents: np.ndarray[Any, Any],
        output_queries: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Read latents with a second cross-attention.

        Parameters
        ----------
        latents : np.ndarray[Any, Any]
            Output of :meth:`encode`.
        output_queries : np.ndarray[Any, Any]
            Queries, shape ``(n_outputs, d_model)``.

        Returns
        -------
        np.ndarray[Any, Any]
            Weighted means of the latents, shape ``(n_outputs, d_model)``.
        """
        return scaled_dot_product_attention(output_queries, latents, latents)

    def reset(self) -> None:
        """Forget the unit embeddings; the same seed draws them again."""
        self._unit_embeddings.clear()
        rng = np.random.default_rng(self.seed)
        self._latent_queries = rng.normal(0.0, 0.02, (self.n_latents, self.d_model))


# ---------------------------------------------------------------------------
# After POSSM — Ryoo et al. (2025), NeurIPS. arXiv:2506.05320
# ---------------------------------------------------------------------------


@dataclass
class POSSMDecoder:
    """Run a diagonal state-space model over the spikes of a population, with fixed random weights.

    ``h_t = A_bar h_(t-1) + B_bar x_t`` and ``y_t = Re(C h_t) + D x_t``, where ``x_t`` is a fixed
    random projection of the samples of all units at step ``t``. The continuous model has
    ``A_n = -1/2 + i pi n``, the initial values that Gu et al. (2022) call S4D-Lin; ``B``, ``C``
    and ``D`` are random. A step of length ``dt`` holds the input constant:
    ``A_bar = exp(dt A)`` and ``B_bar = (A_bar - 1) / A * B``. With ``dt = 1`` every
    ``A_bar`` is ``exp(-1/2)`` or ``-exp(-1/2)``, so the states only differ through ``B``; shorter
    steps make them oscillate at different rates.

    Parts of POSSM (Ryoo et al. 2025) that are here: a recurrent state-space backbone that uses no
    later sample. Parts that are not: spike tokens and the cross-attention that turns each chunk of
    50 ms into one vector (section 2.2), which this class replaces by the projection; the
    cross-attention from the last hidden states to the behaviour; session embeddings; learnt weights
    and pretraining.

    Attributes
    ----------
    d_model : int, default=64
        Length of the input and output vectors.
    d_state : int, default=32
        Number of complex states.
    dt : float, default=1.0
        Length of one step of :meth:`step`.
    seed : int, default=42
        Seed of the random weights.

    References
    ----------
    Ryoo A. H.-W. et al., "Generalizable, real-time neural decoding with hybrid state-space models",
    NeurIPS 2025, arXiv:2506.05320.
    Gu A. et al., "On the parameterization and initialization of diagonal state space models",
    NeurIPS 2022, arXiv:2206.11893.
    """

    d_model: int = 64
    d_state: int = 32
    dt: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        """Set up the state matrix and draw the other weights from the seed."""
        rng = np.random.default_rng(self.seed)
        self._A = -0.5 + 1j * np.pi * np.arange(self.d_state)
        self._B = rng.normal(0.0, 0.02, (self.d_state, self.d_model)).astype(np.complex128)
        self._C = rng.normal(0.0, 0.02, (self.d_model, self.d_state)).astype(np.complex128)
        self._D = rng.normal(0.0, 0.02, (self.d_model, self.d_model))
        self._h = np.zeros(self.d_state, dtype=np.complex128)

    def discretise(self, step_dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Compute the recurrence of a step with constant input (zero-order hold).

        Parameters
        ----------
        step_dt : float
            Length of the step.

        Returns
        -------
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
            ``A_bar = exp(dt A)``, shape ``(d_state,)``, and ``B_bar = (A_bar - 1) / A * B``, shape
            ``(d_state, d_model)``.
        """
        a_bar = np.exp(step_dt * self._A)
        return a_bar, ((a_bar - 1.0) / self._A)[:, np.newaxis] * self._B

    def _advance(
        self, x: np.ndarray[Any, Any], a_bar: np.ndarray[Any, Any], b_bar: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Take one step of the recurrence and return the output."""
        self._h = a_bar * self._h + b_bar @ x
        readout: np.ndarray[Any, Any] = np.real(self._C @ self._h) + self._D @ x
        return readout

    def step(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Take one step of length ``dt`` and keep the state for the next.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Input vector of length ``d_model``.

        Returns
        -------
        np.ndarray[Any, Any]
            Output vector of length ``d_model``.
        """
        return self._advance(x, *self.discretise(self.dt))

    def encode_causal(
        self,
        spike_trains: list[np.ndarray[Any, Any]],
        dt: float | None = None,
    ) -> np.ndarray[Any, Any]:
        """Run the model over a recording from a state of zero.

        Parameters
        ----------
        spike_trains : list[np.ndarray[Any, Any]]
            One train per unit; shorter ones are filled up with zeros.
        dt : float | None, default=None
            Length of one step; ``None`` takes the value of the decoder.

        Returns
        -------
        np.ndarray[Any, Any]
            One output of length ``d_model`` per time step; a row depends on no later sample.
        """
        self.reset()
        if not spike_trains:
            return np.zeros((0, self.d_model))
        n_steps = max(len(t) for t in spike_trains)
        n_units = len(spike_trains)
        padded = np.zeros((n_units, n_steps), dtype=np.float64)
        for i, train in enumerate(spike_trains):
            padded[i, : len(train)] = train
        rng = np.random.default_rng(self.seed + 9999)
        proj = rng.normal(0.0, 1.0 / np.sqrt(n_units), (self.d_model, n_units))
        a_bar, b_bar = self.discretise(self.dt if dt is None else dt)
        outputs = np.zeros((n_steps, self.d_model))
        for t_idx in range(n_steps):
            outputs[t_idx] = self._advance(proj @ padded[:, t_idx], a_bar, b_bar)
        return outputs

    def reset(self) -> None:
        """Set the hidden state to zero."""
        self._h = np.zeros(self.d_state, dtype=np.complex128)


# ---------------------------------------------------------------------------
# After NDT3 — Ye et al. (2025). bioRxiv:2025.02.02.634313
# ---------------------------------------------------------------------------


@dataclass
class NDT3Decoder:
    """Average binned spike counts over the past with causal attention, with fixed random weights.

    The counts ``c_t`` of all units in bin ``t`` give ``e_t = W c_t + PE(t)``. The output of bin
    ``t`` is ``V sum_s a_ts e_s`` over the bins ``s <= t`` with the weights
    ``a_ts = softmax_s(e_t e_s / sqrt(d))``; ``W`` and ``V`` are random matrices. It is a weighted
    mean of the past and no prediction of the next bin. For a single bin the only weight is 1.

    Parts of NDT3 (Ye et al. 2025) that are here: counts in bins of 20 ms and attention that looks
    at no later bin. Parts that are not: learnt weights and pretraining; the projections of
    queries, keys and values; the stack of transformer layers; tokens of 32 channels each; tokens
    of behaviour, phase and return; rotary time codes; and the readouts that predict the next token
    of counts and of behaviour (section 2.2).

    Attributes
    ----------
    d_model : int, default=64
        Length of the embeddings.
    bin_size_ms : float, default=20.0
        Width of a bin (ms).
    seed : int, default=42
        Seed of the random weights.

    References
    ----------
    Ye J. et al., "A generalist intracortical motor decoder", bioRxiv (2025),
    doi:10.1101/2025.02.02.634313.
    """

    d_model: int = 64
    bin_size_ms: float = 20.0
    seed: int = 42

    def __post_init__(self) -> None:
        """Draw the output matrix from the seed; the embedding waits for the number of units."""
        rng = np.random.default_rng(self.seed)
        self._embed_w: np.ndarray[Any, Any] | None = None
        self._embed_b: np.ndarray[Any, Any] | None = None
        self._output_w = rng.normal(0.0, 0.02, (self.d_model, self.d_model))
        self._output_b = np.zeros(self.d_model)

    def bin_and_embed(
        self,
        spike_trains: list[np.ndarray[Any, Any]],
        dt: float = 1.0,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Count the spikes per bin and embed the counts.

        Parameters
        ----------
        spike_trains : list[np.ndarray[Any, Any]]
            One train per unit.
        dt : float, default=1.0
            Time step (ms).

        Returns
        -------
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
            Counts, shape ``(n_bins, n_units)``, and embeddings, shape ``(n_bins, d_model)``. An
            incomplete last bin is left out.
        """
        if not spike_trains:
            return np.zeros((0, 0)), np.zeros((0, self.d_model))
        n_neurons = len(spike_trains)
        samples_per_bin = max(1, steps_within(self.bin_size_ms, dt))
        n_steps = max(len(t) for t in spike_trains)
        n_bins = n_steps // samples_per_bin
        if n_bins == 0:
            return np.zeros((0, n_neurons)), np.zeros((0, self.d_model))
        binned = np.zeros((n_bins, n_neurons), dtype=np.float64)
        for i, train in enumerate(spike_trains):
            for b in range(n_bins):
                start = b * samples_per_bin
                end = min(start + samples_per_bin, len(train))
                binned[b, i] = train[start:end].sum()
        # Lazy init embedding projection
        if self._embed_w is None or self._embed_w.shape[1] != n_neurons:
            rng = np.random.default_rng(self.seed)
            self._embed_w = rng.normal(
                0.0,
                1.0 / np.sqrt(n_neurons),
                (self.d_model, n_neurons),
            )
            self._embed_b = np.zeros(self.d_model)
        assert self._embed_w is not None and self._embed_b is not None
        embedded = binned @ self._embed_w.T + self._embed_b
        pe = sinusoidal_position_encode(
            np.arange(n_bins, dtype=np.float64),
            self.d_model,
        )
        embedded += pe
        return binned, embedded

    def predict_next(self, embedded: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Average the embeddings of each bin and all earlier ones, and project the mean.

        Parameters
        ----------
        embedded : np.ndarray[Any, Any]
            Embeddings of :meth:`bin_and_embed`.

        Returns
        -------
        np.ndarray[Any, Any]
            One row of length ``d_model`` per bin; despite the name it predicts no bin.
        """
        n = embedded.shape[0]
        if n == 0:
            return np.zeros((0, self.d_model))
        d_k = embedded.shape[-1]
        scores = embedded @ embedded.T / np.sqrt(d_k)
        # Causal mask: positions can only attend to earlier positions
        mask = np.triu(np.full((n, n), -1e9), k=1)
        scores += mask
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True) + 1e-30
        attended = weights @ embedded
        projected: np.ndarray[Any, Any] = attended @ self._output_w.T + self._output_b
        return projected

    def decode(
        self,
        spike_trains: list[np.ndarray[Any, Any]],
        dt: float = 1.0,
    ) -> np.ndarray[Any, Any]:
        """Run :meth:`bin_and_embed` and :meth:`predict_next`.

        Parameters
        ----------
        spike_trains : list[np.ndarray[Any, Any]]
            One train per unit.
        dt : float, default=1.0
            Time step (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            One row of length ``d_model`` per bin.
        """
        _, embedded = self.bin_and_embed(spike_trains, dt)
        return self.predict_next(embedded)


# ---------------------------------------------------------------------------
# After CEBRA — Schneider, Lee & Mathis (2023), Nature 617. arXiv:2204.00673
# ---------------------------------------------------------------------------


@dataclass
class CEBRAEncoder:
    """Learn an embedding in which neighbours in time lie close together.

    A network with one hidden layer, ``z = W2 relu(W1 x + b1) + b2`` divided by its length, is
    trained by gradient descent on the InfoNCE loss (van den Oord et al. 2018, arXiv:1807.03748)

    ``L = -mean_i log(exp(s_ii / tau) / sum_j exp(s_ij / tau))``,

    where ``s_ij`` is the cosine similarity of sample ``i`` and the positive partner of sample
    ``j``. The weights are drawn from ``numpy.random.default_rng(seed)``, first ``W1`` with the
    variance ``2 / d_input`` and then ``W2`` with ``2 / d_hidden``, where
    ``d_hidden = max(d_input, 2 d_output)``; ``b1`` and ``b2`` start at 0.

    Parts of CEBRA (Schneider et al. 2023) that are here: the contrastive loss on normalised
    embeddings and positive pairs at a fixed distance in time. Parts that are not: pairs chosen by
    behaviour; negative samples drawn from the recording, for which the partners of the other
    samples stand in; mini-batches; and the networks of the paper (four layers with GELU, or
    convolutions over 10 or 40 samples). The authors' code also leaves the positive pair out of the
    denominator by default.

    Attributes
    ----------
    d_input : int, default=64
        Number of features of a sample.
    d_output : int, default=8
        Dimension of the embedding.
    temperature : float, default=1.0
        Temperature ``tau`` of the loss, above zero.
    learning_rate : float, default=0.001
        Step of the gradient descent.
    seed : int, default=42
        Seed of the initial weights.

    Raises
    ------
    ValueError
        If the temperature is not above zero.

    References
    ----------
    Schneider S., Lee J. H., Mathis M. W., "Learnable latent embeddings for joint behavioural and
    neural analysis", Nature 617 (2023) 360-368, doi:10.1038/s41586-023-06031-6.
    """

    d_input: int = 64
    d_output: int = 8
    temperature: float = 1.0
    learning_rate: float = 0.001
    seed: int = 42

    def __post_init__(self) -> None:
        """Check the temperature and draw the weights from the seed."""
        if not self.temperature > 0.0:
            raise ValueError(f"temperature must be above zero, got {self.temperature!r}")
        rng = np.random.default_rng(self.seed)
        d_hidden = max(self.d_input, 2 * self.d_output)
        self._w1 = rng.normal(0.0, np.sqrt(2.0 / self.d_input), (d_hidden, self.d_input))
        self._b1 = np.zeros(d_hidden)
        self._w2 = rng.normal(0.0, np.sqrt(2.0 / d_hidden), (self.d_output, d_hidden))
        self._b2 = np.zeros(self.d_output)

    def _forward(self, x: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], ...]:
        """Return the hidden layer, the length of the raw output, and the embedding."""
        hidden = np.maximum(x @ self._w1.T + self._b1, 0.0)
        raw = hidden @ self._w2.T + self._b2
        length = np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-30
        return hidden, length, raw / length

    def encode(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute the embedding of samples.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One sample of length ``d_input``, or one per row.

        Returns
        -------
        np.ndarray[Any, Any]
            Vectors of length 1 with ``d_output`` entries, in the same arrangement.
        """
        return self._forward(x)[2]

    @staticmethod
    def cosine_similarity(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute the cosine of the angle between each row of one array and each row of another.

        Parameters
        ----------
        a : np.ndarray[Any, Any]
            Vectors, shape ``(n, d)``.
        b : np.ndarray[Any, Any]
            Vectors, shape ``(m, d)``.

        Returns
        -------
        np.ndarray[Any, Any]
            Cosines, shape ``(n, m)``; 0 for a vector of zeros.
        """
        a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-30)
        b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-30)
        similarity: np.ndarray[Any, Any] = a_norm @ b_norm.T
        return similarity

    def infonce_loss(
        self,
        anchors: np.ndarray[Any, Any],
        positives: np.ndarray[Any, Any],
    ) -> float:
        """Compute the InfoNCE loss of the class text.

        Parameters
        ----------
        anchors : np.ndarray[Any, Any]
            Samples, shape ``(n, d_input)``.
        positives : np.ndarray[Any, Any]
            Positive partner of each sample; the partners of the others are its negatives.

        Returns
        -------
        float
            Loss of zero or more; ``log(n)`` when all embeddings are equal.
        """
        scores = self.encode(anchors) @ self.encode(positives).T / self.temperature
        return float(np.mean(np.asarray(logsumexp(scores, axis=1)) - np.diag(scores)))

    def _descend(self, anchors: np.ndarray[Any, Any], positives: np.ndarray[Any, Any]) -> None:
        """Take one step against the gradient of the loss."""
        n = anchors.shape[0]
        batches = (anchors, positives)
        (h_a, length_a, z_a), (h_p, length_p, z_p) = (self._forward(x) for x in batches)
        # dL/ds for the scores s, a softmax minus the pairs, and from there back to both embeddings.
        d_scores = (softmax(z_a @ z_p.T / self.temperature, axis=1) - np.eye(n)) / n
        d_a, d_p = d_scores @ z_p / self.temperature, d_scores.T @ z_a / self.temperature

        d_w1, d_b1 = np.zeros_like(self._w1), np.zeros_like(self._b1)
        d_w2, d_b2 = np.zeros_like(self._w2), np.zeros_like(self._b2)
        for x, hidden, length, z, d_z in zip(
            batches, (h_a, h_p), (length_a, length_p), (z_a, z_p), (d_a, d_p), strict=True
        ):
            d_raw = (d_z - z * np.sum(d_z * z, axis=1, keepdims=True)) / length
            d_hidden = (d_raw @ self._w2) * (hidden > 0.0)
            d_w2 += d_raw.T @ hidden
            d_b2 += d_raw.sum(axis=0)
            d_w1 += d_hidden.T @ x
            d_b1 += d_hidden.sum(axis=0)
        self._w1 -= self.learning_rate * d_w1
        self._b1 -= self.learning_rate * d_b1
        self._w2 -= self.learning_rate * d_w2
        self._b2 -= self.learning_rate * d_b2

    def fit(
        self,
        data: np.ndarray[Any, Any],
        n_steps: int = 200,
        time_offset: int = 1,
    ) -> float:
        """Train the encoder on pairs of samples at a fixed distance in time.

        Each step uses all pairs ``(data[t], data[t + time_offset])``.

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            Samples in order of time, shape ``(n_samples, d_input)``.
        n_steps : int, default=200
            Number of gradient steps.
        time_offset : int, default=1
            Distance between the samples of a pair.

        Returns
        -------
        float
            Loss after the last step.

        Raises
        ------
        ValueError
            If the offset is below 1 or leaves fewer than two pairs.
        """
        if time_offset < 1 or data.shape[0] - time_offset < 2:
            raise ValueError(
                "time_offset must be at least 1 and leave two pairs, "
                f"got {time_offset!r} for {data.shape[0]} samples"
            )
        anchors, positives = data[:-time_offset], data[time_offset:]
        for _ in range(n_steps):
            self._descend(anchors, positives)
        return self.infonce_loss(anchors, positives)

    def transform(self, data: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute the embedding of samples; the same as :meth:`encode`.

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            Samples, shape ``(n_samples, d_input)``.

        Returns
        -------
        np.ndarray[Any, Any]
            Embeddings, shape ``(n_samples, d_output)``.
        """
        return self.encode(data)

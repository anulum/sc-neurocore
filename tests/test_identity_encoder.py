# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for text as spike patterns

"""Texts as spike patterns: which words are told apart, how many spikes, and what is refused."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.identity import IdentitySubstrate, TraceEncoder


def _rates(encoder: TraceEncoder, text: str) -> npt.NDArray[np.float64]:
    """Return the firing rate of each neuron over a hundred seconds, in hertz."""
    return np.asarray(encoder.encode(text, duration_ms=100_000).sum(axis=1) / 100.0)


def test_a_pattern_holds_one_row_for_each_neuron_and_repeats() -> None:
    """Zeros and ones; the same text gives the same ones, another seed others."""
    first = TraceEncoder(n_neurons=30, seed=1).encode("A text to encode", 200, 0.002)
    assert first.shape == (30, 100)
    assert set(np.unique(first)) == {0.0, 1.0}
    same = TraceEncoder(n_neurons=30, seed=1).encode("A text to encode", 200, 0.002)
    np.testing.assert_array_equal(first, same)
    other = TraceEncoder(n_neurons=30, seed=2).encode("A text to encode", 200, 0.002)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize(
    ("one", "other"),
    [("method", "model"), ("spike", "spine"), ("čas", "as"), ("Привет", "Пока"), ("脳", "心")],
)
def test_words_are_told_apart_by_all_their_letters(one: str, other: str) -> None:
    """Also those that begin alike and those of other alphabets."""
    encoder = TraceEncoder(n_neurons=100, hash_dims=4096)
    first, second = encoder.encode(one), encoder.encode(other)
    assert first.any()
    assert second.any()
    assert not np.array_equal(first, second)


def test_the_order_and_the_case_of_words_do_not_matter() -> None:
    """A sentence is the set of its words."""
    encoder = TraceEncoder(n_neurons=50)
    np.testing.assert_array_equal(
        encoder.encode("Spikes drive neurons"), encoder.encode("neurons DRIVE spikes, spikes")
    )


def test_sentences_with_common_words_drive_common_neurons() -> None:
    """Four of five words in common give a closer pattern than none."""
    encoder = TraceEncoder(n_neurons=200, hash_dims=4096)
    base = _rates(encoder, "a spike moves the potential")
    close = _rates(encoder, "a spike lowers the potential")
    far = _rates(encoder, "bread needs flour and yeast")
    assert np.corrcoef(base, close)[0, 1] > 0.6
    assert abs(np.corrcoef(base, far)[0, 1]) < 0.3


@pytest.mark.parametrize("neurons", [20, 500])
def test_the_mean_rate_does_not_depend_on_the_number_of_neurons(neurons: int) -> None:
    """A single sentence of twenty different words has the salience 1.5, so 7.5 Hz."""
    text = " ".join(f"word{number}" for number in range(20))
    assert _rates(TraceEncoder(neurons), text).mean() == pytest.approx(7.5, rel=0.05)


def test_the_salience_grows_with_the_words_and_at_the_ends() -> None:
    """One word has a third of the rate of twenty; a middle sentence two thirds of an end."""
    encoder = TraceEncoder(n_neurons=100)
    long = " ".join(f"word{number}" for number in range(20))
    assert _rates(encoder, "word0").mean() == pytest.approx(7.5 * 0.335, rel=0.05)
    pattern = encoder.encode(f"{long}. {long}. {long}.", duration_ms=90_000)
    rates = [part.mean() * 1000.0 for part in np.split(pattern, 3, axis=1)]
    np.testing.assert_allclose(rates, [7.5, 5.0, 7.5], rtol=0.06)


def test_sentences_share_all_steps() -> None:
    """Three sentences in 100 steps get 33, 33 and 34; with one step each they still fit."""
    encoder = TraceEncoder(n_neurons=2000)
    assert encoder.encode("One word. Two words. Three words.", 100)[:, 99].any()
    assert encoder.encode("One word. Two words. Three words.", 3).any(axis=0).all()
    with pytest.raises(ValueError, match="3 sentences do not fit into 2 steps"):
        encoder.encode("One word. Two words. Three words.", 2)


@pytest.mark.parametrize("text", ["", "   ", "?! ..."])
def test_a_text_without_words_gives_no_spike(text: str) -> None:
    """The pattern has its shape all the same."""
    pattern = TraceEncoder(n_neurons=10).encode(text, 50)
    assert pattern.shape == (10, 50)
    assert not pattern.any()


def test_a_key_and_its_value_are_one_sentence() -> None:
    """They last 150 steps."""
    encoder = TraceEncoder(n_neurons=40)
    pattern = encoder.encode_key_value("project", "a spiking network")
    np.testing.assert_array_equal(pattern, encoder.encode("project: a spiking network", 150))


def test_an_experience_can_be_given_more_time() -> None:
    """Two sentences do not fit into one step of the network; in 20 ms they take 20 steps."""
    substrate = IdentitySubstrate(20, 4, 2)
    with pytest.raises(ValueError, match="2 sentences do not fit into 1 steps"):
        substrate.inject_experience("One. Two.", duration_ms=1)
    substrate.inject_experience("One. Two.", duration_ms=20)
    assert len(substrate.spike_history) == 20

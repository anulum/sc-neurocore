# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local guidance from labelled passages

"""Choose a learning directive by comparing a prompt with labelled passages.

Put this directory on the interpreter's search path to use the example with
GOTMBrain. It needs no model server. See the quantum cognition API guide for
the format of the reference texts and the limits of this lexical comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sc_neurocore.quantum_cognition.content_indexer import ContentChunk


@dataclass(frozen=True)
class Endpoint:
    """Read a small set of labelled passages on the first request.

    Parameters
    ----------
    model : str
        Path to a UTF-8 JSON object mapping each label to a reference text.
        Create a new endpoint to read a changed file.
    """

    model: str

    @cached_property
    def passages(self) -> tuple[ContentChunk, ...]:
        """Index one passage per label, keeping the label out of the text.

        Returns
        -------
        tuple of ContentChunk
            The reference passages in file order, with their labels as names.

        Raises
        ------
        OSError
            The file cannot be read.
        ValueError
            The file lacks at least two non-empty pairs of labels and texts.
        """
        from sc_neurocore.quantum_cognition.content_indexer import ContentChunk

        texts = json.loads(Path(self.model).read_text(encoding="utf-8"))
        if not isinstance(texts, dict) or len(texts) < 2:
            raise ValueError("Supply a JSON object with at least two labelled passages")
        passages = []
        for label, text in texts.items():
            if not label.strip() or not isinstance(text, str) or not text.strip():
                raise ValueError("Each label and passage must be non-empty text")
            passages.append(ContentChunk(label, self.model, 0, text, "markdown", 1.0))
        return tuple(passages)


def chat(
    prompt: str,
    *,
    endpoint: Endpoint,
    system: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> str:
    """Return the label of the closest passage by TF-IDF cosine similarity.

    Parameters
    ----------
    prompt : str
        Text to compare against the passages.
    endpoint : Endpoint
        The labelled reference texts.
    system : str or None
        Accepted for compatibility. Only the prompt enters the comparison.
    temperature : float
        Accepted for compatibility. The search does not sample.
    max_tokens : int or None
        A non-positive budget suppresses the reply.

    Returns
    -------
    str
        The first word of the winning label. The reply is empty on a tie
        or if no reference shares a significant term with the prompt.
    """
    from sc_neurocore.quantum_cognition.content_indexer import ContentChunk, embed_tfidf

    if max_tokens is not None and max_tokens <= 0:
        return ""
    passages = endpoint.passages
    query = ContentChunk("query", "", 0, prompt, "markdown", 1.0)
    vectors, _ = embed_tfidf([*passages, query], min_df=1)
    scores = vectors[:-1] @ vectors[-1]
    best = scores.max()
    winners = np.flatnonzero(np.isclose(scores, best, rtol=1e-12, atol=0.0))
    if best <= 0.0 or winners.size != 1:
        return ""
    return passages[int(winners[0])].repo_name.split()[0]

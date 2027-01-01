# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shared Jupyter document construction for Studio exports

"""Construct deterministic Jupyter 4.5 documents for Studio exports."""

from __future__ import annotations

from typing import Any

NOTEBOOK_FORMAT = 4
NOTEBOOK_FORMAT_MINOR = 5


def markdown_cell(text: str) -> dict[str, Any]:
    """Build a Markdown cell from its source text.

    Parameters
    ----------
    text : str
        Source text as stored in the notebook.

    Returns
    -------
    dict[str, Any]
        An unrendered Markdown notebook cell.
    """
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(text: str) -> dict[str, Any]:
    """Build an unexecuted Python cell from its source text.

    Parameters
    ----------
    text : str
        Source text as stored in the notebook.

    Returns
    -------
    dict[str, Any]
        An unexecuted code cell with an empty output list.
    """
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text,
    }


def python_notebook(cells: list[dict[str, Any]], studio_metadata: dict[str, Any]) -> dict[str, Any]:
    """Assemble an nbformat 4.5 document with unique, deterministic cell IDs.

    Parameters
    ----------
    cells : list[dict[str, Any]]
        Ordered cells of the generated document. The same order yields the
        same IDs, including when cells contain identical text.
    studio_metadata : dict[str, Any]
        Provenance carried in the notebook's SC-NeuroCore namespace.

    Returns
    -------
    dict[str, Any]
        A Python notebook ready for JSON serialisation.
    """
    return {
        "nbformat": NOTEBOOK_FORMAT,
        "nbformat_minor": NOTEBOOK_FORMAT_MINOR,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "sc_neurocore": studio_metadata,
        },
        "cells": [{**cell, "id": f"cell-{index}"} for index, cell in enumerate(cells, start=1)],
    }

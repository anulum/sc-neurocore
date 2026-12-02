# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Notebook code-cell comment escaping witnesses

"""Verify that graph labels and identifiers cannot inject Python code into tutorial notebooks.

All checks parse generated code cells with :func:`ast.parse` without executing them.
"""

from __future__ import annotations

import ast
import base64
import dataclasses
import io
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.studio.network_graph import create_population, create_projection
from sc_neurocore.studio.network_graph_spec import resolve_graph
from sc_neurocore.studio.network_notebook import network_notebook
from sc_neurocore.studio.network_nir import nir_file_to_graph


def _small_graph(label: str) -> dict[str, Any]:
    """Return a minimal valid Studio graph with one population bearing ``label``.

    Parameters
    ----------
    label : str
        Population label under test.

    Returns
    -------
    dict of str to Any
        Studio network graph dictionary ready for :func:`resolve_graph`.
    """
    pop = create_population(label=label, count=2, drive={"kind": "constant", "current": 1.0})
    pop["id"] = "pop_a"
    pop2 = create_population(label="target", count=2)
    pop2["id"] = "pop_b"
    proj = create_projection("pop_a", "pop_b", weight=0.5, rule="all_to_all")
    proj["id"] = "proj_ab"
    return {
        "populations": [pop, pop2],
        "projections": [proj],
        "duration": 1.0,
        "dt": 0.5,
    }


def _code_cells(notebook: dict[str, Any]) -> list[str]:
    """Extract all code-cell source strings from a notebook dictionary.

    Parameters
    ----------
    notebook : dict of str to Any
        nbformat 4 notebook returned by :func:`network_notebook`.

    Returns
    -------
    list of str
        Source text of every code cell in order.
    """
    return [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _all_ast_names(code: str) -> set[str]:
    """Collect every identifier referenced or assigned in a Python source cell.

    Parameters
    ----------
    code : str
        Python code-cell source string.

    Returns
    -------
    set of str
        All :class:`ast.Name` identifiers found in the parsed module.
    """
    tree = ast.parse(code)
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


@pytest.mark.parametrize(
    "hostile_label",
    [
        "src\nzq9_injected_marker = 1\n#",
        "src\rzq9_injected_marker = 1\r#",
        "src\r\nzq9_injected_marker = 1\r\n#",
        "src\x0bzq9_injected_marker = 1",
        "src\x0czq9_injected_marker = 1",
        "src\x85zq9_injected_marker = 1",
        "src\u2028zq9_injected_marker = 1",
        "src\u2029zq9_injected_marker = 1",
        "src\x1b[31mzq9_injected_marker",
    ],
    ids=["lf", "cr", "crlf", "vt", "ff", "nel", "ls", "ps", "esc"],
)
def test_population_label_cannot_inject_python_statements_into_notebook(
    hostile_label: str,
) -> None:
    """Line breaks and control characters in a population label never alter notebook AST.

    Parameters
    ----------
    hostile_label : str
        Population label containing a line terminator or control sequence.
    """
    baseline_nb = network_notebook(resolve_graph(_small_graph("src")))
    baseline_cells = _code_cells(baseline_nb)
    baseline_non_check_asts = [ast.dump(ast.parse(cell)) for cell in baseline_cells[:-1]]
    baseline_check_stmts = [type(node).__name__ for node in ast.parse(baseline_cells[-1]).body]

    hostile_nb = network_notebook(resolve_graph(_small_graph(hostile_label)))
    escaped = hostile_label.encode("unicode_escape").decode("ascii")
    assert any(f"# {escaped}: 2 " in cell for cell in _code_cells(hostile_nb))
    hostile_cells = _code_cells(hostile_nb)
    hostile_non_check_asts = [ast.dump(ast.parse(cell)) for cell in hostile_cells[:-1]]
    hostile_check_stmts = [type(node).__name__ for node in ast.parse(hostile_cells[-1]).body]

    assert hostile_non_check_asts == baseline_non_check_asts
    assert hostile_check_stmts == baseline_check_stmts
    for cell in hostile_cells:
        assert "zq9_injected_marker" not in _all_ast_names(cell)
        for forbidden in ("\r", "\x0b", "\x0c", "\x1b", "\x85", "\u2028", "\u2029"):
            assert forbidden not in cell


def test_foreign_nir_node_name_with_newlines_cannot_inject_notebook_code() -> None:
    """A hostile foreign NIR node name imported as a label injects zero Python statements."""
    hostile_name = "a\nzq9_injected_marker = 1\n#"
    lif = {
        "tau": np.full(2, 10.0),
        "r": np.full(2, 1.5),
        "v_leak": np.full(2, 0.0),
        "v_threshold": np.full(2, 1.0),
        "v_reset": np.full(2, 0.0),
    }
    nir_graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            hostile_name: nir.LIF(**lif),
            "fc": nir.Linear(weight=np.full((2, 2), 0.5)),
            "out_lif": nir.LIF(**lif),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[
            ("input", hostile_name),
            (hostile_name, "fc"),
            ("fc", "out_lif"),
            ("out_lif", "output"),
        ],
        type_check=False,
    )
    buffer = io.BytesIO()
    nir.write(buffer, nir_graph)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    imported = nir_file_to_graph(encoded)
    graph = imported["graph"]
    graph["duration"] = 1.0
    graph["dt"] = 0.5
    notebook = network_notebook(resolve_graph(graph))

    for cell in _code_cells(notebook):
        assert "zq9_injected_marker" not in _all_ast_names(cell)


def test_projection_and_population_text_cannot_inject_notebook_code() -> None:
    """Line breaks in a resolved graph's projection and population text never reach notebook code.

    The notebook takes a resolved graph, whose specs are public frozen dataclasses. Each case
    replaces one field after resolution, so the notebook's own comment escaping is what holds:
    the projection identifier, its sign, and a population identifier with the projection
    endpoint that names it.
    """
    spec = resolve_graph(_small_graph("src"))
    (projection,) = spec.projections

    def renamed(old: str, new: str, endpoint: str) -> Any:
        """Rename population ``old`` to ``new`` and point the projection's ``endpoint`` at it."""
        populations = tuple(
            dataclasses.replace(population, id=new) if population.id == old else population
            for population in spec.populations
        )
        moved = (
            dataclasses.replace(projection, source=new)
            if endpoint == "source"
            else dataclasses.replace(projection, target=new)
        )
        return dataclasses.replace(spec, populations=populations, projections=(moved,))

    # An untyped Python caller of the public spec API can pass this sign, because the NeuronType Literal is not checked
    # at run time. The document reader cannot produce it: resolve_graph refuses an unknown neuron_type and derives each
    # projection's sign from its weight. So this case pins network_notebook's escaping for direct API callers; the
    # local value is typed Any because it is not a NeuronType.
    hostile_sign: Any = "excitatory\nzq9_sign = 1\n#"
    cases = {
        "zq9_proj": dataclasses.replace(
            spec, projections=(dataclasses.replace(projection, id="p\nzq9_proj = 1\n#"),)
        ),
        "zq9_sign": dataclasses.replace(
            spec,
            projections=(dataclasses.replace(projection, sign=hostile_sign),),
        ),
        "zq9_src": renamed("pop_a", "pop_a\rzq9_src = 1\r#", "source"),
        "zq9_dst": renamed("pop_b", "pop_b\r\nzq9_dst = 1\r\n#", "target"),
    }
    for marker, hostile in cases.items():
        for cell in _code_cells(network_notebook(hostile)):
            assert marker not in _all_ast_names(cell), marker

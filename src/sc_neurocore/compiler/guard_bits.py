# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Guard-bit auto-computation

"""Guard-bit auto-computation utilities.

Counts the extra bits with which a sum of terms that each fit the word cannot
overflow. Products, quotients and constants outside the word are not looked at;
``prove_no_overflow`` follows them with the bounds of the variables.
"""

from __future__ import annotations

import ast
import math


def _count_additions(expr_str: str) -> int:
    """Count the number of addition/subtraction nodes in an expression AST.

    Parameters
    ----------
    expr_str : str
        A Python-syntax arithmetic expression.

    Returns
    -------
    int
        Number of Add/Sub operations in the AST.
    """
    tree = ast.parse(expr_str, mode="eval")
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            count += 1
    return count


def compute_guard_bits(expr_str: str) -> int:
    """Compute the guard bits of a sum whose terms each fit the word.

    An expression with N additions or subtractions has at most N + 1 terms, and
    ``ceil(log2(N + 1))`` extra bits hold every sum of so many words. The count
    says nothing about a product or a quotient that leaves the word by itself.

    Parameters
    ----------
    expr_str : str
        A Python-syntax ODE right-hand-side expression.

    Returns
    -------
    int
        Guard bits that suffice for the sums (0 if there is no addition).

    Examples
    --------
    >>> compute_guard_bits("a + b")
    1
    >>> compute_guard_bits("a + b + c + d")
    2
    >>> compute_guard_bits("a * b")
    0
    """
    n_adds = _count_additions(expr_str)
    if n_adds == 0:
        return 0
    # N additions can produce up to N+1 terms; guard = ceil(log2(N+1))
    return math.ceil(math.log2(n_adds + 1))


def compute_guard_bits_multi(equations: dict[str, str]) -> dict[str, int]:
    """Compute the guard bits of every equation of a system.

    Parameters
    ----------
    equations : dict[str, str]
        Mapping from variable name to RHS expression string.

    Returns
    -------
    dict[str, int]
        Mapping from variable name to the guard bits of its sums.
    """
    return {var: compute_guard_bits(expr) for var, expr in equations.items()}

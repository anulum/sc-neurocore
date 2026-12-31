# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Random order of the tests of one pytest run

"""Run the tests of one pytest run in a random order that its seed repeats.

A test that passes only after another one hides a fault of either. The plugin mixes the
modules, the classes of a module and the tests of a class. A module and a class stay
together, so a fixture that they share is still made once.

Load it by name, as ``tools/run_full_cov.sh --random-order=SEED`` does:
``pytest -p tools.random_test_order --random-order-seed=7``. The header of the run names the
seed, and the same seed gives the same order.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
import random

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that names the seed.

    Parameters
    ----------
    parser : pytest.Parser
        Parser of the command line.
    """
    parser.addoption(
        "--random-order-seed", type=int, required=True, help="seed of the order of the tests"
    )


def pytest_report_header(config: pytest.Config) -> str:
    """Name the seed, so that the order can be repeated.

    Parameters
    ----------
    config : pytest.Config
        Configuration of the run.

    Returns
    -------
    str
        Line for the header of the run.
    """
    return f"tests in random order: --random-order-seed={config.getoption('random_order_seed')}"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Put the collected tests in their random order.

    pytest arranges them once more afterwards, where parametrised fixtures of a wider scope
    would otherwise be made again for each test.

    Parameters
    ----------
    config : pytest.Config
        Configuration of the run.
    items : list[pytest.Item]
        Collected tests, changed in place.
    """
    items[:] = shuffled(items, config.getoption("random_order_seed"))


def shuffled(items: Iterable[pytest.Item], seed: int) -> list[pytest.Item]:
    """Mix modules, the classes in each and the tests in each.

    Parameters
    ----------
    items : Iterable[pytest.Item]
        Collected tests.
    seed : int
        Seed of the order.

    Returns
    -------
    list[pytest.Item]
        The same tests in their new order.
    """
    generator = random.Random(seed)

    def mixed(
        tests: Iterable[pytest.Item], levels: Sequence[Callable[[pytest.Item], Hashable]]
    ) -> list[pytest.Item]:
        if not levels:
            order = list(tests)
            generator.shuffle(order)
            return order
        groups: dict[Hashable, list[pytest.Item]] = {}
        for test in tests:
            groups.setdefault(levels[0](test), []).append(test)
        parts = list(groups.values())
        generator.shuffle(parts)
        return [test for part in parts for test in mixed(part, levels[1:])]

    return mixed(
        items,
        (lambda test: test.getparent(pytest.Module), lambda test: test.getparent(pytest.Class)),
    )

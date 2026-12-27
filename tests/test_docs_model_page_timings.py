# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The timing tables of the model pages against their records

"""The model pages state the times and ratios of their recorded benchmark runs.

A page names the record its table comes from. Each test reads both and compares
every row, so a new record without a new table, or a table without a record, fails.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "docs" / "api" / "models"
RESULTS = ROOT / "benchmarks" / "results"
SECONDS = {"ms": 1e-3, "µs": 1e-6, "ns": 1e-9}
ROW = re.compile(r"^\| (Python|Rust|Go|Julia|Mojo) \| ([\d.]+) (ms|µs|ns) \| ([\d.]+)× \|$", re.M)

RECORDS = [
    ("golomb_fs", "local_python_2026-06-23_golomb_fs_rk4.json", "backend_summary", 1),
    ("pospischil", "local_python_2026-06-23_pospischil_rk4.json", "backend_summary", 1),
    ("wang_buzsaki", "bench_wang_buzsaki.json", "backends", 1),
    ("hodgkin_huxley", "bench_hodgkin_huxley_mojo.json", "backends", 100),
]


def _recorded_seconds(entry: dict[str, float], steps_per_call: int) -> float:
    """Return the recorded median time of one step.

    Parameters
    ----------
    entry : dict[str, float]
        One backend of the record.
    steps_per_call : int
        Steps of one timed call, for a record that times whole calls.

    Returns
    -------
    float
        Seconds per step.
    """
    if "median_ns_per_step" in entry:
        return entry["median_ns_per_step"] * 1e-9
    return entry["median_call_ms"] * 1e-3 / steps_per_call


@pytest.mark.parametrize(("page", "record", "key", "steps_per_call"), RECORDS)
def test_the_table_of_a_page_repeats_its_record(
    page: str, record: str, key: str, steps_per_call: int
) -> None:
    """Every backend of the record stands in the table with its time and its ratio."""
    text = (PAGES / f"{page}.md").read_text(encoding="utf-8")
    recorded = json.loads((RESULTS / record).read_text(encoding="utf-8"))[key]
    rows = {name.lower(): (value, unit, ratio) for name, value, unit, ratio in ROW.findall(text)}

    assert f"benchmarks/results/{record}" in text
    assert set(rows) == set(recorded)
    python = _recorded_seconds(recorded["python"], steps_per_call)
    for backend, (value, unit, ratio) in rows.items():
        seconds = _recorded_seconds(recorded[backend], steps_per_call)
        assert float(value) * SECONDS[unit] == pytest.approx(seconds, rel=6e-3)
        assert float(ratio) == pytest.approx(python / seconds, rel=6e-3)


RUST_ONLY = [
    ("brainscales_adex", "brainscales_1k_steps", "30.2 µs"),
    ("chay", "chay_1k_steps", "34.2 µs"),
    ("clif", "clif_100k_steps", "270 µs"),
    ("dendrify", "dendrify_1k_steps", "19.8 µs"),
    ("destexhe_thalamic", "destexhe_1k_steps", "527.5 µs"),
    ("e_prop_alif", "eprop_alif_10k_steps", "22.6 µs"),
    ("huber_braun", "huber_braun_1k_steps", "51.3 µs"),
    ("mainen_sejnowski", "mainen_sejnowski_1k_steps", "1.33 ms"),
    ("plant_r15", "plant_r15_1k_steps", "899 µs"),
    ("siegert", "siegert_100k_steps", "46.1 ms"),
    ("stochastic_if", "stochastic_if_10k_steps", "941.1 µs"),
    ("truenorth", "truenorth_100k_steps", "85.5 µs"),
    ("tsodyks_markram", "tsodyks_markram_10k_steps", "80.9 µs"),
    ("wendling", "wendling_100k_steps", "10.9 ms"),
]


@pytest.mark.parametrize(("page", "benchmark", "median"), RUST_ONLY)
def test_a_rust_time_without_a_python_record_names_its_own_record(
    page: str, benchmark: str, median: str
) -> None:
    """The page states the recorded Rust median and no ratio against Python.

    The factor of 1000 on the page of BrainScaleS is the speed of the chip against
    biology and not a ratio of two programs.
    """
    record = "local_i5_11600k_criterion_2026-04-05.json"
    text = (PAGES / f"{page}.md").read_text(encoding="utf-8")
    recorded = json.loads((RESULTS / record).read_text(encoding="utf-8"))["benchmarks"]
    value, unit = median.split()
    nanoseconds = recorded[benchmark]["median_ns"]
    ratios = set(re.findall(r"([\d,]+)× (?:Python )?speedup", text.replace("**", "")))

    assert f"benchmarks/results/{record}" in text
    assert "holds no recorded time of the Python class" in text
    assert f"`{benchmark}`" in text
    assert median in text
    assert float(value) * SECONDS[unit] == pytest.approx(nanoseconds * 1e-9, rel=6e-3)
    assert ratios <= ({"1000"} if page == "brainscales_adex" else set())

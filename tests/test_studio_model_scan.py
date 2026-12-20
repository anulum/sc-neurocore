# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Studio model scan hardening and cache behaviour

"""Hold the Studio model scan to real sweeps of the whole catalogue.

Every scan here simulates every registered model with the real simulator and
classifier; a sweep takes a few seconds. Each test drives its own operating
point, so no scan another test ran can answer for it. The cache is observed
through the public ``should_stop`` callback: a scan served from the cache never
consults it, and a scan that has to run stops before its first model when it
answers yes. No part of Studio is replaced.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, cast

import pytest

from sc_neurocore.studio.model_scan import (
    STUDIO_MODEL_SCAN_SCHEMA_VERSION,
    ModelScanEntry,
    scan_all_models,
)
from sc_neurocore.studio.models import list_models
from sc_neurocore.studio.platform import StudioJobCancelled

Entry = dict[str, object]

#: Operating points no other test in the suite scans.
_SWEEP_CURRENT = 10.25
_CACHE_CURRENT = 10.375
_OTHER_CURRENT = 10.5
_CANCEL_CURRENT = 10.625
_DURATION = 100.0


def _always() -> bool:
    """Ask a scan to stop before every model."""
    return True


def _models(scan: dict[str, object]) -> list[Entry]:
    """Return the per-model entries of a scan."""
    return cast(list[Entry], scan["models"])


def _metadata(scan: dict[str, object]) -> Entry:
    """Return the manifest of a scan."""
    return cast(Entry, scan["scan_metadata"])


def _by_name(scan: dict[str, object]) -> dict[str, Entry]:
    """Index the entries of a scan by model name."""
    return {str(entry["name"]): entry for entry in _models(scan)}


@pytest.fixture(scope="module")
def sweep() -> dict[str, object]:
    """Scan the whole catalogue once at an operating point of its own."""
    return cast(dict[str, object], scan_all_models(current=_SWEEP_CURRENT, duration=_DURATION))


def test_a_scan_classifies_every_registered_model(sweep: dict[str, object]) -> None:
    """List every catalogue model once and count each pattern it found."""
    names = [str(model["name"]) for model in list_models()]
    entries = _models(sweep)
    metadata = _metadata(sweep)

    assert sweep["schema_version"] == STUDIO_MODEL_SCAN_SCHEMA_VERSION
    assert sorted(str(entry["name"]) for entry in entries) == sorted(names)
    assert metadata["model_count"] == len(names)
    assert metadata["status"] == "completed"
    assert metadata["evidence_classification"] == "analysis"
    assert (metadata["current"], metadata["duration"]) == (_SWEEP_CURRENT, _DURATION)
    assert metadata["pattern_counts"] == dict(Counter(str(entry["pattern"]) for entry in entries))
    assert _by_name(sweep)["ThetaNeuron"]["pattern"] != "error"


def test_every_scan_entry_is_a_mapping_counted_under_its_text_pattern(
    sweep: dict[str, object],
) -> None:
    """Count every entry of a whole-catalogue scan under the text pattern it carries.

    The manifest builder skips an entry that is not a mapping and counts only a text
    pattern; both guards carry owner-licensed pragmas, because the scan builds each entry
    as a mapping with a text pattern. A scan whose counts left any entry out fails here.
    """
    entries = _models(sweep)
    pattern_counts = cast(dict[str, int], _metadata(sweep)["pattern_counts"])

    assert all(isinstance(entry, dict) for entry in entries)
    assert all(isinstance(entry["pattern"], str) for entry in entries)
    assert sum(pattern_counts.values()) == len(entries) == _metadata(sweep)["model_count"]


def test_an_entry_is_an_error_exactly_when_its_pattern_is_error(sweep: dict[str, object]) -> None:
    """Rebuild every scanned entry and find it an error exactly when the scan recorded one.

    Each public entry is rebuilt as the scan's own entry type; its public form is the entry
    the scan returned, and ``is_error`` holds for the failed models only.
    """
    entries = _models(sweep)
    rebuilt = [ModelScanEntry(**cast(dict[str, Any], entry)) for entry in entries]

    assert [entry.to_public_dict() for entry in rebuilt] == entries
    assert [entry.is_error for entry in rebuilt] == [
        entry["pattern"] == "error" for entry in entries
    ]
    assert any(entry.is_error for entry in rebuilt)
    assert not all(entry.is_error for entry in rebuilt)


def test_a_model_that_cannot_be_driven_is_recorded_not_fatal(sweep: dict[str, object]) -> None:
    """Record each undriveable model as an error entry and finish the rest of the sweep.

    ``DendriticNMDANeuron`` needs a synaptic glutamate input its ``step`` cannot
    get from a constant current; the run contract refuses it before any step.
    Every failed model is named in the manifest with its type and message.
    """
    entries = _models(sweep)
    metadata = _metadata(sweep)
    failed = [entry for entry in entries if entry["pattern"] == "error"]
    dendritic = _by_name(sweep)["DendriticNMDANeuron"]

    assert dendritic["pattern"] == "error"
    assert dendritic["error_type"] == "ModelInputError"
    assert "glutamate" in str(dendritic["description"])
    assert failed and len(failed) < len(entries)
    assert metadata["error_count"] == len(failed)
    assert metadata["failed_models"] == [
        {
            "category": entry["category"],
            "error_message": entry["description"],
            "error_type": entry["error_type"],
            "name": entry["name"],
        }
        for entry in failed
    ]
    assert all(entry["spike_count"] == 0 and entry["rate_hz"] == 0.0 for entry in failed)


def test_a_repeated_scan_of_one_operating_point_is_served_from_its_cache() -> None:
    """Answer the same operating point again without running the sweep a second time."""
    first = scan_all_models(current=_CACHE_CURRENT, duration=_DURATION)

    again = scan_all_models(current=_CACHE_CURRENT, duration=_DURATION, should_stop=_always)

    assert again == first


def test_another_operating_point_is_never_served_from_that_cache(
    sweep: dict[str, object],
) -> None:
    """Run a new sweep for a different current instead of reusing another's evidence."""
    del sweep

    with pytest.raises(StudioJobCancelled, match=r"after 0 of \d+ models"):
        scan_all_models(current=_OTHER_CURRENT, duration=_DURATION, should_stop=_always)


def test_a_cancelled_scan_caches_nothing() -> None:
    """Stop part-way through, then find that no partial sweep was kept as a scan."""
    asked = 0

    def after_three() -> bool:
        nonlocal asked
        asked += 1
        return asked > 3

    with pytest.raises(StudioJobCancelled, match=r"after 3 of \d+ models"):
        scan_all_models(current=_CANCEL_CURRENT, duration=_DURATION, should_stop=after_three)
    with pytest.raises(StudioJobCancelled, match=r"after 0 of \d+ models"):
        scan_all_models(current=_CANCEL_CURRENT, duration=_DURATION, should_stop=_always)

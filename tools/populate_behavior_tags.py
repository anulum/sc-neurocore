#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — model descriptor behaviour tag population tool

"""Populate the measured behaviour facet of the model descriptors.

Runs the behaviour probe, writes the recorded evidence manifest and injects the
measured ``behavior_tags`` of each model into its committed descriptor. The
descriptor corpus is then rendered again so that the drift gate stays satisfied.
The probe simulates every model twice per current; the processes that this one
may use share the models. A change of one model needs only that model measured
again. The recorded digests name the runs of the host that wrote them: the last
digits of a trajectory depend on its mathematics library, so ``--check`` compares
what was derived from the runs and not the digests.

Usage::

    python tools/populate_behavior_tags.py             # probe, write tags and manifest
    python tools/populate_behavior_tags.py --check     # probe and compare, do not write
    python tools/populate_behavior_tags.py --models ThetaNeuron --check
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tomli_w

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO_ROOT), str(_REPO_ROOT / "src")]

from sc_neurocore.neurons.behavior_taxonomy import validate_behavior_tags
from sc_neurocore.neurons.model_catalogue import (
    descriptor_path,
    load_descriptor_payload,
)
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio.behavior_probe import (
    BEHAVIOR_EVIDENCE_PATH,
    behavior_tags_for,
    load_behavior_evidence,
    probe_all_models,
    renew_behavior_evidence,
)
from tools.generate_model_descriptors import write_corpus
from tools.host_limits import this_host

#: The fields of a recorded entry that hold on every host.
_HOST_INDEPENDENT = ("behavior_tags", "drivable", "stochastic")


def _inject_tags(manifest: Mapping[str, Any]) -> int:
    """Write each model's recorded tags into its committed descriptor.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        The recorded behaviour of the whole catalogue.

    Returns
    -------
    int
        How many descriptors got another tag set.
    """
    changed = 0
    for name in sorted(MODEL_MODULES):
        payload = load_descriptor_payload(name)
        if payload is None:
            continue
        tags = list(validate_behavior_tags(behavior_tags_for(name, manifest)))
        metadata = payload.setdefault("metadata", {})
        if metadata.get("behavior_tags") == tags:
            continue
        metadata["behavior_tags"] = tags
        descriptor_path(name).write_text(tomli_w.dumps(payload), encoding="utf-8")
        changed += 1
    return changed


def populate(names: Sequence[str] | None = None, *, jobs: int = 1) -> tuple[int, int]:
    """Probe models, write the manifest and inject the tags.

    Parameters
    ----------
    names : Sequence[str] | None, default=None
        The models to measure; the recorded entries of the others stay, unless a model left
        the catalogue. The whole catalogue when left out.
    jobs : int, default=1
        How many processes share the models.

    Returns
    -------
    tuple[int, int]
        How many descriptors got another tag set, and how many were rendered again.
    """
    manifest = probe_all_models(names=names, jobs=jobs)
    if names is not None:
        recorded = load_behavior_evidence()
        recorded["models"] = {n: e for n, e in recorded["models"].items() if n in MODEL_MODULES}
        manifest = renew_behavior_evidence(recorded, manifest)
    BEHAVIOR_EVIDENCE_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    changed = _inject_tags(manifest)
    return changed, write_corpus()


def check(names: Sequence[str] | None = None, *, jobs: int = 1) -> list[str]:
    """Probe models again and compare what is committed with the measurement.

    Parameters
    ----------
    names : Sequence[str] | None, default=None
        The models to measure; the whole catalogue when left out.
    jobs : int, default=1
        How many processes share the models.

    Returns
    -------
    list[str]
        One line for each model whose descriptor or recorded entry differs, and for each
        recorded entry whose model is not in the catalogue. Another digest is no difference.
    """
    recorded = load_behavior_evidence()["models"]
    measured = probe_all_models(names=names, jobs=jobs)["models"]
    assert isinstance(measured, dict)
    problems = [
        f"{name}: recorded, but not in the catalogue"
        for name in sorted(recorded.keys() - MODEL_MODULES.keys())
    ]
    for name, entry in sorted(measured.items()):
        assert isinstance(entry, dict)
        tags = list(behavior_tags_for(name, {"models": measured}))
        committed = (load_descriptor_payload(name) or {}).get("metadata", {}).get("behavior_tags")
        if committed != tags:
            problems.append(f"{name}: committed {committed} != measured {tags}")
        elif any(recorded.get(name, {}).get(field) != entry[field] for field in _HOST_INDEPENDENT):
            problems.append(
                f"{name}: the descriptor holds, the recorded measurement is another one"
            )
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The arguments; those of the process when left out.

    Returns
    -------
    int
        0 when the tags were written or hold, 1 when ``--check`` finds a difference.
    """
    parser = argparse.ArgumentParser(description="Populate the measured behaviour facet.")
    parser.add_argument(
        "--check", action="store_true", help="probe again and compare instead of writing"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_MODULES),
        metavar="MODEL",
        help="measure only these models (default: the whole catalogue)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=this_host().processors,
        help="processes that share the models (default: the processors this one may use)",
    )
    args = parser.parse_args(argv)
    count = len(args.models or MODEL_MODULES)
    if args.check:
        problems = check(args.models, jobs=args.jobs)
        if problems:
            print(f"behaviour out of step with the models ({len(problems)}):")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print(f"behaviour in step with the models ({count} measured)")
        return 0
    changed, rendered = populate(args.models, jobs=args.jobs)
    print(
        f"measured {count} model(s); changed {changed} tag set(s); rendered {rendered} "
        f"descriptor(s) again; manifest at {BEHAVIOR_EVIDENCE_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

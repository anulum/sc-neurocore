#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — model descriptor corpus generator

"""Generate and maintain the on-disk model descriptor corpus.

For every registered neuron model this writes a curatable v2 descriptor TOML to
``neurons/model_descriptors/<ClassName>.toml``. Structural fields (parameters,
defaults, state, timestep) are read from the model code; any curation already on
disk (units, ranges, meaning, taxonomy, provenance, backends, reproducibility,
notes) is preserved by merging. Re-running is therefore idempotent and safe over
curated descriptors.

Usage::

    python tools/generate_model_descriptors.py            # write/refresh corpus
    python tools/generate_model_descriptors.py --check    # CI: fail on drift

``--check`` regenerates each descriptor in memory, merges committed curation, and
fails when the serialized result differs from the committed file — so the corpus
can never silently drift from the model code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tomli_w

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from sc_neurocore.neurons.descriptor_generator import (
    generate_descriptor_payload,
    merge_descriptor_payloads,
)
from sc_neurocore.neurons.model_catalogue import (
    DESCRIPTOR_DIR,
    descriptor_path,
    load_descriptor_payload,
)
from sc_neurocore.neurons.model_taxonomy import canonical_model_name
from sc_neurocore.neurons.models import _CLASS_TO_MODULE
from tools.header_year import settled_text, write_settled


# The SPDX provenance header every committed descriptor carries (uniform across the
# corpus). Emitting it keeps regenerated files SPDX-compliant and makes ``--check``
# meaningful — without it every committed descriptor read as "out of sync" purely because
# the generator dropped the header, masking genuine body drift.
_DESCRIPTOR_HEADER = (
    "# SPDX-License-Identifier: AGPL-3.0-or-later\n"
    "# Commercial license available\n"
    "# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.\n"
    "# © Code 2020–2026 Miroslav Šotek. All rights reserved.\n"
    "# ORCID: 0009-0009-3560-0851\n"
    "# Contact: www.anulum.li | protoscience@anulum.li\n"
    "# SC-NeuroCore — Source/config provenance header\n\n"
)


def rendered_descriptor(class_name: str) -> str:
    """Return the serialised descriptor TOML of a model, merged with its curation, with the header.

    Parameters
    ----------
    class_name : str
        The model class in the catalogue.

    Returns
    -------
    str
        The text of the descriptor file. The end year of its header is the first one in use.
    """
    regenerated = generate_descriptor_payload(class_name)
    committed = load_descriptor_payload(class_name)
    payload = (
        merge_descriptor_payloads(committed, regenerated) if committed is not None else regenerated
    )
    return _DESCRIPTOR_HEADER + tomli_w.dumps(payload)


def descriptor_identities() -> tuple[str, ...]:
    """Return unique catalogue identities, excluding compatibility aliases.

    Alias classes resolve to their canonical descriptor in ``descriptor_path``.
    Rendering an alias after its canonical class would overwrite that shared file
    with alias metadata and make the generator permanently non-idempotent.
    """
    return tuple(
        class_name
        for class_name in sorted(_CLASS_TO_MODULE)
        if canonical_model_name(class_name) == class_name
    )


def write_corpus(directory: Path = DESCRIPTOR_DIR) -> int:
    """Write or refresh every descriptor.

    Parameters
    ----------
    directory : Path, default=DESCRIPTOR_DIR
        Folder of the descriptor files.

    Returns
    -------
    int
        How many files were written. A current file is left alone.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written = 0
    for class_name in descriptor_identities():
        path = directory / descriptor_path(class_name).name
        written += write_settled(path, rendered_descriptor(class_name))
    return written


def check_corpus(directory: Path = DESCRIPTOR_DIR) -> list[str]:
    """Return descriptors that are missing or out of sync with the code.

    Parameters
    ----------
    directory : Path, default=DESCRIPTOR_DIR
        Folder of the descriptor files.

    Returns
    -------
    list[str]
        One sentence for each such descriptor, in the order of the class names.
    """
    problems: list[str] = []
    for class_name in descriptor_identities():
        path = directory / descriptor_path(class_name).name
        if not path.is_file():
            problems.append(f"missing descriptor: {class_name}")
            continue
        if path.read_text(encoding="utf-8") != settled_text(rendered_descriptor(class_name), path):
            problems.append(f"out-of-sync descriptor: {class_name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Write the corpus, or compare it with the model code.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Command-line arguments; those of the process without it.

    Returns
    -------
    int
        1 when ``--check`` finds a descriptor missing or out of step, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Generate the model descriptor corpus.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed corpus matches the model code instead of writing",
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_corpus()
        if problems:
            print(f"descriptor corpus is out of sync ({len(problems)}):")
            for problem in problems[:50]:
                print(f"  {problem}")
            return 1
        print(f"descriptor corpus is in sync ({len(descriptor_identities())} identities)")
        return 0
    written = write_corpus()
    print(f"wrote {written} descriptor(s) to {DESCRIPTOR_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

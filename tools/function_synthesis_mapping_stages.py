# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Complete adjacent primitive-mapping stages

"""Compose complete primitive mappings through one unchanged intermediate module."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.function_synthesis_dsp_proof import prove_primitive_residual, read_primitive_residual
from tools.function_synthesis_netlist import Netlist
from tools.function_synthesis_toolchain import SynthesisToolchain


def prove_mapping_stages(
    post: Path,
    intermediate: Path,
    physical: Path,
    input_widths: Mapping[str, int],
    output_width: int,
    tools: SynthesisToolchain,
    directory: Path,
    *,
    timeout: float,
) -> None:
    """Prove both complete mappings against the same retained intermediate graph.

    Parameters
    ----------
    post : Path
        Checkpoint after the DSP mapping.
    intermediate : Path
        Generic checkpoint before the mapping to lookup tables.
    physical : Path
        Unchanged physical checkpoint.
    input_widths : Mapping[str, int]
        Every independent original argument and its complete width.
    output_width : int
        Complete original result width.
    tools : SynthesisToolchain
        Existing inspected native profile with the caller's inherited deadline.
    directory : Path
        Existing composition directory; both component directories must be new.
    timeout : float
        Native command allowance, clamped by each component to ninety seconds.

    Notes
    -----
    Each component proves its entire original function by primitive induction.
    Both workers use the same immutable intermediate checkpoint and inherited
    deadline. Their native files are written to separate directories.

    A called function raises ``OSError`` or ``ValueError`` for altered primitives, observed
    unmatched cells, incomplete ports or any unproved component. Actual acquisitions remain for
    diagnosis.

    A called function raises ``SynthesisToolError`` if a native export or complete equivalence query
    fails or times out.
    """
    with ThreadPoolExecutor(max_workers=2) as workers:
        proofs = [
            workers.submit(
                prove_primitive_residual,
                source,
                target,
                input_widths,
                output_width,
                tools,
                directory / name,
                timeout=timeout,
            )
            for source, target, name in (
                (post, intermediate, "word-mapping-proof"),
                (intermediate, physical, "primitive-proof"),
            )
        ]
        for proof in proofs:
            proof.result()


def read_mapping_stages(
    post: Netlist,
    intermediate: Netlist,
    physical: Netlist,
    input_widths: Mapping[str, int],
    output_width: int,
    tools: SynthesisToolchain,
    directory: Path,
) -> dict[str, object]:
    """Reconstruct both source cuts and validate every retained native component.

    Parameters
    ----------
    post : Netlist
        Checkpoint after the DSP mapping.
    intermediate : Netlist
        Checkpoint at which the first proof ends and the second one starts.
    physical : Netlist
        Unchanged physical checkpoint.
    input_widths : Mapping[str, int]
        Every independent original argument and its complete width.
    output_width : int
        Complete original result width.
    tools : SynthesisToolchain
        Inspected existing executables and qualified technology-library hashes.
    directory : Path
        Completed composition artifacts; this reader never writes or reruns tools.

    Returns
    -------
    dict[str, object]
        Both complete primitive domains and their qualified native engines.

    Notes
    -----
    A called function raises ``OSError`` or ``ValueError`` for altered intermediate functions,
    missing source edges, changed cuts, source flows or native evidence without a complete positive
    verdict.
    """
    return {
        key: read_primitive_residual(
            source, target, input_widths, output_width, tools, directory / name
        )
        for source, target, name, key in (
            (post, intermediate, "word-mapping-proof", "pre_mapping_primitives"),
            (intermediate, physical, "primitive-proof", "primitives"),
        )
    }

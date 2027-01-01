# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio federation vertical

"""Publish Studio capabilities and evidence to the Hub.

This package builds schema-A manifests and schema-B evidence bundles.
The local FastAPI app lives in ``sc_neurocore.studio``. Install the
``federation`` extra to use the Hub contract and :mod:`~scpn_studio_platform.seal`.
It requires ``scpn-studio-platform>=0.11.3,<0.13``. Without the SDK,
importing the federation package raises ``ModuleNotFoundError``.

Example
-------
>>> from sc_neurocore.federation import build_manifest, fpga_deployment_evidence
>>> manifest = build_manifest()
>>> manifest.studio
'sc-neurocore'
"""

from __future__ import annotations

from .attestation import (
    FpgaArtifact,
    attest_fpga_deployment,
    regrade_fpga,
    regrade_sc_inference,
    seal_sc_inference,
    verify_envelope,
)
from .evidence import (
    FpgaDeploymentResult,
    ScInferenceResult,
    fpga_deployment_evidence,
    sc_inference_evidence,
)
from .manifest import (
    PLATFORM_SDK_RANGE,
    PROTOCOL_VERSION,
    STUDIO_VERSION,
    build_manifest,
    declared_surface,
)
from .verbs import (
    NEUROCORE_VERBS,
    STUDIO_ID,
    core_verbs,
    domain_verbs,
    evidence_schemas,
)

__all__ = [
    "NEUROCORE_VERBS",
    "PLATFORM_SDK_RANGE",
    "PROTOCOL_VERSION",
    "STUDIO_ID",
    "STUDIO_VERSION",
    "FpgaArtifact",
    "FpgaDeploymentResult",
    "ScInferenceResult",
    "attest_fpga_deployment",
    "build_manifest",
    "core_verbs",
    "declared_surface",
    "domain_verbs",
    "evidence_schemas",
    "fpga_deployment_evidence",
    "regrade_fpga",
    "regrade_sc_inference",
    "sc_inference_evidence",
    "seal_sc_inference",
    "verify_envelope",
]

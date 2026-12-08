# NOTICE — Licensing & Commercial Use

© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
Contact: www.anulum.li | protoscience@anulum.li

## Dual Licensing

SC-NeuroCore is available under two license options:

### Open Source — AGPL-3.0-or-later

The full source code is licensed under the
[GNU Affero General Public License v3.0](LICENSE). Under AGPL-3.0:

- You may use, modify, and distribute SC-NeuroCore freely.
- If you run a modified version as a network service, you must make
  your source code available to users of that service.
- All derivative works must also be licensed under AGPL-3.0.

### Commercial License

A proprietary license is available for organisations that:

- Cannot comply with AGPL-3.0 copyleft requirements
- Need to embed SC-NeuroCore in closed-source products
- Require SLA-backed support, indemnification, or custom builds

Contact [protoscience@anulum.li](mailto:protoscience@anulum.li) for terms.

## AGPL-3.0 Boundary Clarification

| Use Case | License Required |
|----------|-----------------|
| Academic research with published results | AGPL-3.0 (free) |
| Internal simulation not exposed as a service | AGPL-3.0 (free) |
| SaaS / cloud service using SC-NeuroCore | AGPL-3.0 (must release source) **or** Commercial |
| Embedded in closed-source product | Commercial |
| FPGA bitstreams generated from HDL templates | Commercial (HDL templates are AGPL-covered) |

## Development Statement

This project is developed using the owner's in-house agentic engineering system
AGENTIC-COORDINATION-ASSURANCE-AND-CONTINUITY-SYSTEMS under the owner's full
accountability. Verified engineering controls include deterministic static
analysis and verification gates and REUSE 3.3 provenance headers.
All changes are reviewed, tested and verified before they land.

## Third-Party Components

| Component | License | Location |
|-----------|---------|----------|
| NumPy | BSD-3-Clause | runtime dependency |
| SciPy | BSD-3-Clause | runtime dependency |
| Numba | BSD-2-Clause | runtime dependency |
| Matplotlib | PSF-based | runtime dependency |
| PyO3 | MIT/Apache-2.0 | Rust engine binding |

See `sbom.json` (attached to each GitHub Release) for the full software
bill of materials.

## Text and data mining reservation

The rightsholder, Miroslav Šotek (ANULUM), expressly reserves the use of the
works in this repository for text and data mining, including the collection of
this content for, and its use in, training, fine-tuning or evaluating machine
learning and artificial intelligence models, in accordance with Article 4(3) of
Directive (EU) 2019/790 and the national provisions transposing it.

No permission for such use has been granted beyond what the licence in
`LICENSE` grants. This reservation does not change that licence: uses the
licence permits remain permitted on its terms, including its attribution and
share-alike conditions.

Reservation made on 2026-10-19. Requests for permission: contact the
rightsholder through the contact listed in this repository.

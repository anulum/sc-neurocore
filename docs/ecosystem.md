<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Group and project map -->

# Group and Project Map

## What this programme is for

This programme connects models of spiking neurons, circuit design and hardware
testing so teams can carry a design from an experiment to a result they can
check and reproduce. It serves researchers, software and circuit engineers,
measurement teams and collaborators assessing the work. SC-NeuroCore is the
existing software workbench; the smaller components, general circuit platform
and manufacturing integrations are at the stages shown below.


_Last reviewed: 2026-12-02. Status describes the documented delivery boundary,
not blanket qualification of every model, backend or physical target._

<div class="grid cards" markdown="1">

- **Use the workbench today**

    Start with [installation profiles](guides/install_profiles.md) and
    [getting started](guides/getting-started.md). The experimental visual
    interface has its own [Studio manual](studio/manual/index.md).

- **Find your team's entry point**

    Browse [disciplines and interfaces](#where-your-team-fits) or the
    [partner entry map](#partner-entry-map). Teams can contribute an adapter,
    a domain method, a design, a reference or a measurement capability.

- **Understand the architecture**

    Follow the [project catalogue](#programme-overview),
    [processes](#processes-and-interfaces),
    [target state](#where-the-programme-is-heading) and
    [transition roadmap](#neuromorphic-transition-roadmap).

- **Read the evidence boundary**

    [Architecture and delivery](#how-to-read-status) are distinct.
    [Current project status](#what-exists-today) and
    [testable target capabilities](#what-the-system-must-be-able-to-prove)
    separate landed workbench capabilities, staged work, scaffolds and open proofs.

</div>

<div class="admonition info" markdown="1">
<p class="admonition-title"><strong>Documented architecture, explicit delivery</strong></p>

Project summaries below describe their responsibility and main inputs and
outputs. They are architectural interfaces, rather than released API names
or a claim that every planned operation is implemented.

</div>

**SC-NeuroCore will remain a public, open-source development workbench** for the
**SC Neuromorphic Computing Systems** group. The group is building a connected
engineering workflow: develop models, compare their behaviour, implement them
on a selected target and trace measured results back to the original design.
The intended scope extends from neuromorphic software to general circuit
engineering and planned laboratory, manufacturing and equipment integration.

The programme has four connected parts. Each retains its own engineering
semantics, implementation status and evidence requirements.

| Programme line | Purpose and relationship |
| --- | --- |
| Neuromorphic workbench and components | The existing workbench (v4.2.0 released; v4.3.0 hardening active on `main`) brings simulation, learning, analysis, acceleration, compilation, neural codecs and experimental Studio workflows together. Thirteen SC-NC repositories, published as scaffolds, are the planned extractions that would give these responsibilities focused releases and versioned interfaces. |
| Evidence and measurement | LOOP-TIMING-WITNESS (v0.4.0 in simulation) and 25 supporting tools, each a public repository, cover timing, data quality, numerical conformance, provenance, benchmarking, deployment and assurance. EVIDENCE-MANIFEST-TOOLKIT (`0.0.0.dev0`) provides an offline Python evidence runtime and 17 packaged schemas under development; SPIKE-LOG (`0.0.0.dev0`) adds admitted recording and slice commands to its versioned wire schema, and four data/divergence tools host versioned wire schemas and bounded offline validators. Shared records connect a claim to its actual source; they do not replace the domain or instrument checks. |
| General circuit engineering | Eighteen adopted destinations, each a public repository, describe a platform for analogue, digital and mixed-signal designs, with specialist physical domains and technologies. CIRCUIT-CORE (10 wire schemas), CIRCUIT-FLOW (3 wire schemas) and CIRCUIT-TECHNOLOGY (4 wire schemas) host offline-validated contract schemas bound to the shared manifest spine; the other 15 destinations remain scaffolds without domain runtimes. Neuromorphic designs would be one application; the platform would also serve non-neural circuits. |
| Laboratory and production integration | Planned manufacturing, laboratory and equipment paths would connect design identities, approved processes, materials, equipment providers and measured hardware. Design and simulation remain usable without them. Local controllers and manufacturing authorities retain their operational responsibilities. |

The split architecture is prepared, and every destination and tool on this page has a public
repository. The current integrated package retains
its documented maturity; component releases and migration guides will accompany
the transition. General circuit and manufacturing capabilities described here
remain planned: a scaffold repository holds validation tooling and documentation,
not the capability. See the repository releases for the current package version.

## How to read status

| Label | Meaning on this page |
| --- | --- |
| **Existing** | A current repository and usable package surface with its own documented maturity and supported workflows. |
| **Scaffold** | A public repository with its validation infrastructure exists; an installed domain runtime or released service is not established. |
| **Architecture stage** | Owned contracts and architecture-stage software or validation tooling exist; implementation and qualification remain scoped to their actual evidence. |
| **Architecture documented** | An owned written design and main interfaces exist. Implementation, independent qualification and release are separate milestones. |
| **Planned** | An adopted destination or extraction boundary; a separately released implementation is not announced. Current related work may still live in SC-NeuroCore. |

Architecture and delivery are separate axes. “Architecture documented” describes
the design; Existing, Scaffold, Architecture stage and Planned describe delivery.
These labels apply to the project destination. The “Where it lives today”
column lists every top-level package and module of `src/sc_neurocore` that the
planned split assigns to the destination, then related trees and documentation.
It links current source rather than promising that every listed module ships in
the base wheel. Optional and source-only research paths
retain their [package boundaries](architecture/package_boundary_decision.md).
A documented architecture, valid manifest, simulation, synthesis report,
manufacturer acceptance and calibrated physical measurement establish different
facts. Domain laws, uncertainty and approval remain specific to the operation.

The maps share **58 entries: 1 workbench + 13 neuromorphic destinations +
26 measurement and evidence projects + 18 circuit destinations**. In the
catalogue, delivery is written on each card. In the circuit and lifecycle maps,
green denotes existing software, blue architecture-stage projects or adopted
direction, and dashed outlines planned implementation. Arrows in all four maps
show intended handoffs and responsibility, rather than package imports,
extraction order, released capability or physical operating permission.

## Where your team fits

Choose a discipline, identify the artefact your team produces or consumes, and
start with the corresponding project interfaces. A team may span several lanes;
shared participation preserves the single responsibility owner named in each
project summary. Source formats, numerical laws, technology access, instrument
calibration and local operating authority remain explicit at integration.
The [glossary](#abbreviations) explains the technical abbreviations used below;
each discipline starts with what its team would do in everyday engineering terms.

| Discipline | Projects your team touches | Contribute or consume | Interfaces to inspect first |
| --- | --- | --- | --- |
| Neuromorphic modelling and learning | [SC-NEUROCORE](#sc-neurocore), [SC-NC-CORE](#sc-nc-core), [SC-NC-CATALOGUE](#sc-nc-catalogue), [SC-NC-ENGINE](#sc-nc-engine), [SC-NC-LEARN](#sc-nc-learn), [SC-NC-RESEARCH](#sc-nc-research) | Build and compare neuron models, learning rules and ways to run them.<br>Contribute model semantics, learning methods or runtime capabilities; consume explicit state and numerical contracts. | Model/profile identity, neutral state/events and learning/runtime boundaries. |
| Data, sensors and event streams | [SC-NC-DATA](#sc-nc-data), [SPIKE-FORMAT-BRIDGE](#spike-format-bridge), [SPIKE-CODEC-BENCH](#spike-codec-bench), [SPIKE-ENCODER-CHARACTERISER](#spike-encoder-characteriser), [SPIKE-QUALITY-GATE](#spike-quality-gate), [SPIKE-GROUNDTRUTH](#spike-groundtruth), [SPIKE-LOG](#spike-log) | Turn sensor recordings and datasets into usable spike and event streams.<br>Contribute encoders, readers, datasets or data-quality methods; consume identified streams with declared loss. | Dataset and stream identities, timebase, encoding and conversion/loss reports. |
| Compilers and electronic design automation (EDA) | [SC-NC-COMPILER](#sc-nc-compiler), [SC-NC-BRIDGES](#sc-nc-bridges), [CIRCUIT-CORE](#circuit-core), [CIRCUIT-TECHNOLOGY](#circuit-technology), [CIRCUIT-FLOW](#circuit-flow), [CIRCUIT-LEARNING](#circuit-learning) | Connect existing design tools, translate designs between them and study models that propose design steps.<br>Contribute compiler passes, tool adapters or graders; consume typed design views, admitted execution interfaces and no-model references. | Model/IR/target constraints; neutral operation/provider and technology profiles; study and grader terms. |
| Digital programmable logic (FPGA) and custom chips (ASIC) | [SC-NC-HARDWARE](#sc-nc-hardware), [CIRCUIT-DIGITAL](#circuit-digital), [CIRCUIT-PHYSICAL](#circuit-physical), [CIRCUIT-PROTOTYPING](#circuit-prototyping), [BITSTREAM-EVIDENCE-CI](#bitstream-evidence-ci), [SC-STREAM-PROVER](#sc-stream-prover) | Take digital designs from simulation to programmable hardware, FPGA prototypes or custom chips.<br>Contribute RTL, constraints, digital validation or target integration; consume traceable implementation artefacts. | HDL and clock/reset intent, build identities, prototype run records, layout/extraction and comparison results. |
| Analogue and mixed-signal | [CIRCUIT-ANALOG](#circuit-analog), [CIRCUIT-MIXED-SIGNAL](#circuit-mixed-signal) | Simulate analogue circuits and connect them to digital logic.<br>Contribute device-model integration, circuit studies or continuous/discrete coupling; consume scoped simulation results. | Schematic/netlist and operating conditions; participant boundary and error laws. |
| Radio frequency (RF), electromagnetics (EM) and coupled fields | [CIRCUIT-FIELDS](#circuit-fields) | Check how fields, high frequencies and other physical effects change a design.<br>Contribute electromagnetic or coupled-field operations; consume declared port or reduced-model results. | Geometry/material/mesh, boundaries, reference planes and convergence evidence. |
| Photonics and optoelectronics | [CIRCUIT-PHOTONICS](#circuit-photonics) | Design optical circuits and connect them to electronic components.<br>Contribute optical models, layout integration or electrical coupling; consume technology-specific optical views. | Wavelength, mode, polarisation, normalisation and optical/electrical correspondence. |
| Devices, device/process simulation (TCAD) and materials | [CIRCUIT-DEVICES](#circuit-devices), [CIRCUIT-TECHNOLOGY](#circuit-technology) | Study devices and materials, then check the models used in circuit design.<br>Contribute device/process studies, material profiles or compact-model validation; consume explicit applicability limits. | Device/material laws, mesh and operating envelope; model/profile validity and access. |
| Packaging, printed circuit boards (PCB) and assembly | [CIRCUIT-ASSEMBLY](#circuit-assembly) | Connect chips, packages and circuit boards into one testable assembly.<br>Contribute die/package/board interfaces, stackups or test-fixture integration; consume consistent assembly deliverables. | Pin/bump/net correspondence, orientation/units, constraints and manufacturing/test inputs. |
| Laboratory, test and instrumentation | [CIRCUIT-LAB](#circuit-lab), [LOOP-TIMING-WITNESS](#loop-timing-witness), [PLASTICITY-WITNESS](#plasticity-witness), [AER-LINK-WITNESS](#aer-link-witness), [RELIABILITY-WITNESS](#reliability-witness), [SIM-REAL-WITNESS](#sim-real-witness) | Connect instruments and measure what real hardware does.<br>Contribute instrument adapters, measurement methods or independently supported calibration; consume original captures and uncertainty. | Device under test (DUT), fixture and instrument identity; capture/timebase, exposure and comparison protocol. |
| Manufacturing and automation | [CIRCUIT-MANUFACTURING](#circuit-manufacturing), [CIRCUIT-AUTOMATION](#circuit-automation) | Connect approved designs to manufacturing steps, equipment and robots.<br>Contribute supplier/MES/equipment adapters and process qualification; consume approved routes and original execution observations. | Released package/route/recipe, material genealogy and admitted local equipment operation. |
| Verification, assurance and safety | [SC-NC-VERIFY](#sc-nc-verify), [CIRCUIT-ACCEPTANCE](#circuit-acceptance), [SNN-DIVERGENCE-HARNESS](#snn-divergence-harness), [MUTATION-SNN](#mutation-snn), [NIR-CONFORMANCE](#nir-conformance), [RANDOMNESS-WITNESS](#randomness-witness), [NEURO-SAFETY-CASE](#neuro-safety-case) | Check behaviour and requirements, and show where evidence is missing.<br>Contribute independent references, comparison laws or assurance arguments; consume attributable results and visible gaps. | Subject and oracle identity, acceptance law, coverage and claim-to-evidence bindings. |
| Benchmarking and evidence | [SC-NC-BENCH](#sc-nc-bench), [SC-NC-ANALYSIS](#sc-nc-analysis), [EVIDENCE-MANIFEST-TOOLKIT](#evidence-manifest-toolkit), [NEURO-EVIDENCE-BENCH](#neuro-evidence-bench), [EXPERIMENT-LEDGER](#experiment-ledger), [MODEL-PROVENANCE-PACK](#model-provenance-pack), [SPIKE-CALIBRATOR](#spike-calibrator) | Measure performance, reproduce experiments and preserve the supporting records.<br>Contribute workloads, statistics or reproducibility methods; consume evidence-bound results and model/experiment lineage. | Versioned run plan, metric source, canonical manifest, provenance and result protocol. |
| Workbenches, deployment and operations | [SC-NC-STUDIO](#sc-nc-studio), [CIRCUIT-WORKBENCH](#circuit-workbench), [DEPLOY-PACK](#deploy-pack), [FIELD-OPS-WITNESS](#field-ops-witness), [FLIGHT-RECORDER](#flight-recorder) | Build engineering interfaces and deploy, observe and investigate systems.<br>Contribute accessible engineering UI, deployment integration or incident workflows; consume existing headless operations and evidence. | Project/job interfaces, deployment unit identity, health observations and bounded histories. |

### Presentation and print

The detailed maps preserve the complete catalogue. These 16:9 figures provide
larger text for presenting the process and discipline entry points:

- [Engineering chain — PNG](assets/sc_neurocore_process_slide.png)
  ([SVG](assets/sc_neurocore_process_slide.svg)).
- [Models, data, compilers and digital design — PNG](assets/sc_neurocore_partner_modelling_slide.png)
  ([SVG](assets/sc_neurocore_partner_modelling_slide.svg)).
- [Analogue, fields, photonics, devices and assembly — PNG](assets/sc_neurocore_partner_physical_slide.png)
  ([SVG](assets/sc_neurocore_partner_physical_slide.svg)).
- [Laboratory, manufacturing, assurance, evidence and operations — PNG](assets/sc_neurocore_partner_integration_slide.png)
  ([SVG](assets/sc_neurocore_partner_integration_slide.svg)).

[Open the print-friendly page](assets/sc_neurocore_ecosystem_print.html) for a
standalone reading and browser-print version with the same project summaries.

## Programme overview

![All 58 programme entries individually described: the SC-NEUROCORE workbench, 13 neuromorphic extraction destinations, 26 measurement and evidence projects and 18 general circuit destinations. Documented architecture and implementation status are separate. Intended integrations are not a package dependency graph or a declaration of qualified manufacturing.](assets/sc_neurocore_group_map.svg)

[Open the full-size SVG](assets/sc_neurocore_group_map.svg),
[download PNG](assets/sc_neurocore_group_map.png), or
[download JPG](assets/sc_neurocore_group_map.jpg).

Browse the catalogue by responsibility:
[neuromorphic components](#specialized-repositories),
[measurement and evidence tools](#supporting-tools), or
[general circuit destinations](#platform-repositories).
The companion views explain the process interfaces, circuit family and lifecycle.

## Processes and interfaces

![Intended process and artefact interfaces for all 58 programme entries. Neuromorphic development and general circuit engineering retain separate semantics, optional adapters and one traceable evidence chain. Feedback creates successor revisions. Arrows show architectural handoffs, not implemented dependencies or physical operating permission.](assets/sc_neurocore_process_map.svg)

[Open the process and interface SVG](assets/sc_neurocore_process_map.svg),
[download PNG](assets/sc_neurocore_process_map.png), or
[download JPG](assets/sc_neurocore_process_map.jpg).
Follow the [integration contracts](#integration-model),
[measurement responsibilities](#supporting-tools) and
[production path](#manufacturing-and-laboratory-automation) in the text.

This companion view places all 58 entries in their intended engineering flows.
Each operation can reject unsupported inputs and returns attributable results.

Neuromorphic models and streams lead through execution, learning, lowering and
checks to target observations and analysis. Optional compiler and hardware
adapters hand explicit design views to general circuit operations. Circuit
engineering retains its own models, technology profiles and acceptance laws;
existing schematics, RTL, netlists or layouts may enter at the appropriate stage.
The diagram's left-to-right order does not require fabrication for every design.

Input, numerical, hardware and field tools contribute evidence at their relevant
stages. Shared manifests and experiment lineage preserve the source and conditions
of each result. SC-NC-BENCH owns neuromorphic workloads; NEURO-EVIDENCE-BENCH
provides a shared execution and result protocol. CIRCUIT-ACCEPTANCE aggregates
circuit requirement results without replacing domain checks or human approval.

The planned production branch would bind accepted design and process identities to
supplier handoff or admitted local equipment. Original material, inspection and
measurement records return through laboratory and evidence contracts. Failures,
measured divergence and field incidents inform a new revision of the owning
design or model; they do not overwrite its original results. Qualified local
controllers and site authorities retain physical timing and protective control.

### Programme connections

```mermaid
flowchart LR
    N["Neuromorphic workbench<br/>and components"]
    C["General circuit<br/>engineering"]
    P["Planned laboratory<br/>and production<br/>integration"]
    E["Evidence and<br/>measurement"]
    N -. "optional design and<br/>target adapters" .-> C
    C -. "accepted design and<br/>process identities" .-> P
    N -- "models, streams<br/>and run results" --> E
    C -- "simulation and<br/>implementation results" --> E
    P -- "original observations<br/>and inspection records" --> E
    E -. "comparison informs a<br/>new model revision" .-> N
    E -. "comparison informs a<br/>new design revision" .-> C
```

The diagram summarises the four programme lines. Detailed project ownership
appears in the tables and full-size maps; physical control remains with the
qualified local controller and site authority.

### Partner entry map

![Partner disciplines mapped to all 58 programme entries, with contribution and first-interface guidance. Participation may span lanes; architecture and delivery remain separate.](assets/sc_neurocore_partner_entry_map.svg)

[Open the partner entry SVG](assets/sc_neurocore_partner_entry_map.svg),
[download PNG](assets/sc_neurocore_partner_entry_map.png), or
[download JPG](assets/sc_neurocore_partner_entry_map.jpg).
Use the [discipline matrix](#where-your-team-fits) for direct project links and
[project summaries](#specialized-repositories) for exact ownership boundaries.


## Public workbench and future products

SC-NeuroCore keeps its public workbench role and current open-source licence.
Future specialised components may become open-source or proprietary products.
Their licensing and commercial boundaries are not yet decided; they will be set
before any release and announced individually. Several supporting tools
will remain public, with their own documented licensing and release status.

## Where the programme is heading

The target is one connected engineering system. A team should be able to take
a neuron model or a circuit specification, implement it on a declared target,
measure what the hardware actually does and trace every result back to the
exact source, tools and conditions that produced it, without adopting another
discipline's toolchain. The figure shows all 58 repositories in that target
state. It is a target, not a delivery claim, and it carries no dates.

![Target state of all 58 programme repositories: the SC-NEUROCORE workbench integrating 13 versioned neuromorphic components, an 18-destination general circuit platform built in admitted layers and 25 measurement and evidence tools, all bound to the EVIDENCE-MANIFEST-TOOLKIT evidence spine. Admitted operations reach FPGA and ASIC targets, boards, instruments, production and deployed units under local authority; original observations return as evidence that informs new model and design revisions.](assets/sc_neurocore_target_state.svg)

[Open the target-state SVG](assets/sc_neurocore_target_state.svg).

| Programme line | Today (2026-12-02) | Target state | What settles each move |
| --- | --- | --- | --- |
| Integrating workbench | SC-NeuroCore v4.2.0 released at beta maturity; v4.3.0 hardening active on `main`. | The public workbench that installs and composes released components through versioned interfaces and keeps complete workflows in one place. | The [neuromorphic transition gates](#neuromorphic-transition-roadmap) and physical FPGA board qualification. |
| Neuromorphic components | Thirteen public scaffolds; the implementations live in the workbench. | Thirteen independently released components in the split-map import order, each with its maintainers, compatibility checks and migration guide. | A reviewed API, dependency boundary, packaging contract, compatibility checks and a migration guide for each component. |
| Measurement and evidence | LOOP-TIMING-WITNESS 0.4.0 released and verified in simulation; three runtimes or validation tooling in development; four repositories with versioned contracts; 18 scaffolds. | Released evidence tools on one evidence spine; the hardware witnesses settle their claims with original physical observations. | Instrument, calibration and uncertainty evidence; a PolarFire SoC Icicle Kit for the first board steps. |
| General circuit platform | 17 versioned wire schemas with offline validators in CIRCUIT-CORE, CIRCUIT-FLOW and CIRCUIT-TECHNOLOGY; 15 scaffolds. | A domain-neutral, model-optional platform for digital, analogue and mixed-signal design that reaches measured hardware and supervised production through admitted providers. | The six [circuit milestones](#development-roadmap), each with its admission gate. |

### Trajectory of every repository

![Programme trajectory of all 58 repositories: for each, the delivery tier measured on 2026-12-02 (2 released, 3 with a runtime or validation tooling in development, 7 with versioned contract schemas, 46 scaffolds) and the tier its responsibility ends at (39 released with versioned interfaces, 19 measured on physical hardware, equipment or deployed units).](assets/sc_neurocore_programme_trajectory.svg)

[Open the trajectory SVG](assets/sc_neurocore_programme_trajectory.svg).

The filled marker is the delivery tier measured on 2026-12-02; the ring is the
tier the repository's responsibility ends at. Thirty-nine repositories end at a
versioned release. Nineteen end at claims settled by original observations of
physical hardware, equipment or deployed units: the workbench's own board
qualification, SC-NC-HARDWARE, LOOP-TIMING-WITNESS, PLASTICITY-WITNESS,
AER-LINK-WITNESS, RELIABILITY-WITNESS, SIM-REAL-WITNESS, RANDOMNESS-WITNESS,
DEPLOY-PACK, FIELD-OPS-WITNESS, FLIGHT-RECORDER and the prototyping, assembly,
laboratory, manufacturing, automation, fields, photonics and devices circuit
destinations. Tiers describe delivery, not quality; a repository moves to the
next tier through its admission gate, never by a date.

### One repository standard

![The group's repository standard in three stages, S0 foundation, S1 package and S2 release, with what each stage adds, the path every repository follows and the rules for each transition; on 2026-12-02, 53 repositories are at S0, 4 at S1 and SC-NEUROCORE at S2.](assets/sc_neurocore_repository_standard.svg)

[Open the repository-standard SVG](assets/sc_neurocore_repository_standard.svg).

Every repository of the group is built to one standard, so a reader who knows
one repository finds everything in the same place in all of them. The standard
has three stages, read from each repository's tracked files:

| Stage | What the repository carries | Repositories on 2026-12-02 |
| --- | --- | --- |
| S0 · Foundation | README in the common section order with the programme header image and a stage-aware badge row; licence, notice, citation, changelog, governance, security and support files with REUSE metadata; pinned, read-only CI (lint, types, tests, CodeQL, Scorecard, documentation and workflow policy); owned wire schemas, architecture documents, and capability and claim inventories. | 53 |
| S1 · Package | Everything in S0, plus a typed, installable package under `src/`, tests covering every new line and branch, examples, locked environments, and the stale workflow as a narrowly scoped exception. | 4: EVIDENCE-MANIFEST-TOOLKIT, LOOP-TIMING-WITNESS, SPIKE-FORMAT-BRIDGE and SPIKE-LOG |
| S2 · Release | Everything in S1, plus release and attested publishing, wheels, SBOM and security-audit workflows, a container image, benchmarks, fuzzing and a documentation site, with the publishing permissions as named exceptions in the workflow policy. | 1: SC-NEUROCORE |

A repository moves one stage at a time and never carries files of a stage it
has not reached: a publishing workflow without a package would be an empty
claim. Each transition updates the repository's own workflow policy,
inventories, provenance records and changelog in the same reviewed commit. A
released package can sit at S1 until its repository carries the S2 files, as
LOOP-TIMING-WITNESS 0.4.0 does today. The next step for all 58 repositories is
an identity pass: each README opens with a technical header drawn for its
responsibility in its programme line's colours, a stage-aware badge row and
the common section order.

## What exists today

![Visual delivery census across all 58 public programme repositories on 2026-12-02: 1 integrated beta workbench (SC-NEUROCORE v4.2.0 released with v4.3.0 hardening landing on main), 1 simulation-verified and place-and-route-closed hardware witness (LOOP-TIMING-WITNESS v0.4.0, board qualification blocked awaiting PolarFire SoC Icicle Kit), 3 architecture-stage runtime and validation repositories (EVIDENCE-MANIFEST-TOOLKIT, SPIKE-LOG, NEURO-EVIDENCE-BENCH), 7 wire-schema-seeded repositories hosting 22 offline-validated contract schemas, and 46 public scaffold repositories. Architecture documentation and physical delivery stay distinct.](assets/sc_neurocore_delivery_status_2026.svg)

[Open the 2026-12-02 delivery-reality SVG](assets/sc_neurocore_delivery_status_2026.svg).

| Repository | Function | Current status (2026-12-02) |
| --- | --- | --- |
| <a id="sc-neurocore"></a>[SC-NEUROCORE](https://github.com/anulum/sc-neurocore) | Integrated development workbench: simulation, learning, analysis, acceleration, compilation, neural codecs, hardware-oriented evidence and the experimental visual Studio (<code style="white-space: nowrap">sc-neurocore[studio]</code>).<br>**Interfaces:** Model, data and workflow configuration → simulation, analysis and implementation artefacts with scoped evidence. | **Existing** · architecture documented — released v4.2.0 with v4.3.0 hardening landing on `main`; package metadata remains at beta maturity. `main` carries 176 Python model source modules, 183 lazy-loaded Python model classes, 208 Rust PyO3 model wrappers, 185 Studio catalogue models, 89 source-bound benchmark regression gates, the [SymbiYosys formal verification suite](tutorials/21_formal_verification.md), 100 % measured statement and branch coverage across the covered Python scope, the standalone Studio recording codec workflow and lossless simulation spike recording export with bounded AER raster transport, bounded implicit Newton ODE solvers, Sobol-16/LFSR-16 RTL/Python/SC-NIR parameter parity, Dense-layer RTL emission (`sc_dense_matrix_layer`) and bounded iCE40 resource feedback, deterministic seeded stepping with fail-closed domain guards, zero star-imports and continuous multi-target fuzzing in CI, and responsibility-aligned architecture tests. Landed on `main` since 2026-11-28 from the reviewed v4.3.0 queue: wider iCE40 UP5K resource calibration, ECP5 route evidence and Vivado evidence for calibrated Zynq parts with those builds gated on routed results, Dense matrix measured-window k-induction, 32-bit AXI long-stream spike counting without wrap, hardened quantisation and plasticity numerics, and owned-input PyO3 batch execution detached from the Python interpreter; also verified compiler evidence packets (scalar arithmetic, typed words and registers, packed and temporal bitstreams, fixed graph aggregation, fixed Kuramoto and attention, composed Dense graphs and runtime checks), RTL proof transform history, and stochastic dot-product design sweeps qualified against an exact fixed-point baseline and labelled task accuracy. The remaining queue items, out-of-domain refusal with separated generic and iCE40 Dense primitives and Studio completion-only recording publication, are not yet claimed as landed. Physical FPGA board qualification remains open. |
| [LOOP-TIMING-WITNESS](https://github.com/anulum/loop-timing-witness) | Timing instrument for loop and accelerator latency, jitter, deadlines, fault response and energy measurements. | **Implemented and tested in simulation; board qualification blocked (no board)** — evidence maturity `architecture_only`: no board instrument has been built or measured yet. Measurement contracts, fabric timestamp capture, plants and reference generators, PID and discrete LQR controllers with bit-exact C, Rust and RTL results, the deadline monitor and fault injector, a pulse-per-second reference input with a fit of the fabric timebase, event mirror pins for an external time-tagger cross-check, an uncertainty budget with tail-quantile confidence intervals, the RISC-V firmware path for asymmetric multiprocessing in Spike simulation and the host analysis are implemented and tested in simulation; CI requires 100 % line and branch coverage of the Python and controller code. Libero SoC 2026.1 runs of the release design for MPFS250T and the engineering-sample MPFS250T_ES meet every timing constraint ([runs](https://github.com/anulum/loop-timing-witness/blob/main/hardware/icicle/README.md#release-derivation-on-both-devices)); that is place-and-route evidence, not board evidence. Releases: source 0.4.0 ([release](https://github.com/anulum/loop-timing-witness/releases/tag/v0.4.0), [DOI](https://doi.org/10.5281/zenodo.24405489)), [PyPI](https://pypi.org/project/loop-timing-witness/) 0.4.0, [crates.io](https://crates.io/crates/witness-controller) `witness-controller` 0.4.0. The board steps — building and measuring the board instrument, boot and board support, board qualification, board-to-host transfer and power sensing — need a PolarFire SoC Icicle Kit. [Documentation](https://anulum.github.io/loop-timing-witness/) · [roadmap](https://github.com/anulum/loop-timing-witness/blob/main/ROADMAP.md) · [validation](https://github.com/anulum/loop-timing-witness/blob/main/VALIDATION.md). |
| [EVIDENCE-MANIFEST-TOOLKIT](https://github.com/anulum/evidence-manifest-toolkit) | Portable evidence-manifest contracts, canonicalisation, sealing and offline verification infrastructure. | **Architecture stage** (`0.0.0.dev0`) — public repository with an active Python evidence runtime (150 Python source modules, 17 packaged JSON schemas, 202 test files) and four offline CLI grammars; its offline store, configuration and operation-bounds decoders and document acquisition are public API. Covers canonical bytes, manifests, signed statements, group certificates, root-signed successor/trust snapshots, native launch and method bindings, Studio mappings, target descriptors, fail-closed NTP/timesyncd clock qualification and unreadable-source refusal. No released package or operational qualification yet. |
| [SPIKE-LOG](https://github.com/anulum/spike-log) | Event-stream containers, wire-schema integrity checks and logical replay. | **Architecture stage** (`0.0.0.dev0`) — public repository hosting the frozen `spike_log.container.v1` wire schema, hardened offline validator and digest checks (refusing JSON numbers that IEEE-754 binary64 rounding would alter), plus bounded process/child verification controls (70 test files). Its runtime package (35 Python modules) admits a bounded native writer and reader and typed recording and slice commands through the installed `spike-log` CLI, binding unsigned slices to their parent and verifying the complete slice claim. Evidence maturity stays `architecture_only`: no container writer, capture adapter, replay engine or physical measurement is qualified yet. |
| [NEURO-EVIDENCE-BENCH](https://github.com/anulum/neuro-evidence-bench) | Auditable benchmark plans, evidence-backed results and independent reruns. | **Architecture stage** — public repository with repository validation tooling (21 test files); benchmark execution, metric collection and comparison remain under implementation. No released benchmark runtime. |
| Wire-schema-seeded circuit destinations ([CIRCUIT-CORE](#circuit-core), [CIRCUIT-FLOW](#circuit-flow), [CIRCUIT-TECHNOLOGY](#circuit-technology)) | Core contract, orchestration and technology-profile wire schemas for the general circuit platform. | **Scaffold** (contract schemas & offline validators committed; runtime planned) — `CIRCUIT-CORE` hosts 10 versioned wire schemas (`envelope`, `entity_reference`, `design_view`, `operation_profile`, `operation_request`, `admission_record`, `approval_record`, `data_handling_profile`, `design_loop_autonomy_envelope`, `system_architecture_and_budget_spec`), `CIRCUIT-FLOW` hosts 3 (`run_plan`, `run_observation`, `design_step_learning_record`) and `CIRCUIT-TECHNOLOGY` hosts 4 (`technology_profile`, `facility_readiness_record`, `leaf_cell_binding_map`, `prototyping_board_profile`), all bound to `evidence_manifest_toolkit.manifest.v1`, validated offline and refusing trailing newlines through exact end anchors. No execution runtime or tool adapter is released. |
| Wire-schema-seeded supporting tools ([SNN-DIVERGENCE-HARNESS](#snn-divergence-harness), [SPIKE-FORMAT-BRIDGE](#spike-format-bridge), [SPIKE-GROUNDTRUTH](#spike-groundtruth), [SPIKE-QUALITY-GATE](#spike-quality-gate)) | Versioned wire schemas and bounded-read offline validators for divergence reports, format conversion, stimulus manifests and event-data quality reports. | **Scaffold** (wire schemas & bounded offline validators committed; runtime planned) — each hosts its `.v1` wire schema with offline validation, bounded CLI file reads (witnessed against named pipes where applicable) and strict refusal of boolean bounds; `SPIKE-FORMAT-BRIDGE` also admits its typed Python package with a hash-locked runtime. No domain converter, generator or execution engine is released. |
| Remaining 46 public scaffold repositories | The 13 SC-NC destinations, the remaining 15 circuit destinations and the remaining 18 supporting tools (`EXPERIMENT-LEDGER` validation foundation among them), each at <code>github.com/anulum/&lt;name&gt;</code> under its lower-case name and linked from its summary below. | **Scaffold** — repository validation tooling, dependency-lock hygiene and architecture documentation, with architecture-only evidence maturity and empty capability and claim inventories. No domain runtime, released package or moved SC-NeuroCore code. |

## Improvements and engineering moats since 24 November 2026

![End-to-end engineering moats and evidence-bound verification pipeline spanning deterministic cross-backend core models, 64-bit quantisation and bit-exact neural recording codecs, multi-target FPGA calibration with explicit out-of-domain refusal, parameter-scoped SymbiYosys k-induction and 32-bit AXI long-stream RTL verification, and simulation-verified loop-timing witnesses with open physical board qualification, all anchored to a shared tamper-evident provenance, zero-trust wire-contract and model-optional bounded-autonomy spine.](assets/sc_neurocore_moats_pipeline.svg)

[Open the engineering-moats pipeline SVG](assets/sc_neurocore_moats_pipeline.svg).

Each entry below records a concrete architectural capability or engineering safeguard advanced since the 24 November map. Status labels are restricted to **Built** (committed on canonical `main` with automated checks), **Specified** (committed as versioned wire schemas/validators or independently reviewed in the active v4.3.0 integration queue, not yet on released `main`) and **Planned** (adopted in architecture, implementation open).

| Capability or moat | What changed since 24 November 2026 | Delivery mark |
| --- | --- | --- |
| Source-bound evidence and tamper-evident provenance spine | Expanded `SC-NEUROCORE` to 89 source-bound benchmark regression gates and advanced `EVIDENCE-MANIFEST-TOOLKIT` across 150 Python modules and 17 packaged schemas (canonical bytes, signed statements, root-signed trust/successor snapshots, fail-closed NTP/timesyncd clock qualification and unreadable-source refusal). | **Built** (workbench gates on `main`; toolkit offline runtime in `0.0.0.dev0`; standalone release **Planned**) |
| Cross-language deterministic numerical parity and fail-closed guards | Aligned Python and Rust exact flows and coupled RK4 steps across biophysical, chip-integer, surrogate and astrocyte neuron families; enforced seed-domain and non-finite input refusal, atomic `EquationNeuron.step` fault rollback, separated autonomous-learning stochastic RNG streams, repository-wide star-import refusal, continuous multi-target fuzzing and Studio code-generation/notebook injection escaping. | **Built** |
| Whole-container neural codecs and standalone Studio recording workflow | Landed the standalone Studio recording codec workflow and bit-exact Python/Rust whole-container waveform (`WFC2`/`WFCX`), ISI, AER, delta, predictive and lossless stream codecs on `main`; reviewed simulation spike-recording export (canonical hex clock, arbitrary-precision seed, lossless pre-decode header enforcement, bounded AER raster cells), waveform compression profile guides and completion-only Studio recording publication for v4.3.0. | **Built** (core codecs, lossless simulation spike exporter & Studio workflow on `main`); **Specified** (completion-only Studio publication in v4.3.0 queue) |
| Calibrated multi-target FPGA estimation, explicit refusal and formal induction | Landed Dense matrix RTL emission (`sc_dense_matrix_layer`) and bounded iCE40 resource feedback on `main`; reviewed widened 872-graph 12 MHz iCE40 UP5K calibration, out-of-context ECP5 (`LFE5U-25F`) and Zynq (`xc7z020`/`xczu3eg`) calibrated bounds with explicit out-of-domain refusal and heuristic labelling, separated generic vs iCE40 Dense primitives, Dense matrix measured-window k-induction over symbolic positive 32-bit stream lengths (with parameter-scoping preventing lookup inheritance), 32-bit AXI long-stream counter sizing and signed 64-bit fixed-point quantisation with compiler-bound co-simulation receipts for v4.3.0. | **Built** (base compiler, Dense RTL, formal suite, wider iCE40 calibration, ECP5 and Zynq routed evidence, Dense measured-window k-induction, 32-bit AXI counting and quantisation hardening on `main`); **Specified** (out-of-domain refusal with separated generic and iCE40 Dense primitives in the v4.3.0 queue); **Planned** (physical board qualification) |
| Typed cross-repository contract spine and zero-trust wire validators | Committed 10 wire schemas in `CIRCUIT-CORE`, 3 in `CIRCUIT-FLOW`, 4 in `CIRCUIT-TECHNOLOGY`, `spike_log.container.v1` with IEEE-754 binary64 rounding refusal in `SPIKE-LOG`, and bounded-read wire schemas in `SNN-DIVERGENCE-HARNESS`, `SPIKE-FORMAT-BRIDGE`, `SPIKE-GROUNDTRUTH` and `SPIKE-QUALITY-GATE`, all anchored to `evidence_manifest_toolkit.manifest.v1`. | **Specified** (wire schemas & offline validators committed on `main`; domain runtimes **Planned**) |
| Model-optional, bounded closed-loop circuit design envelope | Committed `design_loop_autonomy_envelope.v1`, `approval_record.v1` and `system_architecture_and_budget_spec.v1` in `CIRCUIT-CORE` alongside `design_step_learning_record.v1` in `CIRCUIT-FLOW`: any proposal model remains bounded, graded and reversible, never serves as sign-off verifier, and every operation keeps a deterministic no-model baseline. | **Specified** (contract schemas committed; `CIRCUIT-FLOW` dispatcher & `CIRCUIT-LEARNING` grader runtime **Planned**) |
| Simulation-verified loop-timing and hardware-in-the-loop witness family | Maintained `LOOP-TIMING-WITNESS` v0.4.0 with bit-exact C/Rust/RTL timing and fault-injection simulation plus Libero SoC 2026.1 MPFS250T timing closure, paired with companion witness destinations (`AER-LINK-WITNESS`, `PLASTICITY-WITNESS`, `RELIABILITY-WITNESS`, `SIM-REAL-WITNESS`, `FIELD-OPS-WITNESS`, `FLIGHT-RECORDER`). | **Built** (`LOOP-TIMING-WITNESS` v0.4.0 in simulation); **Planned** (PolarFire SoC Icicle Kit board bring-up & companion witness runtimes) |
| Responsibility-based modularisation and split import governance | Aligned all twelve `SC-NEUROCORE` architecture and modularisation test suites on explicit AST, DAG, facade-delegation and single-responsibility boundaries (replacing arbitrary line ceilings), alongside `tools/sc_nc_split_map.json` and the split import gate. | **Built** |
| Evidence packets for compiled designs and stochastic design sweeps | Landed verification of compiler evidence packets for scalar arithmetic, typed words and registers, packed and temporal bitstreams, fixed graph aggregation, fixed Kuramoto and attention, composed Dense graphs and runtime checks, with RTL proof transform history and refusal of any operation without an independent IR reference; stochastic dot-product design sweeps with error evidence, qualified against an exact fixed-point baseline and labelled task accuracy. | **Built** |
| Admitted event-recording runtime and typed data-tool package | Admitted the `SPIKE-LOG` recording and slice commands with a bounded native writer and reader, unsigned slices bound to their parent and the complete slice claim verified; admitted the typed `SPIKE-FORMAT-BRIDGE` package with a hash-locked runtime; hosted `prototyping_board_profile.v1` in `CIRCUIT-TECHNOLOGY`; tightened the end anchors of every circuit wire schema so trailing newlines are refused. | **Built** (`SPIKE-LOG` runtime in `0.0.0.dev0`; schemas and validators on `main`); **Planned** (releases, the conversion runtime and qualified capture) |

## Why split the workbench

A modeller should be able to work with neuron primitives and analysis without
installing an FPGA toolchain. A hardware engineer should find compilation and
target integration together. A team checking results should be able to use an
evidence tool through a documented contract. Focused repositories make these
entry points easier to understand and maintain.

SC-NeuroCore keeps its role as the place to develop and integrate the complete
workflow. It will continue to support experiments spanning several components
and provide a practical route through the group. Specialised repositories will
own their implementations and public interfaces; shared functionality should
be consumed through those interfaces rather than copied between repositories.

<a id="specialized-repositories"></a>

## Specialised repositories

All 13 repositories in this section are public scaffold repositories and planned
extraction destinations.
Their summaries describe documented ownership and intended interfaces. The
current implementations remain in the workbench until the transition gates pass.

Their imports follow one order: SC-NC-CORE, SC-NC-CATALOGUE, SC-NC-ENGINE,
SC-NC-DATA, SC-NC-ANALYSIS, SC-NC-COMPILER, SC-NC-HARDWARE, SC-NC-LEARN,
SC-NC-BRIDGES, SC-NC-VERIFY, SC-NC-BENCH, SC-NC-RESEARCH and SC-NC-STUDIO. Each
destination may import only some of the destinations before it, as its own
repository states. The workbench records the plan in
[`tools/sc_nc_split_map.json`](https://github.com/anulum/sc-neurocore/blob/main/tools/sc_nc_split_map.json), and its
[split import gate](development/maintenance_tools.md#split-import-gate)
reports every current import that crosses it.

The facade stays in SC-NeuroCore and may import every destination: the `cli`,
`doctor`, `hub` and `pipeline` packages and the `__init__.py`,
`industrial_applications.py` and `license.py` modules.

### Foundation and execution

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-core"></a>[**SC-NC-CORE**](https://github.com/anulum/sc-nc-core) | Neutral population, graph, state, event, seed and numerical protocols, and the protocol by which a computational backend is dispatched. Concrete model selection stays with the catalogue or compatibility facade.<br>**Interfaces:** Resolved model factories and numerical/state contracts → neutral populations, graphs, state and events. | **Architecture documented** · public scaffold · extraction planned | [core](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/core); [identity](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/identity); [math](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/math); [utils](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/utils); [`_host_identity.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_host_identity.py); [`_source_checkout.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_source_checkout.py); [`_version.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_version.py); [`constants.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/constants.py); [`exceptions.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/exceptions.py); [`refusals.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/refusals.py). [Core modules](api/core.md). |
| <a id="sc-nc-catalogue"></a>[**SC-NC-CATALOGUE**](https://github.com/anulum/sc-nc-catalogue) | Canonical model identities, authored equations and profiles, declarations and model factories, with provenance and compatibility preserved.<br>**Interfaces:** Authored equations, profiles and provenance → identified models, declarations and resolved factories. | **Architecture documented** · public scaffold · extraction planned | [model_zoo](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/model_zoo); [models](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/models); [neurons](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/neurons); [residual](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/residual); [spike_gnn](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_gnn); [synapses](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/synapses); [temporal_hierarchy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/temporal_hierarchy). [Neuron APIs](api/neurons.md); [model zoo](api/model_zoo.md). |
| <a id="sc-nc-engine"></a>[**SC-NC-ENGINE**](https://github.com/anulum/sc-nc-engine) | Execution, scheduling and native-runtime boundaries, including supported state, update and restore contracts; model semantics remain catalogue-owned.<br>**Interfaces:** Admitted model/runtime contracts and commands → execution state, events, checkpoints, trace summaries and attributable observations. | **Architecture documented** · public scaffold · extraction planned | [_native](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/_native); [accel](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/accel); [event_driven](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/event_driven); [layers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/layers); [network](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/network); [recorders](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/recorders); [serve](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/serve); [solvers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/solvers); [spike_ode](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_ode); [`runtime_lanes.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/runtime_lanes.py); [Rust engine](https://github.com/anulum/sc-neurocore/tree/main/engine/src). [Acceleration boundaries](api/accel.md). |
| <a id="sc-nc-bridges"></a>[**SC-NC-BRIDGES**](https://github.com/anulum/sc-nc-bridges) | Directional interchange and external-provider adapters with declared transformation assumptions and losses; model equations and lowering retain their owners.<br>**Interfaces:** External models, formats or provider requests → typed representations or results with explicit changes and losses. | **Architecture documented** · public scaffold · extraction planned | [adapters](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/adapters); [bridges](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bridges); [integrations](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/integrations); [interfaces](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/interfaces); [nir_bridge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/nir_bridge). [NIR integration](guides/nir_integration.md). |

### Learning and data

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-learn"></a>[**SC-NC-LEARN**](https://github.com/anulum/sc-nc-learn) | Training orchestration, learning rules and optimiser state, quantisation-aware objectives, distillation and conversion from other networks through explicit model/runtime contracts.<br>**Interfaces:** Model, data, learning rule and optimiser configuration → learned parameters, learning state and provenance. | **Architecture documented** · public scaffold · extraction planned | [continual](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/continual); [contrastive](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/contrastive); [conversion](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/conversion); [digital_twin](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/digital_twin); [distillation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/distillation); [federated](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/federated); [few_shot](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/few_shot); [homeostasis](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/homeostasis); [learning](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/learning); [meta_plasticity](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/meta_plasticity); [nas](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/nas); [online_learning](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/online_learning); [privacy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/privacy); [qat](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/qat); [spike_norm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_norm); [training](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/training); [transfer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/transfer); [`plasticity.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/plasticity.py). [Learning APIs](api/learning.md). |
| <a id="sc-nc-data"></a>[**SC-NC-DATA**](https://github.com/anulum/sc-nc-data) | Dataset manifests, event and spike encodings, lossless spike codecs, and the event datasets and sensor sources they draw on.<br>**Interfaces:** Signals, samples and datasets → dataset manifests, typed spike streams, encodings and codec streams. | **Architecture documented** · public scaffold · extraction planned | [audio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/audio); [augmentation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/augmentation); [datasets](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/datasets); [encoding](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/encoding); [fusion](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fusion); [sensors](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sensors); [sources](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sources); [spike_codec](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_codec); [spike_dsp](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_dsp). [Dataset contracts](api/datasets.md). |
| <a id="sc-nc-analysis"></a>[**SC-NC-ANALYSIS**](https://github.com/anulum/sc-nc-analysis) | Derived observables, statistical summaries, fits and cohorts over identified traces; runtime collection stays with the producer, and views with SC-NC-STUDIO.<br>**Interfaces:** Identified traces, events and comparison results → derived observables, statistical summaries and fits with validity information. | **Architecture documented** · public scaffold · extraction planned | [analysis](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/analysis); [autofit](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/autofit); [debug](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/debug); [explain](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/explain); [explainability](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/explainability); [fitting](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fitting); [spike_train_statistics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_train_statistics); [stochastic_doctor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/stochastic_doctor); [topology](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/topology). [Analysis reference](api/analysis.md). Source-only areas excluded from the base wheel. |

### Silicon and verification

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-compiler"></a>[**SC-NC-COMPILER**](https://github.com/anulum/sc-nc-compiler) | Intermediate representations lowered to RTL/Verilog bundles, co-simulation, compression, energy models, the photonic hand-off and export to the circuit platform. Equivalence proofs belong to SC-NC-VERIFY.<br>**Interfaces:** Model/profile, typed intermediate representation and target constraints → generated source and bound artefact bundles. | **Architecture documented** · public scaffold · extraction planned | [chip_compiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/chip_compiler); [compiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/compiler); [compression](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/compression); [energy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/energy); [export](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/export); [hdl](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdl); [hdl_gen](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdl_gen); [ir](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/ir); [optimizer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/optimizer); [snn_optimizer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/snn_optimizer); [uvm_gen](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/uvm_gen); [`compiler_service.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/compiler_service.py). [Compiler APIs](api/compiler.md). |
| <a id="sc-nc-hardware"></a>[**SC-NC-HARDWARE**](https://github.com/anulum/sc-nc-hardware) | Runtime bindings that connect a compiled network to a device, calibration trim tables and acquisition frames, through drivers, edge, analogue, memristive and spintronic paths.<br>**Interfaces:** Compiled artefacts, device facts and admitted commands → runtime bindings, calibration and original acquisition frames. | **Architecture documented** · public scaffold · extraction planned | [analog_bridge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/analog_bridge); [comm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/comm); [drivers (source-only)](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/drivers); [edge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/edge); [hardware](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hardware); [hypervisor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hypervisor); [memristor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/memristor); [spintronic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spintronic). [Hardware abstraction](api/hardware.md). |
| <a id="sc-nc-verify"></a>[**SC-NC-VERIFY**](https://github.com/anulum/sc-nc-verify) | Equivalence proofs between a network and its compiled form, formal checks, fault-injection and resilience campaigns, and the evidence packets that carry results to safety cases and acceptance.<br>**Interfaces:** Bound subject, comparison law and independent reference → scoped findings, conformance or inconclusive results. | **Architecture documented** · public scaffold · extraction planned | [fault_injection](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fault_injection); [formal](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/formal); [resilience](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/resilience); [safety_cert](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/safety_cert); [verification](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/verification). [Verification contracts](api/verification.md). |

### Workspace and research

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-studio"></a>[**SC-NC-STUDIO**](https://github.com/anulum/sc-nc-studio) | Visual IDE, review sessions, dashboards and views, integration workflows and evidence presentation.<br>**Interfaces:** User projects and public operation requests → observed jobs, design views, replay and evidence presentation. | **Architecture documented** · public scaffold · extraction planned | [bci_studio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bci_studio); [dashboard](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/dashboard); [federation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/federation); [studio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/studio); [viz](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/viz); [frontend](https://github.com/anulum/sc-neurocore/tree/main/studio/frontend). [Studio preview](studio/index.md). |
| <a id="sc-nc-research"></a>[**SC-NC-RESEARCH**](https://github.com/anulum/sc-nc-research) | Named hypotheses, contextual experiments and research workloads with explicit source, purpose, uncertainty and disposition.<br>**Interfaces:** Named hypotheses, source models and experimental context → attributable experiments and explicit limitations. | **Architecture documented** · public scaffold · extraction planned | Not yet consolidated. [bio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bio); [bioware](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bioware); [chaos](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/chaos); [control](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/control); [ensembles](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/ensembles); [evo_substrate](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/evo_substrate); [experimental (opt-in)](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/experimental); [experiments](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/experiments); [generative](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/generative); [graphs](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/graphs); [hdc](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdc); [neuro_symbolic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/neuro_symbolic); [physics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/physics); [quantum](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/quantum); [quantum_cognition](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/quantum_cognition); [reservoir](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/reservoir); [robotics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/robotics); [scpn](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/scpn); [security](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/security); [sleep](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sleep); [spatial](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spatial); [swarm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/swarm); [symbolic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/symbolic); [transformers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/transformers); [world_model](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/world_model); [`arcane_zenith.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/arcane_zenith.py); [source-only research](https://github.com/anulum/sc-neurocore/tree/main/research). [Research boundaries](api/research-speculative.md). |
| <a id="sc-nc-bench"></a>[**SC-NC-BENCH**](https://github.com/anulum/sc-nc-bench) | Versioned neuromorphic workloads, public-runtime comparison adapters, profiling, and energy accounting that keeps measured and estimated figures apart; shared evidence execution protocols remain separately owned.<br>**Interfaces:** Versioned workloads, public runtime adapters and comparison conditions → benchmark observations and reproducibility records. | **Architecture documented** · public scaffold · extraction planned | [benchmarks](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/benchmarks); [energy_accounting](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/energy_accounting); [profiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/profiler); [profiling](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/profiling); [workloads and results](https://github.com/anulum/sc-neurocore/tree/main/benchmarks). [Benchmark evidence](api/benchmarks.md). |

## Supporting tools

These 26 measurement and evidence projects comprise LOOP-TIMING-WITNESS and
25 supporting tools. They serve the group through explicit data,
measurement and evidence contracts. They complement the SC-NC components and
have separate responsibilities. Every project below is a public repository.
LOOP-TIMING-WITNESS is implemented and tested in simulation and released (0.4.0);
its board qualification waits for a PolarFire SoC Icicle Kit.
EVIDENCE-MANIFEST-TOOLKIT (`0.0.0.dev0`) has an active offline Python evidence runtime
and 17 packaged schemas under development. SPIKE-LOG (`0.0.0.dev0`) hosts the frozen
`spike_log.container.v1` wire schema and hardened offline validator while its event
payload codecs remain under development; container writer, capture and replay are open.
NEURO-EVIDENCE-BENCH has architecture-stage validation tooling. Four further data and
divergence tools (`SNN-DIVERGENCE-HARNESS`, `SPIKE-FORMAT-BRIDGE`, `SPIKE-GROUNDTRUTH`
and `SPIKE-QUALITY-GATE`) now host versioned wire schemas and bounded offline validators.
The other 18 tools below remain public scaffolds whose domain implementations are planned.

### Evidence and lineage

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="evidence-manifest-toolkit"></a>[**EVIDENCE-MANIFEST-TOOLKIT**](https://github.com/anulum/evidence-manifest-toolkit) | Shared evidence schemas, canonical bytes, hashing, sealing, signatures and validation.<br>**Interfaces:** Artefacts, schema/profile identities and trust policy → canonical manifests, seals and scoped verification outcomes. | **Architecture stage** (`0.0.0.dev0`) · architecture documented · 149 Python modules, 17 packaged schemas, 4 offline CLI grammars & clock/trust verification under development; release packaging and operational qualification open |
| <a id="model-provenance-pack"></a>[**MODEL-PROVENANCE-PACK**](https://github.com/anulum/model-provenance-pack) | Training, conversion and quantisation provenance tied to evidence.<br>**Interfaces:** Model, training and conversion lineage plus evidence references → policy-checkable provenance packs. | **Architecture documented** · public scaffold · implementation planned |
| <a id="experiment-ledger"></a>[**EXPERIMENT-LEDGER**](https://github.com/anulum/experiment-ledger) | Queryable experiment configurations and evidence lineage.<br>**Interfaces:** Versioned configurations and artefact references → queryable experiment history and lineage reports. | **Architecture documented** · public scaffold · implementation planned |
| <a id="spike-log"></a>[**SPIKE-LOG**](https://github.com/anulum/spike-log) | Event-stream containers, integrity checks and replay.<br>**Interfaces:** Captured events and declared timebase → integrity-checked containers, slices and logical replay. | **Architecture stage** (`0.0.0.dev0`) · architecture documented · frozen `spike_log.container.v1` schema, offline validator & binary64 digest-rounding refusal committed; event payload codecs under development; container writer, capture and replay open |

### Data and encoders

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="spike-format-bridge"></a>[**SPIKE-FORMAT-BRIDGE**](https://github.com/anulum/spike-format-bridge) | Event-format conversion with round-trip and loss evidence.<br>**Interfaces:** Source event files/streams and conversion settings → target formats, correspondence and loss reports. | **Architecture documented** · public scaffold · `spike_format_bridge.conversion.v1` schema & bounded-read offline validator committed; conversion runtime planned |
| <a id="spike-codec-bench"></a>[**SPIKE-CODEC-BENCH**](https://github.com/anulum/spike-codec-bench) | Compression ratio, distortion and computational cost measurements.<br>**Interfaces:** Identified datasets, codec adapters and declared metrics → compression, distortion, runtime and memory results. | **Architecture documented** · public scaffold · implementation planned |
| <a id="spike-encoder-characteriser"></a>[**SPIKE-ENCODER-CHARACTERISER**](https://github.com/anulum/spike-encoder-characteriser) | Sensor-to-spike quality, rate and latency characterisation.<br>**Interfaces:** Continuous-valued stimuli and encoder settings → spikes and measured quality/rate/latency trade-offs. | **Architecture documented** · public scaffold · implementation planned |
| <a id="spike-quality-gate"></a>[**SPIKE-QUALITY-GATE**](https://github.com/anulum/spike-quality-gate) | Versioned event-data quality policies and reports.<br>**Interfaces:** Event streams, conversion context and versioned policy → located quality measurements and policy verdicts. | **Architecture documented** · public scaffold · `event_data_quality.report.v1` schema & bounded offline validator committed; policy evaluation runtime planned |
| <a id="spike-groundtruth"></a>[**SPIKE-GROUNDTRUTH**](https://github.com/anulum/spike-groundtruth) | Reproducible, labelled and sealed stimulus streams.<br>**Interfaces:** Generator identity, parameters and seeds → reproducible stimulus streams, labels and provenance. | **Architecture documented** · public scaffold · `groundtruth_stimulus.manifest.v1` schema & bounded offline validator committed; stimulus generators planned |

### Numerical behaviour and conformance

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="snn-divergence-harness"></a>[**SNN-DIVERGENCE-HARNESS**](https://github.com/anulum/snn-divergence-harness) | Cross-runtime SNN comparisons against declared numerical oracles.<br>**Interfaces:** Network/input specification, backend adapters and declared oracle → comparison outcomes and reproducing counterexamples where found. | **Architecture documented** · public scaffold · `oracle.v1` & `report.v1` wire schemas and bounded-read validator committed; divergence runtime planned |
| <a id="sc-stream-prover"></a>[**SC-STREAM-PROVER**](https://github.com/anulum/sc-stream-prover) | Realised stochastic arithmetic errors compared with declared bounds.<br>**Interfaces:** Arithmetic experiment, stream sources and error budget → realised error, bound comparisons and stream-length results. | **Architecture documented** · public scaffold · implementation planned |
| <a id="randomness-witness"></a>[**RANDOMNESS-WITNESS**](https://github.com/anulum/randomness-witness) | Random and low-discrepancy source qualification for a declared use.<br>**Interfaces:** Source identity, captured streams and intended use → source/capture-specific statistical qualification reports. | **Architecture documented** · public scaffold · implementation planned |
| <a id="mutation-snn"></a>[**MUTATION-SNN**](https://github.com/anulum/mutation-snn) | SNN-specific mutation testing to assess test-suite adequacy.<br>**Interfaces:** Model, passing baseline suite and mutation operators → classified mutant outcomes and test-adequacy findings. | **Architecture documented** · public scaffold · implementation planned |
| <a id="nir-conformance"></a>[**NIR-CONFORMANCE**](https://github.com/anulum/nir-conformance) | Independent checks of versioned NIR import/export semantics.<br>**Interfaces:** Versioned NIR semantics, reference graphs and import/export adapters → per-primitive conformance outcomes. | **Architecture documented** · public scaffold · implementation planned |
| <a id="neuro-evidence-bench"></a>[**NEURO-EVIDENCE-BENCH**](https://github.com/anulum/neuro-evidence-bench) | Shared benchmark-plan execution and verifiable result contracts.<br>**Interfaces:** Sealed benchmark plan and admitted execution/instrument providers → evidence-bound results and comparisons. | **Architecture documented** · public repository · validation tooling; runtime in development |
| <a id="spike-calibrator"></a>[**SPIKE-CALIBRATOR**](https://github.com/anulum/spike-calibrator) | Classifier-confidence calibration and deployment-placement drift.<br>**Interfaces:** Model, datasets, confidence definition and shift protocol → classifier-calibration and placement-drift reports. | **Architecture documented** · public scaffold · implementation planned |

### Hardware measurements

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="loop-timing-witness"></a>[**LOOP-TIMING-WITNESS**](https://github.com/anulum/loop-timing-witness) | Timing instrument for loop and accelerator latency, jitter, deadlines, fault response and energy measurements.<br>**Interfaces:** Loop/accelerator profile, original event captures and instrument context → timing, deadline and fault-response evidence; energy uses its own measurement source. | **Implemented and tested in simulation** · board qualification needs hardware · [documentation](https://anulum.github.io/loop-timing-witness/) · [roadmap](https://github.com/anulum/loop-timing-witness/blob/main/ROADMAP.md) · [status above](#what-exists-today) |
| <a id="bitstream-evidence-ci"></a>[**BITSTREAM-EVIDENCE-CI**](https://github.com/anulum/bitstream-evidence-ci) | Reproducible FPGA build inputs, toolchain and bitstream evidence.<br>**Interfaces:** Pinned HDL, constraints, tools and build conditions → original build outputs and reproducibility evidence. | **Architecture documented** · public scaffold · implementation planned |
| <a id="plasticity-witness"></a>[**PLASTICITY-WITNESS**](https://github.com/anulum/plasticity-witness) | Measured physical learning-rule updates compared with fixed-point oracles.<br>**Interfaces:** Learning-rule protocol, physical update captures and independent oracle → update-level or declared distributional comparisons. | **Architecture documented** · public scaffold · implementation planned |
| <a id="aer-link-witness"></a>[**AER-LINK-WITNESS**](https://github.com/anulum/aer-link-witness) | Address-event link throughput, loss, reordering and starvation.<br>**Interfaces:** Traffic patterns, link/router under test and original event captures → throughput, loss, ordering and service-delay results. | **Architecture documented** · public scaffold · implementation planned |
| <a id="reliability-witness"></a>[**RELIABILITY-WITNESS**](https://github.com/anulum/reliability-witness) | Observed fabric errors and drift within declared exposure limits.<br>**Interfaces:** Identified workloads, valid exposure and observed conditions/events → error-rate bounds and drift reports. | **Architecture documented** · public scaffold · implementation planned |
| <a id="sim-real-witness"></a>[**SIM-REAL-WITNESS**](https://github.com/anulum/sim-real-witness) | Simulation-to-fabric divergence for a declared implementation pair.<br>**Interfaces:** Matched network/input identities and simulation/fabric observations → scoped divergence and budget comparisons. | **Architecture documented** · public scaffold · implementation planned |

### Deployment and assurance

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="deploy-pack"></a>[**DEPLOY-PACK**](https://github.com/anulum/deploy-pack) | Installable deployment units bound to their supporting evidence.<br>**Interfaces:** Target artefacts, provenance and policy-required evidence → verifiable deployment units and installation/update records. | **Architecture documented** · public scaffold · implementation planned |
| <a id="field-ops-witness"></a>[**FIELD-OPS-WITNESS**](https://github.com/anulum/field-ops-witness) | Deployment health, drift, timing and coverage against baselines.<br>**Interfaces:** Unit identity, deployment envelope and observed telemetry → health/drift findings with coverage and gaps explicit. | **Architecture documented** · public scaffold · implementation planned |
| <a id="flight-recorder"></a>[**FLIGHT-RECORDER**](https://github.com/anulum/flight-recorder) | Bounded on-unit event and state histories for incident investigation.<br>**Interfaces:** Declared on-unit capture scope and event/state observations → bounded histories and gap-aware incident reconstruction. | **Architecture documented** · public scaffold · implementation planned |
| <a id="neuro-safety-case"></a>[**NEURO-SAFETY-CASE**](https://github.com/anulum/neuro-safety-case) | Scoped assurance arguments and explicit evidence gaps for human assessment.<br>**Interfaces:** Claim structure and evidence bindings → visible assurance gaps and assessor-oriented exports for human review. | **Architecture documented** · public scaffold · implementation planned |

SC-NC-BENCH owns workload-specific benchmark suites and their run evidence.
NEURO-EVIDENCE-BENCH provides the shared plan-execution and result protocol that
those suites and Studio can consume. LOOP-TIMING-WITNESS measures timing;
AER-LINK-WITNESS assesses event-link behaviour. These boundaries keep domain
workloads, shared tooling and physical measurements distinct.

## General circuit-design platform

The group is designing a general platform connecting circuit specifications,
simulation, implementation, physical design, assembly and measured hardware.
It is intended for analogue, digital and mixed-signal designs from the beginning,
with explicit extension points for other physical domains and technologies.
SC-NeuroCore would be one application of that platform; the general platform
would be usable without neuron models or an SNN runtime.

The eighteen names below are adopted destinations for the new family, each with a
public repository. Three foundation destinations (`CIRCUIT-CORE`, `CIRCUIT-FLOW`
and `CIRCUIT-TECHNOLOGY`) now host versioned contract wire schemas and offline
validators bound to `EVIDENCE-MANIFEST-TOOLKIT`; the remaining fifteen remain
public scaffold repositories. Actual
tool, process, device and manufacturing support is qualified per operation and
published with its limitations. No tapeout or manufacturing schedule is announced.

### Coverage and separate semantics

| Design family | Intended scope and distinct requirements |
| --- | --- |
| Digital | Synchronous and asynchronous logic, control, processors, accelerators and memories; FPGA and ASIC implementations, clocks/reset, equivalence, timing and testability. |
| Analogue | Signal conditioning, references, filters, oscillators, sensors and power circuits; continuous device behaviour, stability, noise, variability and operating limits. |
| Mixed-signal | Data converters, timing circuits, sensor interfaces and digitally assisted analogue; explicit sampling, thresholds, event timing and continuous/discrete coupling. |
| RF and coupled fields | RF/microwave structures, signal/power integrity and electrothermal or electromechanical effects; specialised models, geometry, meshes and boundary conditions. |
| Photonic and optoelectronic | Optical circuit/layout models and electrical coupling, with wavelength, mode, polarisation and optical-loss semantics. |
| Device and specialist technologies | Process/device modelling, specialised memories, MEMS and research extensions such as cryogenic circuits, each with its own supported models and validation. |
| Assembly and boards | Die/package/interposer/PCB interfaces, discrete components, heterogeneous chiplets and stacked systems, test fixtures and bring-up. |

Technology profiles would distinguish silicon CMOS/SOI and device families,
SiGe/BiCMOS and high-voltage processes, compound or wide-bandgap materials such
as GaAs, InP, GaN and SiC, optical platforms and specialised functional materials.
Material, substrate, device, process, layout stack and package are separate
attributes. Adding one profile would not imply support for every design or
operation using that material. Emerging or research models would retain their
research status.

<a id="planned-platform-repositories"></a>

### Platform repositories

| Destination | Responsibility | Status |
| --- | --- | --- |
| <a id="circuit-core"></a>[**CIRCUIT-CORE**](https://github.com/anulum/circuit-core) | Neutral design hierarchy, ports, units, parameters, view correspondence and operation contracts.<br>**Interfaces:** Native design views, hierarchy, units and capability descriptions → typed identities, correspondence and operation contracts. | **Architecture documented** · public scaffold · 10 `.v1` wire schemas (envelope, entity reference, design view, operation profile/request, admission, approval, data handling, autonomy envelope, architecture/budget spec) & offline validators committed; runtime planned |
| <a id="circuit-technology"></a>[**CIRCUIT-TECHNOLOGY**](https://github.com/anulum/circuit-technology) | Identified PDK, device, library, verification-deck and assembly profiles with tool compatibility and applicability.<br>**Interfaces:** Identified PDKs, models, libraries, decks and access conditions → applicable technology/tool profiles. | **Architecture documented** · public scaffold · 3 `.v1` wire schemas (`technology_profile`, `facility_readiness_record`, `leaf_cell_binding_map`) & offline validators committed; PDK/facility adapters planned |
| <a id="circuit-flow"></a>[**CIRCUIT-FLOW**](https://github.com/anulum/circuit-flow) | Reproducible circuit workflows, admitted tool dispatch, artefact propagation and recovery.<br>**Interfaces:** Operation graph, admitted providers and input/profile identities → traceable execution, outputs and recovery state. | **Architecture documented** · public scaffold · 3 `.v1` wire schemas (`run_plan`, `run_observation`, `design_step_learning_record`) bound to manifest spine & offline validators committed; DAG dispatcher runtime planned |
| <a id="circuit-digital"></a>[**CIRCUIT-DIGITAL**](https://github.com/anulum/circuit-digital) | Digital simulation, formal/synthesis and implementation adapters, timing and testability intent.<br>**Interfaces:** HDL, elaboration/stimulus parameters and clock/reset constraints → digital simulation, formal or synthesis artefacts. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-analog"></a>[**CIRCUIT-ANALOG**](https://github.com/anulum/circuit-analog) | Circuit/schematic and device-model integration, analogue simulation, sizing and layout constraints.<br>**Interfaces:** Schematic/netlist, compact models and operating/study conditions → raw circuit results, convergence and specification comparisons. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-mixed-signal"></a>[**CIRCUIT-MIXED-SIGNAL**](https://github.com/anulum/circuit-mixed-signal) | Boundary models and co-simulation integration for continuous and discrete participants.<br>**Interfaces:** Continuous/discrete participant views and explicit coupling laws → coordinated results and cross-domain discrepancy evidence. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-physical"></a>[**CIRCUIT-PHYSICAL**](https://github.com/anulum/circuit-physical) | Layout implementation and interchange, extraction and technology-specific physical-check integration.<br>**Interfaces:** Design/layout correspondence, technology decks and constraints → layout, extraction and physical-check results. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-prototyping"></a>[**CIRCUIT-PROTOTYPING**](https://github.com/anulum/circuit-prototyping) | FPGA emulation and prototype runs of one pinned chip design: design intake, ASIC-to-FPGA conversion with every substitution recorded, partition, inter-FPGA links, runs, debug captures and the host side of a hybrid run.<br>**Interfaces:** Pinned RTL and synthesis results, board and toolchain profiles and run plans → prototype run records that name each phase as virtual, built or physical. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-assembly"></a>[**CIRCUIT-ASSEMBLY**](https://github.com/anulum/circuit-assembly) | Die, package, interposer, board and test-fixture integration.<br>**Interfaces:** Die/package/board views, pin/net correspondence and constraints → assembly, manufacturing and test-fixture deliverables. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-acceptance"></a>[**CIRCUIT-ACCEPTANCE**](https://github.com/anulum/circuit-acceptance) | Requirement-specific checks, comparison laws, coverage and scoped acceptance.<br>**Interfaces:** Requirements, declared laws and actual domain results → scoped coverage and acceptance reports. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-lab"></a>[**CIRCUIT-LAB**](https://github.com/anulum/circuit-lab) | Hardware bring-up, instrument integration and traceable characterisation.<br>**Interfaces:** DUT, fixture, method, instrument/calibration and authority → original measurement captures with conditions and uncertainty. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-workbench"></a>[**CIRCUIT-WORKBENCH**](https://github.com/anulum/circuit-workbench) | General design and review workspace using the same headless operations as the library and command-line clients.<br>**Interfaces:** Projects, design views and authorised user actions → headless operation requests and accessible engineering review. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-manufacturing"></a>[**CIRCUIT-MANUFACTURING**](https://github.com/anulum/circuit-manufacturing) | Versioned routes and recipes, material genealogy, work-order and inspection integration, and controlled supplier handoff.<br>**Interfaces:** Accepted packages, approved routes/recipes and material identities → work-order, genealogy, inspection and supplier-handoff records. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-automation"></a>[**CIRCUIT-AUTOMATION**](https://github.com/anulum/circuit-automation) | Admitted equipment capabilities and local execution-provider adapters for instruments, cells and robot tasks.<br>**Interfaces:** Equipment capabilities, local authority and bounded admitted requests → native execution observations and reconciled outcomes. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-learning"></a>[**CIRCUIT-LEARNING**](https://github.com/anulum/circuit-learning) | The learning application of the circuit design process, built on [DIRECTOR-AI](https://github.com/anulum/director-ai): the process-model inventory, grader bundles, study templates and the circuit-graph exchange contract. It trains nothing itself and is never a sign-off verifier.<br>**Interfaces:** Operation profiles, prototype records and sealed grader bundles → study, promotion and rollback records for models that only propose; every operation keeps a no-model path. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-fields"></a>[**CIRCUIT-FIELDS**](https://github.com/anulum/circuit-fields) | Electromagnetic and coupled-field operations, with specialised geometry, meshes and boundary conditions.<br>**Interfaces:** Geometry, materials, mesh, boundaries and excitation → field/port results and declared reduced-model validity. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-photonics"></a>[**CIRCUIT-PHOTONICS**](https://github.com/anulum/circuit-photonics) | Optical design semantics, including wavelength, mode, polarisation, loss and electrical coupling.<br>**Interfaces:** Optical views, technology and wavelength/mode conventions → optical results and electrical/layout correspondence. | **Architecture documented** · public scaffold · implementation planned |
| <a id="circuit-devices"></a>[**CIRCUIT-DEVICES**](https://github.com/anulum/circuit-devices) | Device/TCAD and compact-model work, with process-specific validation.<br>**Interfaces:** Device geometry, material laws, solver controls and reference data → device studies and validated compact-model candidates. | **Architecture documented** · public scaffold · implementation planned |

The three specialist destinations have scaffold repositories; their implementation
starts only when actual supported use cases, maintainers and release ownership justify it. A distinct material, node or adapter does not automatically require
another repository. Every destination follows a module-first implementation
decision; shared foundation packages may initially live in one workspace.
Separate releases require independent consumers, lifecycle and maintainers.
CIRCUIT-PROTOTYPING records FPGA emulation and prototype runs of a chip design; a
prototype is not the chip, and its fit and timing figures are tool estimates.
CIRCUIT-LEARNING studies, grades, promotes and rolls back models that propose design
steps. It trains nothing itself and is never a sign-off verifier; every operation
keeps a no-model path, so the platform is complete without any model. CIRCUIT-ACCEPTANCE aggregates requirement
results; SC-NC-VERIFY retains SNN fidelity and digital formal operations remain
with their actual tool owners.

![Eighteen circuit destinations grouped into shared foundations, domain operations, physical, prototyping and acceptance operations, workspace and production integration, model learning and three specialist destinations. All use explicit contracts; FLOW dispatches admitted providers.](assets/sc_neurocore_circuit_platform_map.svg)

[Open the circuit-platform SVG](assets/sc_neurocore_circuit_platform_map.svg),
[download PNG](assets/sc_neurocore_circuit_platform_map.png), or
[download JPG](assets/sc_neurocore_circuit_platform_map.jpg).
Browse [all circuit destinations](#platform-repositories) and their
[separate design semantics](#coverage-and-separate-semantics).
The destinations share design and technology contracts while retaining
separate domain models and acceptance rules. Their grouping is navigation, and a public scaffold repository does not mean that
its destination is implemented.

### Integration model

![Intended circuit lifecycle from specifications through simulation, implementation and physical verification to planned assembly, manufacturing and laboratory measurements. Measured feedback creates a new design revision. General circuit stages remain planned; existing bounded SC-NeuroCore workflows are shown separately.](assets/sc_neurocore_design_lifecycle.svg)

[Open the lifecycle SVG](assets/sc_neurocore_design_lifecycle.svg),
[download PNG](assets/sc_neurocore_design_lifecycle.png), or
[download JPG](assets/sc_neurocore_design_lifecycle.jpg).
Read the [integration model](#integration-model),
[production responsibilities](#manufacturing-and-laboratory-automation) and
[acceptance milestones](#development-roadmap).

The arrows describe an intended lifecycle. Individual views and operations keep
their own semantics and entry points; an existing RTL, schematic, netlist or
layout can enter at the appropriate stage. Iterations produce versioned successor
designs and preserve their original inputs and results.

The first integration route uses existing open-source tools. Candidates include
[Yosys/OpenROAD/KLayout through OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts),
[xschem](https://xschem.sourceforge.io/stefan/xschem_man/netlisting.html),
[ngspice with supported compact models and digital co-simulation](https://ngspice.sourceforge.io/extras.html),
and [KiCad](https://docs.kicad.org/) for board integration. Specialist tools and
commercial flows would be admitted through explicit tool/technology contracts.
Existing workflow and representation infrastructure, including
[SiliconCompiler](https://docs.siliconcompiler.com/en/latest/),
[LibreLane](https://librelane.readthedocs.io/en/stable/) and
[CIRCT](https://circt.llvm.org/), would be evaluated before building equivalent
functionality. Relevant [Accellera interface and verification standards](https://www.accellera.org/downloads/standards)
would inform supported interchange contracts. Own tools would address
demonstrated integration or engineering requirements.
PDK and IP access, applicable licences and manufacturer requirements remain
specific to the selected target; open tooling alone does not establish
production readiness.

The general platform would reuse the existing evidence, record and measurement
contracts as those capabilities become available. Tool operations would treat
designs, PDK decks and embedded scripts as untrusted executable inputs, with
explicit isolated execution and bounded resources. Instrument drivers and
original calibration associations would have one source owner. The platform
would preserve original artefacts and distinguish simulated, implemented,
manufacturer-accepted and measured results. Digital exactness, analogue error/statistical laws and
specialist physics would retain separate acceptance criteria.

### Manufacturing and laboratory automation

Manufacturing is a planned integration path. Circuit design and simulation
would remain usable without a laboratory, production line or manufacturing
execution system. The supported modes would distinguish supplier handoff,
operator-owned equipment and non-actuating qualification or replay.

CIRCUIT-MANUFACTURING would bind design and technology identities to approved
routes, recipe versions, material genealogy, work orders and inspection results.
It would integrate an existing manufacturing authority and its records rather
than introduce a competing factory-management system. CIRCUIT-AUTOMATION would
provide explicit equipment capabilities and adapters to qualified local execution
providers. Instruments shared with CIRCUIT-LAB would retain one canonical driver
and their original calibration associations.

Platform workflows would dispatch admitted operations through CIRCUIT-FLOW.
Actual control-loop timing, equipment arbitration, interlocks and protective
responses would remain with the qualified local controller and site authority.
A circuit view, manufacturing recipe, robot task and measurement record would
keep distinct semantics. Lost acknowledgements or restarts must be reconciled
against actual equipment state; they cannot authorise blind physical replay.

The first operating integration would use read-only equipment observations and
real material records. Supervised operations, robot handling, lithography or
other specialist processes would require their own selected equipment, process
window, calibration, inspection, failure and recovery evidence. Bounded unattended
operation would require an explicit qualified operating envelope and intervention
path. No automated fabrication capability or machine-control permission is
announced by this architecture.

### Effect on the SC-NeuroCore split

The thirteen SC-NC destinations remain the neuromorphic decomposition.
Three workbench packages leave the SC-NC graph for the circuit platform:
`asic_flow` to [CIRCUIT-PHYSICAL](#circuit-physical), `chiplet` to
[CIRCUIT-ASSEMBLY](#circuit-assembly) and `optics` to
[CIRCUIT-PHOTONICS](#circuit-photonics). They must leave without importing
SC-NeuroCore code.
SC-NC-COMPILER would retain model-specific numerical semantics and lowering;
SC-NC-HARDWARE would retain SNN target and runtime integration. They could
consume admitted general circuit operations through optional adapters.
SC-NC-VERIFY would retain domain fidelity checks, and SC-NC-STUDIO could expose
those operations to its users.

Execution profiles would support admitted local, cloud, cluster and future
environments; the architecture is not tied to the current machines. Actual
provider resources, data/IP access and isolation would be checked per operation.

The generic platform would have no production dependency on SC-NeuroCore.
Simulation and learning users would not acquire mandatory PDK, physical-design
or laboratory installations. The existing parent-stability and separately
reviewed extraction gates still apply. Open implementation, native-runtime,
scientific and hardware obligations remain requirements of their actual
components; an architecture document does not complete them.

### Development roadmap

![Two-track architecture and admission-gate roadmap showing the bottom-up six-layer general circuit platform on the left (Layer 0 evidence spine through Layer 5 laboratory, manufacturing and automation with explicit admission gates between layers) paired with the six-milestone neuromorphic workbench transition ladder on the right, separated by a strict zero-import isolation boundary.](assets/sc_neurocore_roadmap_layers_gates.svg)

[Open the architecture layers and admission-gates SVG](assets/sc_neurocore_roadmap_layers_gates.svg).

The general circuit platform builds strictly bottom-up across six architectural layers. Each layer admits the next only when its contract and verification gate passes:

| Layer | Repositories | Role and dependency rule | Current stage (2026-12-02) |
| --- | --- | --- | --- |
| Layer 0 — Evidence spine | `EVIDENCE-MANIFEST-TOOLKIT` | Canonical bytes, digests, signed statements, trust snapshots and clock-bound provenance consumed by all higher layers. | Offline runtime & 17 schemas under development (`0.0.0.dev0`). |
| Layer 1 — Neutral contract & technology kernel | `CIRCUIT-CORE`, `CIRCUIT-TECHNOLOGY` | Domain-free design views, operation profiles, admission/approval/autonomy envelopes, technology profiles, facility readiness and leaf-cell binding maps; zero neural dependency. | 14 `.v1` wire schemas & offline validators committed; runtime planned. |
| Layer 2 — Deterministic orchestration | `CIRCUIT-FLOW` | DAG dispatcher with deterministic no-model baseline, crash quarantine, branch re-verification and provenance-complete learning records. | 3 `.v1` wire schemas & offline validators committed; dispatcher planned. |
| Layer 3 — Domain & physical engines | `CIRCUIT-DIGITAL`, `CIRCUIT-ANALOG`, `CIRCUIT-MIXED-SIGNAL`, `CIRCUIT-PHYSICAL`, `CIRCUIT-PROTOTYPING`, `CIRCUIT-ASSEMBLY` (plus specialist `CIRCUIT-FIELDS`, `CIRCUIT-PHOTONICS`, `CIRCUIT-DEVICES`) | Isolated execution of open-source and admitted EDA tools with separate domain error laws and recorded ASIC-to-FPGA substitutions. | Public scaffolds; implementation opens per domain after Layer 1–2 gates pass. |
| Layer 4 — Acceptance, workspace & bounded learning | `CIRCUIT-ACCEPTANCE`, `CIRCUIT-WORKBENCH`, `CIRCUIT-LEARNING` | Requirement aggregation, accessible headless UI and bounded proposal-model grading (never sign-off authority). | Public scaffolds; consumes Layer 2–3 outputs. |
| Layer 5 — Laboratory, manufacturing & automation | `CIRCUIT-LAB`, `CIRCUIT-MANUFACTURING`, `CIRCUIT-AUTOMATION` | Traceable hardware bring-up, supplier handoff, material genealogy and admitted local equipment adapters with local protective control. | Public scaffolds; starts strictly read-only after Layer 3–4 gates pass. |

| Milestone (in order) | Intended result | Admission gate (evidence required before advancing) | Current status |
| --- | --- | --- | --- |
| 1. Architecture and contract schemas | Accepted ownership, design/view, orchestration and technology wire schemas, tool boundaries and compatibility policy. | Versioned `.v1` schemas bound to the manifest spine, offline validators passing in CI, and reviewed compatibility rules with unsupported cases explicit. | **In progress** (17 schemas committed across `CIRCUIT-CORE`, `CIRCUIT-FLOW`, `CIRCUIT-TECHNOLOGY`; remaining domain schemas open). |
| 2. Qualified design operations | Usable Layer 2–3 digital and analogue operations with selected real open-source tools (`Yosys`/`OpenROAD`, `xschem`/`ngspice`, `KiCad`) and technology profiles. | Installed library/CLI workflows, isolated execution of untrusted decks, real simulation/implementation outputs and failure/recovery checks on deterministic no-model paths. | **Planned** (gated on Milestone 1 runtime kernel). |
| 3. Integrated mixed-signal workflow | Real continuous/discrete participants, `CIRCUIT-ACCEPTANCE` and `CIRCUIT-WORKBENCH` over the same headless operations. | Non-neural digital, analogue and mixed-signal reference designs, cross-view correspondence, coupling/error checks and reproducible re-runs. | **Planned** (gated on Milestone 2). |
| 4. Manufacturing preparation | Consistent physical, die/package/board, prototype-substitution and test deliverables for a selected target. | Applicable physical checks (DRC/LVS/extraction), testability, actual manufacturer review and accepted fabrication/assembly conditions. | **Planned** (gated on Milestone 3). |
| 5. Measured hardware and extensions | Characterised physical implementations and independently qualified specialist profiles (`CIRCUIT-FIELDS`, `CIRCUIT-PHOTONICS`, `CIRCUIT-DEVICES`). | Original DUT/instrument/calibration identities, uncertainty budgets, measured-versus-predicted comparisons (`SIM-REAL-WITNESS`, `LOOP-TIMING-WITNESS`) and compatibility evidence. | **Planned** (gated on Milestone 4 and physical test hardware). |
| 6. Qualified manufacturing operations | Selected supplier, laboratory or cell integration with controlled material and process records. | Read-only provider round-trips, approved route/recipe identities, qualified local protective controllers, supervised operation and inspection/recovery evidence before any actuated or unattended claim. | **Planned** (gated on Milestone 5 and site authority). |

Milestone 1 (architecture, contract schemas and offline validators) is the current stage. Implementation stages
depend on accepted boundaries, supplier contracts and actual engineering
capacity. Publicly documented measured designs, such as the
[OpenFASOC temperature-sensor tapeout](https://openfasoc.readthedocs.io/en/latest/tapeouts.html),
would provide external comparison references after their source/data and
measurement conditions are admitted.

These milestones describe intended capability and acceptance. They carry no
release dates and do not announce packages, fabricated devices or specialist
support that has not been demonstrated. The original workbench and component
transition continues under its existing stability and migration requirements.

## Neuromorphic transition roadmap

The thirteen destinations follow the retained workbench's stability gates.
Milestones describe the exact admission gates required before advancing; no extraction date is
announced and current users continue with the existing package.

| Milestone (in order) | Intended result | Admission gate (evidence required before advancing) | Current status |
| --- | --- | --- | --- |
| 1. v4.3.0 workbench hardening & compiler qualification | Land the reviewed numerical, Studio, codec, security, quantisation, multi-target FPGA calibration, Dense formal induction and AXI stream-counter fixes onto `main`, clear all CI/security checks and tag v4.3.0. | All local and remote CI workflows green, 100 % covered Python statement/branch coverage, all 89 source-bound benchmark gates passing, compiler-bound co-simulation receipts current, strict MkDocs and security scanners clean. | **Active** (v4.2.0 released; verified v4.3.0 queue landing sequentially on `main`). |
| 2. Retained workbench stability | Complete the remaining retained component, model-fidelity, Studio and split-import obligations before any extraction. | Reviewed behaviour, native and scientific evidence, reproducible workflows, zero unexcused cross-boundary imports in the split import gate, and applicable stability gates across the retained programme. | **In progress** (responsibility-aligned architecture tests & split import gate active on `main`). |
| 3. Component boundaries | Versioned public APIs, dependency and package boundaries for the thirteen destinations. | Reviewed contracts, real consumers, compatibility checks and explicit optional dependencies matching `tools/sc_nc_split_map.json`. | **Specified** (dependency order & split map committed; public versioned extraction APIs open). |
| 4. First qualified extraction | An independently installable component (following the import order starting from `SC-NC-CORE`) consumed by the workbench. | Installed producer and separate consumer workflows, matching numerical/artefact behaviour, release ownership and migration guidance. | **Planned** (gated on Milestones 2–3). |
| 5. Progressive migration | Extract further components only when each accepted boundary is qualified, and move `asic_flow`, `chiplet` and `optics` to their circuit-platform destinations without importing SC-NeuroCore code. | Per-component packaging, compatibility, documentation, parity and benchmark evidence where applicable; supported workbench workflows preserved. | **Planned** (gated on Milestone 4). |
| 6. Integrated component ecosystem | Workbench and specialised consumers use maintained versioned interfaces alongside qualified witness and evidence tools. | End-to-end cross-component workflows, maintained releases, signed evidence provenance and published migration/support contracts. | **Planned** (gated on Milestone 5). |

## What the system must be able to prove

![Visual readiness scorecard mapping all ten falsifiable target-capability claims to their settling evidence anchors and honest 2026-11-28 status across canonical main or simulation, reviewed v4.3.0 staging or committed version-1 wire schemas, and open physical hardware or planned runtimes.](assets/sc_neurocore_capability_proof_matrix.svg)

[Open the testable-capabilities scorecard SVG](assets/sc_neurocore_capability_proof_matrix.svg).

The programme treats architectural claims and delivered capabilities as falsifiable engineering obligations. Every target capability below is stated as a testable claim, paired with the concrete evidence required to settle it and its honest status on 2026-11-28.

| Target capability (testable claim) | Evidence required to settle the claim | Status today (2026-11-28) |
| --- | --- | --- |
| **1. Cross-backend numerical fidelity:** For every admitted neuron, synapse and codec contract, Python and Rust (plus declared polyglot lanes) reproduce bit-identical or declared-tolerance outputs under fixed seeds and fail closed on non-finite or out-of-domain inputs. | Deterministic cross-backend parity suites, 100 % statement and branch coverage on covered modules, and passing source-bound multi-backend benchmark regression gates. | **Met for admitted workbench models and codecs on `main`** (89 source-bound gates passing; Lapicque CI source-gate and remaining solver/numerics hardenings reviewed in the active v4.3.0 queue; research-only models remain explicitly scoped). |
| **2. Overflow-free quantisation and compiler-bound readiness:** Fixed-point quantisation preserves the full signed 64-bit integer range without wrap-around and invalidates stale co-simulation readiness receipts automatically whenever compiler sources change. | 100 % statement and branch quantisation suites, fresh compiler-bound Icarus co-simulation receipts, and passing profile-ledger, evidence-ledger and Studio seal checks. | **Verified in reviewed v4.3.0 staging; awaiting canonical `main` commit** (baseline quantisation and automated ledger/seal checks are live on `main`). |
| **3. Calibrated FPGA resource bounds and explicit out-of-domain refusal:** For admitted graphs on calibrated FPGA targets (iCE40 UP5K, ECP5, Zynq-7000/UltraScale+), emitted RTL carries tool-calibrated resource bounds and explicitly refuses calibrated estimates (or labels uncalibrated heuristics) outside the measured domain. | Committed Yosys/nextpnr/Vivado calibration tables, paired native/Icarus/CIRCT simulation observations, separated generic vs iCE40 primitives, and automated fit/violation/refusal tests. | **Partially met on `main` (base iCE40 resource feedback); widened 872-graph iCE40 and ECP5/Zynq calibration and refusal verified in reviewed v4.3.0 staging** (synthesis and place-and-route tool estimates only; physical board measurements open). |
| **4. Parameter-scoped formal hardware invariants:** Core stochastic hardware blocks satisfy bounded model checking and k-induction invariants over arbitrary fixed positive 32-bit stream lengths, and guarantee summaries never propagate proofs across changed RTL parameters. | Committed SymbiYosys `.sby` proofs with non-vacuous assertion and cover reachability, plus automated guarantee-summary and evidence-packet scope checks. | **Met for the committed RTL formal suite on `main`; Dense arbitrary-32-bit-window k-induction and iCE40 lookup non-inheritance guard verified in reviewed v4.3.0 staging.** |
| **5. Long-stream hardware spike counting without wrap:** The top-level AXI firing-rate bank counts spikes accurately across and beyond 65,536-clock streams without 16-bit counter rollover. | Native RTL lifecycle simulation past 65,536 clocks reading actual AXI registers, formal top-level BMC/cover, and same-tool 10-module synthesis comparison. | **Verified in reviewed v4.3.0 staging; awaiting canonical `main` commit** (simulation, bounded formal and synthesis evidence; physical board open). |
| **6. Integrity-checked neural recording and cross-backend codec parity:** Neural waveform (`WFC2`/`WFCX`) and spike-raster codecs round-trip bit-identically between Python and Rust within bounded memory, reject malformed or lossy-substituted payloads, and publish Studio recording artefacts strictly upon job completion. | Cross-backend bit-exact encoding/decoding matrices across optional compression profiles (`zstandard`, `PyWavelets`, `zlib`), malformed-frame refusal suites, installed-wheel tests and Studio browser E2E checks. | **Met for core codecs, lossless simulation spike recording export, bounded AER raster transport and standalone Studio recording on `main`; completion-only Studio publication verified in reviewed v4.3.0 staging.** |
| **7. Tamper-evident provenance and fail-closed offline verification:** Any benchmark, simulation or hardware claim binds cryptographically to exact source, schema, environment and time-source digests, refusing altered, incomplete or uncalibrated inputs offline. | Canonical-byte digest tests, signed-statement and root-signed successor-snapshot suites, NTP/timesyncd qualification refusal tests, and `benchmark_evidence_gate` checks. | **Met for `SC-NEUROCORE` committed benchmark gates on `main` and `EVIDENCE-MANIFEST-TOOLKIT` offline runtime under development (`0.0.0.dev0`); standalone released signing/verification package and cross-repo production adoption open.** |
| **8. Deterministic, uncertainty-bounded hardware loop timing:** Real-time control/accelerator latency, jitter, deadline misses and fault responses are measured with fabric timestamps and calibrated confidence bounds cross-checked against external reference pulses. | Bit-exact C/Rust/RTL simulation with 100 % coverage, FPGA place-and-route timing closure, and calibrated PolarFire SoC Icicle Kit board captures. | **Met in simulation and Libero SoC 2026.1 MPFS250T place-and-route (`LOOP-TIMING-WITNESS` v0.4.0); physical board qualification blocked awaiting PolarFire SoC Icicle Kit hardware.** |
| **9. Domain-neutral, model-optional general circuit execution:** Non-neural digital, analogue and mixed-signal reference designs run reproducibly through `CIRCUIT-CORE`, `CIRCUIT-TECHNOLOGY` and `CIRCUIT-FLOW` with untrusted-deck isolation, preserved original artefacts and a deterministic no-model baseline. | Versioned `.v1` wire schemas validated offline, installed open-source tool adapters (`Yosys`/`OpenROAD`, `xschem`/`ngspice`, `KiCad`), and reproducible multi-domain reference runs. | **Contract schemas and offline validators committed (`CIRCUIT-CORE` 10, `CIRCUIT-FLOW` 3, `CIRCUIT-TECHNOLOGY` 3); execution dispatcher and tool adapters planned.** |
| **10. Traceable hardware bring-up, laboratory and manufacturing integration:** Physical DUT measurements, supplier handoffs and admitted equipment operations preserve original instrument calibrations, material genealogy and local protective control without blind physical replay. | Read-only instrument/MES round-trips, matched simulation-versus-hardware divergence reports (`SIM-REAL-WITNESS`), facility-readiness records and site-authority qualification evidence. | **Architecture and `facility_readiness_record.v1` schema specified (`CIRCUIT-TECHNOLOGY`); laboratory, physical bring-up and manufacturing integration open.** |

Since this review, three of the staged items have landed on `main`: the 32-bit AXI long-stream counter
fix (claim 5), the quantisation and plasticity numerics hardening (claim 2) and the Dense
measured-window induction (claim 4); `CIRCUIT-TECHNOLOGY` has added a fourth wire schema (claim 9).
The next review of the scorecard restates every status.

## How the transition will work

The retained programme must reach its evidenced stability gates before
extraction. Each component then needs a reviewed API, dependency boundary,
packaging contract, compatibility checks and a migration guide. The workbench
will integrate components through those contracts as they become available.
There is no announced split date or migration deadline.

For current use, continue with the existing
[SC-NeuroCore installation profiles](guides/install_profiles.md) and
[getting-started guide](guides/getting-started.md). This map introduces the
repository organisation; it does not announce a package-name change or ask
users to migrate now. Release notes and migration guides will describe any
future import or installation changes before users need to act.

Use the [product overview](product_overview.md) for today's workflow and
[evidence boundary](benchmarks/cross_framework.md) when evaluating results.
Measurement, verification and assurance tools will report scoped evidence;
certification and deployment approval require the applicable human assessment.

## Reading paths by role

<div class="grid cards" markdown="1">

- **Modeller or researcher**

    [Installation](guides/install_profiles.md) → [getting started](guides/getting-started.md)
    → [neuron APIs](api/neurons.md), [model zoo](api/model_zoo.md) and
    [Studio manual](studio/manual/index.md).

- **Hardware engineer**

    [Compiler APIs](api/compiler.md) → [hardware abstraction](api/hardware.md)
    → [target profiles](guides/hardware_profiles.md) and
    [hardware evidence](studio/manual/hardware.md).

- **Evaluator or reviewer**

    [Cross-framework evidence](benchmarks/cross_framework.md) →
    [benchmark contracts](api/benchmarks.md), [verification](api/verification.md)
    and the [process map](#processes-and-interfaces).

- **Partner or investor**

    [Product overview](product_overview.md) → [where your team fits](#where-your-team-fits)
    → [target state](#where-the-programme-is-heading), [current status](#what-exists-today), [licensing](#public-workbench-and-future-products),
    [neuromorphic transition](#neuromorphic-transition-roadmap) and
    [circuit milestones](#development-roadmap).

</div>

## Abbreviations

<details class="info" markdown="1">
<summary>Engineering and technology terms used on this page</summary>

| Term | Meaning |
| --- | --- |
| AER | Address-event representation: an event interface carrying source addresses. |
| API | Application programming interface. |
| ASIC | Application-specific integrated circuit. |
| AXI | Advanced eXtensible Interface: on-chip bus protocol used for register and stream transport. |
| BMC | Bounded model checking: formal verification up to a declared step depth. |
| BiCMOS | Bipolar and complementary metal-oxide-semiconductor devices in one process. |
| CIRCT | Circuit IR Compilers and Tools: LLVM-based hardware compiler infrastructure. |
| CMOS | Complementary metal-oxide-semiconductor technology. |
| CRC | Cyclic redundancy check: integrity checksum (not cryptographic authentication). |
| DAG | Directed acyclic graph. |
| DRC / LVS | Design rule check / layout versus schematic physical verification. |
| DSP | Digital signal processing hardware block. |
| DUT | Device under test. |
| EDA | Electronic design automation. |
| EM | Electromagnetic. |
| MES | Manufacturing execution system. |
| FPGA | Field-programmable gate array. |
| GaAs / GaN | Gallium arsenide / gallium nitride. |
| HDL | Hardware description language. |
| IDE | Integrated development environment. |
| InP | Indium phosphide. |
| IP | Intellectual property; reusable design blocks in circuit engineering. |
| IR | Intermediate representation used between design or compiler stages. |
| ISI | Inter-spike interval: time delta between consecutive spikes. |
| LFSR | Linear-feedback shift register. |
| LFP | Local field potential. |
| LUT | Look-up table logic element in an FPGA. |
| MEMS | Microelectromechanical systems. |
| MPI | Message Passing Interface for distributed computation. |
| NIR | Neuromorphic Intermediate Representation for exchanging neural graphs. |
| NTP | Network Time Protocol. |
| PCB | Printed circuit board. |
| PDK | Process design kit: process-specific device, layout and verification resources. |
| PyO3 | Rust bindings for Python interfaces and extension modules. |
| QAT | Quantisation-aware training. |
| RF | Radio frequency. |
| RNG | Random-number generator. |
| RTL | Register-transfer level, a digital hardware representation. |
| SBOM | Software bill of materials: the inventory of a release's components. |
| SC | Stochastic computing. |
| SiC / SiGe | Silicon carbide / silicon-germanium. |
| SIMD | Single instruction, multiple data. |
| SNN | Spiking neural network. |
| SOI | Silicon on insulator. |
| TCAD | Technology computer-aided design for device and process modelling. |
| UI / CLI | User interface / command-line interface. |
| WFC2 / WFCX | Version 2 and legacy waveform container wire formats. |

</details>

## Get involved

Use [GitHub issues](https://github.com/anulum/sc-neurocore/issues) for reproducible
problems or a concrete contribution proposal, and
[discussions](https://github.com/anulum/sc-neurocore/discussions) for workflow and
integration questions. Include the affected model, package/profile, inputs and
evidence boundary so the discussion reaches the relevant responsibility.

For research collaboration, manufacturing integration, commercial licensing or
partnership/IP enquiries: [www.anulum.li](https://www.anulum.li) |
[protoscience@anulum.li](mailto:protoscience@anulum.li).

When citing the software, use the versioned
[CITATION.cff metadata](https://github.com/anulum/sc-neurocore/blob/main/CITATION.cff)
and identify the release used. Project-level citation does not replace the
original model publication or the provenance of a particular dataset or result.

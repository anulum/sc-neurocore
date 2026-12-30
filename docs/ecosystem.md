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

_Last reviewed: 2026-12-28 against each repository's canonical local main.
Repository mirroring, package release and physical qualification have their
own evidence._

<div class="grid cards" markdown="1">

- **Use the workbench today**

    Start with [installation profiles](guides/install_profiles.md) and
    [getting started](guides/getting-started.md). For the visual workbench,
    see [SNN Studio](#snn-studio) and its [manual](studio/manual/index.md).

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
| Neuromorphic workbench and components | SC-NeuroCore brings simulation, learning, analysis, acceleration, compilation, neural codecs and experimental Studio workflows together. Its current public release is v4.3.0. Thirteen component repositories define focused extraction boundaries and versioned interfaces. |
| Evidence and measurement | Twenty-six projects cover evidence records, benchmarking, data quality, numerical conformance, timing, deployment and assurance. LOOP-TIMING-WITNESS v0.4.0 is released with simulation and routed FPGA evidence. Its physical board measurements remain open. EVIDENCE-MANIFEST-TOOLKIT v0.1.0 and SPIKE-LOG v0.1.1 are first source releases with tested offline commands. |
| General circuit engineering | Twenty-two destinations cover integrated and discrete electronics, from component and technology data through chip and board design, packaging, enclosures and supported engineering tools. The core, flow and technology repositories carry 17 versioned wire schemas between them. |
| Laboratory and production integration | The planned path covers supplier handoff, pilots, series production, service, and owner-controlled integration of instruments and equipment. Manufacturing and automation consume the same versioned design and evidence identities and leave protective control with local authorities. |

The [catalogue by repository](#programme-overview) and its [machine-readable inventory](assets/sc_neurocore_programme_catalogue.json) include the intended scope
and the supported delivery boundary. Scoped releases and migration guides
accompany the workbench transition.

## How to read status

| Label | Meaning on this page |
| --- | --- |
| **Existing** | A current repository and usable package surface with its own documented maturity and supported workflows. |
| **Scaffold** | The canonical repository contains its foundation and validation infrastructure. Installed domain runtimes and services require separate evidence. |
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

The maps share **62 entries: 1 workbench + 13 neuromorphic destinations +
26 measurement and evidence projects + 22 circuit destinations**. The catalogue
marks the stage of each destination. Diagrams show engineering handoffs
and responsibility. Consult a destination's release and evidence records
for what can be installed, operated or relied on in a qualified process.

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
| Packaging, printed circuit boards (PCB) and assembly | [CIRCUIT-PCB](#circuit-pcb), [CIRCUIT-ASSEMBLY](#circuit-assembly) | Connect chips, packages and circuit boards into one testable assembly.<br>Contribute die/package/board interfaces, stackups or test-fixture integration; consume consistent assembly deliverables. | Pin/bump/net correspondence, orientation/units, constraints and manufacturing/test inputs. |
| Component, schematic and board design | [CIRCUIT-COMPONENTS](#circuit-components), [CIRCUIT-SCHEMATICS](#circuit-schematics), [CIRCUIT-PCB](#circuit-pcb) | Qualify parts, compile schematic connectivity, design a board for a declared stackup and prepare it for inspection. | Part identity and lifecycle, typed symbols and footprints, canonical netlist, board rules and fabrication-test equivalence. |
| Power and protective electronics | [CIRCUIT-POWER-AND-INTERLOCKS](#circuit-power-and-interlocks), [CIRCUIT-SCHEMATICS](#circuit-schematics), [CIRCUIT-LAB](#circuit-lab) | Specify and review power domains, isolation, hardwired protection and test coverage. | Power-tree budgets, fault analysis, proof-test observations and local safety authority. |
| Mechanical CAD, materials and additive processes | [CIRCUIT-ASSEMBLY](#circuit-assembly), [CIRCUIT-MANUFACTURING](#circuit-manufacturing), [CIRCUIT-FIELDS](#circuit-fields), [CIRCUIT-LAB](#circuit-lab) | Join PCB, package, fixture and enclosure revisions. Define materials, hybrid assemblies and process capability. | Native parametric source, coordinate frames and tolerances, neutral solid, manufacturing geometry, qualified routes and lot-level inspection. |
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

[Open the print-friendly page](https://anulum.github.io/sc-neurocore/assets/sc_neurocore_ecosystem_print.html) for a
standalone reading and browser-print version. [HTML source](assets/sc_neurocore_ecosystem_print.html).

## Programme overview

![All 62 programme entries individually described: the SC-NEUROCORE workbench, 13 neuromorphic extraction destinations, 26 measurement and evidence projects and 22 general circuit destinations. Documented architecture and implementation status are separate. Intended integrations are not a package dependency graph or a declaration of qualified manufacturing.](assets/sc_neurocore_group_map.svg)

[Open the full-size SVG](assets/sc_neurocore_group_map.svg),
[download PNG](assets/sc_neurocore_group_map.png), or
[download JPG](assets/sc_neurocore_group_map.jpg).

Browse the catalogue by responsibility:
[neuromorphic components](#specialized-repositories),
[measurement and evidence tools](#supporting-tools), or
[general circuit destinations](#platform-repositories).
The companion views explain the process interfaces, circuit family and lifecycle.

## Processes and interfaces

![Intended process and artefact interfaces for all 62 programme entries. Neuromorphic development and general circuit engineering retain separate semantics, optional adapters and one traceable evidence chain. Feedback creates successor revisions. Arrows show architectural handoffs, not implemented dependencies or physical operating permission.](assets/sc_neurocore_process_map.svg)

[Open the process and interface SVG](assets/sc_neurocore_process_map.svg),
[download PNG](assets/sc_neurocore_process_map.png), or
[download JPG](assets/sc_neurocore_process_map.jpg).
Follow the [integration contracts](#integration-model),
[measurement responsibilities](#supporting-tools) and
[production path](#manufacturing-and-laboratory-automation) in the text.

This companion view places all 62 entries in their intended engineering flows.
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

<small>© Concepts 1996–2026 · Code 2020–2026 · Miroslav Šotek / ANULUM · <a href="https://orcid.org/0009-0009-3560-0851">ORCID 0009-0009-3560-0851</a> · <a href="https://www.anulum.li">anulum.li</a> · <a href="https://protoscience.eu">protoscience.eu</a> · <a href="mailto:protoscience@anulum.li">protoscience@anulum.li</a><br><a href="https://github.com/anulum/sc-neurocore/blob/main/NOTICE.md#text-and-data-mining-reservation">Text and data mining and AI training reserved. Prior permission required beyond the licence.</a></small>

The diagram summarises the four programme lines. Detailed project ownership
appears in the tables and full-size maps; physical control remains with the
qualified local controller and site authority.

### Partner entry map

![Partner disciplines mapped to all 62 programme entries, with contribution and first-interface guidance. Participation may span lanes; architecture and delivery remain separate.](assets/sc_neurocore_partner_entry_map.svg)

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

The target connects a design decision to its implementation, its measured
behaviour and a subsequent engineering revision. The workbench stays usable
while the component transition proceeds. The circuit and manufacturing paths
add independently reviewable contracts as their validation gates pass.

![Target state of the 62-project programme. The workbench, component repositories, circuit platform and measurement tools share versioned evidence and track delivery separately.](assets/sc_neurocore_target_state.svg)

[Open the target-state SVG](assets/sc_neurocore_target_state.svg).

| Programme line | Today | Target state | What settles each move |
| --- | --- | --- | --- |
| Integrating workbench | v4.3.0 released at beta maturity. Main carries the work for the next release. | A workbench that composes independently released components through versioned interfaces. | [Workbench stability and extraction gates](#neuromorphic-transition-roadmap), with separate FPGA board qualification. |
| Neuromorphic components | Thirteen documented extraction destinations. The implementations remain in the workbench. | Independently released components with compatibility checks and migration guidance. | A reviewed API, package and dependency boundary with installed producer and consumer workflows. |
| Measurement and evidence | A released timing witness verified in simulation and routed on a selected FPGA, and first source releases of the evidence toolkit and the event log. Other projects span schemas, validation tooling and a package foundation. | Qualified evidence and measurement paths from software to deployed systems. | Original instrument captures, calibration, uncertainty, declared reference cases and independent reproduction. |
| General circuit platform | Seventeen hosted wire schemas across three foundations. Circuit operations, fabrication and physical qualification remain planned. | A domain-neutral engineering platform from chip and board design to measured hardware and supervised production. | [Circuit admission gates](#development-roadmap) for tools, design artefacts, suppliers, sites and actual process capability. |

### Trajectory of every repository

![The 62 repository destinations with current and intended stages. SNN Studio appears as a development-preview component of SC-NeuroCore.](assets/sc_neurocore_programme_trajectory.svg)

[Open the trajectory SVG](assets/sc_neurocore_programme_trajectory.svg).
[SNN Studio](#snn-studio) has its own development-preview row under
SC-NeuroCore. It belongs to the single integrating workbench entry.
Release is the shared engineering target. Repositories that make physical
claims also require scoped observations from the actual board, instrument,
equipment or deployed unit. Delivery dates follow the evidence.

#### Delivery status and plan readiness

The trajectory shows **repository delivery**. **Scaffold** means the current
repository contains its foundation, documentation and validation tooling.
It can already have a detailed implementation sequence and draft schemas.
All 50 scaffold repositories have an architecture document in canonical main.
The source check of 2026-12-28 found only each repository's domain declaration
in those schema directories. The **Wire schemas** tier groups hosted
contracts with the typed conversion package that also carries a schema.
An accepted plan, a hosted schema, an installed runtime
and an end-to-end qualification each supply different evidence.

The 4 December 2026 planning inventory records milestones and a construction
order for all 62 repositories. Each repository still has open work. The [machine-readable planning snapshot](assets/sc_neurocore_programme_catalogue.json) records the scope for each repository. Approval
applies to a specific scope, and build readiness depends on the relevant
prerequisites, accepted interfaces and verification for the work being started.

| Plan scope at the review | Repositories |
| --- | ---: |
| Original circuit plan approved for its reviewed scope | 10 |
| Circuit foundation approved, extensions open | 8 |
| Implementation plan documented, full-scope acceptance open | 27 |
| Extraction plan documented, independent scope acceptance open | 13 |
| Electronics foundation approved, record interfaces in draft | 4 |

For example, [CIRCUIT-DIGITAL](#circuit-digital) has an approved original plan
and currently delivers a scaffold. [SC-NC-STUDIO](#sc-nc-studio) documents an
extraction path while the maintained Studio remains in SC-NeuroCore.
[SPIKE-QUALITY-GATE](#spike-quality-gate) hosts a versioned report schema and
offline validator. Its policy evaluation runtime remains planned.

### One repository standard

![Repository standard with foundation, package and release stages and their expected evidence.](assets/sc_neurocore_repository_standard.svg)

[Open the repository-standard SVG](assets/sc_neurocore_repository_standard.svg).

| Stage | What the repository carries |
| --- | --- |
| S0 · Foundation | Owned repository, licence, identity, contribution path, dependency and workflow policy, architecture scope and validation infrastructure. |
| S1 · Package | S0 plus a typed installable interface, locked environment, documentation, examples and tests that exercise installed entry points. |
| S2 · Release | S1 plus maintained releases, verified distribution and publishing provenance, generated docs, security reporting, SBOM, reproducible validation and relevant performance evidence. |

### Publication and citation

Project descriptions and technical status on this page and in the programme's
public profiles follow each repository's canonical local main. The catalogue
records the revisions reviewed. GitHub is a publication mirror and may lag
during the group's publishing queue.

A public source mirror, a package on [PyPI](https://docs.pypi.org/), a [Zenodo](https://zenodo.org/) release DOI
and an [OpenSSF Best Practices record](https://www.bestpractices.dev/en) denote
different milestones. Each destination will link its verified artefacts and
applicable attestations as they become available. Use the immutable version
DOI and repository citation metadata when reproducing a released result.
Use the repository's own licence for source and hardware design files.
The four electronics foundations use AGPL-3.0-or-later for software and
CERN-OHL-S-2.0 for hardware design files under their respective notices.

At the mirror check on 2026-12-28 00:09:55 UTC, 19 matched canonical main, 43 mirrored earlier revisions. The catalogue pins all 62 reviewed canonical revisions.

| Verified release | Source | Package | Citation | Best Practices project |
| --- | --- | --- | --- | --- |
| SC-NeuroCore 4.3.0 | [Releases](https://github.com/anulum/sc-neurocore/releases) | [PyPI](https://pypi.org/project/sc-neurocore/4.3.0/) | [Zenodo](https://doi.org/10.5281/zenodo.18881374) | [OpenSSF listing](https://www.bestpractices.dev/projects/12175) |
| LOOP-TIMING-WITNESS 0.4.0 | [Releases](https://github.com/anulum/loop-timing-witness/releases) | [PyPI](https://pypi.org/project/loop-timing-witness/0.4.0/) | [Zenodo](https://doi.org/10.5281/zenodo.24405489) | See the repository for its current evidence. |
| EVIDENCE-MANIFEST-TOOLKIT 0.1.0 | [Release](https://github.com/anulum/evidence-manifest-toolkit/releases/tag/v0.1.0) | Source release | [Zenodo](https://doi.org/10.5281/zenodo.25539422) | See the repository for its current evidence. |
| SPIKE-LOG 0.1.1 | [Release](https://github.com/anulum/spike-log/releases/tag/v0.1.1) | Source release | [Zenodo](https://doi.org/10.5281/zenodo.25630772) | See the repository for its current evidence. |

The other 58 repositories carry a v0.1.0 release. It holds their documented
architecture and validation tooling, and for some of them schemas, and is no
statement that the described tool works. The group's shared build tooling will
live in one more repository, SC-NC-FOUNDATION-TOOLS, which has no release and
is not counted among the 62.

## What exists today

![Delivery boundaries across the 62 destinations, including released tools, developing runtimes, package foundations, hosted contracts and scaffolds.](assets/sc_neurocore_delivery_status_2026.svg)

[Open the delivery SVG](assets/sc_neurocore_delivery_status_2026.svg).

| Repository or family | Implemented or evidenced boundary on canonical main |
| --- | --- |
| <a id="sc-neurocore"></a>[SC-NEUROCORE](https://github.com/anulum/sc-neurocore) | v4.3.0 is released with fixed-point quantisation hardening, dense-matrix RTL induction, a long-stream 32-bit AXI counter, and scoped ECP5 and Zynq routed evidence. Main carries the repairs and additions for the next release. [SNN Studio](#snn-studio) is a development preview with scoped recording, project export, replay and compiler-evidence workflows. The [changelog](CHANGELOG.md) records landed changes and [hardware profiles](guides/hardware_profiles.md) define the physical evidence boundary. |
| [LOOP-TIMING-WITNESS](#loop-timing-witness) | v0.4.0 is released with bit-exact timing simulation and timing closure for the scoped PolarFire tool flow. Original observations from a qualified board remain open. |
| [EVIDENCE-MANIFEST-TOOLKIT](#evidence-manifest-toolkit) | v0.1.0 is the first source release. It holds the offline evidence runtime with five commands, and the evidence-core v2 exact-number contract and conformance vectors. Operational and cross-tool qualification have separate evidence requirements. |
| [SPIKE-LOG](#spike-log) | v0.1.1 is released as source with commands that record, inspect, verify, replay and slice an event container. Recording reads one source, a retained simulator observation. Adapters for other files and live capture will follow, and replay does not promise wall-clock timing. |
| [SPIKE-FORMAT-BRIDGE](#spike-format-bridge) | A typed package foundation with pinned dependencies, a conversion schema, and a bounded validator are present. Recording readers, writers and conversion commands remain planned. |
| [NEURO-EVIDENCE-BENCH](#neuro-evidence-bench) | Repository validation tooling and benchmark architecture are present. Benchmark execution, metrics and comparison remain open. |
| Circuit contract repositories | CIRCUIT-CORE has 10 hosted domain wire schemas, CIRCUIT-FLOW has 3, and CIRCUIT-TECHNOLOGY has 4. These are checked offline. Tool dispatch and qualified domain runtimes have independent admission steps. |
| Other destinations | The repository cards describe each project's canonical schema or scaffold boundary. The four electronics destinations have established repositories with validation tooling and documented architecture. |

<a id="improvements-and-engineering-moats-since-24-november-2026"></a>

## SNN Studio

**Development preview within SC-NeuroCore.** SNN Studio is the visual
workbench for spiking neural networks. It brings model authoring, numerical
experiments, network training, hardware inspection and reproducibility into
one project. The installed browser interface uses SC-NeuroCore's optional
Studio dependencies and bundled UI assets. A source-based Linux desktop and
integration with admitted federated hosts have their own requirements. The
bundled Linux desktop remains a preview and its public release is pending.
See [installation and deployment modes](studio/manual/installation.md).

The maintained implementation lives in [SC-NeuroCore](#sc-neurocore).
[SC-NC-STUDIO](#sc-nc-studio) is the planned extraction home for the visual
interface, review sessions and evidence presentation. Independent delivery
depends on the [workbench stability and extraction gates](#neuromorphic-transition-roadmap).
CIRCUIT-WORKBENCH has a separate remit for general circuit engineering.

### From an experiment to a result someone else can check

![SNN Studio workflow. Choose a catalogue neuron, equations or a network graph. Run the applicable simulation or training path, inspect the result and save a replayable result or a scoped hardware handoff.](assets/sc_neurocore_studio_workflow.svg)

| Starting point | What Studio can do today | What to keep |
| --- | --- | --- |
| **Catalogue model** | Explore traces, firing statistics and parameter sweeps. Available analyses follow the model's capabilities and the data returned by the run. | Model and parameter identity, method, timestep, initial state and the result. [Experiment guide](studio/manual/experiments.md). |
| **Authored equations** | Run a numerical experiment, inspect precision and, for supported inputs, generate RTL or lower the model through the native IR inspector. | Equations and units, solver settings, rounding and overflow policy, source digest and generated artefacts. [Compiler inspector](studio/compiler-inspector.md). |
| **Network canvas or event data** | Build populations and projections, simulate the graph and train supported architectures on admitted data. The canvas can import and export supported NIR graphs. The hardware pipeline admits a narrower set of models, drives and numeric configurations. | Graph revision, realised connectivity, input recording or stimulus, seed, training configuration and job result. [Networks and training](studio/manual/networks-and-training.md). |
| **Saved project or completed job** | Restore a workspace, inspect a prior result or export the applicable replay, data and evidence. Stored jobs retain their own scopes. | Workspace revision, original job receipt, artefact digests and replay prerequisites. [Projects and evidence](studio/manual/projects-and-evidence.md). |

Studio binds run results to their inputs. Editing a model, graph, numeric
profile or target withdraws affected completion states. A restored job
retains its original identity and artefacts. The [evidence verifier](studio/evidence-verification.md)
reports integrity and completeness separately, so reviewers can see which
links in a chain have supporting receipts.

### A reproducible first experiment

![Simulated model state and spike times for constant inputs of 1.2 and 0. The driven model spikes once at 35.9 ms. The zero-input model stays at rest.](assets/sc_neurocore_studio_first_experiment.svg)

These curves come from the Studio model simulation API using the
[first-experiment settings](studio/manual/first-experiment.md). Each run uses
the default `SCLapicqueLIFNeuron`, a 50 ms duration and a 0.1 ms timestep.
The input of 1.2 produces one spike at 35.9 ms. The control at zero stays at rest
and produces zero spikes. The values follow the model's units. This example
demonstrates reproducible numerical behaviour for these inputs.

### Hardware evidence and handoffs

![Evidence path from numerical simulation through fixed-point comparison, RTL co-simulation, synthesis and routing to physical measurement. Each stage shows the question its result answers.](assets/sc_neurocore_studio_evidence.svg)

For a supported model and compatible tools, Studio can compare numerical
precision, inspect generated source, exercise bounded co-simulation and
produce a synthesis report. The Studio synthesis catalogue exposes iCE40,
ECP5, Gowin and Xilinx profiles. Its iCE40 and ECP5 profiles offer routing in
the admitted flow. Board execution, timing, power and fault-response claims
each require a measured result tied to the actual device, image, stimuli,
instrumentation and conditions. The [hardware guide](studio/manual/hardware.md)
shows the tool and target limits.

| Handoff across the programme | Minimum evidence passed forward | Where acceptance belongs |
| --- | --- | --- |
| Studio experiment → numerical review | Source or graph identity, inputs, environment, precision and outputs or replay package. | The [workbench](#sc-neurocore) owns the current run. The planned [SC-NC-ANALYSIS](#sc-nc-analysis) and [SC-NC-VERIFY](#sc-nc-verify) boundaries own derived analysis and numerical checks after extraction. |
| Studio compile → digital or prototype review | Generated RTL digest, compile configuration, parity result and the selected target or tool profile. | Studio displays the evidence. [CIRCUIT-DIGITAL](#circuit-digital) and [CIRCUIT-PROTOTYPING](#circuit-prototyping) define downstream circuit and emulation responsibilities as their integrations mature. |
| Routed prototype → laboratory measurement | Exact implementation image, board and fixture identity, workload and measurement conditions. | [LOOP-TIMING-WITNESS](#loop-timing-witness) records independent timing evidence. [CIRCUIT-LAB](#circuit-lab) defines the planned lab integration. The instrument-bound result supplies the physical claim. |
| Approved engineering revision → production | Accepted design baseline, manufacturing artefacts, supplier or site qualification and inspection criteria. | [CIRCUIT-ACCEPTANCE](#circuit-acceptance) and [CIRCUIT-MANUFACTURING](#circuit-manufacturing) define the downstream approval scopes. Studio results remain traceable inputs to that decision. |

Start with the [SNN Studio manual](studio/manual/index.md), run a
[first experiment](studio/manual/first-experiment.md), then follow the
[replay and export guide](studio/replay-and-export.md) or the
[hardware path](studio/manual/hardware.md) for the evidence you need.

## Engineering safeguards

![Versioned design and evidence connected to independent checks, qualified operation and successor revisions.](assets/sc_neurocore_moats_pipeline.svg)

[Open the engineering safeguards SVG](assets/sc_neurocore_moats_pipeline.svg).

| Safeguard | Evidence and delivery boundary |
| --- | --- |
| Source-bound provenance | Workbench benchmark evidence is bound to declared sources. The evidence toolkit provides offline inspection, sealing and verification. Tool and process profiles extend this principle to chip, board and factory handoffs. |
| Numerical and formal boundaries | Admitted models and codecs use scoped parity checks. FPGA estimates retain their calibrated domains. Parameter-scoped induction, routed tool reports and original board measurements support different claims. |
| Independent acceptance and local authority | Domain tools emit raw and derived results. Acceptance applies the agreed rule to those results. Local authority governs protective controls, manufacturing release and equipment operation. |
| Reproducible improvement loop | A reported discrepancy retains its original evidence. The owning team reviews its cause, issues a successor revision with a scoped regression, then checks the affected consumers and their acceptance decisions. |
| Model-optional engineering | Deterministic tool execution provides a baseline. A proposal model can be evaluated and withdrawn through versioned decisions. Sign-off retains the same evidence requirements. |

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

All 13 repositories in this section are scaffold repositories and planned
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
| <a id="sc-nc-core"></a>[**SC-NC-CORE**](https://github.com/anulum/sc-nc-core) | Neutral population, graph, state, event, seed and numerical protocols, and the protocol by which a computational backend is dispatched. Concrete model selection stays with the catalogue or compatibility facade.<br>**Interfaces:** Resolved model factories and numerical/state contracts → neutral populations, graphs, state and events. | **Architecture documented** · scaffold · extraction planned | [core](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/core); [identity](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/identity); [math](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/math); [utils](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/utils); [`_bit_correlation.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_bit_correlation.py); [`_hdf5.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_hdf5.py); [`_host_identity.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_host_identity.py); [`_host_memory.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_host_memory.py); [`_packed_words.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_packed_words.py); [`_script_text.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_script_text.py); [`_source_checkout.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_source_checkout.py); [`_version.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/_version.py); [`constants.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/constants.py); [`exceptions.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/exceptions.py); [`refusals.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/refusals.py). [Core modules](api/core.md). |
| <a id="sc-nc-catalogue"></a>[**SC-NC-CATALOGUE**](https://github.com/anulum/sc-nc-catalogue) | Canonical model identities, authored equations and profiles, declarations and model factories, with provenance and compatibility preserved.<br>**Interfaces:** Authored equations, profiles and provenance → identified models, declarations and resolved factories. | **Architecture documented** · scaffold · extraction planned | [model_zoo](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/model_zoo); [models](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/models); [neurons](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/neurons); [residual](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/residual); [spike_gnn](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_gnn); [synapses](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/synapses); [temporal_hierarchy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/temporal_hierarchy). [Neuron APIs](api/neurons.md); [model zoo](api/model_zoo.md). |
| <a id="sc-nc-engine"></a>[**SC-NC-ENGINE**](https://github.com/anulum/sc-nc-engine) | Execution, scheduling and native-runtime boundaries, including supported state, update and restore contracts; model semantics remain catalogue-owned.<br>**Interfaces:** Admitted model/runtime contracts and commands → execution state, events, checkpoints, trace summaries and attributable observations. | **Architecture documented** · scaffold · extraction planned | [_native](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/_native); [accel](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/accel); [event_driven](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/event_driven); [layers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/layers); [network](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/network); [recorders](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/recorders); [serve](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/serve); [solvers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/solvers); [spike_ode](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_ode); [`runtime_lanes.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/runtime_lanes.py); [Rust engine](https://github.com/anulum/sc-neurocore/tree/main/engine/src). [Acceleration boundaries](api/accel.md). |
| <a id="sc-nc-bridges"></a>[**SC-NC-BRIDGES**](https://github.com/anulum/sc-nc-bridges) | Directional interchange and external-provider adapters with declared transformation assumptions and losses; model equations and lowering retain their owners.<br>**Interfaces:** External models, formats or provider requests → typed representations or results with explicit changes and losses. | **Architecture documented** · scaffold · extraction planned | [adapters](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/adapters); [bridges](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bridges); [integrations](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/integrations); [interfaces](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/interfaces); [nir_bridge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/nir_bridge). [NIR integration](guides/nir_integration.md). |

### Learning and data

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-learn"></a>[**SC-NC-LEARN**](https://github.com/anulum/sc-nc-learn) | Training orchestration, learning rules and optimiser state, quantisation-aware objectives, distillation and conversion from other networks through explicit model/runtime contracts.<br>**Interfaces:** Model, data, learning rule and optimiser configuration → learned parameters, learning state and provenance. | **Architecture documented** · scaffold · extraction planned | [continual](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/continual); [contrastive](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/contrastive); [conversion](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/conversion); [digital_twin](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/digital_twin); [distillation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/distillation); [federated](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/federated); [few_shot](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/few_shot); [homeostasis](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/homeostasis); [learning](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/learning); [meta_plasticity](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/meta_plasticity); [nas](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/nas); [online_learning](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/online_learning); [privacy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/privacy); [qat](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/qat); [spike_norm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_norm); [training](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/training); [transfer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/transfer); [`plasticity.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/plasticity.py). [Learning APIs](api/learning.md). |
| <a id="sc-nc-data"></a>[**SC-NC-DATA**](https://github.com/anulum/sc-nc-data) | Dataset manifests, event and spike encodings, lossless spike codecs, and the event datasets and sensor sources they draw on.<br>**Interfaces:** Signals, samples and datasets → dataset manifests, typed spike streams, encodings and codec streams. | **Architecture documented** · scaffold · extraction planned | [audio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/audio); [augmentation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/augmentation); [datasets](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/datasets); [encoding](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/encoding); [fusion](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fusion); [sensors](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sensors); [sources](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sources); [spike_codec](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_codec); [spike_dsp](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_dsp). [Dataset contracts](api/datasets.md). |
| <a id="sc-nc-analysis"></a>[**SC-NC-ANALYSIS**](https://github.com/anulum/sc-nc-analysis) | Derived observables, statistical summaries, fits and cohorts over identified traces; runtime collection stays with the producer, and views with SC-NC-STUDIO.<br>**Interfaces:** Identified traces, events and comparison results → derived observables, statistical summaries and fits with validity information. | **Architecture documented** · scaffold · extraction planned | [analysis](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/analysis); [autofit](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/autofit); [debug](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/debug); [explain](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/explain); [explainability](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/explainability); [fitting](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fitting); [spike_train_statistics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spike_train_statistics); [stochastic_doctor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/stochastic_doctor); [topology](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/topology). [Analysis reference](api/analysis.md). Source-only areas excluded from the base wheel. |

### Silicon and verification

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-compiler"></a>[**SC-NC-COMPILER**](https://github.com/anulum/sc-nc-compiler) | Intermediate representations lowered to RTL/Verilog bundles, co-simulation, compression, energy models, the photonic hand-off and export to the circuit platform. Equivalence proofs belong to SC-NC-VERIFY.<br>**Interfaces:** Model/profile, typed intermediate representation and target constraints → generated source and bound artefact bundles. | **Architecture documented** · scaffold · extraction planned | [chip_compiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/chip_compiler); [compiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/compiler); [compression](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/compression); [energy](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/energy); [export](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/export); [hdl](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdl); [hdl_gen](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdl_gen); [ir](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/ir); [optimizer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/optimizer); [snn_optimizer](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/snn_optimizer); [uvm_gen](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/uvm_gen); [`compiler_service.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/compiler_service.py). [Compiler APIs](api/compiler.md). |
| <a id="sc-nc-hardware"></a>[**SC-NC-HARDWARE**](https://github.com/anulum/sc-nc-hardware) | Runtime bindings that connect a compiled network to a device, calibration trim tables and acquisition frames, through drivers, edge, analogue, memristive and spintronic paths.<br>**Interfaces:** Compiled artefacts, device facts and admitted commands → runtime bindings, calibration and original acquisition frames. | **Architecture documented** · scaffold · extraction planned | [analog_bridge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/analog_bridge); [comm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/comm); [drivers (source-only)](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/drivers); [edge](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/edge); [hardware](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hardware); [hypervisor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hypervisor); [memristor](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/memristor); [spintronic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spintronic). [Hardware abstraction](api/hardware.md). |
| <a id="sc-nc-verify"></a>[**SC-NC-VERIFY**](https://github.com/anulum/sc-nc-verify) | Equivalence proofs between a network and its compiled form, formal checks, fault-injection and resilience campaigns, and the evidence packets that carry results to safety cases and acceptance.<br>**Interfaces:** Bound subject, comparison law and independent reference → scoped findings, conformance or inconclusive results. | **Architecture documented** · scaffold · extraction planned | [fault_injection](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/fault_injection); [formal](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/formal); [resilience](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/resilience); [safety_cert](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/safety_cert); [verification](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/verification). [Verification contracts](api/verification.md). |

### Workspace and research

| Destination | Responsibility | Status | Where it lives today |
| --- | --- | --- | --- |
| <a id="sc-nc-studio"></a>[**SC-NC-STUDIO**](https://github.com/anulum/sc-nc-studio) | Visual IDE, review sessions, dashboards and views, integration workflows and evidence presentation.<br>**Interfaces:** User projects and public operation requests → observed jobs, design views, replay and evidence presentation. | **Architecture documented** · scaffold · extraction planned | [bci_studio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bci_studio); [dashboard](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/dashboard); [federation](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/federation); [studio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/studio); [viz](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/viz); [frontend](https://github.com/anulum/sc-neurocore/tree/main/studio/frontend). [Studio preview](studio/index.md). |
| <a id="sc-nc-research"></a>[**SC-NC-RESEARCH**](https://github.com/anulum/sc-nc-research) | Named hypotheses, contextual experiments and research workloads with explicit source, purpose, uncertainty and disposition.<br>**Interfaces:** Named hypotheses, source models and experimental context → attributable experiments and explicit limitations. | **Architecture documented** · scaffold · extraction planned | Not yet consolidated. [bio](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bio); [bioware](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/bioware); [chaos](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/chaos); [control](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/control); [ensembles](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/ensembles); [evo_substrate](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/evo_substrate); [experimental (opt-in)](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/experimental); [experiments](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/experiments); [generative](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/generative); [graphs](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/graphs); [hdc](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/hdc); [neuro_symbolic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/neuro_symbolic); [physics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/physics); [quantum](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/quantum); [quantum_cognition](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/quantum_cognition); [reservoir](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/reservoir); [robotics](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/robotics); [scpn](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/scpn); [security](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/security); [sleep](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/sleep); [spatial](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/spatial); [swarm](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/swarm); [symbolic](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/symbolic); [transformers](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/transformers); [world_model](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/world_model); [`arcane_zenith.py`](https://github.com/anulum/sc-neurocore/blob/main/src/sc_neurocore/arcane_zenith.py); [source-only research](https://github.com/anulum/sc-neurocore/tree/main/research). [Research boundaries](api/research-speculative.md). |
| <a id="sc-nc-bench"></a>[**SC-NC-BENCH**](https://github.com/anulum/sc-nc-bench) | Versioned neuromorphic workloads, public-runtime comparison adapters, profiling, and energy accounting that keeps measured and estimated figures apart; shared evidence execution protocols remain separately owned.<br>**Interfaces:** Versioned workloads, public runtime adapters and comparison conditions → benchmark observations and reproducibility records. | **Architecture documented** · scaffold · extraction planned | [benchmarks](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/benchmarks); [energy_accounting](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/energy_accounting); [profiler](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/profiler); [profiling](https://github.com/anulum/sc-neurocore/tree/main/src/sc_neurocore/profiling); [workloads and results](https://github.com/anulum/sc-neurocore/tree/main/benchmarks). [Benchmark evidence](api/benchmarks.md). |

## Supporting tools

These 26 measurement and evidence projects comprise LOOP-TIMING-WITNESS and
25 supporting tools. They serve the group through explicit data, measurement
and evidence contracts and complement the SC-NC components.

LOOP-TIMING-WITNESS 0.4.0 is released and tested in simulation. Qualification
on the PolarFire SoC Icicle Kit remains open. EVIDENCE-MANIFEST-TOOLKIT 0.1.0 is
the first source release of the offline runtime and the evidence-core v2
conformance vectors. SPIKE-LOG 0.1.1 is released as source with commands that
record, inspect, verify, replay and slice an event container. Live capture and
replay with qualified timing remain open.

NEURO-EVIDENCE-BENCH contains validation tooling. SNN-DIVERGENCE-HARNESS,
SPIKE-FORMAT-BRIDGE, SPIKE-GROUNDTRUTH and SPIKE-QUALITY-GATE carry hosted
wire schemas and bounded offline validators. SPIKE-FORMAT-BRIDGE also
contains a typed package foundation. Eighteen further supporting projects
carry repository foundations.

### Evidence and lineage

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="evidence-manifest-toolkit"></a>[**EVIDENCE-MANIFEST-TOOLKIT**](https://github.com/anulum/evidence-manifest-toolkit) | Shared evidence schemas, canonical bytes, hashing, sealing, signatures and validation.<br>**Interfaces:** Artefacts, schema/profile identities and trust policy → canonical manifests, seals and scoped verification outcomes. | **Architecture stage** · offline runtime, canonical evidence-core v2 and exact-number conformance vectors. v0.1.0 is the first source release. Operational qualification remains open. |
| <a id="model-provenance-pack"></a>[**MODEL-PROVENANCE-PACK**](https://github.com/anulum/model-provenance-pack) | Training, conversion and quantisation provenance tied to evidence.<br>**Interfaces:** Model, training and conversion lineage plus evidence references → policy-checkable provenance packs. | **Architecture documented** · scaffold · implementation planned |
| <a id="experiment-ledger"></a>[**EXPERIMENT-LEDGER**](https://github.com/anulum/experiment-ledger) | Queryable experiment configurations and evidence lineage.<br>**Interfaces:** Versioned configurations and artefact references → queryable experiment history and lineage reports. | **Architecture documented** · scaffold · implementation planned |
| <a id="spike-log"></a>[**SPIKE-LOG**](https://github.com/anulum/spike-log) | Event-stream containers, integrity checks and replay.<br>**Interfaces:** Captured events and declared timebase → integrity-checked containers, slices and logical replay. | **Architecture stage** · bounded payload codecs, versioned container schema, and commands that record, inspect, verify, replay and slice. v0.1.1 is released as source. Live capture and replay with qualified timing remain open. |

### Data and encoders

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="spike-format-bridge"></a>[**SPIKE-FORMAT-BRIDGE**](https://github.com/anulum/spike-format-bridge) | Event-format conversion with round-trip and loss evidence.<br>**Interfaces:** Source event files/streams and conversion settings → target formats, correspondence and loss reports. | **Architecture documented** · typed package foundation, conversion schema and bounded offline validator. Conversion commands remain planned. |
| <a id="spike-codec-bench"></a>[**SPIKE-CODEC-BENCH**](https://github.com/anulum/spike-codec-bench) | Compression ratio, distortion and computational cost measurements.<br>**Interfaces:** Identified datasets, codec adapters and declared metrics → compression, distortion, runtime and memory results. | **Architecture documented** · scaffold · implementation planned |
| <a id="spike-encoder-characteriser"></a>[**SPIKE-ENCODER-CHARACTERISER**](https://github.com/anulum/spike-encoder-characteriser) | Sensor-to-spike quality, rate and latency characterisation.<br>**Interfaces:** Continuous-valued stimuli and encoder settings → spikes and measured quality/rate/latency trade-offs. | **Architecture documented** · scaffold · implementation planned |
| <a id="spike-quality-gate"></a>[**SPIKE-QUALITY-GATE**](https://github.com/anulum/spike-quality-gate) | Versioned event-data quality policies and reports.<br>**Interfaces:** Event streams, conversion context and versioned policy → located quality measurements and policy verdicts. | **Architecture documented** · scaffold · `event_data_quality.report.v1` schema & bounded offline validator committed; policy evaluation runtime planned |
| <a id="spike-groundtruth"></a>[**SPIKE-GROUNDTRUTH**](https://github.com/anulum/spike-groundtruth) | Reproducible, labelled and sealed stimulus streams.<br>**Interfaces:** Generator identity, parameters and seeds → reproducible stimulus streams, labels and provenance. | **Architecture documented** · scaffold · `groundtruth_stimulus.manifest.v1` schema & bounded offline validator committed; stimulus generators planned |

### Numerical behaviour and conformance

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="snn-divergence-harness"></a>[**SNN-DIVERGENCE-HARNESS**](https://github.com/anulum/snn-divergence-harness) | Cross-runtime SNN comparisons against declared numerical oracles.<br>**Interfaces:** Network/input specification, backend adapters and declared oracle → comparison outcomes and reproducing counterexamples where found. | **Architecture documented** · scaffold · `oracle.v1` & `report.v1` wire schemas and bounded-read validator committed; divergence runtime planned |
| <a id="sc-stream-prover"></a>[**SC-STREAM-PROVER**](https://github.com/anulum/sc-stream-prover) | Realised stochastic arithmetic errors compared with declared bounds.<br>**Interfaces:** Arithmetic experiment, stream sources and error budget → realised error, bound comparisons and stream-length results. | **Architecture documented** · scaffold · implementation planned |
| <a id="randomness-witness"></a>[**RANDOMNESS-WITNESS**](https://github.com/anulum/randomness-witness) | Random and low-discrepancy source qualification for a declared use.<br>**Interfaces:** Source identity, captured streams and intended use → source/capture-specific statistical qualification reports. | **Architecture documented** · scaffold · implementation planned |
| <a id="mutation-snn"></a>[**MUTATION-SNN**](https://github.com/anulum/mutation-snn) | SNN-specific mutation testing to assess test-suite adequacy.<br>**Interfaces:** Model, passing baseline suite and mutation operators → classified mutant outcomes and test-adequacy findings. | **Architecture documented** · scaffold · implementation planned |
| <a id="nir-conformance"></a>[**NIR-CONFORMANCE**](https://github.com/anulum/nir-conformance) | Independent checks of versioned NIR import/export semantics.<br>**Interfaces:** Versioned NIR semantics, reference graphs and import/export adapters → per-primitive conformance outcomes. | **Architecture documented** · scaffold · implementation planned |
| <a id="neuro-evidence-bench"></a>[**NEURO-EVIDENCE-BENCH**](https://github.com/anulum/neuro-evidence-bench) | Shared benchmark-plan execution and verifiable result contracts.<br>**Interfaces:** Sealed benchmark plan and admitted execution/instrument providers → evidence-bound results and comparisons. | **Architecture stage** · repository validation tooling; runtime in development |
| <a id="spike-calibrator"></a>[**SPIKE-CALIBRATOR**](https://github.com/anulum/spike-calibrator) | Classifier-confidence calibration and deployment-placement drift.<br>**Interfaces:** Model, datasets, confidence definition and shift protocol → classifier-calibration and placement-drift reports. | **Architecture documented** · scaffold · implementation planned |

### Hardware measurements

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="loop-timing-witness"></a>[**LOOP-TIMING-WITNESS**](https://github.com/anulum/loop-timing-witness) | Timing instrument for loop and accelerator latency, jitter, deadlines, fault response and energy measurements.<br>**Interfaces:** Loop/accelerator profile, original event captures and instrument context → timing, deadline and fault-response evidence; energy uses its own measurement source. | **Implemented and tested in simulation** · board qualification needs hardware · [documentation](https://anulum.github.io/loop-timing-witness/) · [roadmap](https://github.com/anulum/loop-timing-witness/blob/main/ROADMAP.md) · [status above](#what-exists-today) |
| <a id="bitstream-evidence-ci"></a>[**BITSTREAM-EVIDENCE-CI**](https://github.com/anulum/bitstream-evidence-ci) | Reproducible FPGA build inputs, toolchain and bitstream evidence.<br>**Interfaces:** Pinned HDL, constraints, tools and build conditions → original build outputs and reproducibility evidence. | **Architecture documented** · scaffold · implementation planned |
| <a id="plasticity-witness"></a>[**PLASTICITY-WITNESS**](https://github.com/anulum/plasticity-witness) | Measured physical learning-rule updates compared with fixed-point oracles.<br>**Interfaces:** Learning-rule protocol, physical update captures and independent oracle → update-level or declared distributional comparisons. | **Architecture documented** · scaffold · implementation planned |
| <a id="aer-link-witness"></a>[**AER-LINK-WITNESS**](https://github.com/anulum/aer-link-witness) | Address-event link throughput, loss, reordering and starvation.<br>**Interfaces:** Traffic patterns, link/router under test and original event captures → throughput, loss, ordering and service-delay results. | **Architecture documented** · scaffold · implementation planned |
| <a id="reliability-witness"></a>[**RELIABILITY-WITNESS**](https://github.com/anulum/reliability-witness) | Observed fabric errors and drift within declared exposure limits.<br>**Interfaces:** Identified workloads, valid exposure and observed conditions/events → error-rate bounds and drift reports. | **Architecture documented** · scaffold · implementation planned |
| <a id="sim-real-witness"></a>[**SIM-REAL-WITNESS**](https://github.com/anulum/sim-real-witness) | Simulation-to-fabric divergence for a declared implementation pair.<br>**Interfaces:** Matched network/input identities and simulation/fabric observations → scoped divergence and budget comparisons. | **Architecture documented** · scaffold · implementation planned |

### Deployment and assurance

| Project | Responsibility | Status |
| --- | --- | --- |
| <a id="deploy-pack"></a>[**DEPLOY-PACK**](https://github.com/anulum/deploy-pack) | Installable deployment units bound to their supporting evidence.<br>**Interfaces:** Target artefacts, provenance and policy-required evidence → verifiable deployment units and installation/update records. | **Architecture documented** · scaffold · implementation planned |
| <a id="field-ops-witness"></a>[**FIELD-OPS-WITNESS**](https://github.com/anulum/field-ops-witness) | Deployment health, drift, timing and coverage against baselines.<br>**Interfaces:** Unit identity, deployment envelope and observed telemetry → health/drift findings with coverage and gaps explicit. | **Architecture documented** · scaffold · implementation planned |
| <a id="flight-recorder"></a>[**FLIGHT-RECORDER**](https://github.com/anulum/flight-recorder) | Bounded on-unit event and state histories for incident investigation.<br>**Interfaces:** Declared on-unit capture scope and event/state observations → bounded histories and gap-aware incident reconstruction. | **Architecture documented** · scaffold · implementation planned |
| <a id="neuro-safety-case"></a>[**NEURO-SAFETY-CASE**](https://github.com/anulum/neuro-safety-case) | Scoped assurance arguments and explicit evidence gaps for human assessment.<br>**Interfaces:** Claim structure and evidence bindings → visible assurance gaps and assessor-oriented exports for human review. | **Architecture documented** · scaffold · implementation planned |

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

The table lists the 22 adopted circuit destinations. CIRCUIT-CORE,
CIRCUIT-FLOW and CIRCUIT-TECHNOLOGY carry 17 versioned wire schemas and
offline validators bound to EVIDENCE-MANIFEST-TOOLKIT. Nineteen other
destinations carry repository foundations. Qualified tools, processes and
manufacturing support are recorded per operation and scope.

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

Planned and qualified wire schemas come from each pinned repository descriptor. Qualified here denotes hosted schema and validation scope for a record type. Tool dispatch, runtime integration and physical qualification have their own evidence.

| Destination | Responsibility | Delivery | Planned wire schemas | Qualified wire schemas |
| --- | --- | --- | ---: | ---: |
| <a id="circuit-core"></a>[**CIRCUIT-CORE**](https://github.com/anulum/circuit-core) | Neutral design hierarchy, ports, units, parameters, view correspondence and operation contracts.<br>**Interfaces:** Native design views, hierarchy, units and capability descriptions → typed identities, correspondence and operation contracts. | **Hosted contracts** · offline validation | 0 | 10 |
| <a id="circuit-technology"></a>[**CIRCUIT-TECHNOLOGY**](https://github.com/anulum/circuit-technology) | Identified PDK, device, library, verification-deck and assembly profiles with tool compatibility and applicability.<br>**Interfaces:** Identified PDKs, models, libraries, decks and access conditions → applicable technology/tool profiles. | **Hosted contracts** · offline validation | 0 | 4 |
| <a id="circuit-flow"></a>[**CIRCUIT-FLOW**](https://github.com/anulum/circuit-flow) | Reproducible circuit workflows, admitted tool dispatch, artefact propagation and recovery.<br>**Interfaces:** Operation graph, admitted providers and input/profile identities → traceable execution, outputs and recovery state. | **Hosted contracts** · offline validation | 0 | 3 |
| <a id="circuit-digital"></a>[**CIRCUIT-DIGITAL**](https://github.com/anulum/circuit-digital) | Digital simulation, formal/synthesis and implementation adapters, timing and testability intent.<br>**Interfaces:** HDL, elaboration/stimulus parameters and clock/reset constraints → digital simulation, formal or synthesis artefacts. | **Scaffold** · implementation planned | 5 | 0 |
| <a id="circuit-analog"></a>[**CIRCUIT-ANALOG**](https://github.com/anulum/circuit-analog) | Circuit/schematic and device-model integration, analogue simulation, sizing and layout constraints.<br>**Interfaces:** Schematic/netlist, compact models and operating/study conditions → raw circuit results, convergence and specification comparisons. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-mixed-signal"></a>[**CIRCUIT-MIXED-SIGNAL**](https://github.com/anulum/circuit-mixed-signal) | Boundary models and co-simulation integration for continuous and discrete participants.<br>**Interfaces:** Continuous/discrete participant views and explicit coupling laws → coordinated results and cross-domain discrepancy evidence. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-physical"></a>[**CIRCUIT-PHYSICAL**](https://github.com/anulum/circuit-physical) | Layout implementation and interchange, extraction and technology-specific physical-check integration.<br>**Interfaces:** Design/layout correspondence, technology decks and constraints → layout, extraction and physical-check results. | **Scaffold** · implementation planned | 3 | 0 |
| <a id="circuit-prototyping"></a>[**CIRCUIT-PROTOTYPING**](https://github.com/anulum/circuit-prototyping) | FPGA emulation and prototype runs of one pinned chip design: design intake, ASIC-to-FPGA conversion with every substitution recorded, partition, inter-FPGA links, runs, debug captures and the host side of a hybrid run.<br>**Interfaces:** Pinned RTL and synthesis results, board and toolchain profiles and run plans → prototype run records that name each phase as virtual, built or physical. | **Scaffold** · implementation planned | 7 | 0 |
| <a id="circuit-assembly"></a>[**CIRCUIT-ASSEMBLY**](https://github.com/anulum/circuit-assembly) | Die, package, interposer, board and test-fixture integration.<br>**Interfaces:** Die/package/board views, pin/net correspondence and constraints → assembly, manufacturing and test-fixture deliverables. | **Scaffold** · implementation planned | 3 | 0 |
| <a id="circuit-acceptance"></a>[**CIRCUIT-ACCEPTANCE**](https://github.com/anulum/circuit-acceptance) | Requirement-specific checks, comparison laws, coverage and scoped acceptance.<br>**Interfaces:** Requirements, declared laws and actual domain results → scoped coverage and acceptance reports. | **Scaffold** · implementation planned | 3 | 0 |
| <a id="circuit-lab"></a>[**CIRCUIT-LAB**](https://github.com/anulum/circuit-lab) | Hardware bring-up, instrument integration and traceable characterisation.<br>**Interfaces:** DUT, fixture, method, instrument/calibration and authority → original measurement captures with conditions and uncertainty. | **Scaffold** · implementation planned | 5 | 0 |
| <a id="circuit-workbench"></a>[**CIRCUIT-WORKBENCH**](https://github.com/anulum/circuit-workbench) | General design and review workspace using the same headless operations as the library and command-line clients.<br>**Interfaces:** Projects, design views and authorised user actions → headless operation requests and accessible engineering review. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-manufacturing"></a>[**CIRCUIT-MANUFACTURING**](https://github.com/anulum/circuit-manufacturing) | Versioned routes and recipes, material genealogy, work-order and inspection integration, and controlled supplier handoff.<br>**Interfaces:** Accepted packages, approved routes/recipes and material identities → work-order, genealogy, inspection and supplier-handoff records. | **Scaffold** · implementation planned | 13 | 0 |
| <a id="circuit-automation"></a>[**CIRCUIT-AUTOMATION**](https://github.com/anulum/circuit-automation) | Admitted equipment capabilities and local execution-provider adapters for instruments, cells and robot tasks.<br>**Interfaces:** Equipment capabilities, local authority and bounded admitted requests → native execution observations and reconciled outcomes. | **Scaffold** · implementation planned | 9 | 0 |
| <a id="circuit-learning"></a>[**CIRCUIT-LEARNING**](https://github.com/anulum/circuit-learning) | The learning application of the circuit design process, built on [DIRECTOR-AI](https://github.com/anulum/director-ai): the process-model inventory, grader bundles, study templates and the circuit-graph exchange contract. It trains nothing itself and is never a sign-off verifier.<br>**Interfaces:** Operation profiles, prototype records and sealed grader bundles → study, promotion and rollback records for models that only propose; every operation keeps a no-model path. | **Scaffold** · implementation planned | 3 | 0 |
| <a id="circuit-fields"></a>[**CIRCUIT-FIELDS**](https://github.com/anulum/circuit-fields) | Electromagnetic and coupled-field operations, with specialised geometry, meshes and boundary conditions.<br>**Interfaces:** Geometry, materials, mesh, boundaries and excitation → field/port results and declared reduced-model validity. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-photonics"></a>[**CIRCUIT-PHOTONICS**](https://github.com/anulum/circuit-photonics) | Optical design semantics, including wavelength, mode, polarisation, loss and electrical coupling.<br>**Interfaces:** Optical views, technology and wavelength/mode conventions → optical results and electrical/layout correspondence. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-devices"></a>[**CIRCUIT-DEVICES**](https://github.com/anulum/circuit-devices) | Device/TCAD and compact-model work, with process-specific validation.<br>**Interfaces:** Device geometry, material laws, solver controls and reference data → device studies and validated compact-model candidates. | **Scaffold** · implementation planned | 2 | 0 |
| <a id="circuit-components"></a>[**CIRCUIT-COMPONENTS**](https://github.com/anulum/circuit-components) | Qualified part identity, approved sources, schematic symbols, footprints, 3D bodies, derating and validity of behavioural models. | **Scaffold** · implementation planned | 5 | 0 |
| <a id="circuit-schematics"></a>[**CIRCUIT-SCHEMATICS**](https://github.com/anulum/circuit-schematics) | Hierarchical sheets, canonical connectivity, electrical rules, power and isolation. The simulation deck is an output of the canonical schematic. | **Scaffold** · implementation planned | 7 | 0 |
| <a id="circuit-pcb"></a>[**CIRCUIT-PCB**](https://github.com/anulum/circuit-pcb) | Board stackup, layout, design rules, panel and test points, board integrity and references to field models. Consumes the canonical netlist. | **Scaffold** · implementation planned | 9 | 0 |
| <a id="circuit-power-and-interlocks"></a>[**CIRCUIT-POWER-AND-INTERLOCKS**](https://github.com/anulum/circuit-power-and-interlocks) | Power and hardwired protection specifications, fault analysis and observation interfaces for local safety authority. | **Scaffold** · implementation planned | 6 | 0 |

The three specialist destinations have scaffold repositories. Their implementation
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

![Twenty-two circuit destinations grouped into shared foundations, domain operations, physical, prototyping and acceptance operations, workspace and production integration, model learning and three specialist destinations. All use explicit contracts; FLOW dispatches admitted providers.](assets/sc_neurocore_circuit_platform_map.svg)

[Open the circuit-platform SVG](assets/sc_neurocore_circuit_platform_map.svg),
[download PNG](assets/sc_neurocore_circuit_platform_map.png), or
[download JPG](assets/sc_neurocore_circuit_platform_map.jpg).
Browse [all circuit destinations](#platform-repositories) and their
[separate design semantics](#coverage-and-separate-semantics).
The destinations share design and technology contracts while retaining
separate domain models and acceptance rules. Their grouping is navigation, and a scaffold repository does not mean that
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

### From chip design to fabrication and test

| Handoff | Owning work | Acceptance evidence |
| --- | --- | --- |
| Requirements to technology baseline | CIRCUIT-CORE and CIRCUIT-TECHNOLOGY bind views, tool and deck versions, PDK, cell libraries, IP, operating corners and access terms. CIRCUIT-DIGITAL, CIRCUIT-ANALOG and CIRCUIT-MIXED-SIGNAL own their domain representations. | Pinned technology and IP scope, validated models and a reference result with explicit error, operating and unsupported boundaries. |
| Implementation to mask release | CIRCUIT-PHYSICAL coordinates layout, sign-off checks and extraction with DFT, timing, power, reliability and acceptance owners. CIRCUIT-PROTOTYPING tracks recorded ASIC-to-FPGA substitutions. | Declared DRC, LVS, parasitic extraction, timing and power checks on the exact post-fill views. Independent review, approved exceptions and foundry acceptance attach to the released mask revision. |
| Wafer to tested assembly | CIRCUIT-ASSEMBLY binds die, interposer, package, connections and thermal interfaces. CIRCUIT-LAB and CIRCUIT-MANUFACTURING bind wafer sort, known-good die, assembly, test access and final results. | Identity per die, lot, package and test revision, calibrated observations, uncertainty and failure disposition. Chiplet and stacked systems require checks at the assembly stages that alter access or thermal behaviour. |
| Results to next design | CIRCUIT-ACCEPTANCE reconciles requirements, test outcomes and scoped approval. Evidence tools preserve raw results and revisions. | Distinguish simulation, tool estimates, accepted fabrication data, measured yield and reliability. A corrective design revision preserves the previous evidence. |

Technology profiles can express chiplets and 2.5D or 3D integration,
photonic packages, emerging memories, compute-in-memory and wide-bandgap
devices as candidate or research domains. The operation and technology owner
establishes the scope and evidence for an admitted profile.

### Board, enclosure and additive manufacturing

Parts and approved sources flow into typed symbols, footprints and 3D bodies.
The schematic produces the canonical netlist and assigns power, isolation and
diagnostic boundaries. Board design consumes that netlist and its stackup and
returns layout, panelisation and fabrication-test data. CIRCUIT-FIELDS provides
field predictions for signal and power integrity, electromagnetic compatibility
and coupled physical effects. CIRCUIT-LAB owns calibrated observations.

#### Board-level record handoffs

The table identifies the planned producers and consumers of the board records.
Acceptance follows the exact revision and the recipient's validation evidence.

| Handoff | Record owner | Recipient and evidence |
| --- | --- | --- |
| Part to schematic and protection | [CIRCUIT-COMPONENTS](#circuit-components) | [CIRCUIT-SCHEMATICS](#circuit-schematics) consumes part records and symbols. [CIRCUIT-POWER-AND-INTERLOCKS](#circuit-power-and-interlocks) consumes part and derating records. |
| Schematic to board | [CIRCUIT-SCHEMATICS](#circuit-schematics) | [CIRCUIT-PCB](#circuit-pcb) consumes the compiled netlist, isolation domains and power-tree budget. |
| Protection to schematic and board | [CIRCUIT-POWER-AND-INTERLOCKS](#circuit-power-and-interlocks) | [CIRCUIT-SCHEMATICS](#circuit-schematics) instantiates protection specifications. [CIRCUIT-PCB](#circuit-pcb) consumes clearance, creepage and separation requirements. |
| Board and field analysis | [CIRCUIT-PCB](#circuit-pcb) and [CIRCUIT-FIELDS](#circuit-fields) | PCB owns the board revision and study request. FIELDS supplies the electromagnetic or thermal result for that revision. |
| Footprint to layout | [CIRCUIT-COMPONENTS](#circuit-components) | [CIRCUIT-PCB](#circuit-pcb) consumes footprints, 3D bodies and referenced models. |
| Measured protection | [CIRCUIT-LAB](#circuit-lab) | [CIRCUIT-POWER-AND-INTERLOCKS](#circuit-power-and-interlocks) consumes proof-test and trip-time observations bound to the test configuration. |

![Two distinct board-level protection records. Power and Interlocks supplies the protection specification to Schematics, which returns a compiled netlist tied to that specification for single-fault review.](assets/sc_neurocore_board_protection_records.svg)

The **protection specification** goes forward into the schematic. The **compiled
netlist** comes back for single-fault review with the identities of the schematic
revision and the protection requirements it implements. These are separate
handoffs in the design history. Lab measurements attach to a tested configuration.

CIRCUIT-ASSEMBLY owns the editable parametric chassis or enclosure, feature
identities, tolerances, fit and clearances. Board and enclosure reviews bind
both revisions, frames, units, keep-outs, mounting points, connector cut-outs
and thermal interfaces. A change in one revision invalidates the affected
acceptance evidence until the pair is checked again. [KiCad](https://docs.kicad.org/)
and [FreeCAD](https://www.freecad.org/) are candidate tools for the electronic and
mechanical sides. STEP solids carry agreed geometry for exchange and
[3MF](https://3mf.io/spec/) carries manufacturing geometry where the receiving
process supports the declared profile. The editable source retains its history.

Manufacturing can record material extrusion, vat photopolymerisation, powder
bed fusion, binder jetting, material jetting, directed energy deposition and
sheet lamination. Each process records whether it is a candidate, qualified
within a declared envelope, supplied externally, or outside scope. Qualification
binds geometry revision, material lot, orientation, equipment, post-processing
and inspection. Hybrid assemblies may combine functional substrates,
reinforcement, printed conductors and dielectrics, placed parts, contacts and
encapsulation. Stable region identities connect electrical properties and
mechanical features to the route, constituent lots and measured results for
each article. Material properties declare their source, conditions and
validity. Chemistry and electrochemistry enter through versioned property
interfaces with the relevant model owners. Specialist field models also
declare coordinate frame, basis, uncertainty and supported conditions.

### Manufacturing and laboratory automation

Manufacturing is a planned integration path. Engineering teams can use design
and simulation tools independently. Manufacturing mode distinguishes supplier
handoff, site-owned equipment and non-actuating qualification or replay.

| Stage | What a team hands over | What allows the next step |
| --- | --- | --- |
| Engineering prototype | Design and BOM revisions, approved substitutes, firmware, intended deviations, fixtures and a calibrated measurement plan. | Observations for each unit, identified changes and the disposition of unresolved requirements. |
| Pilot and first article | Frozen baseline, manufacturing BOM and process plan, qualified suppliers and tooling, tolerances, inspection, measurement capability and sampling. | First-article acceptance, repeatability, yield and corrective actions, with a documented route, site and volume scope. |
| Series production | Released package with serial, lot or date effectivity, signed work instructions and recipe versions, reserved material, approved stations and documented competence. | Traceability to the approved package, limits, calibrated instruments, operation results and inspection disposition. Ambiguous or overlapping effectivity holds the order. |
| Service and retirement | As-maintained configuration, replacement and retest records, field incidents and end-of-life disposition. | Forward tracing from a suspect lot to affected units and backward tracing from a failed unit to its original inputs and approvals. |

CIRCUIT-MANUFACTURING owns routes, release effectivity, work orders, lot and
serial genealogy, inspection references and disposition. CIRCUIT-AUTOMATION
provides equipment capability, reservations and local execution adapters.
CIRCUIT-LAB owns instrument identity, calibration and raw observations.
CIRCUIT-ACCEPTANCE owns scoped requirement acceptance. Planned boundaries with
product lifecycle management, business planning, manufacturing execution,
quality and lab information systems preserve one owner for each authoritative
record. Management views cover scheduling, procurement, qualified capacity,
stock and cost, maintenance, scrap, rework and first-pass and final yield.

The first operating integration is read-only and reconciles original records.
Supervised execution requires a qualified site, equipment profile, process
window, inspection, fault recovery and trained people. Local controllers
retain timing, arbitration, interlocks and protective responses. A lost
acknowledgement or restart requires reconciliation with observed equipment
state before another physical command.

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

| Layer | Repositories | Role and dependency rule | Current stage (2026-12-28) |
| --- | --- | --- | --- |
| Layer 0 — Evidence spine | `EVIDENCE-MANIFEST-TOOLKIT` | Canonical bytes, digests, signed statements, trust snapshots and clock-bound provenance consumed by all higher layers. | Offline runtime and evidence-core v2 in the first source release, 0.1.0. |
| Layer 1 — Neutral contract & technology kernel | `CIRCUIT-CORE`, `CIRCUIT-TECHNOLOGY` | Domain-free design views, operation profiles, admission/approval/autonomy envelopes, technology profiles, facility readiness and leaf-cell binding maps; zero neural dependency. | 14 `.v1` wire schemas & offline validators committed; runtime planned. |
| Layer 2 — Deterministic orchestration | `CIRCUIT-FLOW` | DAG dispatcher with deterministic no-model baseline, crash quarantine, branch re-verification and provenance-complete learning records. | 3 `.v1` wire schemas & offline validators committed; dispatcher planned. |
| Layer 3 — Domain & physical engines | `CIRCUIT-DIGITAL`, `CIRCUIT-ANALOG`, `CIRCUIT-MIXED-SIGNAL`, `CIRCUIT-PHYSICAL`, `CIRCUIT-PROTOTYPING`, `CIRCUIT-ASSEMBLY`, `CIRCUIT-COMPONENTS`, `CIRCUIT-SCHEMATICS`, `CIRCUIT-PCB`, `CIRCUIT-POWER-AND-INTERLOCKS` (plus specialist `CIRCUIT-FIELDS`, `CIRCUIT-PHOTONICS`, `CIRCUIT-DEVICES`) | Isolated execution of open-source and admitted EDA tools with separate domain error laws and recorded ASIC-to-FPGA substitutions. | Scaffolds; implementation opens per domain after Layer 1–2 gates pass. |
| Layer 4 — Acceptance, workspace & bounded learning | `CIRCUIT-ACCEPTANCE`, `CIRCUIT-WORKBENCH`, `CIRCUIT-LEARNING` | Requirement aggregation, accessible headless UI and bounded proposal-model grading (never sign-off authority). | Scaffolds; consumes Layer 2–3 outputs. |
| Layer 5 — Laboratory, manufacturing & automation | `CIRCUIT-LAB`, `CIRCUIT-MANUFACTURING`, `CIRCUIT-AUTOMATION` | Traceable hardware bring-up, supplier handoff, material genealogy and admitted local equipment adapters with local protective control. | Scaffolds; starts strictly read-only after Layer 3–4 gates pass. |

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
| 1. v4.3.0 workbench hardening & compiler qualification | Land the reviewed numerical, Studio, codec, security, quantisation, multi-target FPGA calibration, Dense formal induction and AXI stream-counter fixes onto `main`, clear all CI/security checks and tag v4.3.0. | All local and remote CI workflows green, 100 % covered Python statement/branch coverage, all 89 source-bound benchmark gates passing, compiler-bound co-simulation receipts current, strict MkDocs and security scanners clean. | **Done** (v4.3.0 released on 8 December 2026). |
| 2. Retained workbench stability | Complete the remaining retained component, model-fidelity, Studio and split-import obligations before any extraction. | Reviewed behaviour, native and scientific evidence, reproducible workflows, zero unexcused cross-boundary imports in the split import gate, and applicable stability gates across the retained programme. | **In progress** (responsibility-aligned architecture tests & split import gate active on `main`). |
| 3. Component boundaries | Versioned public APIs, dependency and package boundaries for the thirteen destinations. | Reviewed contracts, real consumers, compatibility checks and explicit optional dependencies matching `tools/sc_nc_split_map.json`. | **Specified** (dependency order & split map committed; public versioned extraction APIs open). |
| 4. First qualified extraction | An independently installable component (following the import order starting from `SC-NC-CORE`) consumed by the workbench. | Installed producer and separate consumer workflows, matching numerical/artefact behaviour, release ownership and migration guidance. | **Planned** (gated on Milestones 2–3). |
| 5. Progressive migration | Extract further components only when each accepted boundary is qualified, and move `asic_flow`, `chiplet` and `optics` to their circuit-platform destinations without importing SC-NeuroCore code. | Per-component packaging, compatibility, documentation, parity and benchmark evidence where applicable; supported workbench workflows preserved. | **Planned** (gated on Milestone 4). |
| 6. Integrated component ecosystem | Workbench and specialised consumers use maintained versioned interfaces alongside qualified witness and evidence tools. | End-to-end cross-component workflows, maintained releases, signed evidence provenance and published migration/support contracts. | **Planned** (gated on Milestone 5). |

## What the system must be able to prove

![Evidence matrix showing implemented digital capabilities, current interface contracts and open physical and manufacturing qualification.](assets/sc_neurocore_capability_proof_matrix.svg)

[Open the testable-capabilities scorecard SVG](assets/sc_neurocore_capability_proof_matrix.svg).

| Capability | Settling evidence | Current boundary (2026-12-28) |
| --- | --- | --- |
| Cross-backend numerical fidelity | Deterministic Python and Rust parity and declared tolerances on the admitted models and codecs. | Workbench main carries scoped parity and source-bound benchmark gates. |
| Fixed-point and compiler readiness | Overflow and refusal cases, fresh compiler-bound co-simulation receipts and applicable profile/ledger checks. | Quantisation and plasticity hardening landed on main. Exact receipts remain compiler- and profile-specific. |
| Calibrated FPGA evidence | Characterised targets, routed implementation artefacts and negative checks beyond the supported envelope. | Scoped iCE40, ECP5 and Zynq evidence is available on main. Physical FPGA verification remains open. |
| Formal guarantees | Assertions and reachable covers under fixed RTL parameters, with scope verified for emitted artefacts. | Main includes dense-matrix measured-window induction. Each proof applies to its stated parameter set. |
| Long-stream AXI counting | Native long-run RTL, actual register reads and scoped synthesis and formal evidence. | The 32-bit counter fix is on main. Physical measurement remains open. |
| Recording and replay integrity | Bit-exact cross-backend data, bounded validation, and installed decoder and writer cases. | Core codec and recording-export capabilities land in the workbench. Studio publication and storage behaviour require their own acceptance evidence. |
| Portable evidence | Versioned canonical bytes, source and environment binding, tamper refusal and independent validation. | Toolkit offline interfaces and workbench evidence exist. Cross-repository and production adoption is scoped separately. |
| Hardware loop timing | Bit-exact simulation, timing closure, calibrated reference capture and uncertainty. | LOOP-TIMING-WITNESS v0.4.0 delivers simulation and routing evidence. Physical qualification remains open. |
| General circuit execution | Hosted schemas plus installed adapters and reproducible native digital, analogue and mixed-signal workflows. | 17 hosted circuit wire schemas and offline validators exist. Qualified domain execution remains planned. |
| Fabrication, assembly and production | Accepted mask and test releases, original lab observations, material genealogy, site qualification and reconciliation. | The architectures describe the handoffs. Manufacturer acceptance, hardware measurements and operating authority remain open. |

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
| BOM | Bill of materials. |
| DFT | Design for test. |
| MCAD | Mechanical computer-aided design. |
| 3MF | 3D Manufacturing Format. |
| FPGA | Field-programmable gate array. |
| GaAs / GaN | Gallium arsenide / gallium nitride. |
| HDL | Hardware description language. |
| IDE | Integrated development environment. |
| InP | Indium phosphide. |
| IP | Intellectual property, including reusable design blocks in circuit engineering. |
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

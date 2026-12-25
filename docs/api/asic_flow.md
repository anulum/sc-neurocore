# ASIC Flow

The ASIC-flow package materialises deterministic Yosys, OpenROAD, OpenSTA,
KLayout, Magic, and Netgen inputs for Sky130, GF180MCU, commercial-template,
and custom process configurations. It does not execute those external tools or
claim physical area, power, timing, DRC, LVS, or GDSII closure.

## Architecture

The historical `sc_neurocore.asic_flow.asic_flow` import remains available, but
implementation ownership is split by responsibility:

| Module | Responsibility |
| --- | --- |
| `liberty_corners` | verified Sky130 and GF180MCU Liberty corner tables and PVT descriptors |
| `pdk` | PDK presets, path resolution, installation checks, and validation |
| `design` | physical-design and stochastic-synthesis parameters |
| `decks` | Yosys, OpenROAD, SDC, and GDSII scripts |
| `signoff` | STA/DRC/LVS scripts, PVT corners, OCV, and summaries |
| `constraints` | CDC, IR-drop, IO-placement, and equivalence scripts |
| `estimation` | deterministic pre-synthesis screening estimates |
| `flow` | complete deck generation, bundle writes, and evidence manifests |
| `hierarchy` | per-block synthesis and hard-macro top integration |
| `readiness` | evidence-derived tape-out checklist state |

The modules form an acyclic import graph. All 38 historical definitions retain
their original qualified names and pickle paths. The package root intentionally
keeps the narrower one-command API:

```python
from sc_neurocore.asic_flow import ASICFlowBundle, generate_asic_flow_bundle
```

## Generate a bundle

```python
from sc_neurocore.asic_flow.asic_flow import DesignParams, generate_asic_flow_bundle

bundle = generate_asic_flow_bundle(
    "build/asic/sky130_demo",
    pdk_type="sky130",
    design=DesignParams(
        top_module="sc_neurocore_top",
        rtl_files=["rtl/top.sv"],
    ),
    pdk_root="/opt/pdks",
    require_pdk_files=True,
    n_neurons=32,
    n_synapses=512,
    bitstream_width=256,
    n_aer_ports=8,
    formal_evidence_artifacts=[
        "formal/sc_neurocore_top.sby",
        "formal/report.json",
    ],
)

print(bundle.manifest_path)
print(bundle.pdk_resolution.usable_for_synthesis)
```

The bundle contains nine generated flow files and
`asic_flow_manifest.json`. When `require_pdk_files=True`, missing Liberty,
cell-LEF, technology-LEF, setup, DRC, and LVS inputs are recorded rather than
hidden. Formal evidence is complete for a claim only when at least one proof
source (`.sby`, `.sv`, or `.sva`) and one report (`.json`, `.txt`, or `.log`)
are attached.

The manifest always reports `external_eda_executed: false` and
`physical_ppa_claim_allowed: false`. A downstream run must attach exact tool,
container, PDK revision, command, and signoff artefacts before physical claims
are made.

## Prove that routing kept the function

`LECGenerator` writes a Yosys script that compares the synthesised netlist
`synth_<top>.v` with the routed netlist `<top>_final.v`:

```python
from pathlib import Path

from sc_neurocore.asic_flow.asic_flow import DesignParams, LECGenerator, PDKConfig, PDKType

pdk = PDKConfig.from_pdk_type(PDKType.SKY130).with_pdk_root("/opt/pdks")
script = LECGenerator.generate(DesignParams(top_module="sc_neurocore_top"), pdk)
Path("lec.ys").write_text(script, encoding="utf-8")
```

Run it with `yosys -s lec.ys` beside the two netlists. It ends with an error
unless every compared net is proven equal. The Liberty file of the process gives
the cells their functions; leave the process out only when the netlists define
all their modules themselves.

The proof does not walk through time. It compares nets of the same name as
functions of the inputs and the register outputs. Two registers count as one only
when they have the same data, clock, reset and start value. Equal functions then
keep equal registers equal in every later cycle, not only up to a chosen depth.

A router may resize cells, exchange equal inputs of a gate, add buffers and a
clock tree, and join modules. The proof accepts all of these. It refuses

- a register that starts, resets or is clocked differently;
- a net without a driver or with two, and a loop of gates;
- a cell whose function the library does not state, such as a memory macro;
- other ports, and a netlist without outputs.

An open point is not yet a difference. Logic that was rewritten around renamed
nets, or a memory written as an array, can stay unproven although it is equal. The
script judges neither timing nor glitches, and it takes a register without a start
value to start alike in both netlists.

A design with modules needs Yosys 0.49 or newer. Older versions cannot name joined
modules as the router does, so their points stay open.

## Polyglot boundary

Deck construction is typed text and filesystem orchestration, not a numerical
kernel. Earlier Rust, Go, Julia, and Mojo files named for `asic_flow` were
nonfunctional generated mirrors and have been removed. The maintained execution
boundary is the external EDA toolchain; no language-speed comparison is claimed
for removed code.

## Verification and benchmark evidence

The focused suite contains 142 tests and covers all 628 statements and 88
branches across the 12 package files. Its equivalence tests run Yosys on netlists
that a flow can leave behind. It locks the historical facade, exclusive
symbol ownership, the real import DAG, pickle paths, package API, responsibility
size limits, removed false mirrors, clock-port SDC exclusion, verified per-PDK
Sky130 and GF180MCU Liberty corner tables, fail-closed corner refusals, and live
benchmark hashes.

`benchmarks/bench_asic_flow.py` compares the package with its parent commit over 30 interleaved cold processes (`--allow-output-change`,
`evidence_class: local_source_behaviour_change_diagnostics`). The candidate
emits a deterministic 12,516-byte canonical payload at SHA-256
`c6959fcbe003faec5f83731f85f1cf0268ed32342a1854488a7aa3368cb8ce9c` against the
10,535-byte baseline of that commit
(`7d604bbb4f2b37e4748b6df1336efdfc40ccc6d791936576c9de08b60b318d25`).
The committed capture used CPU affinity without exclusive isolation while the
workstation was under load, so its timing medians are local regression context,
not publishable throughput evidence.

## API reference

::: sc_neurocore.asic_flow.asic_flow

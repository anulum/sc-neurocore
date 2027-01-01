<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Reproducing a Dense RTL build from the installed package -->

# Reproduce a Dense RTL build

Use the installed Python package, the matching native engine and Icarus Verilog.
The HDL modules work without Studio. Keep the original canonical graph text,
target, clock and manifest digest in an independent record. Store the three
byte strings unchanged. Opening a file in text mode can change its line endings.

```python
from pathlib import Path

from sc_neurocore_engine.ir import ScGraphBuilder, parse_ir
from sc_neurocore.hdl.binding import RtlBundle, emit_rtl_bundle, replay_rtl_bundle

builder = ScGraphBuilder("product")
first = builder.encode(builder.input("a", "rate"), length=1024, seed=0xACE1)
second = builder.encode(builder.input("b", "rate"), length=1024, seed=0xBEEF)
builder.output("rate", builder.decode(builder.bitwise_and(first, second)))
Path("design.sc").write_text(builder.build().to_text(), encoding="utf-8")

graph = parse_ir(Path("design.sc").read_text(encoding="utf-8"))
ir = graph.to_text()
bundle = emit_rtl_bundle(graph, target="ice40:UP5K", clock_mhz=12)
pin = bundle.sha256
Path("top.sv").write_bytes(bundle.source)
Path("design.sv").write_bytes(bundle.assembled)
Path("binding.json").write_bytes(bundle.manifest)

saved = RtlBundle(
    Path("top.sv").read_bytes(),
    Path("design.sv").read_bytes(),
    Path("binding.json").read_bytes(),
)
checked = replay_rtl_bundle(
    saved, expected_sha256=pin, ir=ir, target="ice40:UP5K", clock_mhz=12
)
```

For a generic build use `target="generic", clock_mhz=None` at both calls.
The generic record has no device report. The UP5K build binds the SG48
part and frequency in MHz to the report from the same compiler invocation.
Both builds hash the native extension and the exact UTF-8 source bytes.
The top comes first. Each provider follows once in the recorded order.
The paths are relative to `sc_neurocore.hdl.primitives`. All instance
parameters are in the sources. The compilation uses no external parameter
overrides, defines or include directories.

Replay re-emits the graph, checks the candidate and elaborates the resulting
SystemVerilog with Icarus. A different binary, graph, clock, provider, report
or newline sequence requires a new emission and validation. A hash stored
only beside an untrusted packet cannot establish its origin.

For graph verification, construct
`RtlReplay(saved, pin, ir, "ice40:UP5K", 12)` from
`sc_neurocore.hdl.binding`. Pass it as `replay=` to
`check_graph_equivalence` or `cosimulate_graph` with the original top text
from `saved.source.decode("utf-8")`. A bounded proof covers only its stated
depth. Placement and timing require separate routing results for the selected
part, clock and tool versions. Neither check measures a physical board.

The Studio function `with_instanced_primitives` remains a text preview.
A stripped target comment can leave a device design indistinguishable from
generic text. Never use a preview to recover a lost binding. Older route
records without a binding cannot supply a verified device replay.

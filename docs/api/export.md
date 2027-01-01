# Export

Model export to standard interchange formats.

Two ONNX-oriented export paths are maintained:

- `SCOnnxExporter` — file-oriented exporter for SC networks that writes ONNX
  protobuf files when the optional `onnx` dependency is installed, or a JSON
  graph with `.npy` sidecars for lightweight deployment.
- `sc_neurocore.export.onnx_export.ONNXExporter` — dependency-free graph
  exporter for SC-IR-style nodes. It emits a JSON-serialisable `ONNXGraph`
  envelope using the custom `sc.neurocore` domain.

```python
from sc_neurocore.export import SCOnnxExporter
from sc_neurocore.layers import VectorizedSCLayer

network = [
    VectorizedSCLayer(n_inputs=4, n_neurons=8, length=256, seed=1),
    VectorizedSCLayer(n_inputs=8, n_neurons=2, length=256, seed=2),
]
SCOnnxExporter.export(network, "model.json")
SCOnnxExporter.export(network, "model.onnx")
```

A network is a list of layers, and each layer takes as many inputs as the one before it
has neurons. A node holds the class of its layer (`layer_type`), `n_neurons`, the
bitstream `length`, the encoding `sc_mode` if the layer has one, and these arrays:

| Array | Shape | Place in ONNX | In JSON | Layers that have it |
| --- | --- | --- | --- | --- |
| `weights` | `n_neurons` x `n_inputs` | input 1 | `weights_file` | all |
| `bias` | `n_neurons` | input 2 | `bias_file` | `VectorizedSCLayer(..., bias=...)` |
| `recurrent_weights` | `n_neurons` x `n_neurons` | input 3 | `recurrent_weights_file` | `SCRecurrentLayer` |

An ONNX file holds the arrays rounded to 32-bit floats. A JSON graph names each `.npy`
file as it stands beside the graph, with the precision of the layer, so the folder can be
moved. The operators `SC_Dense` and `SC_Custom` belong to the domain `sc_neurocore`: the
ONNX checker accepts the file, and a runtime needs an implementation of them to run it.

A layer that states no size, length or weights is refused with a `ValueError` that names
it, and no file is written. `SCDenseLayer`, which holds its input values itself, and
`SCConv2DLayer` are such layers.

For dependency-free graph export, use the SC-IR graph exporter directly:

```python
from types import SimpleNamespace

from sc_neurocore.export.onnx_export import ONNXExporter

ir_graph = SimpleNamespace(
    nodes=[
        SimpleNamespace(id="n0", type="SC_AND", inputs=["input_a", "input_a"], output="both"),
        SimpleNamespace(id="n1", type="SC_POPCOUNT", inputs=["both"], output="count"),
    ]
)
graph = ONNXExporter().export(ir_graph, {"input_a": (128, 1024)})
payload = graph.to_dict()
```

Final graph output metadata follows the actual final emitted node. For example,
a final `SC_POPCOUNT` node produces an ONNX `int32` tensor (`elem_type=6`),
while stochastic bitstream outputs remain `bool` tensors (`elem_type=9`).
Mapped SC-IR node types that do not have a shape inference rule fail closed
instead of silently emitting a guessed `(1,)` output.

For MLIR/SSA lowering, use the compiler exporter on the same graph-style
surface:

```python
from sc_neurocore.export.compiler_export import CompilerExporter

mlir_text = CompilerExporter().export_to_mlir(ir_graph, {"input_a": (128, 1024)})
```

`CompilerExporter` supports the `mlir` target and validates the graph before
emission. Empty graphs, duplicate node IDs, duplicate output edges, unsupported
node types, wrong node arity, missing external input shapes, non-positive tensor
dimensions, and output names that collide with graph inputs raise `ValueError`
before SSA text is emitted. MLIR-facing input names are validated with the
shared HDL identifier guard; invalid identifiers fail closed instead of being
rewritten.

## From a neuron model to the circuit of a layer

`ExportPipeline` compiles the equations of a neuron plugin and writes a module with
`n_neurons` independent neurons. They share the clock and the reset. Every other port
is a vector with one word per neuron, and neuron 0 has the lowest bits.

```python
from sc_neurocore.export.pipeline import ExportPipeline

result = ExportPipeline().run(
    "Izhikevich", n_neurons=8, module_name="izhikevich_layer", formats=["verilog"]
)
if not result.success:
    raise SystemExit(result.summary())
with open("izhikevich_layer.v", "w", encoding="utf-8") as file:
    file.write(result.verilog)
```

The default number format is Q16.16 (`bit_width=32, frac_bits=16`), which holds the four
built-in models. A port may have at most 65536 bits, the length that every Verilog tool
has to accept: 2048 neurons with words of 32 bits.

Without `formats` the pipeline also tries `onnx`, `tvm_relay` and `mlir`. These formats
know a neuron only by a threshold and a leak and cannot hold the equations of a model,
its reset or its parameters. Their stages fail with that reason, and `result.success` is
then false although the circuit has been written. `result.summary()` shows every reason.

::: sc_neurocore.export.pipeline
    options:
      show_root_heading: true

::: sc_neurocore.export.neuron_layer
    options:
      show_root_heading: true

::: sc_neurocore.export.onnx_exporter
    options:
      show_root_heading: true

::: sc_neurocore.export.onnx_export
    options:
      show_root_heading: true

::: sc_neurocore.export.compiler_export
    options:
      show_root_heading: true

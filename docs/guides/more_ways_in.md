<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — More ways in
-->

# More Ways In

This text was part of the repository README until the README became a short landing page.

## Zenith Quickstart

Train plasticity rules with PyTorch surrogate autograd, and run the same rules in the Rust
backend, whose layer state saves to and loads from a file. The Rust layer starts from one
scalar weight; no call yet copies trained Torch weights into it.

```python
from sc_neurocore.plasticity import create_plasticity_layer
from sc_neurocore._native.learning_bridge import RULE_STDP

# 1. Train the rule layer with PyTorch autograd (needs the training extra)
torch_layer = create_plasticity_layer(count=128, rule_type=RULE_STDP, backend="torch", autograd=True)
# ... standard cross-entropy loss.backward() loop

# 2. Run the same rule in the Rust backend and save its state to a file
rust_layer = create_plasticity_layer(count=128, rule_type=RULE_STDP, backend="rust", weight=0.5)
rust_layer.step(pre_spikes=[True] * 128, post_spikes=[False] * 128, rewards=[0.0] * 128, dt=0.001)
rust_layer.save("rule_layer.scal")
```

See the full end-to-end integration demo in [`examples/zenith_hybrid_resnet.py`](https://github.com/anulum/sc-neurocore/blob/main/examples/zenith_hybrid_resnet.py).

## Bio-hybrid Closed-Loop with ArcaneZenith (Experimental)

The experimental `bioware` module validates finite MEA frames and maps them through spike detection, 16-bit AER epochs, deterministic stochastic bitstreams, and optogenetic pulse proposals. It includes PCA/K-Means spike sorting, heuristic culture monitoring, an onset-gain pharmacology prototype, and an optional `ArcaneZenithCognitiveCore` callback. It is research software, not a clinical or tissue-safety controller; see [the maintained contract](../api/bioware.md).

```bash
# Add only the extras needed for the current workflow.
pip install "sc-neurocore[minimal]"   # explicit v4 minimal profile
pip install "sc-neurocore[core]"      # explicit base profile
pip install "sc-neurocore[nir]"       # NIR interop
pip install "sc-neurocore[training]"  # PyTorch-backed training
pip install "sc-neurocore[studio]"    # local web studio
pip install "sc-neurocore[full]"      # local research environment only
```

See [Install Profiles](install_profiles.md) for the full optional
dependency matrix and research-only boundaries.

## Visual SNN Design Studio (Experimental)

> **Status:** Development preview. Selected workflows are available for
> evaluation, while production hardening continues. API and UI may change
> between releases until the reviewed stable API freeze.

A web interface for designing, training, compiling, and inspecting hardware
evidence for spiking neural networks. Physical FPGA deployment requires
separate board validation.

```bash
pip install sc-neurocore[studio]
sc-neurocore studio              # opens browser at http://127.0.0.1:8001
```

| Feature | What it does |
|---------|-------------|
| **Model Browser** | Browse every registered catalogue entry by category (count in the capability snapshot of the [README](https://github.com/anulum/sc-neurocore#version-and-capability-snapshot)), simulate with parameter sliders |
| **Analysis Views** | Trace, phase portrait, ISI, f-I curve, bifurcation, heatmap, STA, frequency response, characterisation dashboard |
| **Compiler Inspector** | Lower authored equations and numeric profiles to native IR, inspect graph structure, replay bound source and emit SystemVerilog |
| **Synthesis Dashboard** | One-click Yosys synthesis to ice40/ECP5/Gowin/Xilinx, multi-target comparison, resource bars |
| **Training Monitor** | Live loss/accuracy curves via SSE, 6 surrogate gradients, per-layer spike rates |
| **Network Canvas** | Drag-and-drop populations and projections (React Flow), NIR export/import |
| **Full Pipeline** | Network → simulate → compile → synthesise in one click |
| **Project Save/Load** | Persistent workspaces as JSON, server-side storage |

For measured comparisons and their evidence limits, see
[Cross-Framework Evidence](../benchmarks/cross_framework.md).

User manual: [SNN Studio](../studio/manual/index.md).
Technical overview: [Studio Guide](https://anulum.github.io/sc-neurocore/studio/)

## Recordings in standalone Studio

Open **Recordings** in the standalone web workbench or desktop application.
Choose a NumPy array, PCM16 WAV, sorted event CSV, legacy BCI RLE, or an
existing `.sc-codec` file. **Inspect** shows the sample count, channels and
sample rate. For WAV, use 16 bits per sample and two bytes per channel
in each frame. Extensible WAV must specify 16 valid bits.
Select **Legacy BCI RLE** explicitly for a legacy recording.
For event CSV and legacy BCI RLE, supply the original sample and channel counts.
Put the event CSV header `sample,channel` on its own line. Use at most 64
characters for the header, counting LF or CRLF as one character. List
sorted, unique, zero-based coordinates on the following lines. **Inspect** checks the header and shows
the dimensions you supplied. **Encode** checks the coordinates as it reads
the events.

Choose a codec family, variant and backend for the source. When a NumPy
file represents binary spikes, mark it as a **Binary spike raster**. Check
the fidelity shown for the selected variant before compressing. Use
**Cancel** to stop the upload or request cancellation of an active job.

A successful compression shows file sizes, measured encode and decode
times, the backend used and a bounded preview. **Download verified
recording** saves the framed file. To reopen it in a later session, choose
that file and select **Verify** or **Export decoded arrays**. Export
produces a NumPy `.npz` archive with the fields recovered by that variant.
The receiver verifies every packet and the final file digest before
making a download available.

### When a recording is refused

A job that cannot process the recording ends as failed, and its `error` says
why in fixed words. The reason tells apart

- a file that is damaged, incomplete or of another format than the chosen one:
  for a codec file also whether its description, a packet or its checksum is
  at fault, and for an event CSV whether it is the header, a line or the order
  of the events;
- a recording a codec cannot take: samples it does not accept, an unsuitable
  sample rate, or more rows and channels than a codec file holds;
- a choice that does not fit: an unknown codec or variant, options the codec
  does not accept, a backend this installation lacks, a missing sample rate,
  or rows and channels given for a format that carries its own;
- a decoded or encoded size above the limit below.

The words of the parser that failed stay with the operator. The console
command prints them for the same file.

If Studio reports floating-point WAV samples, export a separate copy
as uncompressed signed 16-bit PCM. Check the scale and peaks for clipping
before uploading the copy. If Studio reports a damaged or incomplete WAV,
check the original recording and repeat the export.

### Recording storage limits

Set `SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES` to configure the separate
recording limit. The default is 268435456 bytes (256 MiB). In isolated
storage, set the same value in the API and storage authority processes.
An operator can stage four uploads with a combined declaration up to
twice the recording limit. Abandoned uploads expire in 15 minutes.
Compression and export enforce the recording byte limit.

See the [Python and Rust recording benchmarks](../benchmarks/BENCHMARKS.md#recording-codec-command-line-benchmarks)
for timings across all codec variants, hardware details and reproduction steps.

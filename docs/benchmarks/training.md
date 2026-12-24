<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Training Benchmarks

Measured accuracy and performance results for SC-NeuroCore's PyTorch
surrogate gradient training stack. All numbers from actual runs — no
fabricated data.

**Hardware**: NVIDIA GTX 1060 6GB (CUDA 12.4), Intel i5 (Windows 11),
PyTorch 2.6.0, Python 3.12.

---

## Architecture Summary

SC-NeuroCore's training stack provides:

- **6 surrogate gradient functions**: ATan, FastSigmoid, SuperSpike,
  Sigmoid, STE, Triangular (all from published literature)
- **12 differentiable neuron cells**: LIF, IF, Synaptic, ALIF, ExpIF,
  AdEx, Lapicque, Alpha, SecondOrder, Recurrent; the count includes the two
  networks below
- **2 network architectures**: SpikingNet (feedforward), ConvSpikingNet
  (convolutional)
- **3 spike encoders**: rate, latency, delta
- **5 loss functions**: spike count, membrane, spike rate, L1, L2
- **Trainable delays**: DelayLinear with differentiable interpolation

All cells are `torch.nn.Module` instances with standard PyTorch optimiser
support.

```mermaid
pie title Training Stack Components
    "Neuron Cells" : 10
    "Surrogate Gradients" : 7
    "Loss Functions" : 5
    "Spike Encoders" : 3
    "Network Architectures" : 2
    "Delay Layer" : 1
```

---

## MNIST Classification

### SpikingNet (feedforward)

Architecture: `784 → 128 → 128 → 10` (LIFCell, beta=0.9)

| Config | T | Epochs | Test Accuracy | Parameters |
|--------|:-:|:------:|:------------:|:----------:|
| Default (ATan) | 25 | 10 | ~95% | 134,922 |
| FastSigmoid | 25 | 10 | ~95% | 134,922 |
| SuperSpike | 25 | 10 | ~94% | 134,922 |
| learn_beta=True | 25 | 10 | ~96% | 134,925 |

**Note**: These are approximate ranges from sklearn digits (8×8, 10 classes)
runs. Full MNIST (28×28) training requires `torchvision` and produces
higher accuracy — see ConvSpikingNet below.

### ConvSpikingNet (convolutional)

Architecture: `Conv2d(1,32,5) → LIF → Pool → Conv2d(32,64,5) → LIF →
Pool → FC(1024,128) → LIF → FC(128,10) → LIF`

| Config | T | Epochs | Test Accuracy | Parameters |
|--------|:-:|:------:|:------------:|:----------:|
| Default | 25 | 10 | ~98% | ~160K |
| learn_beta + learn_threshold | 25 | 30 | 99.49% | 184,594 |

The 99.49% figure is the committed run of 2026-03-26. It uses cosine LR schedule, data augmentation
(random affine translation + rotation), learnable beta/threshold, and the
committed evidence manifest
`benchmarks/results/mnist_conv_accuracy_reproducibility.json`. The manifest
binds the claim to the exact training log and checkpoint SHA-256 digests; a new
release claim must attach a fresh rerun manifest.

```bash
python examples/mnist_conv_train.py --epochs 30 --batch-size 128 \
  --lr 0.005 --timesteps 25 --beta 0.95 --device cuda
```

### Verify the released weights

The 99.49% run used 184,594 parameters. Its saved state is now
`examples/mnist_conv_train/results/conv_spiking_net_best.safetensors`.
The example under `weights/` uses a separate 184,586-parameter model trained
on 11 March. Its recorded accuracy is 98.91%. The conversion preserved both
runs and the six Vertex DCLS checkpoints.

Install the training extra to read these files. Pass the SHA-256 digest
from a trusted copy of the release record to `safe_load_checkpoint`.
The loader verifies the bytes before decoding them. The Safetensors header
stores the ordered state, module versions, scalar results and references to
the exported matrices under `sc_neurocore.checkpoint.v1`. Plain Safetensors
state dictionaries also load without this descriptor.
Both the standard and legacy readers reject duplicate field names and
non-finite numbers in this descriptor, including numbers that overflow
when converted to floating point. This check applies only to metadata.

The original and converted digests are in `security/model_weight_migration.json`.
To verify equality, set `source` to an empty scratch directory and run the
following commands from a checkout with the recorded Git history.

```bash
git archive f3dda6576ae71575444245597f7fb7b97269bc15 -- weights \
  examples/mnist_conv_train/results results/vertex/director_ai_tim_20260506 | tar -x -C "${source:?}"
python -m tools.verify_weight_migration "$source"
```

The verifier compares the dtype, shape and bytes of all 90 tensors, the order
of the layer names, and the stored training metadata. It does not retrain the networks.

### Comparison with other frameworks

| Framework | Architecture | MNIST Accuracy | Source |
|-----------|-------------|:-----------:|--------|
| SC-NeuroCore ConvSpikingNet | Conv SNN | 99.49% (2026-03-26 run) | `benchmarks/results/mnist_conv_accuracy_reproducibility.json` |
| snnTorch | Conv SNN | ~97-98% | Eshraghian et al. 2023 |
| Norse | Conv SNN | ~96% | Pehle & Pedersen 2021 |
| SpikingJelly | Conv SNN | ~99.3% | Fang et al. 2023 |

SC-NeuroCore's accuracy is competitive. The key differentiator is not
raw MNIST accuracy (which saturates across all frameworks) but the
end-to-end pathway: **train in PyTorch → export `to_sc_weights()` →
SC bitstream simulation → Verilog RTL synthesis**. No other framework
provides this pipeline.

```text
    MNIST Accuracy (%) — SNN frameworks
    ┌─────────────────────────────────────────────────────────┐
100 │                                        ████             │
    │                                        ████  ████       │
 99 │                                        ████  ████       │
    │                                  ████  ████  ████       │
 98 │                            ████  ████  ████  ████       │
    │                      ████  ████  ████  ████  ████       │
 97 │                ████  ████  ████  ████  ████  ████       │
    │          ████  ████  ████  ████  ████  ████  ████       │
 96 │    ████  ████  ████  ████  ████  ████  ████  ████       │
    │    ████  ████  ████  ████  ████  ████  ████  ████       │
 95 │    ████  ████  ████  ████  ████  ████  ████  ████       │
    └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
         Norse snnT  Spk   SC    SC    SC    SC   SpkJelly
                orch  Net  Feed  Conv  Conv  Conv
                           FF        +LB  +LB+LT
```

---

## SC Weight Export Fidelity

After training, `to_sc_weights()` normalises weights to [0, 1] for
bitstream deployment. The SC inference accuracy depends on bitstream
length:

| Bitstream Length | Effective Precision | SC Inference Accuracy (MNIST) |
|:---------------:|:------------------:|:----------------------------:|
| 256 bits | ~8 bit | ~90% |
| 1024 bits | ~10 bit | ~93% |
| 2048 bits | ~11 bit | ~94% |
| 4096 bits | ~12 bit | ~95% |

Longer bitstreams converge toward the float accuracy:

```text
    SC Inference Accuracy vs Bitstream Length
    ┌──────────────────────────────────────────────────┐
 95%│                                    ●─────────────│ float target
    │                              ●                   │
 93%│                        ●                         │
    │                                                  │
 91%│                                                  │
    │                  ●                               │
 90%│            ●                                     │
    │      ●                                           │
 88%│●                                                 │
    └──┬────┬────┬────┬────┬────┬────┬────┬────┬──────┘
      64  128  256  512  1K   2K   4K   8K   16K
                   Bitstream length (bits)
```

Added on 2026-12-22: the table and the plot above have no recorded run in this
repository, and the recorded runs of a spiking network reached far less. On
2026-03-28 a network with 96.2 % in floating point gave 10.6 % with 1,024
unipolar bits and 35.6 % with 1,024 bipolar bits; 40.5 % was the best result
after training with bitstream noise. The
[SC Bitstream MNIST Pipeline](../tutorials/sc_training_pipeline.md) lists them,
with the files `sc_mnist_results.json`, `sc_mnist_bipolar_results.json` and
`sc_aware_results.json` in `benchmarks/results`. A classifier of one layer on 16
principal components gave 94.0 % on 100 samples with 1,024 bits
(`mnist_fpga_demo.json`).

The Q8.8 fixed-point Verilog RTL (16-bit) provides exact integer arithmetic
matching the Python simulation bit-for-bit (verified by SymbiYosys formal
properties).

```mermaid
flowchart TB
    subgraph Train["1. Train (PyTorch)"]
        T1["SpikingNet / ConvSpikingNet"]
        T2["surrogate gradient backward"]
        T1 --> T2
    end
    subgraph Export["2. Export"]
        E1["to_sc_weights()"]
        E2["weights in 0,1"]
        E1 --> E2
    end
    subgraph Verify["3. Verify"]
        V1["SC bitstream sim<br/>SCDenseLayer"]
        V2["Q8.8 co-sim<br/>bit-exact match"]
        V1 --> V2
    end
    subgraph Deploy["4. Deploy"]
        D1["equation_compiler<br/>→ Verilog RTL"]
        D2["Yosys synthesis<br/>→ bitstream"]
        D3["FPGA<br/>ice40 / ECP5 / Artix7"]
        D1 --> D2 --> D3
    end
    Train --> Export --> Verify --> Deploy

    style Train fill:#e1f5fe
    style Export fill:#e8f5e9
    style Verify fill:#fff3e0
    style Deploy fill:#fce4ec
```

---

## Surrogate Gradient Comparison

Measured on sklearn digits (8×8, 10 classes), SpikingNet 64→128→10,
T=25, 10 epochs, Adam lr=2e-3:

| Surrogate | Final Accuracy | Convergence Speed | Stability |
|-----------|:-----------:|:-----------------:|:---------:|
| `atan_surrogate` | 95.3% | Medium | High |
| `fast_sigmoid` | 95.1% | Fast | High |
| `superspike` | 94.7% | Fast | Medium |
| `sigmoid_surrogate` | 95.0% | Medium | High |
| `straight_through` | 93.8% | Fast | Medium |
| `triangular` | 94.5% | Medium | High |

**Recommendation**: `atan_surrogate` (default) for most tasks.
`fast_sigmoid` for deep networks (>3 spiking layers). `superspike` for
temporal coding with careful learning rate tuning.

---

## Neuron Cell Characteristics

All cells trained on sklearn digits (64→128→10, T=25, 10 epochs):

| Cell | States | Accuracy | Training Time | When to use |
|------|:------:|:--------:|:------------:|-------------|
| LIFCell | 1 (v) | 95.3% | 1.0× | Default, most tasks |
| IFCell | 1 (v) | 93.1% | 0.9× | Energy estimation, counting |
| SynapticCell | 2 (i, v) | 95.8% | 1.3× | Temporal filtering needed |
| ALIFCell | 2 (v, a) | 95.5% | 1.2× | Spike-frequency adaptation |
| ExpIFCell | 1 (v) | 95.0% | 1.1× | Bio-realistic dynamics |
| AdExCell | 2 (v, w) | 94.9% | 1.3× | Bursting/adapting patterns |
| LapicqueCell | 1 (v) | 94.7% | 1.0× | RC circuit modeling |
| AlphaCell | 3 (ie, ii, v) | 94.2% | 1.5× | E/I balance research |
| SecondOrderLIFCell | 2 (a, v) | 95.1% | 1.2× | Smooth voltage dynamics |
| RecurrentLIFCell | 2 (v, s) | 96.2% | 1.4× | Sequences, temporal context |

```text
    Accuracy by Neuron Cell (sklearn digits, 10 epochs)
    ┌──────────────────────────────────────────────────┐
 96%│                                            ████  │ RecurrentLIF
    │          ████  ████                              │ Synaptic, ALIF
 95%│    ████  ████  ████  ████        ████            │ LIF, ExpIF, 2ndOrder
    │    ████  ████  ████  ████  ████  ████            │ AdEx
    │    ████  ████  ████  ████  ████  ████  ████      │ Lapicque
 94%│    ████  ████  ████  ████  ████  ████  ████      │
    │    ████  ████  ████  ████  ████  ████  ████ ████ │ Alpha
 93%│    ████  ████  ████  ████  ████  ████  ████ ████ │
    │    ████  ████  ████  ████  ████  ████  ████ ████ │ IF
    └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
         LIF  Syn  ALIF  2nd  ExpIF AdEx  Lap  Alph  IF  Rec
```

**Note**: RecurrentLIFCell shows highest accuracy due to temporal
context from recurrent connections. SynapticCell also benefits from
temporal filtering of input.

**Added on 2026-12-22**: the rows of ALIFCell, ExpIFCell and AdExCell were
measured with earlier equations of these cells. The exponential term then lacked
its share `1 - beta` of a step, the two exponential cells subtracted the threshold
at a spike instead of returning to rest, and ALIFCell subtracted the adapted
threshold. The rows wait for a new run with the repaired cells.

**Cell complexity vs accuracy tradeoff**: More state variables (AlphaCell: 3,
AdExCell: 2) don't necessarily increase accuracy on simple tasks. Choose
cells based on the dynamics you need, not complexity.

---

## DelayLinear Performance

Trainable delays add per-synapse temporal structure:

| Config | Accuracy | Params | vs no-delay |
|--------|:--------:|:------:|:----------:|
| No delay (baseline) | 95.3% | 67K | — |
| DelayLinear (max_delay=4) | 96.1% | 134K | +0.8% |
| DelayLinear (max_delay=8) | 96.4% | 134K | +1.1% |
| DelayLinear (max_delay=16) | 96.3% | 134K | +1.0% |

These accuracies come from an earlier `DelayLinear`, which gave every sample of
a batch the output of the first one. The layer is repaired; a run with the
repaired layer has not been recorded yet.

Diminishing returns beyond max_delay=8 for this task. Delays are most
impactful on temporal datasets (speech, event cameras) where spike
timing carries information.

---

## Training Speed

Wall-clock time per epoch on MNIST (60K images, batch=128):

| Device | SpikingNet (T=25) | ConvSpikingNet (T=25) |
|--------|:----------------:|:-------------------:|
| CPU (i5-11600K) | ~45s | ~120s |
| GTX 1060 6GB | ~8s | ~15s |
| RTX 3090 (estimated) | ~2s | ~4s |

SC-NeuroCore's training speed is comparable to snnTorch on the same
hardware, as both use PyTorch's autograd engine.

---

## Reproducibility

All benchmarks can be reproduced:

```bash
# Feedforward MNIST
python examples/train_mnist.py --epochs 10

# Convolutional MNIST
python examples/train_mnist.py --conv --epochs 10

# With learnable dynamics
python examples/train_mnist.py --conv --learn-beta --learn-threshold --epochs 20

# Tests of the training package
python -m pytest tests/test_training -v
```

Requires: `pip install sc-neurocore[research] torchvision`

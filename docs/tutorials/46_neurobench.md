<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 46: NeuroBench Benchmarking

Generate standardised evaluation reports compatible with the
[NeuroBench](https://neurobench.ai/) framework for fair comparison
with other neuromorphic systems. A report holds accuracy, parameter
count, spike count, activation sparsity and synaptic operations.
Latency and energy have a place in it too; nothing estimates them, so
they stay zero until you give a measured value.

## Why NeuroBench

Every framework reports different metrics in different ways. NeuroBench
provides a standard: same tasks, same metrics, same reporting format.
This makes cross-framework comparison honest and reproducible.

## Compute Metrics

```python
import numpy as np
from sc_neurocore.benchmarks import compute_metrics

rng = np.random.default_rng(42)

result = compute_metrics(
    predictions=np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0]),
    targets=np.array([0, 1, 2, 0, 0, 2, 0, 1, 2, 1]),
    spike_counts=rng.integers(10, 50, size=10),
    weights=[rng.standard_normal((128, 64)).astype(np.float32)],
    timesteps=16,
    task="mnist",
)

print(result.summary())
```

```text
NeuroBench Result: mnist / sc_neurocore
  Accuracy:          0.8000
  Parameters:        8,192
  Synaptic ops:      137,216
  Sparsity:          99.98%
  Total spikes:      268
  Timesteps:         16
  Latency:           0.00 ms
```

Predictions and targets need the same shape. Flatten a column of
predictions first (`predictions.ravel()`); other shapes are refused.

## Export NeuroBench JSON

The report groups its values as NeuroBench does, into correctness and
complexity, and adds a group for what you measured on your system:

```python
json_report = result.to_neurobench_json()
print(json_report)
```

```text
{
  "task": "mnist",
  "model": "sc_neurocore",
  "metrics": {
    "correctness": {
      "accuracy": 0.8
    },
    "complexity": {
      "total_parameters": 8192,
      "synaptic_operations": 137216,
      "activation_sparsity": 0.9997955322265625,
      "total_spikes": 268,
      "timesteps": 16
    },
    "system": {
      "latency_ms": 0.0,
      "energy_nj": 0.0
    }
  },
  "framework": "sc-neurocore"
}
```

Save it for a submission:

```python
from pathlib import Path
Path("neurobench_result.json").write_text(json_report)
```

## Available Tasks

NeuroBench defines standardised benchmarks:

```python
from sc_neurocore.benchmarks import TASKS

for name, task in TASKS.items():
    print(f"{name:17} | {task.n_classes:>2} classes | "
          f"baseline {task.baseline_accuracy:.0%} | {task.description}")
```

```text
keyword_spotting  | 12 classes | baseline 92% | 12-class spoken keyword classification (Google Speech Commands v2)
dvs_gesture       | 11 classes | baseline 95% | 11-class gesture classification from DVS128 event camera
heartbeat_anomaly |  2 classes | baseline 97% | Binary anomaly detection on MIT-BIH ECG dataset
mnist             | 10 classes | baseline 99% | 10-class handwritten digit classification
shd               | 20 classes | baseline 85% | 20-class spoken digit classification (spiking audio)
```

## Full Benchmark Pipeline

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from sc_neurocore.benchmarks import compute_metrics
from sc_neurocore.training import SpikingNet, auto_device, train_epoch
from sc_neurocore.training.utils import SpikeMonitor

# 1. Data: noisy copies of four patterns of 64 pixels. Put your own data set here.
torch.manual_seed(0)
labels = torch.arange(240) % 4
images = (torch.rand(4, 64)[labels] + 0.1 * torch.randn(240, 64)).clamp(0, 1)
train_set = TensorDataset(images[:200], labels[:200])

# 2. Train the model.
device = auto_device()
model = SpikingNet(n_input=64, n_hidden=32, n_output=4).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loader = DataLoader(train_set, batch_size=20, shuffle=True)
for _ in range(5):
    train_epoch(model, loader, optimizer, n_timesteps=25, device=device)

# 3. Classify the rest and count the spikes of every sample over all layers.
model.eval()
monitor = SpikeMonitor(model)
with torch.no_grad():
    counts, _ = model(images[200:].expand(25, -1, -1).to(device))
spikes = sum(monitor.get(name).sum(dim=(0, 2)) for name in monitor.layer_names)
monitor.remove()

# 4. Write the NeuroBench report.
result = compute_metrics(
    predictions=counts.argmax(dim=1).cpu().numpy(),
    targets=labels[200:].numpy(),
    spike_counts=spikes.cpu().numpy(),
    weights=[p.detach().cpu().numpy() for p in model.parameters()],
    timesteps=25,
    task="four_patterns",
)

print(result.summary())
print(result.to_neurobench_json())
```

## SC-NeuroCore vs NeuroBench Leaderboard

Honest comparison (measured, not estimated):

| Task | SC-NeuroCore | Best Published | Gap |
|------|-------------|---------------|-----|
| MNIST | 99.49% (ConvSNN, committed 2026-03-26 run; `benchmarks/results/mnist_conv_accuracy_reproducibility.json`) | 99.72% (SEW-ResNet) | -0.23% |
| SHD | 79.28% (feedforward SpikingNet, Kaggle CPU, 2026-03-28) | 95.1% (SpikFormer) | -15.82% |
| DVS Gesture | no committed current-checkout measurement | 98.2% (TET) | — |

We publish measured numbers only. The SHD number is documented in
[`validation/neurobench_shd.md`](../validation/neurobench_shd.md) and backed by
`benchmarks/results/neurobench_shd_results.json`. DVS Gesture remains outside
the committed benchmark evidence set and should not be used in public
performance claims until a reproducible artifact lands.

## References

- Yik et al. (2024). "NeuroBench: Advancing Neuromorphic Computing
  through Collaborative, Fair and Representative Benchmarking."
  Nature Communications.
- Cramer et al. (2020). "The Heidelberg Spiking Data Sets for the
  Systematic Evaluation of Spiking Neural Networks." IEEE TNNLS.

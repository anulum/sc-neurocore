# SC Bitstream MNIST Pipeline

First attempt at stochastic computing inference through an SNN trained
on MNIST.

## Pipeline

1. Train float SpikingNet(784->128->10) on MNIST: **96.2%** accuracy
2. Export weights via `to_sc_weights()`: normalise to [0,1]
3. SC inference: Bernoulli bitstream encoding, AND multiplication, popcount

## Results (Kaggle run 2026-03-28)

| Bitstream Length L | SC Accuracy | Float Accuracy | Drop |
|:------------------:|:-----------:|:--------------:|:----:|
| 64 | 9.0% | 96.2% | 87.2% |
| 128 | 11.2% | 96.2% | 85.0% |
| 256 | 8.2% | 96.2% | 88.0% |
| 512 | 10.8% | 96.2% | 85.4% |
| 1024 | 10.6% | 96.2% | 85.6% |

## Analysis: Why SC Inference Failed

SC accuracy is at random chance (~10% for 10 classes). The naive
float-to-SC conversion does not preserve discriminative power. Causes:

1. **Weight normalisation destroys relative magnitudes**: `to_sc_weights()`
   maps all weights to [0,1] per layer. This removes the sign information
   and relative scale between layers that the float network relies on.

2. **No bipolar SC representation**: Standard SC uses unipolar [0,1]
   probabilities with AND multiplication. The trained SNN has both positive
   and negative weights. Bipolar SC (using XNOR for multiplication) is
   needed but not yet implemented.

3. **Layer-to-layer propagation**: SC dot product output is a probability.
   Feeding this into the next layer's input encoding requires calibration
   of the probability-to-current mapping. The current implementation uses
   a fixed [y_min, y_max] range that doesn't match what the LIF expects.

4. **No SC-aware training**: The float SNN was trained without quantisation
   or SC-awareness. QAT (Task 2.4) constrains weights during training to
   be SC-compatible.

Added on 2026-12-22: points 1 and 2 describe the export at the time of that run.
`to_sc_weights()` returns `weight_scale` and `weight_offset` with every layer
now, and `weight * weight_scale + weight_offset` is the trained weight.
`to_sc_weights(encoding="bipolar")` keeps the signs for XNOR gates. The tables on
this page have not been measured again since.

## Path Forward

- Implement bipolar SC (XNOR multiplication for signed weights)
- Add SC-aware quantisation during training (QAT + SC constraint)
- Calibrate inter-layer probability mapping
- Consider SC-native training (gradient through bitstream operations)

## Bipolar SC Results (Fix 1 + Fix 3, Kaggle 2026-03-28)

After implementing bipolar XNOR multiplication and per-layer calibration:

| Bitstream Length L | Bipolar Accuracy | Unipolar Accuracy | Float |
|:------------------:|:----------------:|:-----------------:|:-----:|
| 64 | 17.4% | 9.0% | 96.2% |
| 128 | 24.0% | 11.2% | 96.2% |
| 256 | 25.0% | 8.2% | 96.2% |
| 512 | 33.6% | 10.8% | 96.2% |
| 1024 | **35.6%** | 10.6% | 96.2% |

Bipolar XNOR + calibration improved from random chance (10%) to 35.6%.
Accuracy increases with L (expected SC convergence). Remaining gap
is from layer calibration not fully matching float distributions.

## SC-Aware Training Results (Fix 2, Kaggle 2026-03-28)

SC-aware training injects bitstream noise during float training,
so the model tolerates SC variance.

| Model | Float | SC L=256 | SC L=512 | SC L=1024 |
|-------|:-----:|:--------:|:--------:|:---------:|
| Standard SNN | 96.6% | 24.5% | 25.0% | 31.0% |
| SC-Aware L=256 | 96.8% | 25.5% | 32.5% | 34.0% |
| SC-Aware L=1024 | 96.6% | 27.5% | 34.5% | **40.5%** |

SC-aware training improves SC inference by **9.5 percentage points**
(31.0% -> 40.5% at L=1024) without degrading float accuracy.

Added on 2026-12-22: these runs drew the noise with a deviation of
`sqrt(p * (1 - p) / L)`, where `p` is the probability of a one. That is half the
noise of a bipolar stream, whose value `2p - 1` spreads twice as far. The three
Kaggle scripts still hold the formula of the recorded runs; `SCAwareLIFNet` in
`sc_neurocore.qat` trains with the full noise now. The table has not been measured
again since.

## SC Pipeline Progression

| Method | SC Accuracy (L=1024) |
|--------|:-------------------:|
| Unipolar AND (naive) | ~10% (random) |
| Bipolar XNOR | 35.6% |
| Bipolar + SC-aware training | **40.5%** |

## Honest Assessment

- 40.5% is well above random (10%) but well below float (96.6%)
- Remaining gap from calibration compression + single-pass inference
- End-to-end SC training (Fix 4) is the path to 80%+
- Literature SC accuracy on MNIST with careful design: 85-95%

Added on 2026-12-26: two later runs of 2026-03-28 are missing above. With four
changes to calibration and inference the bipolar network reached 50.0 % with
1,024 bits and 47.7 % with 2,048 (`sc_all_fixes_results.json`, 300 images), the
best recorded result of that month. With spiking neurons between the layers it
reached 24.7 % at most (`sc_spike_threshold_results.json`).

The calibration was not the main cause of the gap. The five Kaggle scripts with
bipolar streams move the image from [0, 1] to [-1, 1] before inference, while the
network was trained on [0, 1]. Repeated on 2026-12-25 with the functions of
`sc_all_fixes_kaggle.py` and exact products in place of bitstreams, a network with
96.6 % fell to 66.3 % through that shift alone and kept 96.1 % when the image was
only divided by its largest value. The first run, with unipolar streams, lost the
signs of the weights as well.

With the input as trained and the scale, the offset and the bias of the export
applied, exported weights reach 96.1 % with 256 unipolar bits and 96.8 % with
1,024 bipolar bits, where the networks have 97.2 % without bitstreams. The table is
in [Training Benchmarks](../benchmarks/training.md#sc-weight-export-fidelity).
Training through the bitstreams is not needed for more than 80 %.

## Files

- `benchmarks/results/sc_mnist_results.json` -- unipolar
- `benchmarks/results/sc_mnist_bipolar_results.json` -- bipolar
- `benchmarks/results/sc_aware_results.json` -- SC-aware training
- `benchmarks/results/sc_all_fixes_results.json` -- bipolar with four changes
- `benchmarks/results/sc_spike_threshold_results.json` -- spiking neurons between layers
- `benchmarks/results/sc_mnist_exported_weights.json` -- exported weights, 2026-12-25
- `notebooks/sc_aware_standalone_kaggle.py` -- standalone Kaggle script

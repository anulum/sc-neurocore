<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Model card of the convolutional MNIST networks
-->

# Convolutional Networks for MNIST

Two trained states of one small convolutional spiking network that recognises handwritten digits.

| File | SHA-256 |
|---|---|
| `weights/conv_spiking_net_mnist.safetensors` | `4b5790eadf54dba28fa565cebb60a082e8046be55914a706149a386505f583a0` |
| `examples/mnist_conv_train/results/conv_spiking_net_best.safetensors` | `1aac96abe53ced61c3e918ee99d86982f73681df1cdf3a5a0f1067a754a41d76` |

The files are in the Safetensors format, which holds no code. Up to version 4.3.0 they were PyTorch files; the
[training page](../benchmarks/training.md#verify-the-released-weights) shows how to compare both.

## Model

`sc_neurocore.training.ConvSpikingNet` with 10 outputs: two convolutions with 32 and 64 filters of 5 × 5, average
pooling after each, a dense layer with 128 neurons and the output layer. Every layer is followed by leaky
integrate-and-fire neurons. The input image is repeated in each of 25 time steps.

| | `conv_spiking_net_mnist.safetensors` | `conv_spiking_net_best.safetensors` |
|---|---|---|
| Date | 11 March 2026 | 15 March 2026 |
| Trainable parameters | 184,586 | 184,594 (also leak and threshold of each layer) |
| Class is read from | the number of output spikes | the summed membrane potential |

## Training

| | `conv_spiking_net_mnist.safetensors` | `conv_spiking_net_best.safetensors` |
|---|---|---|
| Script | `tools/train_pretrained_mnist.py` | `examples/mnist_conv_train.py` |
| Epochs, batch size | 5, 128 | 30, 128 |
| Optimiser, learning rate | Adam, 0.002 | AdamW, 0.005 with cosine annealing |
| Augmentation | none | rotation up to 10°, shift up to 10 % |

Both learned the 60,000 training images of MNIST with surrogate gradients. No seed was set, so a new run gives other
weights.

## Measured Results

| | `conv_spiking_net_mnist.safetensors` | `conv_spiking_net_best.safetensors` |
|---|---|---|
| Accuracy stated at training | 98.91 % | 99.49 % |
| Measured again on 22 December 2026 | 98.92 % | 99.49 % |

All figures refer to the 10,000 test images; the second measurement ran on a processor instead of a graphics card. The
figure of the longer training is optimistic: its script kept the state with the best result on these same images, and no
separate validation part was set aside.

## Limits

- The networks know only centred, white digits on black, 28 × 28 pixels, scaled as in MNIST. Any other image also gets
  one of the ten answers.
- Nothing was measured with noise, with other handwriting or after conversion to fixed point for these files.
- They show the training code. Do not use them where a wrong digit does harm.

## Use

```bash
python examples/12_load_pretrained_model.py \
  --checkpoint-sha256 4b5790eadf54dba28fa565cebb60a082e8046be55914a706149a386505f583a0
```

## Licence and Data

The weights are under AGPL-3.0-or-later with a commercial licence on request; see
[Licensing](../development/licensing.md). MNIST was published by LeCun, Cortes and Burges and is not part of the
repository.

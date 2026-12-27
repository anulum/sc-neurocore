# Residual Blocks

Shortcuts for deep spiking networks, for the forward pass in NumPy. The blocks have random weights, no batch
normalisation and no gradients.

- `MembraneShortcutBlock`: the basic block of MS-ResNet (Hu et al., 2024). The shortcut carries the summed input of
  the neurons past every spike; the output is the input of the next neurons.
- `SEWBlock`: the spike-element-wise block (Fang et al., 2021). The shortcut carries spikes; the output is 1 where the
  neuron fires or the input was 1.
- `DeepSNNStack`: blocks of one kind behind one another, `block_type="ms"` or `"sew"`. `.depth` is the number of
  weight matrices.

Hu et al. trained networks of up to 482 layers on CIFAR-10. That is a result of their paper and not of this
package.

```python
from sc_neurocore.residual import MembraneShortcutBlock, SEWBlock, DeepSNNStack
```

See [Tutorial 78: Residual Blocks](../tutorials/78_residual.md) for usage examples.

::: sc_neurocore.residual.blocks
    options:
      show_root_heading: true
      members:
        - MembraneShortcutBlock
        - SEWBlock
        - DeepSNNStack

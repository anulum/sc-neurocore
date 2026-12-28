# Speculative Modules (research/)

The `research/` directory contains theoretical explorations and speculative modules
that are **not part of the installable `sc_neurocore` package**.

These modules are maintained separately for academic interest and future research
directions. They are not covered by the core test suite's 100% coverage threshold.

## Packages

| Package | Description |
|---------|-------------|
| `eschaton/` | Terminal-horizon computing explorations |
| `exotic/` | Non-standard computing substrates (anyon, chemical, fungal, mechanical) |
| `meta/` | Meta-computing paradigms (hyper-Turing, time-crystal, vacuum) |
| `post_silicon/` | Post-silicon computing architectures |
| `transcendent/` | Transcendent computing models (noetic, cosmic) |
| `speculative/` | Individual speculative modules extracted from core packages |

## Usage

Speculative modules are not auto-imported. To use them, add `research/` to your
Python path:

```bash
PYTHONPATH=src:bridge:research python your_script.py
```

```python
from exotic.space import RadHardLayer
from meta.time_crystal import TimeCrystalLayer

layer = RadHardLayer(n_inputs=2, n_neurons=3, seu_rate=0.01)
rates = layer.forward([0.2, 0.8])

bits = TimeCrystalLayer(n_spins=8).get_bitstream(cycles=16)
```

## Running Speculative Tests

```bash
PYTHONPATH=src:bridge:research python -m pytest --import-mode=importlib research/tests/ -v
```

`--import-mode=importlib` keeps this folder apart from `tests/` in the root of the repository,
which has the same name. The hosted checks run the same command on every supported version of Python.

See the `research/` directory in the repository root for full details.

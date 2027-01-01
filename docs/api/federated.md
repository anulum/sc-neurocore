# Federated SC Learning

A simulation of federated learning with stochastic bitstreams. Each client trains on its own data and
sends its gradients as bitstreams with random bit flips. The aggregator combines them by majority.

## Quick Start

```python
import numpy as np
from sc_neurocore.federated.federated_sc import (
    DPCertificate,
    DPMechanism,
    FederatedAggregator,
    FederatedClient,
    FederatedRound,
    PrivacyAccountant,
    SCGradientEncoder,
)

data = np.random.default_rng(42)
mechanism = DPMechanism(epsilon=0.1)
encoder = SCGradientEncoder(bitstream_length=256, dp=mechanism)
clients = [
    FederatedClient(client_id=i, encoder=encoder, rng=np.random.default_rng()) for i in range(5)
]
training = FederatedRound(
    clients=clients,
    aggregator=FederatedAggregator(num_clients=5, bitstream_length=256),
    accountant=PrivacyAccountant(target_epsilon=50.0),
    clip_norm=1.0,
)

features = [data.standard_normal((20, 3)) for _ in clients]
labels = [data.standard_normal(20) for _ in clients]
while (gradient := training.run(features, labels)) is not None:
    status = training.status()
    print(f"Round {status['round']}: epsilon {status['epsilon_consumed']:.1f}")

certificate = DPCertificate.from_accountant(training.accountant, mechanism, 256)
print(f"Within the target: {certificate.is_compliant}")
```

`run` returns `None` before the first round that would pass the target. It raises `ValueError` with the number of the
client when a gradient is not finite, as with data that are not a number. Nothing has been sent then, the round
does not count, and every client keeps the weights it had before. The same holds for any other error and for an
interrupt from the keyboard until the round is charged to the budget.

## What the privacy cost covers

- ε is the cost for everything one client holds. It counts every bit the client sends, in every round.
- Each bit costs the ε of `DPMechanism`. A model with many parameters sends many bits, so a useful
  total needs a small ε for each bit, short streams or few rounds.
- Set `clip_norm`. Without it the clients also send their smallest and largest gradient as they are. No
  ε covers that: the status then reports `range_disclosed`, and the certificate is never compliant.
- Give each client its own unpredictable `rng`. Without one it draws from a generator made from its
  number, which repeats a simulation exactly and protects nothing. The status then reports
  `noise_repeatable`, and the certificate is never compliant. A generator with a seed that others
  know protects nothing either; only you can know that.
- A `sampling_rate` below 1 saves work, but no ε: the aggregator sees which clients send, so do not lower
  the cost with `amplified_epsilon`. Without `rng` the draw follows from the number of the round, so that a
  simulation repeats exactly. Give `FederatedRound` an unpredictable `rng` when others must not be able to
  repeat the draw.
- A draw can be empty. Such a round counts, costs nothing and returns zeros.
- The aggregator checks each update against the client's commitment. This shows that the update was not
  changed after the commitment, not that the client computed it honestly.

## What the result is

The aggregator takes the majority of the clients' bits at each position. This limits what a single
client can change, but it is not the mean of the gradients: it moves values away from the middle of the
range, towards the nearer end.

`SecretShare`, `krum_select`, `trimmed_mean`, `stochastic_quantize`, `sparsify_topk` and
`ErrorFeedback` are separate building blocks. `FederatedRound` does not use them.

::: sc_neurocore.federated.federated_sc

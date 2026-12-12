<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — SCPN NeuroCore bridge API -->

# SCPN NeuroCore Bridge API

`scpn_neurocore` is the canonical Python namespace for SC-NeuroCore bridge
surfaces consumed by SCPN repositories. It is intentionally separate from the
core `sc_neurocore` simulation package: `sc_neurocore` hosts the neuromorphic
engine, while `scpn_neurocore` hosts source-facing artifacts and datastream
packets for cross-repository SCPN workflows.

The previous unseparated namespace spelling is no longer an active tracked
package. Current consumers must import the bridge through:

```python
from scpn_neurocore.bridge import (
    load_connectome,
    load_live_stream,
    load_power_grid,
    load_tokamak_data,
)
```

Bridge-only imports are kept lightweight. Importing `scpn_neurocore.bridge`
does not eagerly import datastream codecs or optional engine modules. Datastream
exports from `scpn_neurocore` are resolved lazily when requested.

## Artifact Contract

The bridge loaders return `QPUBridgeArtifact` objects. Each artifact carries:

- `K_nm`: finite, symmetric, non-negative coupling matrix with zero diagonal.
- `omega`: finite natural-frequency vector matching `K_nm.shape[0]`.
- `theta0`: optional finite initial phase vector.
- `layer_assignments`: per-oscillator integer layer labels.
- `source_mode`, `source_name`, `normalization`, and `extraction_method`.
- `source_timestamp` or `replay_id`.
- stable SHA-256 hashes for numerical arrays and the full artifact payload.

Publication-safe modes are `recorded`, `replay`, `curated`, and `derived`.
Smoke-test modes are `synthetic`, `simulation`, and `fixture`; they are useful
for interface health checks but are not publication evidence.

## Datastream Contract

`scpn_neurocore.build_datastream_packet` takes a waveform and a binary
spike raster with the same shape. Each row is a time step and each column
is a channel. The packet contains SHA-256 digests and metrics for both
compressed streams, telemetry summaries, an optional QPU artifact hash
and optional optimiser observations. Keep the encoded bytes separately
if a consumer needs to decode them.

The default waveform mode is `spike`. For exact waveform samples, pass
`WaveformCodec(mode="lossless")` or `WaveformCodec(mode="lossless_rice")`
from `sc_neurocore.spike_codec`. Both modes require real, finite integer
values from −32768 through 32767. Validation uses the original array
precision. A fractional value that would round to an integer in
`float32` raises `DatastreamValidationError`.

Telemetry totals cover every row, including silence. The layer's
`mean_spike_rate` counts spikes per row over the last 64 rows or the
whole recording if shorter. For `mean_utilization`, each row's active
channel percentage is rounded down before averaging over the same
window. A recording ending in 64 silent rows can therefore have positive
`total_spikes` and zero rolling activity.

The packet uses this schema version.

```text
scpn_neurocore.datastream.v1
```

This bridge packet is distinct from the internal 16-layer
`sc_neurocore.scpn.datastream` JSON contract, whose schema remains
`sc-neurocore.scpn.datastream.v1`.

### Retain and verify both compressed streams

Use `on_encoded` to collect the exact bytes hashed by the builder. The
callback receives one tuple in waveform, AER order after packet validation.
It runs synchronously. If the callback raises, the builder propagates the
exception. Publish the pair and its packet together only after success.

```python
import json
import numpy as np
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import build_datastream_packet, validate_datastream_payload

samples = np.arange(32, dtype=np.int16).reshape(8, 4)
raster = (samples % 5 == 0).astype(np.int8)
streams = []
packet = build_datastream_packet(
    waveform=samples,
    spike_raster=raster,
    source_name="example",
    source_mode="fixture",
    waveform_codec=WaveformCodec(mode="lossless"),
    on_encoded=streams.append,
)
payload = json.loads(json.dumps(packet.to_bridge_dict()))
pair, = streams
validate_datastream_payload(payload, encoded_streams=pair)
waveform, events = pair
np.testing.assert_array_equal(WaveformCodec.decompress(waveform).waveform, samples)
np.testing.assert_array_equal(AERSpikeCodec().decompress(events), raster)
```

Keep the pair outside the JSON document. At the receiver, pass both
non-empty byte strings. The builder and receiver check the complete
encoded lengths, including headers. `waveform_metrics.compressed_bytes`
counts bytes and `aer_metrics.compressed_bits` counts bits, including
for a silent raster. Both must be positive integers. The receiver checks
each stream against its declared length and SHA-256 digest before decoding
or forwarding the AER bytes to `send_aer_packet`. Omitting the pair
validates only the packet. Matching digests bind the bytes to that
packet. Source authentication and decoder checks remain separate.

## API Reference

::: scpn_neurocore.bridge
    options:
      show_root_heading: true

::: scpn_neurocore.datastream
    options:
      show_root_heading: true

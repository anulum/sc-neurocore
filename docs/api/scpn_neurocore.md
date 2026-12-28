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

The packet copies its input mappings, including nested clock records and
channel lists, before calling `on_encoded`. The sender may then reuse its
metadata for the next acquisition. Each `to_bridge_dict()` call returns
an independent mapping. Editing an export leaves the packet and earlier
exports unchanged. Treat the packet's own dictionaries as read-only.
The digest covers the exported snapshot and does not certify a physical
clock calibration.

A recorded zero and a missing observation have different meanings.
If either NumPy input contains a masked sample, the builder raises
`DatastreamValidationError` before encoding either stream or calling
`on_encoded`. A masked array with no missing values is accepted.
Resolve missing samples before conversion because `np.asarray` discards
the mask.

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
from sc_neurocore.spike_codec import WaveformCodec
from scpn_neurocore import build_datastream_packet, decode_datastream_payload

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
decoded, activity = decode_datastream_payload(payload, encoded_streams=pair, max_samples=32)
np.testing.assert_array_equal(decoded.waveform, samples)
np.testing.assert_array_equal(activity, raster)
```

The installed `scpn_neurocore` package includes type information. A type checker
can check the keyword-only `encoded_streams` argument as `tuple[bytes, bytes]`.
The result pairs a `WaveformDecodeResult` with an `int8` NumPy raster. Check
that `decoded.waveform` is present before reading its shape in code that
also accepts spike-only packets. Both streams have the same static type,
so their order still needs the runtime digest check.

Keep the pair outside the JSON document. At the receiver, pass both
non-empty byte strings. The builder and receiver check the complete
encoded lengths, including headers. `waveform_metrics.compressed_bytes`
counts bytes and `aer_metrics.compressed_bits` counts bits, including
for a silent raster. Both must be positive integers. The receiver checks
each stream against its declared length and SHA-256 digest before decoding
or forwarding the AER bytes to `send_aer_packet`. Use `validate_datastream_payload(payload)`
for packet-only checks. Matching digests bind the bytes to that
packet. Source authentication and decoder checks remain separate.

Both packet validation and paired decoding raise `DatastreamValidationError`
for an unsupported `source_mode`, including a JSON array or object in place
of the mode string. Telemetry means and the optimiser's power and accuracy
must fit in finite, non-negative floating-point numbers. A JSON integer too
large for that conversion raises the same field-specific validation error.

### Decode both streams together

Use `decode_datastream_payload` when you need the decoded arrays. It requires
both byte strings and checks the packet and stream digests before decoding.
Set `backend="python"` or `backend="rust"` to select the same implementation
for both streams. The default is `"auto"`. Set `max_samples` to the largest
allowed product of time steps and channels per stream. The default is
268,435,456 cells. This limit counts cells, not memory bytes.

The first result preserves the waveform codec mode. For spike-only mode,
its waveform is absent. The second result is the independent AER raster.
The receiver compares `waveform_metrics.n_spikes_detected` with the
number of occupied cells in the decoded detector raster. Both lossless
modes skip detection and require a count of zero. A silent AER raster
can accompany a waveform with detected spikes, and vice versa.
For dense activity, AER can store silent cells, so the stored event count
can differ from the spike count. The receiver checks both counts as well
as the waveform mode and dimensions. It requires `codec_type="aer"` and
`lossless=true` in `aer_metrics`. The receiver checks `original_bits` at
one bit per raster cell and divides it by the full container length in
bits to verify `compression_ratio`. For `bytes_per_event`, it divides the
container length in bytes by the stored event count, using one as the
divisor when no events are stored.

For `waveform_metrics`, the receiver compares `original_bytes` with the
16-bit sample size and uses the complete container for `compression_ratio`.
It checks `n_templates` against the header. The `spike_bytes`, `snippet_bytes`
and `background_bytes` counts exclude their length prefixes. Both lossless
modes store a single sample payload, so all three counts are zero.
`lossless_spikes` describes exact detector timing in the three detection
modes. It is false in both lossless sample modes.

The paired reader expects the single telemetry layer produced by
`build_datastream_packet`. A raster carries no mapping for multiple
layers. The reader checks the last 64 ticks, or the whole recording
if shorter, against the decoded AER raster. `mean_spike_rate` averages
the number of spikes per tick. For `mean_utilization`, each tick's
percentage of active channels is rounded down before averaging.
The lifetime counters still include all earlier ticks.

A mismatch raises `ValueError` before either result is returned.
Matching counts alone cannot establish that
the two inputs came from the same acquisition.

## API Reference

::: scpn_neurocore.bridge
    options:
      show_root_heading: true

::: scpn_neurocore.datastream
    options:
      show_root_heading: true

::: scpn_neurocore.receiver
    options:
      show_root_heading: true

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike Log verification receipt

import type { SpikeLogRecordingResult } from "../api/recordingsApi";

/**
 * Render the admitted Common status and declared recording metadata.
 *
 * @returns The verified Spike Log receipt.
 */
export default function SpikeLogReceipt({ result }: { result: SpikeLogRecordingResult }) {
  const wire = result.spike_log;
  const header = wire.declared_header;
  const verification = wire.verification;
  return (
    <section aria-label="Spike Log inspection">
      <p>Unsigned source verified for reproduction.</p>
      <dl>
        <dt>Authenticity</dt><dd>{verification.authenticity}</dd>
        <dt>Common</dt><dd>{verification.common}</dd>
        <dt>Current eligibility</dt><dd>{verification.current}</dd>
        <dt>Domain</dt><dd>Not evaluated</dd>
        <dt>Events</dt><dd>{wire.event_count}</dd>
        <dt>Checked chunks</dt><dd>{wire.chunk_count}</dd>
        <dt>Input size</dt><dd>{result.source_bytes.toLocaleString()} bytes</dd>
      </dl>
      {header !== null && (
        <>
          <h3>Declared recording metadata</h3>
          <dl>
            <dt>Capture lane</dt><dd>{header.capture_lane}</dd>
            <dt>Event order</dt><dd>{header.declared_order}</dd>
            <dt>Source time unit</dt><dd>{header.timebase.source_unit}</dd>
            <dt>Ticks per second</dt><dd>{header.timebase.ticks_per_second}</dd>
            <dt>Origin ticks</dt><dd>{header.timebase.origin_ticks}</dd>
          </dl>
        </>
      )}
      <details>
        <summary>Recording digests</summary>
        <dl>
          <dt>Raw file</dt><dd><code>{wire.raw_digest}</code></dd>
          <dt>Index</dt><dd><code>{wire.index_digest}</code></dd>
          <dt>Chain root</dt><dd><code>{wire.chain_root}</code></dd>
          <dt>Manifest</dt><dd><code>{verification.manifest.digest}</code></dd>
          <dt>Registry</dt><dd><code>{verification.registry.digest}</code></dd>
          <dt>Policy</dt><dd><code>{verification.policy.digest}</code></dd>
          {header?.run_plan_ref && (
            <><dt>Declared run plan</dt><dd><code>{header.run_plan_ref.digest}</code></dd></>
          )}
          {header?.capture_provenance_ref && (
            <><dt>Declared capture provenance</dt><dd><code>{header.capture_provenance_ref.digest}</code></dd></>
          )}
        </dl>
      </details>
    </section>
  );
}

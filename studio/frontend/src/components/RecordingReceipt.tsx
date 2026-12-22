// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — receipt of a sampled recording

import type { SampleRecordingResult } from "../api/recordingsApi";

/**
 * Format one measured job duration for the receipt.
 *
 * @param value - Measured duration in seconds.
 * @returns The duration rounded to milliseconds.
 */
function seconds(value: number): string {
  return value.toFixed(3) + " s";
}

/**
 * Show bounded verified preview and measured artifact information.
 *
 * @returns The recording receipt.
 */
export default function RecordingReceipt({ result }: { result: SampleRecordingResult }) {
  return (
    <section aria-label="Recording result">
      <dl>
        <dt>Samples</dt><dd>{result.rows.toLocaleString()} × {result.channels} channels</dd>
        {result.sample_rate_hz !== null && (
          <><dt>Sample rate</dt><dd>{result.sample_rate_hz} Hz</dd></>
        )}
        <dt>Input size</dt><dd>{result.source_bytes.toLocaleString()} bytes</dd>
        {result.artifact_bytes !== undefined && (
          <><dt>Output size</dt><dd>{result.artifact_bytes.toLocaleString()} bytes</dd></>
        )}
        {result.frames !== undefined && (
          <><dt>Verified frames</dt><dd>{result.frames.toLocaleString()}</dd></>
        )}
        {result.encode_seconds !== undefined && (
          <><dt>Encode</dt><dd>{seconds(result.encode_seconds)} ({result.encode_backend})</dd></>
        )}
        {result.decode_seconds !== undefined && (
          <><dt>Decode</dt><dd>{seconds(result.decode_seconds)} ({result.decode_backend})</dd></>
        )}
      </dl>
      {Object.entries(result.preview ?? {}).map(([name, rows]) => (
        <details key={name}>
          <summary>Preview {name}</summary>
          <table>
            <caption>First samples and channels</caption>
            <tbody>{rows.map((row, index) => (
              <tr key={index}>
                <th scope="row">{index}</th>
                {row.map((value, channel) => <td key={channel}>{value ?? "Unavailable"}</td>)}
              </tr>
            ))}</tbody>
          </table>
        </details>
      ))}
    </section>
  );
}

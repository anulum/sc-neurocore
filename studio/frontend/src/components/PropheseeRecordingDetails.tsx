// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Prophesee Studio recording details

import { countText } from "../countText";
import type { PropheseeHdf5RecordingResult, PropheseeRawRecordingResult } from "../api/recordingsApi";

/**
 * Display selected contrast events and streams retained in the original.
 *
 * @param props - Verified Prophesee preview or import result.
 * @returns The recording details.
 */
export default function PropheseeRecordingDetails({
  result,
}: {
  result: PropheseeHdf5RecordingResult | PropheseeRawRecordingResult;
}) {
  const detail = result.source_kind === "prophesee_hdf5" ? result.prophesee_hdf5 : result.prophesee_raw;
  const hdf5 = "layout" in detail;
  return <section aria-label={hdf5 ? "Prophesee HDF5 recording result" : "Prophesee RAW recording result"}>
    <dl>
      {hdf5 ? <><dt>Layout</dt><dd>{detail.layout}</dd></> : <><dt>Encoding</dt><dd>{detail.encoding}</dd></>}
      <dt>Sensor geometry</dt><dd>{detail.geometry.join(" × ")}</dd>
      <dt>DVS events</dt><dd>{detail.spike_count}</dd>
      <dt>Ticks per second</dt><dd>{detail.ticks_per_second}</dd>
      {hdf5 ? <><dt>Trigger edges</dt><dd>{detail.trigger_count}</dd></> : <>
        <dt>Clock wraps</dt><dd>{detail.clock_wraps}</dd>
        <dt>Unclocked words</dt><dd>{detail.unclocked_words}</dd>
      </>}
      {detail.conversion !== undefined &&
        <><dt>Conversion report</dt><dd>{detail.conversion.digest}</dd></>}
    </dl>
    <ul aria-label="Original streams">
      {detail.streams.map(stream => <li key={stream.kind + ":" + stream.stream_id}>
        {stream.kind} {stream.stream_id} · {countText(stream.records, "record")} · {stream.selected ? "DVS conversion scope" : "Retained in original"}
      </li>)}
    </ul>
  </section>;
}

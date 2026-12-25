// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — AEDAT 2.0 recording details

import { countText } from "../countText";
import type { Aedat2RecordingResult } from "../api/recordingsApi";

const LAYOUTS = {
  "aedat-2.0-davis240c": "DAVIS240C",
  "aedat-2.0-dvs128-specification": "DVS128 specification",
  "aedat-2.0-dvs128-jaer": "DVS128 jAER",
};

/**
 * Show the selected DVS interpretation and retained physical streams.
 *
 * @param props - Exact recording details from the worker.
 * @returns The AEDAT 2.0 receipt view.
 */
export default function Aedat2RecordingDetails({ detail }: { detail: Aedat2RecordingResult["aedat2"] }) {
  return <section aria-label="AEDAT 2.0 recording result">
    <dl>
      <dt>Address layout</dt><dd>{LAYOUTS[detail.layout]}</dd>
      <dt>Sensor geometry</dt><dd>{detail.geometry.join(" × ")}</dd>
      <dt>Coordinate origin</dt><dd>{detail.coordinate_origin.replace("_", " ")}</dd>
      <dt>Physical words</dt><dd>{detail.physical_records}</dd>
      <dt>DVS events</dt><dd>{detail.spike_count}</dd>
      <dt>Ticks per second</dt><dd>{detail.ticks_per_second}</dd>
      <dt>Timestamp decreases</dt><dd>{detail.timestamp_decreases}</dd>
      {detail.conversion !== undefined &&
        <><dt>Conversion report</dt><dd>{detail.conversion.digest}</dd></>}
    </dl>
    <ul aria-label="Original streams">
      {detail.streams.map(stream => <li key={stream.kind}>
        {stream.kind.toUpperCase()} · {countText(stream.records, "record")} · {stream.selected ? "DVS conversion scope" : "Retained in original"}
      </li>)}
    </ul>
  </section>;
}

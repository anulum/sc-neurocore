// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — DVS event table recording preview

import { countText } from "../countText";
import type { TabularDvsRecordingResult } from "../api/recordingsApi";

/**
 * Show the selected tabular DVS clock, geometry and retained auxiliary records.
 *
 * @param props - Independently selected event census and optional conversion receipt.
 * @returns The physical recording details.
 */
export default function TabularDvsRecordingDetails(
  props: { detail: TabularDvsRecordingResult["tabular_dvs"] },
) {
  const { detail } = props;
  return (
    <section aria-label="DVS event table result">
      <dl>
        <dt>Format</dt><dd>{detail.format}</dd>
        <dt>DVS events</dt><dd>{detail.spike_count}</dd>
        <dt>Pixel origin</dt><dd>{detail.coordinate_origin === "upper_left" ? "Upper left" : "Lower left"}</dd>
        <dt>Ticks per second</dt><dd>{detail.ticks_per_second}</dd>
        <dt>Source unit</dt><dd>{detail.source_unit}</dd>
        <dt>Origin tick</dt><dd>{detail.origin_ticks}</dd>
        {detail.conversion !== undefined && <><dt>Conversion report</dt><dd>{detail.conversion.digest}</dd></>}
      </dl>
      <ul aria-label="DVS streams and retained records">
        {detail.streams.map(stream => <li key={stream.stream_id}>
          Stream {stream.stream_id} · {stream.geometry.join(" × ")} · {countText(stream.records, "event")}
        </li>)}
        {Object.entries(detail.retained_csv_rows).map(([stream, count]) => (
          <li key={stream}>IMU stream {stream} · {countText(count, "row")} · Retained in original</li>
        ))}
        {detail.format === "NPZ" && <li>Archive context retained in original</li>}
      </ul>
    </section>
  );
}

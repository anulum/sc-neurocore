// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — AEDAT 3.1 recording preview

import { countText } from "../countText";
import type { Aedat31RecordingResult } from "../api/recordingsApi";

const STREAM_NAMES = {
  dvs: "DVS",
  frame: "APS frames",
  special: "Special events",
  imu6: "IMU6",
  imu9: "IMU9",
  spike: "Spike events",
} as const;

/**
 * Show the selected DVS scope and the packet streams kept in the original.
 *
 * @param props - Independently selected source census and optional conversion receipt.
 * @returns The physical recording details.
 */
export default function Aedat31RecordingDetails(
  props: { detail: Aedat31RecordingResult["aedat31"] },
) {
  const { detail } = props;
  return (
    <section aria-label="AEDAT 3.1 recording result">
      <dl>
        <dt>DVS events</dt><dd>{detail.spike_count}</dd>
        <dt>Packets</dt><dd>{detail.packet_count}</dd>
        <dt>Physical records</dt><dd>{detail.physical_records}</dd>
        <dt>Pixel origin</dt><dd>Upper left</dd>
        {detail.conversion !== undefined && <><dt>Conversion report</dt><dd>{detail.conversion.digest}</dd></>}
      </dl>
      <ul aria-label="Original packet streams">
        {detail.streams.map(stream => (
          <li key={stream.stream_id}>
            {stream.device} source {stream.source_id} · {STREAM_NAMES[stream.kind]}
            {stream.geometry === null ? "" : ` · ${stream.geometry.join(" × ")}`}
            {" · "}{stream.valid_records} valid of {countText(stream.records, "record")} · {stream.selected ? "DVS conversion scope" : "Retained in original"}
            {stream.records !== stream.valid_records && " · Invalid slots retained in original"}
          </li>
        ))}
      </ul>
    </section>
  );
}

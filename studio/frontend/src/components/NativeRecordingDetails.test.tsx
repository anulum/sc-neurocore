// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — native recording detail and conversion scope rendering

import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import type {
  Aedat2RecordingResult,
  Aedat31RecordingResult,
  PropheseeHdf5RecordingResult,
  PropheseeRawRecordingResult,
  TabularDvsRecordingResult,
} from "../api/recordingsApi";
import Aedat2RecordingDetails from "./Aedat2RecordingDetails";
import Aedat31RecordingDetails from "./Aedat31RecordingDetails";
import PropheseeRecordingDetails from "./PropheseeRecordingDetails";
import TabularDvsRecordingDetails from "./TabularDvsRecordingDetails";

const conversion = { digest: "sha256:" + "4".repeat(64) };

it("keeps the selected AEDAT 2.0 address layout and shows retained physical records", () => {
  const preview: Aedat2RecordingResult["aedat2"] = {
    layout: "aedat-2.0-davis240c",
    geometry: ["240", "180"],
    coordinate_origin: "lower_left",
    ticks_per_second: "1000000",
    spike_count: "3",
    physical_records: "5",
    timestamp_decreases: "1",
    streams: [
      { kind: "dvs", stream_id: "0", records: "3", selected: true },
      { kind: "imu", stream_id: null, records: "2", selected: false },
    ],
  };
  const inspected = renderToStaticMarkup(<Aedat2RecordingDetails detail={preview} />);
  expect(inspected).toContain("DAVIS240C");
  expect(inspected).toContain("240 × 180");
  expect(inspected).toContain("DVS · 3 records · DVS conversion scope");
  expect(inspected).toContain("IMU · 2 records · Retained in original");
  expect(inspected).not.toContain("Conversion report");
  expect(renderToStaticMarkup(<Aedat2RecordingDetails detail={{ ...preview, conversion }} />)).toContain(conversion.digest);
});

it("distinguishes valid AEDAT 3.1 records from invalid and unselected packet slots", () => {
  const preview: Aedat31RecordingResult["aedat31"] = {
    layout: "aedat-3.1-raw", coordinate_origin: "upper_left", ticks_per_second: "1000000",
    spike_count: "2", physical_records: "5", packet_count: "2", invalid_records_retained: true,
    streams: [
      { source_id: "1", stream_id: "0", device: "Camera", kind: "dvs", geometry: ["128", "128"],
        records: "3", valid_records: "2", selected: true },
      { source_id: "2", stream_id: "1", device: "Camera", kind: "imu6", geometry: null,
        records: "2", valid_records: "2", selected: false },
    ],
  };
  const inspected = renderToStaticMarkup(<Aedat31RecordingDetails detail={preview} />);
  expect(inspected).toContain("DVS · 128 × 128 · 2 valid of 3 records · DVS conversion scope");
  expect(inspected).toContain("Invalid slots retained in original");
  expect(inspected).toContain("IMU6 · 2 valid of 2 records · Retained in original");
  expect(inspected).not.toContain("Conversion report");
  expect(renderToStaticMarkup(<Aedat31RecordingDetails detail={{ ...preview, conversion }} />)).toContain(conversion.digest);
});

it("keeps clock diagnostics and trigger edges on their own Prophesee receipt types", () => {
  const raw: PropheseeRawRecordingResult = {
    source_kind: "prophesee_raw", source_bytes: 32,
    prophesee_raw: {
      encoding: "EVT3", geometry: ["1280", "720"], spike_count: "2", ticks_per_second: "1000000",
      clock_wraps: "1", unclocked_words: "3",
      streams: [{ stream_id: "0", kind: "contrast", records: "2", selected: true }],
    },
  };
  const hdf5: PropheseeHdf5RecordingResult = {
    source_kind: "prophesee_hdf5", source_bytes: 64,
    prophesee_hdf5: {
      layout: "prophesee-events-1.0", geometry: ["1280", "720"], spike_count: "5",
      ticks_per_second: "1000000", trigger_count: "1", conversion,
      streams: [{ stream_id: "1", kind: "trigger", records: "1", selected: false }],
    },
  };
  const rawMarkup = renderToStaticMarkup(<PropheseeRecordingDetails result={raw} />);
  expect(rawMarkup).toContain("EVT3");
  expect(rawMarkup).toContain("Clock wraps");
  expect(rawMarkup).not.toContain("Trigger edges");
  const hdf5Markup = renderToStaticMarkup(<PropheseeRecordingDetails result={hdf5} />);
  expect(hdf5Markup).toContain("Trigger edges");
  expect(hdf5Markup).toContain("trigger 1 · 1 record · Retained in original");
  expect(hdf5Markup).toContain(conversion.digest);
  expect(hdf5Markup).not.toContain("Clock wraps");
});

it("shows the event table's origin and preserves CSV or archive context separately", () => {
  const preview: TabularDvsRecordingResult["tabular_dvs"] = {
    format: "CSV", layout: "time-x-y-polarity", coordinate_origin: "lower_left",
    source_unit: "microsecond", ticks_per_second: "1000000", origin_ticks: "-8", spike_count: "3",
    retained_csv_rows: { "1": "2", "2": "1" },
    streams: [{ stream_id: "0", geometry: ["128", "128"], records: "3", source_polarity: "zero_one" }],
  };
  const csv = renderToStaticMarkup(<TabularDvsRecordingDetails detail={preview} />);
  expect(csv).toContain("Lower left");
  expect(csv).toContain("IMU stream 1 · 2 rows · Retained in original");
  expect(csv).toContain("IMU stream 2 · 1 row · Retained in original");
  expect(csv).toContain("Stream 0 · 128 × 128 · 3 events");
  expect(csv).not.toContain("Archive context retained");
  const npz = renderToStaticMarkup(<TabularDvsRecordingDetails detail={{
    ...preview, format: "NPZ", coordinate_origin: "upper_left", retained_csv_rows: {}, conversion,
  }} />);
  expect(npz).toContain("Upper left");
  expect(npz).toContain("Archive context retained in original");
  expect(npz).toContain(conversion.digest);
  expect(npz).not.toContain("IMU stream 1");
});

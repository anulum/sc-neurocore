// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio trace import request builder tests

import { describe, expect, it } from "vitest";
import { studioTraceImportRequest } from "./studioTraceImport";

const values = Array.from({ length: 10 }, (_, i) => -65 + i / 4);
const times = values.map((_, i) => -2 + i * i / 8);
const table = (header: string, rows: readonly string[]) => [header, ...rows].join("\n");

describe("Studio trace import", () => {
  it("imports the named voltage and exact times from the Studio CSV", () => {
    const csv = table("time,u,v,current", values.map((v, i) => `${String(times[i])},7,${String(v)},22`));
    expect(studioTraceImportRequest(csv, 0.01)).toEqual({ time: times, voltage: values, dt: 0.01 });
  });

  it("accepts quoted, reordered columns and ignores unrelated measurements", () => {
    const csv = table('\uFEFF "voltage_mv" , "time_ms" , "note, label"', values.map(
      (v, i) => `"${String(v)}", "${String(times[i])}", "note ""quote"""`,
    ));
    expect(studioTraceImportRequest("# measurement\r\n" + csv.replaceAll("\n","\r\n"), 0.1))
      .toEqual({ time: times, voltage: values, dt: 0.1 });
  });

  it("uses the first column as time in headerless two-column measurements", () => {
    const csv = values.map((v, i) => `${String(times[i])}${i % 2 === 0 ? " " : "\t"}${String(v)}`).join("\n");
    expect(studioTraceImportRequest(csv, 0.1)).toEqual({ time: times, voltage: values, dt: 0.1 });
  });

  it("keeps the editor timestep for one-column and sample-index measurements", () => {
    expect(studioTraceImportRequest(values.join("\n"), 0.1)).toEqual({ voltage: values, dt: 0.1 });
    const csv = table("sample,voltage", values.map((v, i) => `${String(i)},${String(v)}`));
    expect(studioTraceImportRequest(csv, 0.1)).toEqual({ voltage: values, dt: 0.1 });
  });

  it.each([
    ["time,u,current\n0,1,2", /exactly one voltage/],
    ["time,v,voltage,current\n0,1,2,3", /exactly one voltage/],
    ["0,1,2\n1,2,3", /needs a voltage header/],
    ["time_ms,v,t\n0,1,0", /more than one time/],
    ["time_s,v\n0,1", /milliseconds/],
    ["offset,voltage\n0,1", /Name the time column/],
    ["time,v\n0,1\n0,2", /must increase strictly.*line 3/],
    ["time,v\n1,1\n0,2", /must increase strictly.*line 3/],
    ["time,v\n0,-65junk", /Invalid voltage on line 2/],
    ["time,v\n0,1e309", /Invalid voltage on line 2/],
    ["time,v\n,1", /Invalid time on line 2/],
    ["time,v\n0,1,2", /Wrong number of columns on line 2/],
    ['"time",v\n"0",', /Invalid voltage on line 2/],
    ['"time",v\n"unterminated,1', /Malformed CSV field on line 2/],
    ["", /Need at least 10 data points/],
    ["0,-65\n1,-64", /Need at least 10 data points/],
  ])("refuses invalid time or signal input %s", (csv, error) => {
    expect(() => studioTraceImportRequest(csv, 0.1)).toThrow(error);
  });
});

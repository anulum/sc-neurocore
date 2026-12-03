// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio trace import request builder

import type { StudioTraceImportRequest } from "./api/types";
import { at } from "./arrayAt";

/** The fewest samples accepted by the workbench for a trace overlay. */
export const MIN_TRACE_IMPORT_SAMPLES = 10;

const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
const VOLTAGE_NAMES = new Set(["v", "vm", "voltage", "v_mv", "vm_mv", "voltage_mv", "membrane_voltage"]);
const TIME_NAMES = new Set(["time", "time_ms", "t", "t_ms", "timestamp_ms"]);
const SAMPLE_NAMES = new Set(["sample", "index"]);

/**
 * Recognise a voltage label in a trace table or plotted state.
 *
 * @param name - The column or state name.
 * @returns Whether the label explicitly identifies voltage.
 */
export function isTraceVoltageName(name: string): boolean {
  return VOLTAGE_NAMES.has(name.toLowerCase());
}

/** A decoded record and its location in the pasted text. */
interface TraceRow {
  fields: string[];
  line: number;
}

/** The selected overlay signal and its optional clock column. */
interface TraceColumns {
  voltage: number;
  time?: number;
}

/**
 * Split one comma-separated record into trimmed fields.
 *
 * @param text - A line of CSV.
 * @param line - Its line number in the input.
 * @returns The decoded fields, including empty ones.
 */
function csvFields(text: string, line: number): string[] {
  if (!text.includes('"')) return text.split(",").map((field) => field.trim());
  const pattern = /[ \t]*(?:"((?:[^"]|"")*)"[ \t]*|([^", \t][^",]*)?)(,|$)/gy;
  const fields: string[] = [];
  for (;;) {
    const match = pattern.exec(text);
    if (match === null) throw new Error(`Malformed CSV field on line ${String(line)}`);
    fields.push((match[1]?.replaceAll('""', '"') ?? match[2] ?? "").trim());
    if (match[3] === "") return fields;
  }
}

/**
 * Select a single voltage column and, where declared, a millisecond clock.
 *
 * @param first - The first non-empty row.
 * @returns Column positions and whether the first row names the fields.
 */
function traceColumns(first: TraceRow): TraceColumns & { header: boolean } {
  const fields = first.fields.map((field) => field.toLowerCase());
  const isHeader = !fields.every((field) => NUMBER.test(field));
  if (!isHeader && fields.length === 1) return { voltage: 0, header: false };
  if (!isHeader && fields.length === 2) return { time: 0, voltage: 1, header: false };
  if (!isHeader) throw new Error("A trace with more than two columns needs a voltage header");

  const voltage = fields.flatMap((name, index) => isTraceVoltageName(name) ? [index] : []);
  if (voltage.length !== 1) {
    throw new Error("The trace header must identify exactly one voltage column, such as v or voltage");
  }

  // Studio's documented first and last columns identify its clock and drive.
  // An authored state between them may itself be named t or time_ms.
  const studio = fields[0] === "time" && fields.at(-1) === "current" && fields.length > 2;
  const clocks = studio ? [0] : fields.flatMap((name, index) => TIME_NAMES.has(name) ? [index] : []);
  if (clocks.length > 1) throw new Error("The trace header identifies more than one time column");
  if (!studio && fields.some((name) => /^(?:t|time|timestamp)[_ (]/.test(name) && !TIME_NAMES.has(name))) {
    throw new Error("Trace timestamps must be expressed in milliseconds using a time or time_ms header");
  }
  const column = at(voltage, 0);
  const time = clocks[0];
  if (time === undefined && fields.length > 1 && !fields.some((name) => SAMPLE_NAMES.has(name))) {
    throw new Error("Name the time column time_ms, or provide a single voltage column");
  }
  return time === undefined
    ? { voltage: column, header: true }
    : { time, voltage: column, header: true };
}

/**
 * Read one real-valued decimal or scientific-notation field.
 *
 * @param row - The original data row.
 * @param column - Position of the selected field.
 * @param name - The name used in an actionable error.
 * @returns The finite binary64 value.
 */
function numberAt(row: TraceRow, column: number, name: string): number {
  const field = at(row.fields, column);
  const value = Number(field);
  if (!NUMBER.test(field) || !Number.isFinite(value)) {
    throw new Error(`Invalid ${name} on line ${String(row.line)}`);
  }
  return value;
}

/**
 * Read a measured or exported trace without discarding samples.
 *
 * @param csv - Pasted trace text with one record per line.
 * @param dt - The workbench step when the trace has no clock column.
 * @returns Voltage samples and, when present, the original millisecond timestamps.
 */
export function studioTraceImportRequest(csv: string, dt: number): StudioTraceImportRequest {
  const lines = csv.split(/\r?\n/).flatMap((value, index) => {
    const text = value.trim();
    return text === "" || text.startsWith("#") ? [] : [{ text, line: index + 1 }];
  });
  const first = lines[0];
  if (first === undefined) throw new Error(`Need at least ${String(MIN_TRACE_IMPORT_SAMPLES)} data points`);
  const commaSeparated = first.text.includes(",") || first.text.includes('"');
  const fieldsOf = (text: string, line: number): string[] =>
    commaSeparated ? csvFields(text, line) : text.split(/\s+/);
  const firstRow = { line: first.line, fields: fieldsOf(first.text, first.line) };
  const columns = traceColumns(firstRow);
  const voltage: number[] = [];
  const time: number[] = [];
  for (const { text, line } of columns.header ? lines.slice(1) : lines) {
    const row = { line, fields: fieldsOf(text, line) };
    if (row.fields.length !== firstRow.fields.length) {
      throw new Error(`Wrong number of columns on line ${String(row.line)}`);
    }
    voltage.push(numberAt(row, columns.voltage, "voltage"));
    if (columns.time !== undefined) {
      const sample = numberAt(row, columns.time, "time");
      const previous = time.at(-1);
      if (previous !== undefined && sample <= previous) {
        throw new Error(`Trace timestamps must increase strictly (line ${String(row.line)})`);
      }
      time.push(sample);
    }
  }
  if (voltage.length < MIN_TRACE_IMPORT_SAMPLES) {
    throw new Error(`Need at least ${String(MIN_TRACE_IMPORT_SAMPLES)} data points`);
  }
  return columns.time === undefined ? { voltage, dt } : { voltage, time, dt };
}

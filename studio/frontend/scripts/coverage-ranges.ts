// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Frontend executable coverage ranges

import { relative, resolve, sep } from "node:path";

import { LedgerInputError } from "./coverage-ledger.ts";

/** Inclusive source lines, together with their execution count. */
export interface CoveredRange {
  readonly first: number;
  readonly last: number;
  readonly hits: number;
}

/** The executable statements and decisions measured by V8 for a file. */
export interface ExecutableCoverage {
  readonly statements: readonly CoveredRange[];
  readonly branches: readonly CoveredRange[];
}

/**
 * Read a required JSON object.
 *
 * @param value - Untrusted report value.
 * @param field - Field name for diagnostics.
 * @returns Its object members.
 */
export function object(value: unknown, field: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new LedgerInputError(`${field}: expected a coverage report object`);
  }
  return value as Record<string, unknown>;
}

/**
 * Read a nonnegative integer from a coverage report.
 *
 * @param value - Untrusted numeric value.
 * @param field - Field name for diagnostics.
 * @returns A safe integer.
 */
function integer(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new LedgerInputError(`${field}: expected a nonnegative integer`);
  }
  return value;
}

/**
 * Read an Istanbul source location and its optional implicit branch fallback.
 *
 * @param location - A remapped V8 range.
 * @param field - Field name for diagnostics.
 * @param fallback - The enclosing decision for an implicit branch.
 * @returns Inclusive source bounds.
 */
function bounds(location: unknown, field: string, fallback?: Omit<CoveredRange, "hits">): Omit<CoveredRange, "hits"> {
  const position = object(location, field);
  const start = object(position.start, field);
  const end = object(position.end, field);
  if (start.line === undefined && end.line === undefined && fallback !== undefined) return fallback;
  const first = integer(start.line, field);
  const endLine = integer(end.line, field);
  const last = end.column === 0 && endLine > first ? endLine - 1 : endLine;
  if (first === 0 || last < first) throw new LedgerInputError(`${field}: invalid source bounds`);
  return { first, last };
}

/**
 * Pair remapped source ranges with the original V8 counters.
 *
 * @param entry - One Istanbul file coverage entry.
 * @param path - Production filename relative to the frontend.
 * @returns Executable source ranges from that file.
 */
function v8File(entry: unknown, path: string): ExecutableCoverage {
  const file = object(entry, path);
  const statementMap = object(file.statementMap, path);
  const branchMap = object(file.branchMap, path);
  const statementHits = object(file.s, path);
  const branchHits = object(file.b, path);
  const statements = Object.entries(statementMap).map(([key, place]) =>
    ({ ...bounds(place, path), hits: integer(statementHits[key], path) }));
  const branches = Object.entries(branchMap).flatMap(([key, raw]) => {
    const branch = object(raw, path);
    const alternatives = branch.locations;
    const counts = branchHits[key];
    if (!Array.isArray(alternatives) || !Array.isArray(counts) ||
      alternatives.length === 0 || alternatives.length !== counts.length) {
      throw new LedgerInputError(`${path}: invalid coverage for decision ${key}`);
    }
    const enclosing = bounds(branch.loc, path);
    return alternatives.map((location: unknown, index) => {
      const arm = bounds(location, path, enclosing);
      // An edit to the decision or its controlled code affects every outcome.
      return {
        first: Math.min(arm.first, enclosing.first),
        last: Math.max(arm.last, enclosing.last),
        hits: integer(counts[index], path),
      };
    });
  });
  if (Object.keys(statementHits).length !== statements.length ||
    Object.keys(branchHits).length !== Object.keys(branchMap).length) {
    throw new LedgerInputError(`${path}: counters and executable ranges disagree`);
  }
  return { statements, branches };
}

/**
 * Read the lossless Vitest V8 report and make paths relative to this frontend.
 *
 * @param input - Parsed coverage-final.json.
 * @param frontend - Directory where Vitest ran.
 * @returns File coverage keyed by stable source path.
 */
export function readV8Report(input: unknown, frontend: string): ReadonlyMap<string, ExecutableCoverage> {
  const result = new Map<string, ExecutableCoverage>();
  for (const [name, row] of Object.entries(object(input, "V8 coverage"))) {
    const absolute = resolve(frontend, name);
    const path = relative(frontend, absolute).split(sep).join("/");
    if (/^(?:$|\/|[A-Za-z]:|\.\.(?:\/|$))/.test(path) || result.has(path)) {
      throw new LedgerInputError(`${name}: coverage source lies outside the frontend or is duplicated`);
    }
    result.set(path, v8File(row, path));
  }
  return result;
}

/**
 * Read source ranges from a recorded cohort after transport.
 *
 * @param input - The recorded file coverage.
 * @param path - Production filename relative to the frontend.
 * @returns Validated executable coverage.
 */
export function readRecordedFile(input: unknown, path: string): ExecutableCoverage {
  const file = object(input, path);
  /**
   * Read each original executable item and its hit count.
   *
   * @param key - The executable measure to validate.
   * @returns The recorded source ranges for that measure.
   */
  function read(key: "statements" | "branches"): CoveredRange[] {
    const ranges = file[key];
    if (!Array.isArray(ranges)) throw new LedgerInputError(`${path}: missing ${key} coverage ranges`);
    return ranges.map((raw: unknown) => {
      const row = object(raw, path);
      const first = integer(row.first, path);
      const last = integer(row.last, path);
      const hits = integer(row.hits, path);
      if (first === 0 || last < first) throw new LedgerInputError(`${path}: invalid recorded source bounds`);
      return { first, last, hits };
    });
  }
  return { statements: read("statements"), branches: read("branches") };
}

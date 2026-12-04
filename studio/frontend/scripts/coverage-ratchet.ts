// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Check changed frontend executable coverage against trusted Git history

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { compare, LedgerInputError, percent } from "./coverage-ledger.ts";
import { changedLines, floorFailures, git, readRevision, revisionPair } from "./coverage-ratchet-base.ts";
import type { ChangedLines, CoverageRevision } from "./coverage-ratchet-base.ts";
import { object, readRecordedFile, readV8Report } from "./coverage-ranges.ts";
import type { CoveredRange, ExecutableCoverage } from "./coverage-ranges.ts";
import { supplementalCoverageSources, type CoverageCohort } from "./coverage-scope.ts";

const supplemental = ["compiler", "candidates", "hardware"] as const;
const cohorts = ["default", ...supplemental] as const;
const measures = ["statements", "branches"] as const;
const receiptSchema = "sc-neurocore.frontend-coverage-receipt.v1";
/** Files and executable ranges belonging to one qualified test cohort. */
type CohortFiles = ReadonlyMap<string, ExecutableCoverage>;
/** A transported cohort with every source linked to the checked-out Git blob. */
type QualifiedFiles = ReadonlyMap<string, ExecutableCoverage & { readonly source: string }>;

/**
 * Read a coverage report or receipt from disk.
 *
 * @param path - Required JSON file.
 * @returns Its untrusted parsed record.
 */
function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, "utf8")) as unknown;
}

/**
 * Find a roster of protected sources for a coverage cohort.
 *
 * @param cohort - The declared Vitest coverage profile.
 * @param revision - Candidate tree identity and production roster.
 * @returns The full set of files that this report must account for.
 */
function roster(cohort: CoverageCohort, revision: CoverageRevision): ReadonlySet<string> {
  if (cohort === "default") return new Set(revision.sources.keys());
  return new Set(supplementalCoverageSources[cohort]);
}

/**
 * Require each recording to match its declared cohort and production sources.
 *
 * @param cohort - The expected coverage profile.
 * @param revision - Current tree and source object identities.
 * @param files - Normalized files from the original or transported report.
 */
function checkRoster(cohort: CoverageCohort, revision: CoverageRevision, files: CohortFiles): void {
  const expected = roster(cohort, revision);
  for (const path of expected) {
    if (!files.has(path)) throw new LedgerInputError(`${cohort}: missing coverage for ${path}`);
  }
  for (const [path, result] of files) {
    if (!expected.has(path) || !revision.sources.has(path)) {
      throw new LedgerInputError(`${cohort}: unexpected coverage source ${path}`);
    }
    if (cohort !== "default" && measures.some((key) => result[key].some(({ hits }) => hits === 0))) {
      throw new LedgerInputError(`${cohort}: ${path} did not reach its independent 100 % gate`);
    }
  }
}

/**
 * Record an executed coverage profile and its source identities for later reconciliation.
 *
 * @param cohort - The selected coverage profile.
 * @param root - Frontend script working directory.
 * @param source - Raw V8 report path.
 * @param output - Normalized receipt destination.
 */
function record(cohort: CoverageCohort, root: string, source: string, output: string): void {
  git(root, "diff", "--quiet", "--no-ext-diff", "HEAD", "--", ".");
  const head = readRevision(root, "HEAD");
  const files = readV8Report(readJson(source), root);
  checkRoster(cohort, head, files);
  writeFileSync(output, `${JSON.stringify({
    schema: receiptSchema,
    cohort,
    revision: head.sha,
    node: process.version,
    files: Object.fromEntries([...files].map(([name, coverage]) =>
      [name, { blob: head.sources.get(name), coverage }])),
  })}\n`);
}

/**
 * Read a completed profile and bind it to the exact candidate and producer runtime.
 *
 * @param cohort - The expected profile name.
 * @param head - Revision tested by every profile.
 * @param directory - Directory containing named coverage receipts.
 * @returns File coverage for this profile.
 */
function receive(cohort: CoverageCohort, head: CoverageRevision, directory: string): QualifiedFiles {
  const receipt = object(readJson(join(directory, `${cohort}.json`)), cohort);
  if (receipt.schema !== receiptSchema || receipt.cohort !== cohort ||
    receipt.revision !== head.sha || receipt.node !== process.version) {
    throw new LedgerInputError(`${cohort}: coverage receipt does not match the candidate revision and runtime`);
  }
  const files = new Map<string, ExecutableCoverage & { readonly source: string }>();
  for (const [name, entry] of Object.entries(object(receipt.files, cohort))) {
    const row = object(entry, name);
    const source = head.sources.get(name);
    if (source === undefined || row.blob !== source) {
      throw new LedgerInputError(`${cohort}: incorrect Git source identity for ${name}`);
    }
    files.set(name, { ...readRecordedFile(row.coverage, name), source });
  }
  checkRoster(cohort, head, files);
  return files;
}

/**
 * Determine if an executable range includes new code or spans a deletion.
 *
 * @param range - The statement or branch decision's source range.
 * @param lines - Added lines and adjacent retained boundaries from Git.
 * @returns Whether this executable range was touched.
 */
function changed(range: CoveredRange, lines: ChangedLines): boolean {
  for (const line of lines.added) {
    if (line >= range.first && line <= range.last) return true;
  }
  for (const line of lines.deletedAfter) {
    if (line >= range.first && line < range.last) return true;
  }
  return false;
}

/**
 * Check unchanged floors and the changed executable paths using compatible cohorts.
 *
 * @param root - Frontend script working directory.
 * @param baseline - Trusted base commit for comparison with the candidate.
 * @param directory - Profiles produced by the same CI run.
 * @param log - Destination for the verdict.
 * @returns A failing result for any uncovered changed executable path.
 */
function verify(root: string, baseline: string, directory: string, log: (line: string) => void): string[] {
  const { base, head } = revisionPair(root, baseline);
  const failures = floorFailures(root, base, head);
  const defaultFiles = receive("default", head, directory);
  const alternatives = new Set<string>();
  for (const cohort of supplemental) {
    const report = receive(cohort, head, directory);
    for (const file of report.keys()) alternatives.add(file);
    log(`${cohort}: ${report.size} files independently at 100 %`);
  }
  const current = new Map([...defaultFiles].map(([path, result]) => [path, {
    statements: percent(result.statements.filter(({ hits }) => hits > 0).length, result.statements.length),
    branches: percent(result.branches.filter(({ hits }) => hits > 0).length, result.branches.length),
  }]));
  failures.push(...compare(current, head.ledger.files));
  for (const measure of measures) {
    const ranges = [...defaultFiles.values()].flatMap((file) => file[measure]);
    const covered = ranges.filter(({ hits }) => hits > 0).length;
    const observed = percent(covered, ranges.length);
    const floor = head.aggregate?.[measure];
    log(`default ${measure}: ${covered}/${ranges.length} (${observed} %)`);
    if (floor !== undefined && observed < floor) {
      failures.push(`default ${measure}: ${observed} % is below the aggregate floor ${floor} %`);
    }
  }
  let changedFiles = 0;
  for (const [file, result] of defaultFiles) {
    const { source } = result;
    if (source === base.sources.get(file)) continue;
    changedFiles += 1;
    if (/\b(?:v8|c8|istanbul)\s+ignore\b/i.test(git(root, "cat-file", "blob", source))) {
      failures.push(`${file}: a changed production source contains a coverage suppression`);
    }
    if (alternatives.has(file)) continue;
    const lines = changedLines(root, base.sha, head.sha, file);
    for (const measure of measures) {
      for (const range of result[measure]) {
        if (range.hits === 0 && changed(range, lines)) {
          failures.push(`${file}:${range.first}-${range.last}: uncovered changed ${measure}`);
        }
      }
    }
  }
  log(`Compared ${changedFiles} changed production files, ${current.size} default files and ${alternatives.size} exact supplemental files`);
  return [...new Set(failures)].sort();
}

/**
 * Run the protected-baseline, receipt producer or final coverage check.
 *
 * @param args - CLI arguments without Node and the script path.
 * @param root - Frontend working directory.
 * @param log - Destination for diagnostics.
 * @returns CLI exit status.
 */
export function main(args: readonly string[], root: string, log: (line: string) => void): number {
  try {
    const [command, target, source, output] = args;
    let failures: readonly string[];
    if (command === "floors" && target !== undefined && args.length === 2) {
      const pair = revisionPair(root, target);
      failures = floorFailures(root, pair.base, pair.head);
    } else if (command === "verify" && target !== undefined && source !== undefined && args.length === 3) {
      failures = verify(root, target, source, log);
    } else if (command === "record" && source !== undefined && output !== undefined && args.length === 4 &&
      cohorts.some((cohort) => cohort === target)) {
      record(target as CoverageCohort, root, source, output);
      return 0;
    } else {
      throw new LedgerInputError("use floors BASE, verify BASE RECEIPT-DIR, or record COHORT V8-JSON RECEIPT");
    }
    for (const failure of failures) log(failure);
    log(failures.length === 0 ? "frontend coverage ratchet holds" : "frontend coverage ratchet failed");
    return Number(failures.length > 0);
  } catch (error) {
    log(error instanceof Error ? error.message : String(error));
    return 2;
  }
}

if (import.meta.main) {
  process.exitCode = main(process.argv.slice(2), process.cwd(), (line) => { console.log(line); });
}

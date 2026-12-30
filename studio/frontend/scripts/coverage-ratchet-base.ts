// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Git-backed frontend coverage baseline

import { execFileSync } from "node:child_process";
import { availableParallelism, loadavg } from "node:os";

import { CLASSIFIED_LEDGER_SCHEMA, LedgerInputError, readLedger, type FileCoverage, type Ledger } from "./coverage-ledger.ts";
import { productionCoveragePath } from "./coverage-scope.ts";

const frontend = "studio/frontend/";
const ledgerFile = `${frontend}coverage-ledger.json`;
const aggregateFile = `${frontend}coverage-aggregate.json`;
// Measured by the published default cohort when the protected gate was introduced.
const originalAggregate = { statements: 84.93, branches: 80.41 } as const;

/** Git identities and the tracked production files admitted to a run. */
export interface CoverageRevision {
  readonly sha: string;
  readonly tracked: ReadonlySet<string>;
  readonly sources: ReadonlyMap<string, string>;
  readonly ledger: Ledger;
  readonly aggregate: FileCoverage | undefined;
}

/** Inclusive changed lines in the candidate and boundaries where code was deleted. */
export interface ChangedLines {
  readonly added: ReadonlySet<number>;
  readonly deletedAfter: ReadonlySet<number>;
}

/**
 * Read Git metadata or source without consulting worktree files or shell aliases.
 *
 * A Git command that hangs ends after 30 seconds, longer on a loaded host. This module is run from a copy of the
 * accepted revision, so it takes the load from Node and not from a module of this repository.
 *
 * @param root - Git checkout directory.
 * @param args - A fixed Git command and its arguments.
 * @returns The Git output, including any NUL separators.
 */
export function git(root: string, ...args: string[]): string {
  const [load = 0] = loadavg();
  const timeout = Math.ceil(30_000 * Math.max(1, load / availableParallelism()));
  return execFileSync("git", args, {
    cwd: root, encoding: "utf8", timeout, maxBuffer: 16 * 1024 * 1024,
    stdio: ["ignore", "pipe", "pipe"],
  });
}

/**
 * Load the tracked production scope independently of Vitest coverage filters.
 *
 * @param root - Git checkout directory.
 * @param revision - Trusted commit name or HEAD.
 * @returns Source paths and Git blob identities together with the declared floors.
 */
export function readRevision(root: string, revision: string): CoverageRevision {
  const sha = git(root, "rev-parse", "--verify", `${revision}^{commit}`).trim();
  const tracked = new Set<string>();
  const sources = new Map<string, string>();
  for (const entry of git(root, "ls-tree", "-rz", "--full-tree", sha, "--", frontend).split("\0")) {
    if (entry === "") continue;
    // git ls-tree -z puts a tab before each literal path, including unusual filenames.
    const tab = entry.indexOf("\t");
    const repositoryPath = entry.slice(tab + 1);
    const path = repositoryPath.slice(frontend.length);
    tracked.add(path);
    if (!productionCoveragePath(path)) {
      continue;
    }
    const mode = entry.slice(0, 6);
    if (mode !== "100644" && mode !== "100755") {
      throw new LedgerInputError(`${path}: a tracked production source must be a regular file`);
    }
    const oid = entry.slice(entry.lastIndexOf(" ", tab) + 1, tab);
    sources.set(path, oid);
  }
  if (sources.size === 0) throw new LedgerInputError("the tracked frontend production scope is empty");
  const ledger = readLedger(JSON.parse(git(root, "show", `${sha}:${ledgerFile}`)) as unknown);
  const aggregateEntry = git(root, "ls-tree", "--full-tree", sha, "--", aggregateFile);
  const aggregate = aggregateEntry === "" ? undefined : readAggregate(root, sha);
  return { sha, tracked, sources, ledger, aggregate };
}

/**
 * Read the protected default cohort's aggregate floors.
 *
 * @param root - Git checkout directory.
 * @param sha - Commit that supplied the floors.
 * @returns Committed floors for statements and branches.
 */
function readAggregate(root: string, sha: string): FileCoverage {
  const value: unknown = JSON.parse(git(root, "show", `${sha}:${aggregateFile}`));
  if (typeof value !== "object" || value === null || !("statements" in value) || !("branches" in value)) {
    throw new LedgerInputError("the frontend aggregate needs statement and branch floors");
  }
  const { statements, branches } = value;
  if (typeof statements !== "number" || typeof branches !== "number" ||
    statements < originalAggregate.statements || statements > 100 ||
    branches < originalAggregate.branches || branches > 100) {
    throw new LedgerInputError("the frontend aggregate floors must retain the original published floors");
  }
  return { statements, branches };
}

/**
 * Resolve the immutable base and reject stale or unrelated comparisons.
 *
 * @param root - Git checkout directory.
 * @param base - Full base commit from the caller's protected history.
 * @returns The base and current committed Git revisions.
 */
export function revisionPair(root: string, base: string): { base: CoverageRevision; head: CoverageRevision } {
  if (!/^[\da-f]{40}$/.test(base) || base === "0".repeat(40)) {
    throw new LedgerInputError("the frontend ratchet needs a full, nonzero base commit");
  }
  git(root, "merge-base", "--is-ancestor", base, "HEAD");
  return { base: readRevision(root, base), head: readRevision(root, "HEAD") };
}

/**
 * Guard every retained floor, including the implicit 100 percent for a new file.
 *
 * @param root - Git checkout directory.
 * @param base - The previously accepted revision.
 * @param head - The proposed revision.
 * @returns Refusals for lowered, dropped or orphaned ledger entries.
 */
export function floorFailures(root: string, base: CoverageRevision, head: CoverageRevision): string[] {
  const failures: string[] = [];
  if (base.ledger.schema === CLASSIFIED_LEDGER_SCHEMA && head.ledger.schema !== CLASSIFIED_LEDGER_SCHEMA) {
    failures.push("the proposed revision removed frontend coverage debt classification");
  }
  for (const [file, previous] of base.ledger.files) {
    if (!head.tracked.has(file)) continue;
    const next = head.ledger.files.get(file);
    if (next === undefined) {
      failures.push(`${file}: a retained source lost its coverage ledger entry`);
      continue;
    }
    for (const measure of ["statements", "branches"] as const) {
      if (next[measure] < previous[measure]) {
        failures.push(`${file}: ${measure} floor fell from ${previous[measure]} % to ${next[measure]} %`);
      }
    }
  }
  for (const [file, entry] of head.ledger.files) {
    if (!head.sources.has(file)) failures.push(`${file}: coverage ledger entry has no tracked production source`);
    if (!base.ledger.files.has(file) && (entry.statements < 100 || entry.branches < 100)) {
      failures.push(`${file}: a new coverage ledger entry requires 100 % statements and branches`);
    }
  }
  if (base.aggregate !== undefined) {
    if (head.aggregate === undefined) {
      failures.push("the proposed revision removed the frontend aggregate floors");
    } else {
      for (const measure of ["statements", "branches"] as const) {
        if (head.aggregate[measure] < base.aggregate[measure]) {
          failures.push(`the frontend aggregate ${measure} floor fell below the accepted baseline`);
        }
      }
    }
  }
  const moved = git(root, "diff", "--no-relative", "--name-status", "-z", "--find-renames", "--diff-filter=R",
    base.sha, head.sha).split("\0");
  for (let index = 1; index + 1 < moved.length; index += 3) {
    const original = moved[index] ?? "";
    const destination = moved[index + 1] ?? "";
    if (original.startsWith(frontend) && base.sources.has(original.slice(frontend.length)) &&
      (!destination.startsWith(frontend) || !head.sources.has(destination.slice(frontend.length)))) {
      failures.push(`${original}: tracked production source was moved outside the coverage roster`);
    }
  }
  return failures.sort();
}

/**
 * Get the candidate-side executable range to inspect for one changed source.
 *
 * @param root - Git checkout directory.
 * @param base - Trusted base SHA.
 * @param head - Candidate SHA.
 * @param path - Protected production path relative to the frontend.
 * @returns Added lines and retained lines immediately before each deletion.
 */
export function changedLines(root: string, base: string, head: string, path: string): ChangedLines {
  const added = new Set<number>();
  const deletedAfter = new Set<number>();
  const diff = git(root, "diff", "--no-ext-diff", "--no-textconv", "--no-relative", "--no-renames", "--unified=0",
    base, head, "--", `:(top,literal)${frontend}${path}`);
  for (const match of diff.matchAll(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/gm)) {
    const start = Number(match[1]);
    const count = Number(match[2] ?? "1");
    if (count === 0) deletedAfter.add(start);
    for (let line = start; line < start + count; line += 1) added.add(line);
  }
  if (added.size === 0 && deletedAfter.size === 0) {
    throw new LedgerInputError(`${path}: changed source has no readable Git line ranges`);
  }
  return { added, deletedAfter };
}

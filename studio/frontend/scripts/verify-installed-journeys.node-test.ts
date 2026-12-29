// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Regression checks for installed Studio release evidence

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, test } from "node:test";
import { fileURLToPath } from "node:url";

let directory: string;
let reportPath: string;
beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "studio-journey-report-"));
  reportPath = join(directory, "report.json");
});
afterEach(() => { rmSync(directory, { recursive: true, force: true }); });
const command = fileURLToPath(new URL("verify-installed-journeys.ts", import.meta.url));

// The minimal fields below come from the installed Chromium report.
// Keep these observed identities independent of the release verifier's allowlist.
const identities = [
  "catalogue-draft-reopen", "candidate-import-export", "job-input-identity",
  "job-cancel-reload", "poisson-replay", "compiler-project-replay",
  "compiler-partial-state", "compiler-refusal", "seed-custody-ode",
  "seed-custody-model", "seed-custody-huber-braun", "seed-custody-stochastic-if",
  "session-quota-recovery",
  "frequency-signed-phase", "frequency-clock", "heatmap-coordinate",
  "compiler-settings-reopen", "compiler-unsupported-choice", "compiler-function-accuracy",
  "notebook-cited-export",
  "network-tutorial-export", "trace-reduction", "csv-overlay",
  "trace-omission-recovery", "keyboard-help-focus", "nir-runtime-profiles",
  "characterisation-stream", "characterisation-delivery", "characterisation-fallback", "characterisation-integral",
  "characterisation-sine", "characterisation-late-result", "keyboard-import-dialogue", "keyboard-catalogue-dialogue",
  "keyboard-welcome-dialogue", "refused-edit-recovery",
  "native-model-step", "recurrence-clock", "project-restart", "training-checkpoint-transfer",
  "training-failure-reopen",
  "outdated-precision", "outdated-refused-settings", "outdated-comparison",
  "outdated-sweep", "outdated-characterisation", "outdated-plot",
  "trace-seed-and-drive", "trace-pointer", "trace-panel-resize", "trace-zoom",
];

const result = { status: "passed", retry: 0, errors: [] };
const run = { expectedStatus: "passed", status: "expected", projectName: "installed-chromium", results: [result] };
const stats = { expected: identities.length, unexpected: 0, flaky: 0, skipped: 0 };

/**
 * Construct the reporter fields read by the release command.
 *
 * @returns A complete passing report with a nested suite.
 */
function report() {
  const specs = identities.map(name => ({
    title: "a display title", tags: [`installed-journey:${name}`], ok: true, tests: [run],
  }));
  return { errors: [], suites: [{ specs: [], suites: [{ specs }] }], stats };
}

/**
 * Execute the actual file-reading command and inspect its exit and diagnostic.
 *
 * @param args - Paths supplied after the script name.
 * @param error - Expected failure text, or undefined for a successful run.
 */
function check(args: string[], error?: string): void {
  const child = spawnSync(process.execPath, [command, ...args], { encoding: "utf8" });
  assert.equal(child.status, error === undefined ? 0 : 1, child.stderr);
  assert.ok((error === undefined ? child.stdout : child.stderr)
    .includes(error ?? `Verified ${identities.length} installed Studio journeys passed exactly once.`), child.stderr);
}

/**
 * Store one report in the same format the workflow passes to the command.
 *
 * @param value - The complete or deliberately incomplete report.
 * @param error - Diagnostic expected for a rejected report.
 */
function verify(value: unknown, error?: string): void {
  writeFileSync(reportPath, JSON.stringify(value));
  check([reportPath], error);
}

await test("accepts all expanded identities independently of titles, files and suite nesting", () => {
  verify(report());
});

await test("requires a readable JSON report", () => {
  check([], "Usage:");
  check([join(directory, "absent.json")], "ENOENT");
  writeFileSync(reportPath, "{");
  check([reportPath], "SyntaxError");
});

await test("rejects a missing case or a missing seed variant even with matching green totals", () => {
  for (const missing of identities) {
    const specs = report().suites[0]?.suites[0]?.specs;
    assert.ok(specs);
    verify({ errors: [], suites: [{ specs: specs.filter(spec =>
      !spec.tags.includes(`installed-journey:${missing}`)) }], stats: { ...stats, expected: identities.length - 1 } },
    `Missing installed journeys: ${missing}`);
  }
});

await test("rejects ambiguous identities and every non-passing test or attempt", () => {
  const specs = report().suites[0]?.suites[0]?.specs;
  assert.ok(specs);
  const [first, ...others] = specs;
  assert.ok(first);
  const refusals: [object, string][] = [
    [{ tags: null }, "Missing Playwright tags"],
    [{ tags: [] }, "Expected one installed journey identity"],
    [{ tags: [...first.tags, "installed-journey:another"] }, "Expected one installed journey identity"],
    [{ tags: ["installed-journey:unknown"] }, "Unexpected installed journey"],
    [{ tags: ["installed-journey:seed-custody-model"] }, "Duplicate installed journey"],
    [{ tests: [] }, "Expected one test"], [{ tests: [run, run] }, "Expected one test"],
    [{ tests: [null] }, "Unexpected browser project"],
    [{ tests: [{ ...run, projectName: "source" }] }, "Unexpected browser project"],
    [{ tests: [{ ...run, results: [] }] }, "Expected one attempt"],
    [{ tests: [{ ...run, results: [result, result] }] }, "Expected one attempt"],
    [{ ok: false }, "Unsuccessful Playwright case"],
    [{ tests: [{ ...run, expectedStatus: "failed" }] }, "Journey did not pass"],
    [{ tests: [{ ...run, status: "flaky" }] }, "Journey did not pass"],
    [{ tests: [{ ...run, results: [null] }] }, "Journey did not pass"],
    [{ tests: [{ ...run, results: [{ ...result, retry: 1 }] }] }, "Journey did not pass"],
    [{ tests: [{ ...run, results: [{ ...result, errors: [{ message: "browser failure" }] }] }] }, "Journey recorded errors"],
  ];
  for (const status of ["skipped", "interrupted", "timedOut", "failed"]) {
    refusals.push([{ tests: [{ ...run, results: [{ ...result, status }] }] }, "Journey did not pass"]);
  }
  for (const [change, error] of refusals) {
    verify({ errors: [], suites: [{ specs: [{ ...first, ...change }, ...others] }], stats }, error);
  }
});

await test("rejects runner errors, malformed suites and mismatched outcome totals", () => {
  const valid = report();
  verify({ ...valid, errors: [{ message: "reporter failure" }] }, "runner errors");
  verify({ ...valid, suites: null }, "Missing Playwright suites");
  verify({ ...valid, suites: [{}] }, "Invalid Playwright suite");
  verify({ ...valid, suites: [{ specs: [], suites: null }] }, "Invalid nested Playwright suites");
  for (const key of ["expected", "skipped", "flaky", "unexpected"]) {
    verify({ ...valid, stats: { ...stats, [key]: 1 } }, "Inconsistent Playwright totals");
  }
});

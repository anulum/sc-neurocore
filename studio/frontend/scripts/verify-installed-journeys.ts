// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Verify the required installed Studio browser journeys

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import type { JSONReport, JSONReportSuite } from "@playwright/test/reporter";

// Release requirements are independent of the tests discovered by Playwright.
const required = [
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
const prefix = "installed-journey:";

/**
 * Inspect each collected case, including cases nested inside describe blocks.
 *
 * @param suite - The suite emitted by the Playwright JSON reporter.
 * @param seen - Journeys already verified in this run.
 */
function recordSuite(suite: JSONReportSuite, seen: Set<string>): void {
  assert(Array.isArray(suite.specs), "Invalid Playwright suite");
  for (const spec of suite.specs) {
    assert(Array.isArray(spec.tags), "Missing Playwright tags");
    const tags = spec.tags.filter(tag => tag.startsWith(prefix));
    const [tag] = tags;
    assert(tag && tags.length === 1, `Expected one installed journey identity for ${spec.title}`);
    const name = tag.slice(prefix.length);
    assert(required.includes(name), `Unexpected installed journey: ${name}`);
    assert(!seen.has(name), `Duplicate installed journey: ${name}`);
    assert(Array.isArray(spec.tests) && spec.tests.length === 1, `Expected one test: ${name}`);
    const [test] = spec.tests;
    assert(test?.projectName === "installed-chromium", `Unexpected browser project: ${name}`);
    assert(Array.isArray(test.results) && test.results.length === 1, `Expected one attempt: ${name}`);
    const [attempt] = test.results;
    assert.equal(spec.ok, true, `Unsuccessful Playwright case: ${name}`);
    assert(test.expectedStatus === "passed" && test.status === "expected"
      && attempt?.status === "passed" && attempt.retry === 0, `Journey did not pass: ${name}`);
    assert.deepEqual(attempt.errors, [], `Journey recorded errors: ${name}`);
    seen.add(name);
  }
  if (suite.suites !== undefined) {
    assert(Array.isArray(suite.suites), "Invalid nested Playwright suites");
    for (const child of suite.suites) recordSuite(child, seen);
  }
}

const reportPath = process.argv[2];
assert(reportPath, "Usage: node scripts/verify-installed-journeys.ts <playwright-report.json>");
const report = JSON.parse(readFileSync(reportPath, "utf8")) as JSONReport;
assert.deepEqual(report.errors, [], "Playwright reported runner errors");
assert(Array.isArray(report.suites), "Missing Playwright suites");
const seen = new Set<string>();
for (const suite of report.suites) recordSuite(suite, seen);
const missing = required.filter(name => !seen.has(name));
assert.equal(missing.length, 0, `Missing installed journeys: ${missing.join(", ")}`);
assert(report.stats.expected === seen.size && report.stats.skipped === 0
  && report.stats.flaky === 0 && report.stats.unexpected === 0, "Inconsistent Playwright totals");
console.log(`Verified ${seen.size} installed Studio journeys passed exactly once.`);

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Verify the required installed Studio browser journeys

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { basename, join } from "node:path";
import type { JSONReport, JSONReportSuite } from "@playwright/test/reporter";

// Release requirements are independent of the tests discovered by Playwright.
const baseJourneys = [
  "catalogue-draft-reopen", "candidate-import-export", "job-input-identity",
  "job-cancel-reload", "poisson-replay", "compiler-project-replay",
  "compiler-partial-state", "compiler-refusal", "seed-custody-ode",
  "seed-custody-model", "seed-custody-huber-braun", "seed-custody-stochastic-if",
  "session-quota-recovery",
  "frequency-signed-phase", "frequency-clock", "heatmap-coordinate",
  "compiler-settings-reopen", "compiler-unsupported-choice", "compiler-function-accuracy",
  "notebook-cited-export",
  "graph-history-export",
  "network-tutorial-export", "trace-reduction", "csv-overlay",
  "trace-omission-recovery", "keyboard-help-focus", "nir-runtime-profiles",
  "characterisation-stream", "characterisation-delivery", "characterisation-fallback", "characterisation-integral",
  "characterisation-sine", "characterisation-late-result", "keyboard-import-dialogue", "keyboard-catalogue-dialogue",
  "keyboard-welcome-dialogue", "refused-edit-recovery",
  "native-model-step", "recurrence-clock", "project-restart", "training-checkpoint-transfer",
  "training-failure-reopen", "fit-holdout-replay",
  "outdated-precision", "outdated-refused-settings", "outdated-comparison",
  "outdated-sweep", "outdated-characterisation", "outdated-plot",
  "trace-seed-and-drive", "trace-pointer", "trace-panel-resize", "trace-zoom",
  "recording-roundtrip",
];
const trainingJourneys = [
  "conversion-report", "met-criterion", "exponent-input", "missed-criterion-reopen",
  "checkpoint-import", "exact-resume",
];

const profiles = {
  base: { project: "installed-chromium", prefix: "installed-journey:", required: baseJourneys,
    refusal: "training_needs_pytorch" },
  cpu: { project: "installed-training-chromium", prefix: "installed-training:", required: trainingJourneys,
    refusal: "training_mnist_torchvision" },
};
/** Installation whose interpreter and browser report must agree. */
type Profile = keyof typeof profiles;

/** Identity of a release archive recorded by the installed interpreter. */
interface Wheel {
  file: string;
  version: string;
  sha256: string;
}

/** Package versions and import locations observed before the browser starts. */
interface Inventory {
  profile: Profile;
  python: string;
  prefix: string;
  interpreter: string;
  module: string;
  core: Wheel;
  engine: Wheel;
  packages: Record<string, string>;
}

/**
 * Inspect each collected case, including cases nested inside describe blocks.
 *
 * @param suite - The suite emitted by the Playwright JSON reporter.
 * @param profile - Required environment for this report.
 * @param seen - Journeys already verified in this run.
 */
function recordSuite(suite: JSONReportSuite, profile: Profile, seen: Set<string>): void {
  const { prefix, required, project } = profiles[profile];
  assert(Array.isArray(suite.specs), "Invalid Playwright suite");
  for (const spec of suite.specs) {
    assert(Array.isArray(spec.tags), "Missing Playwright tags");
    const tags = spec.tags.filter(tag => /^installed-(?:journey|training):/u.test(tag));
    const [tag] = tags;
    assert(tag !== undefined && tag.startsWith(prefix) && tags.length === 1,
      `Expected one installed journey identity for ${spec.title}`);
    const name = tag.slice(prefix.length);
    assert(required.includes(name), `Unexpected installed journey: ${name}`);
    assert(!seen.has(name), `Duplicate installed journey: ${name}`);
    assert(Array.isArray(spec.tests) && spec.tests.length === 1, `Expected one test: ${name}`);
    const [test] = spec.tests;
    assert(test?.projectName === project, `Unexpected browser project: ${name}`);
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
    for (const child of suite.suites) recordSuite(child, profile, seen);
  }
}

/**
 * Bind one complete run to the inventory read by its Playwright configuration.
 *
 * @param root - Directory containing both browser installations' evidence.
 * @param profile - Required role, independent of the report's own declaration.
 * @returns The checked inventory for comparison with the other installation.
 */
function verify(root: string, profile: Profile): Inventory {
  const folder = join(root, profile);
  const report = JSON.parse(readFileSync(join(folder, "report.json"), "utf8")) as JSONReport;
  assert.deepEqual(report.errors, [], "Playwright reported runner errors");
  assert(Array.isArray(report.suites), "Missing Playwright suites");
  const seen = new Set<string>();
  for (const suite of report.suites) recordSuite(suite, profile, seen);
  const missing = profiles[profile].required.filter(name => !seen.has(name));
  assert.equal(missing.length, 0, `Missing installed journeys: ${missing.join(", ")}`);
  assert(report.stats.expected === seen.size && report.stats.skipped === 0
    && report.stats.flaky === 0 && report.stats.unexpected === 0, "Inconsistent Playwright totals");

  const bytes = readFileSync(join(folder, "inventory.json"));
  const inventory = JSON.parse(bytes.toString("utf8")) as Inventory;
  const recorded = report.config.metadata;
  assert.equal(inventory.profile, profile, "Wrong installation profile");
  assert.equal(recorded.profile, profile, "Wrong browser profile");
  assert.equal(recorded.inventorySha256, createHash("sha256").update(bytes).digest("hex"),
    "Browser used a different inventory");
  assert.equal(recorded.installedModule, inventory.module, "Wrong Studio import");
  assert.equal(recorded.installedPython, inventory.interpreter, "Wrong browser interpreter");
  assert.equal(inventory.interpreter, join(inventory.prefix, "bin", "python"), "Wrong interpreter prefix");
  assert.deepEqual(JSON.parse(readFileSync(join(folder, "worker.json"), "utf8")), {
    profile, interpreter: inventory.interpreter, refusal: profiles[profile].refusal,
  }, "Worker result does not match the installation");
  return inventory;
}

/**
 * Read exactly the two files recorded by sha256sum, in core and engine order.
 *
 * @param root - Evidence root whose original files were verified by sha256sum.
 * @param inventory - Installation whose wheel names and hashes must match.
 */
function matchWheels(root: string, inventory: Inventory): void {
  const lines = readFileSync(join(root, "wheel.sha256"), "utf8").trimEnd().split("\n");
  assert.equal(lines.length, 2, "Expected exactly two release wheels");
  for (const [index, wheel] of [inventory.core, inventory.engine].entries()) {
    const line = lines[index];
    assert(line && /^[a-f0-9]{64} {2}.+\.whl$/u.test(line), "Malformed wheel digest");
    assert.equal(line.slice(0, 64), wheel.sha256, "Wrong release wheel digest");
    assert.equal(basename(line.slice(66)), wheel.file, "Wrong release wheel name");
  }
}

const root = process.argv[2];
assert(root && process.argv.length === 3, "Usage: node scripts/verify-installed-journeys.ts <evidence-directory>");
const base = verify(root, "base");
const cpu = verify(root, "cpu");
matchWheels(root, base);
assert.deepEqual(cpu.core, base.core, "Different Studio wheels");
assert.deepEqual(cpu.engine, base.engine, "Different engine wheels");
assert.notEqual(base.prefix, cpu.prefix, "The two installations share an environment");
assert.equal(base.python, cpu.python, "Different Python versions");
assert.equal(base.packages.torch, undefined, "Unexpected PyTorch in the base installation");
assert(cpu.packages.torch?.endsWith("+cpu"), "Missing CPU PyTorch");
for (const [name, version] of Object.entries(base.packages)) {
  assert.equal(cpu.packages[name], version, `Different shared package: ${name}`);
}
console.log(`Verified ${baseJourneys.length} base and ${trainingJourneys.length} CPU journeys on the same two wheels.`);

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Regression checks for installed Studio release evidence

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, test } from "node:test";
import { fileURLToPath } from "node:url";

let directory: string;
let reportPath: string;
beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "studio-journey-report-"));
  for (const role of ["base", "cpu"] as const) {
    mkdirSync(join(directory, role));
    store(role, inventory(role));
  }
  reportPath = join(directory, "base", "report.json");
  writeFileSync(join(directory, "wheel.sha256"), wheelManifest);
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

const training = ["conversion-report", "met-criterion", "exponent-input", "missed-criterion-reopen",
  "checkpoint-import", "exact-resume"];
/** The report directory identifies which installation to verify. */
type Role = "base" | "cpu";

// Reduced fields from a real pair of release-candidate installations. The
// command checks receipts. Only the install step has access to the archives.
const core = {
  file: "sc_neurocore-5.0.0-py3-none-any.whl", version: "5.0.0",
  sha256: "474bd45c2b238b73592f5f99e40d5e95772a7ffe40ff2eaadfa9995cb41dd9ec",
};
const engine = {
  file: "sc_neurocore_engine-5.0.0-cp314-cp314-manylinux_2_39_x86_64.whl", version: "5.0.0",
  sha256: "f2614a40504222f3423e214cd94eeabf0b07a80b94b39141d7f1baecdef88de7",
};
const wheelManifest = `${core.sha256}  ${core.file}\n${engine.sha256}  ${engine.file}\n`;

/**
 * Describe one interpreter using only the inventory fields checked by the command.
 *
 * @param profile - Which installation the browser used.
 * @returns The selected interpreter and the versions shared across both runs.
 */
function inventory(profile: Role) {
  const prefix = join(directory, profile === "base" ? "installed" : "installed-training");
  const packages: Record<string, string> = { numpy: "2.6.0", "sc-neurocore": core.version, "sc-neurocore-engine": engine.version };
  if (profile === "cpu") packages.torch = "2.16.0+cpu";
  return {
    profile, prefix, python: "3.14.11", interpreter: join(prefix, "bin", "python"),
    module: join(prefix, "lib", "python3.14", "site-packages", "sc_neurocore", "__init__.py"),
    packages, core, engine,
  };
}

/**
 * Bind browser metadata to the bytes saved for this run.
 *
 * @param record - Interpreter inventory stored with the report.
 * @returns Metadata included in the Playwright JSON report.
 */
function binding(record: ReturnType<typeof inventory>) {
  return {
    profile: record.profile, installedPython: record.interpreter, installedModule: record.module,
    inventorySha256: createHash("sha256").update(JSON.stringify(record)).digest("hex"),
  };
}

/**
 * Write the three related inputs read by the release verifier.
 *
 * @param role - Expected directory of the run.
 * @param record - Interpreter, dependencies and wheel receipts.
 * @param result - Playwright result, possibly missing a case.
 * @param metadata - Browser inventory reference to check.
 */
function store(role: Role, record: ReturnType<typeof inventory>, result = report(role), metadata = binding(record)): void {
  const folder = join(directory, role);
  writeFileSync(join(folder, "report.json"), JSON.stringify({ config: { metadata }, ...result }));
  writeFileSync(join(folder, "inventory.json"), JSON.stringify(record));
  writeFileSync(join(folder, "worker.json"), JSON.stringify({
    profile: role, interpreter: record.interpreter,
    refusal: role === "base" ? "training_needs_pytorch" : "training_mnist_torchvision",
  }));
}

const result = { status: "passed", retry: 0, errors: [] };
const run = { expectedStatus: "passed", status: "expected", projectName: "installed-chromium", results: [result] };
const stats = { expected: identities.length, unexpected: 0, flaky: 0, skipped: 0 };

/**
 * Construct the reporter fields read by the release command.
 *
 * @param role - Installation represented in this report.
 * @returns A complete passing report with a nested suite.
 */
function report(role: Role = "base") {
  const names = role === "base" ? identities : training;
  const tag = role === "base" ? "installed-journey" : "installed-training";
  const projectName = role === "base" ? "installed-chromium" : "installed-training-chromium";
  const specs = names.map(name => ({
    title: name, tags: [`${tag}:${name}`], ok: true, tests: [{ ...run, projectName }],
  }));
  return { errors: [], suites: [{ specs: [], suites: [{ specs }] }], stats: { ...stats, expected: names.length } };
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
    .includes(error ?? `Verified ${identities.length} base and ${training.length} CPU journeys on the same two wheels.`), child.stderr);
}

/**
 * Store one report in the same format the workflow passes to the command.
 *
 * @param value - The complete or deliberately incomplete report.
 * @param error - Diagnostic expected for a rejected report.
 */
function verify(value: unknown, error?: string): void {
  writeFileSync(reportPath, JSON.stringify({ ...value as object, config: { metadata: binding(inventory("base")) } }));
  check([directory], error);
}

await test("accepts all expanded identities independently of titles, files and suite nesting", () => {
  verify(report());
});

await test("requires a readable JSON report", () => {
  check([], "Usage:");
  check([join(directory, "absent.json")], "ENOENT");
  writeFileSync(reportPath, "{");
  check([directory], "SyntaxError");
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

await test("requires every CPU journey to pass in the training installation", () => {
  check([directory]);
  const record = inventory("cpu");
  for (const missing of training) {
    const result = report("cpu");
    const suite = result.suites[0]?.suites[0];
    assert.ok(suite);
    suite.specs = suite.specs.filter(spec => !spec.tags.includes(`installed-training:${missing}`));
    result.stats.expected--;
    store("cpu", record, result);
    check([directory], `Missing installed journeys: ${missing}`);
  }
  store("cpu", record, report("base"));
  check([directory], "Expected one installed journey identity");
  const wrong = report("cpu");
  const first = wrong.suites[0]?.suites[0]?.specs[0];
  assert.ok(first);
  first.tests = [run];
  store("cpu", record, wrong);
  check([directory], "Unexpected browser project");
  rmSync(join(directory, "cpu", "report.json"));
  check([directory], "ENOENT");
});

await test("rejects swapped inventories, wrong interpreters and detached worker results", () => {
  const cpu = inventory("cpu");
  const base = inventory("base");
  const bound = binding(cpu);
  store("cpu", base);
  check([directory], "Wrong installation profile");
  for (const [change, reason] of [
    [{ profile: "base" }, "Wrong browser profile"],
    [{ inventorySha256: binding(base).inventorySha256 }, "Browser used a different inventory"],
    [{ installedModule: base.module }, "Wrong Studio import"],
    [{ installedPython: base.interpreter }, "Wrong browser interpreter"],
  ] as const) {
    store("cpu", cpu, report("cpu"), { ...bound, ...change });
    check([directory], reason);
  }
  store("cpu", { ...cpu, prefix: base.prefix });
  check([directory], "Wrong interpreter prefix");
  store("cpu", cpu);
  writeFileSync(join(directory, "cpu", "worker.json"), "{}");
  check([directory], "Worker result does not match the installation");
});

await test("refuses different wheels and changes in the release digest list", () => {
  const cpu = inventory("cpu");
  store("cpu", { ...cpu, core: { ...core, sha256: engine.sha256 } });
  check([directory], "Different Studio wheels");
  store("cpu", { ...cpu, engine: { ...engine, sha256: core.sha256 } });
  check([directory], "Different engine wheels");
  store("cpu", cpu);
  for (const [text, reason] of [
    [wheelManifest.repeat(2), "Expected exactly two release wheels"],
    [wheelManifest.replace(core.sha256, "broken"), "Malformed wheel digest"],
    [wheelManifest.replace(engine.sha256, core.sha256), "Wrong release wheel digest"],
    [wheelManifest.replace(core.file, engine.file), "Wrong release wheel name"],
  ] as const) {
    writeFileSync(join(directory, "wheel.sha256"), text);
    check([directory], reason);
  }
});

await test("requires two distinct environments and consistent shared dependencies", () => {
  const cpu = inventory("cpu");
  const base = inventory("base");
  store("cpu", { ...cpu, prefix: base.prefix, interpreter: base.interpreter, module: base.module });
  check([directory], "The two installations share an environment");
  store("cpu", { ...cpu, python: "3.13.18" });
  check([directory], "Different Python versions");
  store("cpu", cpu);
  store("base", { ...base, packages: cpu.packages });
  check([directory], "Unexpected PyTorch in the base installation");
  store("base", base);
  store("cpu", { ...cpu, packages: base.packages });
  check([directory], "Missing CPU PyTorch");
  store("cpu", { ...cpu, packages: { ...cpu.packages, numpy: "2.5.0" } });
  check([directory], "Different shared package: numpy");
});

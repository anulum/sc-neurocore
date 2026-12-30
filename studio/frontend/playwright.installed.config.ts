// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed-wheel browser and independent replay acceptance

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { delimiter, dirname, isAbsolute, join } from "node:path";

import { defineConfig, devices } from "@playwright/test";
import { hostTime, serviceJobSeconds } from "./src/hostTime.ts";

const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
if (python === undefined || !isAbsolute(python) || !existsSync(python)) {
  throw new Error("SC_NEUROCORE_STUDIO_INSTALLED_PYTHON must name an existing absolute installed Python.");
}
const root = process.env.SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT;
if (root === undefined || !isAbsolute(root)) {
  throw new Error("SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT must name an absolute test directory.");
}
const launcher = join(dirname(python), "sc-neurocore");
if (!existsSync(launcher)) throw new Error("The installed environment has no sc-neurocore launcher.");
const port = Number(process.env.SC_NEUROCORE_STUDIO_INSTALLED_PORT ?? "18005");
if (!Number.isInteger(port) || port < 1 || port > 65_535) {
  throw new Error("SC_NEUROCORE_STUDIO_INSTALLED_PORT must be an integer port in 1..65535.");
}
const inventory = readFileSync(join(root, "inventory.json"));
const { profile, interpreter, module: expectedModule } = JSON.parse(inventory.toString("utf8")) as {
  profile: string; interpreter: string; module: string;
};
assert(profile === "base" || profile === "cpu", "Unknown installed Studio profile");
assert.equal(interpreter, python, "Studio inventory belongs to a different interpreter");
const inventorySha256 = createHash("sha256").update(inventory).digest("hex");
// Refuse editable source imports before browser success can be mistaken for wheel acceptance.
const installedModule = execFileSync(python, ["-I", "-c", [
  "from pathlib import Path",
  "import sys, sc_neurocore",
  "assert Path(sc_neurocore.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'Studio imports outside the installed environment'",
  "print(Path(sc_neurocore.__file__).resolve())",
].join("\n")], { cwd: root, timeout: hostTime(120_000), encoding: "utf8" }).trim();

assert.equal(installedModule, expectedModule, "Studio import differs from the installation inventory");
const origin = `http://127.0.0.1:${port}`;
const path = `${dirname(python)}${delimiter}${process.env.PATH ?? ""}`;

export default defineConfig({
  metadata: { installedPython: python, installedModule, profile, inventorySha256 },
  testDir: "./e2e",
  testMatch: [
    "catalogue-to-silicon-live.spec.ts", "experiment-export-live.spec.ts", "equation-ir-live.spec.ts",
    "candidate-authoring-live.spec.ts", "candidate-jobs-live.spec.ts", "frequency-response-live.spec.ts",
    "graph-history-installed.spec.ts",
    "heatmap-live.spec.ts", "characterisation-live.spec.ts", "project-compiler-custody-live.spec.ts", "refused-edit-live.spec.ts",
    "notebook-export-live.spec.ts", "network-notebook-live.spec.ts", "trace-data-custody-live.spec.ts",
    "outdated-results-live.spec.ts", "workbench-accessibility-live.spec.ts", "nir-installed.spec.ts",
    "project-restart-installed.spec.ts", "recording-installed.spec.ts",
    "training-checkpoint-installed.spec.ts", "fit-live.spec.ts",
    "training-conversion-live.spec.ts", "training-preregistration-live.spec.ts", "training-worker-installed.spec.ts",
  ],
  timeout: hostTime(900_000),
  expect: { timeout: hostTime(120_000) },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  outputDir: join(root, "playwright"),
  reporter: [[process.env.CI ? "github" : "list"], ["json", { outputFile: join(root, "report.json") }]],
  use: {
    ...devices["Desktop Chrome"],
    launchOptions: { executablePath: process.env.SC_NEUROCORE_STUDIO_BROWSER_EXECUTABLE },
    baseURL: `${origin}/studios/sc-neurocore/`,
    trace: "retain-on-failure",
  },
  projects: [
    { name: "installed-chromium", grep: /@installed-journey:/ },
    { name: "installed-training-chromium", grep: /@installed-training:/ },
  ],
  webServer: {
    command: `sc-neurocore studio --port ${port}`,
    env: {
      PATH: path,
      PYTHONPATH: "",
      PYTHONHOME: "",
      BROWSER: "true",
      OMP_NUM_THREADS: "1",
      OPENBLAS_NUM_THREADS: "1",
      MKL_NUM_THREADS: "1",
      SC_NEUROCORE_STUDIO_JOB_ROOT: join(root, "jobs"),
      SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: join(root, "audit.jsonl"),
      SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(root, "projects"),
      SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS: origin,
      SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
    },
    reuseExistingServer: false,
    timeout: hostTime(120_000),
    url: `${origin}/api/health`,
  },
});

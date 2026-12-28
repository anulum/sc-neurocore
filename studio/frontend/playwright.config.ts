// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser test configuration for cases with prepared service answers

import { defineConfig, devices } from "@playwright/test";
import { hostTime } from "./src/hostTime.ts";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  // Live-backend specs run under their own configs (graph, live, event, export),
  // which start the real API they need; the mocked default run cannot serve them.
  testIgnore: [
    "accessibility-scan-live.spec.ts",
    "balanced-network-live.spec.ts",
    "benchmark-contribution-live.spec.ts",
    "hardware-catalogue-live.spec.ts",
    "analysis-plot-live.spec.ts",
    "candidate-authoring-live.spec.ts",
    "candidate-jobs-live.spec.ts",
    "characterisation-live.spec.ts",
    "catalogue-to-silicon-live.spec.ts",
    "equation-ir-live.spec.ts",
    "event-training-live.spec.ts",
    "experiment-examples-live.spec.ts", "experiment-export-live.spec.ts", "outdated-results-live.spec.ts", "codegen-copy-live.spec.ts",
    "fit-live.spec.ts",
    "model-reference-live.spec.ts",
    "frequency-response-live.spec.ts",
    "guided-flow-truth-live.spec.ts",
    "guided-operator-run.spec.ts",
    "heatmap-live.spec.ts",
    "module-federation-host.spec.ts",
    "module-federation-opaque.spec.ts",
    "network-canvas-live.spec.ts",
    "network-notebook-live.spec.ts",
    "nir-installed.spec.ts",
    "project-restart-installed.spec.ts",
    "notebook-export-live.spec.ts",
    "operator-readiness-live.spec.ts",
    "project-compiler-custody-live.spec.ts", "refused-edit-live.spec.ts",
    "project-datasets-live.spec.ts",
    "render-timing-live.spec.ts",
    "recording-form-live.spec.ts",
    "review-live.spec.ts",
    "saved-sessions-live.spec.ts",
    "share-link-live.spec.ts",
    "sign-out-live.spec.ts",
    "training-conversion-live.spec.ts",
    "training-preregistration-live.spec.ts",
    "trace-data-custody-live.spec.ts",
    "workbench-accessibility-live.spec.ts",
  ],
  timeout: hostTime(900_000),
  expect: {
    timeout: hostTime(120_000),
  },
  fullyParallel: true,
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: "http://127.0.0.1:5174",
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    command: "npm run dev -- --host 127.0.0.1 --port 5174",
    reuseExistingServer: !process.env.CI,
    timeout: hostTime(120_000),
    url: "http://127.0.0.1:5174",
  },
});

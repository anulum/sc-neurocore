// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live FastAPI-to-browser catalogue-to-silicon contract

import { join } from "node:path";

import { defineConfig, devices } from "@playwright/test";

import { browserRunFolder } from "./e2e/browserRunFolder.ts";
import { hostTime, serviceJobSeconds } from "./src/hostTime.ts";

/**
 * Read a port from the environment, refusing anything that is not one.
 *
 * @param name - The environment variable to read.
 * @param fallback - The port to use when it is not set.
 * @returns The port.
 * @throws {Error} When the variable is set to something that is not a port.
 *   A run configured with a bad port should stop here rather than start a
 *   server somewhere nobody is looking.
 */
function configuredPort(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  const port = Number(raw);
  if (!Number.isInteger(port) || port < 1 || port > 65_535) {
    throw new Error(`${name} must be an integer port in the range 1..65535.`);
  }
  return port;
}

const built = process.env.SC_NEUROCORE_STUDIO_LIVE_BUILT === "1";

const apiPort = configuredPort("SC_NEUROCORE_STUDIO_LIVE_API_PORT", 18_001);
const uiPort = configuredPort("SC_NEUROCORE_STUDIO_LIVE_UI_PORT", 15_174);
const apiOrigin = `http://127.0.0.1:${apiPort}`;
const uiOrigin = `http://127.0.0.1:${uiPort}`;
const jobRoot = process.env.SC_NEUROCORE_STUDIO_LIVE_JOB_ROOT
  ?? join(browserRunFolder(), "jobs");
const projectRoot = process.env.SC_NEUROCORE_STUDIO_LIVE_PROJECT_ROOT
  ?? join(browserRunFolder(), "projects");
const auditLogPath = process.env.SC_NEUROCORE_STUDIO_LIVE_AUDIT_LOG_PATH
  ?? join(browserRunFolder(), "audit.jsonl");
const benchmarkDatabankPath = join(browserRunFolder(), "benchmarks.jsonl");

export default defineConfig({
  testDir: "./e2e",
  testMatch: [
    "balanced-network-live.spec.ts",
    "benchmark-contribution-live.spec.ts",
    "candidate-authoring-live.spec.ts",
    "analysis-plot-live.spec.ts",
    "candidate-jobs-live.spec.ts",
    "hardware-catalogue-live.spec.ts",
    "catalogue-to-silicon-live.spec.ts",
    "equation-ir-live.spec.ts",
    "training-preregistration-live.spec.ts",
    "training-conversion-live.spec.ts",
    ...(built ? ["accessibility-scan-live.spec.ts"] : []),
  ],
  timeout: hostTime(900_000),
  expect: {
    timeout: hostTime(120_000),
  },
  fullyParallel: false,
  workers: 1,
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: `${uiOrigin}/studios/sc-neurocore/`,
    // Repeated axe injection produces large traces. The scan attaches its own receipt.
    trace: built ? "off" : "retain-on-failure",
  },
  projects: [
    {
      name: "chromium-live",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: [
    {
      command: `python -m uvicorn sc_neurocore.studio.app:create_app --factory --host 127.0.0.1 --port ${apiPort} --log-level warning`,
      env: {
        SC_NEUROCORE_STUDIO_CORS_ORIGINS: [apiOrigin, uiOrigin].join(","),
        SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS: [apiOrigin, uiOrigin].join(","),
        SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
        SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: auditLogPath,
        SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK: benchmarkDatabankPath,
        SC_NEUROCORE_STUDIO_JOB_ROOT: jobRoot,
        SC_NEUROCORE_STUDIO_PROJECT_ROOT: projectRoot,
      },
      reuseExistingServer: false,
      timeout: hostTime(120_000),
      url: `${apiOrigin}/api/health`,
    },
    {
      command: `npm run ${built ? "preview" : "dev"} -- --host 127.0.0.1 --port ${uiPort} --strictPort`,
      env: {
        SC_NEUROCORE_STUDIO_API_ORIGIN: apiOrigin,
      },
      reuseExistingServer: false,
      timeout: hostTime(120_000),
      url: `${uiOrigin}/studios/sc-neurocore/`,
    },
  ],
});

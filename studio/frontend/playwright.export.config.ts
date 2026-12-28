// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — built-bundle browser-to-server-to-replay export contract

import { join } from "node:path";

import { defineConfig, devices } from "@playwright/test";

import { browserRunFolder } from "./e2e/browserRunFolder.ts";
import { hostTime, serviceJobSeconds } from "./src/hostTime.ts";

/**
 * Return a port from the environment, refusing anything that is not one.
 *
 * A shared workstation runs several of these suites at once, so the ports are
 * configurable; a silent fallback on a malformed value would start the servers
 * somewhere the tests do not look.
 *
 * @param name - Environment variable that may hold the port.
 * @param fallback - Port to use when it is unset.
 * @returns The port to bind.
 * @throws {Error} When the variable holds something that is not a port.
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

const apiPort = configuredPort("SC_NEUROCORE_STUDIO_EXPORT_API_PORT", 18_002);
const uiPort = configuredPort("SC_NEUROCORE_STUDIO_EXPORT_UI_PORT", 15_176);
const apiOrigin = `http://127.0.0.1:${apiPort}`;
const uiOrigin = `http://127.0.0.1:${uiPort}`;
// The page as another machine opens it over plain http. The service takes work only from the addresses it is given.
const distantOrigin = `http://192.0.2.1:${uiPort}`;
const auditLogPath = process.env.SC_NEUROCORE_STUDIO_EXPORT_AUDIT_LOG_PATH
  ?? join(browserRunFolder(), "audit.jsonl");

// The export receipt runs against the built bundle served by `vite preview`,
// which proxies /api to a real Studio backend. Run `npm run build` first; the
// `test:e2e:export` script does.
export default defineConfig({
  testDir: "./e2e",
  testMatch: ["experiment-export-live.spec.ts", "codegen-copy-live.spec.ts", "share-link-live.spec.ts", "saved-sessions-live.spec.ts", "operator-readiness-live.spec.ts", "sign-out-live.spec.ts", "admin-panel-live.spec.ts", "experiment-examples-live.spec.ts", "outdated-results-live.spec.ts", "trace-downloads-live.spec.ts"],
  // A shared workstation can be heavily loaded; the budget is for the
  // boundary, not for the host's spare capacity.
  timeout: hostTime(900_000),
  expect: { timeout: hostTime(120_000) },
  fullyParallel: false,
  workers: 1,
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: `${uiOrigin}/studios/sc-neurocore/`,
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium-export",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: [
    {
      command: `python -m uvicorn sc_neurocore.studio.app:create_app --factory --host 127.0.0.1 --port ${apiPort} --log-level warning`,
      env: {
        SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: auditLogPath,
        SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(browserRunFolder(), "projects"),
        SC_NEUROCORE_STUDIO_CORS_ORIGINS: [apiOrigin, uiOrigin, distantOrigin].join(","),
        SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS: [apiOrigin, uiOrigin, distantOrigin].join(","),
        SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
      },
      reuseExistingServer: false,
      timeout: hostTime(120_000),
      url: `${apiOrigin}/api/health`,
    },
    {
      command: `npm run preview -- --host 127.0.0.1 --port ${uiPort} --strictPort`,
      env: {
        SC_NEUROCORE_STUDIO_API_ORIGIN: apiOrigin,
      },
      reuseExistingServer: false,
      timeout: hostTime(120_000),
      url: `${uiOrigin}/studios/sc-neurocore/`,
    },
  ],
});

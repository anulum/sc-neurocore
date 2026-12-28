// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Authored compiler frontend coverage

import { randomInt } from "node:crypto";
import { createServer } from "node:net";
import { configDefaults, defineConfig } from "vitest/config";
import base, { defaultLimits } from "./vitest.config.ts";
import { supplementalCoverageSources } from "./scripts/coverage-scope.ts";
import { webStorageFile } from "./scripts/web-storage-setup.ts";

/**
 * Find a loopback port that is free now and that the kernel gives to nobody by itself.
 *
 * Each run gets its own, so a server left by an earlier run, or another run on the
 * same host, cannot answer in place of the server this run starts. The server takes
 * the port only when its file begins, which can be many minutes later. A port from
 * the kernel's own range for outgoing connections, 32768 and above, may belong to a
 * connection of another test by then, and stays closed to a server for a minute
 * after that connection has ended.
 *
 * @returns The port number.
 */
async function freeLoopbackPort(): Promise<number> {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    const port = randomInt(20_000, 32_768), probe = createServer();
    const free = await new Promise<boolean>((accept) => {
      probe.once("error", () => { accept(false); });
      probe.listen(port, "127.0.0.1", () => { probe.close(() => { accept(true); }); });
    });
    if (free) return port;
  }
  throw new Error("None of 50 loopback ports below 32768 is free.");
}

const compilerOrigin = process.env.SC_NEUROCORE_STUDIO_COMPILER_API_ORIGIN
  ?? `http://127.0.0.1:${String(await freeLoopbackPort())}`;

export default defineConfig({
  ...base,
  test: {
    ...base.test,
    include: [
      "src/equationIrConfig.test.ts", "src/compilerStoreState.test.ts",
      "src/components/EquationIrOptions.test.tsx", "src/components/CompilerInspector.test.tsx",
      "src/stores/studioEquationIrActions.test.ts", "src/stores/studioIR.test.ts",
      "src/stores/studioCompile.test.ts", "src/stores/studioBundle.test.ts",
      "src/studioBundleContext.test.ts", "src/studioProjectState.test.ts",
      "src/studioSavedSessions.test.ts",
      "e2e/compiler-inspector-live.test.tsx",
      "e2e/compiler-current-range-live.test.tsx",
    ],
    exclude: configDefaults.exclude,
    environmentOptions: {
      happyDOM: {
        url: compilerOrigin,
        settings: {
          navigation: { disableMainFrameNavigation: true, disableFallbackToSetURL: true },
          fetch: { requestHeaders: [{
          url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
          headers: { "Sec-Fetch-Site": "same-origin" },
          }] },
        },
      },
    },
    maxWorkers: 1,
    isolate: true,
    fileParallelism: false,
    coverage: {
      enabled: true,
      provider: "v8",
      include: [...supplementalCoverageSources.compiler],
      reporter: ["text", "json", "json-summary"],
      reportsDirectory: process.env.SC_NEUROCORE_STUDIO_COMPILER_COVERAGE_DIR ?? "coverage/compiler",
      thresholds: { perFile: true, statements: 100, branches: 100, functions: 100, lines: 100 },
    },
    projects: [
      { extends: true, test: { name: "compiler" } },
      {
        // Not inherited: the root's include list would join this project's.
        extends: false,
        test: {
          ...defaultLimits,
          // Only the session persistence cases get Node's own Web Storage, in a private per-run file;
          // the cohort's other node-environment files keep a process without storage.
          name: "compiler-storage",
          environment: "node",
          include: ["src/stores/studioSessionPersistence.test.ts"],
          globalSetup: ["./scripts/web-storage-setup.ts"],
          execArgv: [`--localstorage-file=${webStorageFile("writable")}`],
          maxWorkers: 1,
          isolate: true,
          fileParallelism: false,
        },
      },
    ],
  },
});

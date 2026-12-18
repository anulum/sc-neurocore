// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Authored compiler frontend coverage

import { createServer } from "node:net";
import { configDefaults, defineConfig } from "vitest/config";
import base from "./vitest.config.ts";
import { supplementalCoverageSources } from "./scripts/coverage-scope.ts";
import { webStorageFile } from "./scripts/web-storage-setup.ts";

/**
 * Ask the kernel for a loopback port that is free now.
 *
 * Each run gets its own, so a server left by an earlier run, or another run on the
 * same host, cannot answer in place of the server this run starts.
 *
 * @returns The port number.
 */
async function freeLoopbackPort(): Promise<number> {
  const probe = createServer();
  await new Promise<void>((accept, reject) => {
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", accept);
  });
  const address = probe.address();
  await new Promise<void>((accept) => { probe.close(() => { accept(); }); });
  if (address === null || typeof address === "string") throw new Error("The kernel gave no loopback port.");
  return address.port;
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

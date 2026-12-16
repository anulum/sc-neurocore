// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Frontend ledger coverage including the native graph runtime

import { configDefaults, defineConfig } from "vitest/config";
import base from "../vitest.config.ts";
import { nativeGraphTests } from "../vitest.candidates.config.ts";
import compiler from "../vitest.compiler.config.ts";

export default defineConfig({
  ...base,
  test: {
    coverage: { ...base.test?.coverage },
    projects: [
      { extends: "./vitest.config.ts", test: { name: "frontend" } },
      {
        test: {
          name: "compiler-evidence",
          isolate: true,
          include: ["e2e/compiler-inspector-live.test.tsx", "e2e/compiler-current-range-live.test.tsx"],
          environmentOptions: compiler.test?.environmentOptions,
          fileParallelism: false,
          maxWorkers: 1,
          sequence: { groupOrder: 2 },
        },
      },
      {
        test: {
          name: "workbench",
          include: ["e2e/benchmark-consent-live.test.tsx", "src/components/ComparePanel.test.tsx", "src/studioHeatmapSelection.test.ts", "e2e/network-clock-live.test.ts", "e2e/operator-session-live.test.ts", "e2e/model-scan-live.test.ts", "e2e/saved-session-live.test.tsx", "e2e/workbench-keyboard-live.test.tsx", "e2e/workbench-navigation-live.test.tsx", "e2e/codegen-workbench-live.test.tsx", "e2e/fit-panel-live.test.tsx", "e2e/training-checkpoint-live.test.tsx", "e2e/review-panel-live.test.tsx", "e2e/analysis-view-descriptions-live.test.tsx", "e2e/analysis-sweep-from-zero-live.test.tsx", "e2e/analysis-job-session-live.test.tsx", "e2e/model-browser-live.test.tsx"],
          fileParallelism: false,
          maxWorkers: 1,
          sequence: { groupOrder: 2 },
        },
      },
      {
        test: {
          name: "graph-jobs",
          exclude: configDefaults.exclude,
          include: nativeGraphTests,
          execArgv: ["--no-experimental-webstorage"],
          fileParallelism: false,
          maxWorkers: 1,
          sequence: { groupOrder: 1 },
        },
      },
    ],
  },
});

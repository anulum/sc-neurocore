// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Real candidate and graph process lifecycle with exact frontend coverage

import { configDefaults, defineConfig } from "vitest/config";
import base from "./vitest.config.ts";
import { supplementalCoverageSources } from "./scripts/coverage-scope.ts";

/** Cases of the candidate workbench against a real service, shared by the focused and frontend ledger checks. */
export const nativeCandidateTests = [
  "src/candidateCatalogue.test.ts",
  "src/candidateJobs.test.ts",
  "src/components/CandidateCatalogueStart.test.tsx",
  "src/components/CandidatePanel.test.tsx",
  "e2e/candidate-jobs-live.test.tsx",
];

/** Native graph cases shared by the focused and frontend ledger checks. */
export const nativeGraphTests = [
  "e2e/network-pipeline-live.test.tsx",
  "e2e/network-table-live.test.tsx",
  "e2e/graph-jobs-live.test.ts",
  "e2e/graph-workspace-jobs-live.test.tsx",
  "e2e/graph-job-races-live.test.tsx",
  "src/components/GraphJobsPanel.test.tsx",
];

export default defineConfig({
  ...base,
  test: {
    ...base.test,
    setupFiles: ["./scripts/candidate-test-titles.ts"],
    include: ["src/candidateWorkbench.test.ts",
      "src/components/CandidateJobHistory.test.tsx", ...nativeCandidateTests, ...nativeGraphTests,
      "src/graphJobs.test.ts", "src/graphJobRequest.test.ts", "src/graphJobResult.test.ts",
      "src/graphJobResultTransport.test.ts", "src/graphJobSavedInput.test.ts", "src/graphJobRecovery.test.ts",
      "src/studioGraphWorkspace.test.ts", "src/studioProjectState.test.ts",
      "src/studioProjectRevisions.integration.test.ts", "src/studioSavedSessions.test.ts",
      "src/components/NetworkCanvas.test.tsx", "src/stores/studioBundle.test.ts",
      // The second check of a refused network, which the graph account store starts, runs only here.
      "src/stores/studioGraphActions.integration.test.ts"],
    exclude: configDefaults.exclude,
    maxWorkers: 1,
    fileParallelism: false,
    execArgv: ["--no-experimental-webstorage"],
    coverage: {
      enabled: true,
      provider: "v8",
      include: [...supplementalCoverageSources.candidates],
      reporter: ["text", "json", "json-summary"],
      reportsDirectory: process.env.SC_NEUROCORE_STUDIO_CANDIDATE_COVERAGE_DIR ?? "coverage/candidates",
      thresholds: { perFile: true, statements: 100, branches: 100, functions: 100, lines: 100 },
    },
  },
});

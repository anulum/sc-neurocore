// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio frontend source files measured by the coverage ledger

import { matchesGlob } from "node:path";

const executableSource = "**/*.{ts,tsx,mts,cts,js,jsx,mjs,cjs}";

/** Production source globs shared by V8 and the protected Git inventory. */
export const frontendCoverageScope = {
  include: [executableSource],
  exclude: [
    "node_modules/**",
    "dist/**",
    "coverage/**",
    "test-results/**",
    "playwright-report/**",
    "scripts/**",
    "e2e/**",
    "**/*.{test,spec,node-test}.{ts,tsx,mts,cts,js,jsx,mjs,cjs}",
    "**/*.d.{ts,mts,cts}",
    "eslint.config.js",
    "eslint.measure.js",
    "playwright.config.ts",
    "playwright.event.config.ts",
    "playwright.export.config.ts",
    "playwright.federation.config.ts",
    "playwright.graph.config.ts",
    "playwright.installed.config.ts",
    "playwright.live.config.ts",
    "playwright.timing.config.ts",
    "vite.config.ts",
    "vitest.candidates.config.ts",
    "vitest.compiler.config.ts",
    "vitest.config.ts",
    "src/candidateTestServer.ts",
    "src/equationIrTestSupport.ts",
    "src/plots/mockPlotContext.ts",
  ],
};

/**
 * Determine whether a frontend path belongs to the production coverage roster.
 *
 * @param path - A normalized frontend-relative path.
 * @returns Whether the trusted coverage policy measures this executable source.
 */
export function productionCoveragePath(path: string): boolean {
  return matchesGlob(path, executableSource) &&
    !frontendCoverageScope.exclude.some((pattern) => matchesGlob(path, pattern));
}

/** Each supplemental cohort must execute every source in its declared profile. */
export const supplementalCoverageSources = {
  compiler: [
    "src/equationIrConfig.ts",
    "src/compilerStoreState.ts",
    "src/components/EquationIrOptions.tsx",
    "src/components/CompilerInspector.tsx",
    "src/stores/studioEquationIrActions.ts",
    "src/stores/studioCompile.ts",
    "src/api/compilerApi.ts",
    "src/studioBundleContext.ts",
    "src/studioProjectState.ts",
    "src/studioSavedSessions.ts",
  ],
  candidates: [
    "src/candidateJobs.ts",
    "src/useCandidateJobs.ts",
    "src/api/candidatesApi.ts",
    "src/candidateCatalogue.ts",
    "src/components/CandidateCatalogueStart.tsx",
    "src/components/CandidateJobHistory.tsx",
    "src/components/CandidatePanel.tsx",
    "src/graphJobs.ts",
    "src/graphJobRequest.ts",
    "src/api/graphJobsApi.ts",
    "src/graphJobResult.ts",
    "src/graphJobResultTransport.ts",
    "src/graphJobSavedInput.ts",
    "src/graphJobRecovery.ts",
    "src/studioGraphWorkspace.ts",
    "src/useGraphJobs.ts",
    "src/components/GraphJobsPanel.tsx",
    "src/studioProjectState.ts",
    "src/studioSavedSessions.ts",
    "src/stores/studioInitialState.ts",
    "src/studioGraphAccountStore.ts",
    "src/stores/studioBundle.ts",
  ],
  hardware: [
    "src/components/HardwareCatalogue.tsx",
    "src/components/HardwareCatalogueDialog.tsx",
    "src/workbenchKeyboard.ts",
    "src/api/hardwareApi.ts",
  ],
} as const;

/** A frontend cohort with coverage recorded against tracked production sources. */
export type CoverageCohort = "default" | keyof typeof supplementalCoverageSources;

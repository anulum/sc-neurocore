// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Compiler export context follows native graph custody
// @vitest-environment happy-dom

import { createHash } from "node:crypto";
import { beforeAll, beforeEach, expect, it } from "vitest";
import { fetchStudioJobArtifact } from "./api/client";
import { equationIrRequest } from "./equationIrConfig";
import { compilerTestPage } from "../e2e/compilerTestPage";
import { canonicalSealText } from "./evidenceSeal";
import { currentStudioBundle, studioBundleContextKey } from "./studioBundleContext";
import { useStudioStore } from "./stores/studio";

const get = useStudioStore.getState;
const page = compilerTestPage();
beforeAll(page.connect);
beforeEach(page.newDraft);

/**
 * Compile the current source and require its own completed, exportable job.
 *
 * @returns The graph and the receipt issued for this invocation.
 */
async function compile() {
  const request = canonicalSealText(equationIrRequest(get()));
  await get().runBuildIR();
  const { error, irResult, irText, irRequestKey, svSource } = get();
  expect(error).toBeNull();
  if (!irResult) throw new Error("The native compiler returned no graph.");
  expect(irResult).toMatchObject({
    operation: "build", valid: true, source_present: true,
    studio_job_receipt: { kind: "compiler", status: "completed" },
  });
  expect(irResult.studio_job_receipt.job_id).toMatch(/^sj_/);
  expect(irText).toContain("sc.graph @sc_equation_neuron");
  expect(irText).toBe(irResult.ir_text);
  expect(irRequestKey).toBe(request);
  expect(svSource).toBe("");
  return irResult;
}

/**
 * Read the exported replay and verify its graph, job path and byte identity.
 *
 * @returns The export accepted for the current graph.
 */
async function exportGraph() {
  const graph = get().irResult;
  if (!graph) throw new Error("There is no graph to export.");
  await get().exportCompileEvidenceBundle();
  expect(get().compileEvidenceBundleError).toBeNull();
  const bundle = currentStudioBundle("compile", get());
  if (!bundle) throw new Error("The compiler export no longer belongs to the page.");
  expect(bundle.artifact_paths).toContain(`evidence/jobs/${graph.studio_job_receipt.job_id}/record.json`);
  const path = "evidence/command-replay.json";
  const artifact = await fetchStudioJobArtifact(bundle.job_id, path);
  const bytes = Buffer.from(await artifact.arrayBuffer());
  expect(bundle.artifacts.find(({ relative_path }) => relative_path === path)).toMatchObject({
    size_bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex"),
  });
  expect(JSON.parse(bytes.toString("utf8")) as unknown).toMatchObject({
    method: "POST", route: "/api/ir/replay", body: { ir_text: graph.ir_text },
    expected_source_graph_sha256: graph.source_graph_sha256,
  });
  return bundle;
}

it("changes compile export ownership for a native graph before RTL exists", async () => {
  const before = studioBundleContextKey("compile", get());
  await compile();
  const built = studioBundleContextKey("compile", get());
  expect(built).not.toBe(before);
  await exportGraph();
  get().setEquationIrConfig(get().equationIrConfig);
  expect(studioBundleContextKey("compile", get())).not.toBe(built);
  expect(currentStudioBundle("compile", get())).toBeNull();
  const sent = page.requests.length;
  await get().exportCompileEvidenceBundle();
  expect(page.requests).toHaveLength(sent);
  expect(get().compileEvidenceBundle).toBeNull();
});

it.each([
  ["an emptied seed", { seed: undefined }, "seed"],
  ["the all_to_all rule, which drops the probability", { probability: undefined, rule: "all_to_all" as const }, "probability"],
] as const)("keeps the project export's key computable after %s", async (_change, updates, removed) => {
  await get().addPopulation("excitatory");
  await get().addPopulation("inhibitory");
  const [source, target] = get().graphPopulations;
  if (!source || !target) throw new Error("Both populations are needed for a projection.");
  await get().addProjection(source.id, target.id);
  expect(get().error).toBeNull();
  const [edge] = get().graphProjections;
  if (!edge) throw new Error("The service did not create the projection.");
  get().updateProjection(edge.id, { delay: 0, probability: 0.2, rule: "random", seed: 7, weight: 8 });
  expect(get().graphProjections[0]).toMatchObject({ probability: 0.2, rule: "random", seed: 7 });
  const before = studioBundleContextKey("project", get());
  get().updateProjection(edge.id, updates);
  expect(get().graphProjections[0]).not.toHaveProperty(removed);
  expect(() => studioBundleContextKey("project", get())).not.toThrow();
  expect(studioBundleContextKey("project", get())).not.toBe(before);
});

it("binds repeat compilation exports to their actual job receipt", async () => {
  const first = await compile();
  const before = studioBundleContextKey("compile", get());
  const previous = await exportGraph();
  const second = await compile();
  const { studio_job_receipt: firstReceipt, ...firstGraph } = first;
  const { studio_job_receipt: secondReceipt, ...secondGraph } = second;
  expect(secondGraph).toStrictEqual(firstGraph);
  expect(second.ir_text).toBe(first.ir_text);
  expect(second.source_graph_sha256).toBe(first.source_graph_sha256);
  expect(secondReceipt.job_id).not.toBe(firstReceipt.job_id);
  expect(studioBundleContextKey("compile", get())).not.toBe(before);
  expect(currentStudioBundle("compile", get())).toBeNull();
  const current = await exportGraph();
  expect(current.job_id).not.toBe(previous.job_id);
  expect(current.artifact_paths).not.toContain(`evidence/jobs/${first.studio_job_receipt.job_id}/record.json`);
  expect(studioBundleContextKey("admin", get())).toBe("admin");
});

it("refuses a late export of the same graph after a fresh compilation", async () => {
  const first = await compile();
  await page.duringReply("POST /api/studio/evidence/bundle", get().exportCompileEvidenceBundle, async () => {
    expect(get().compileEvidenceBundleLoading).toBe(true);
    const second = await compile();
    expect(second.ir_text).toBe(first.ir_text);
    expect(second.studio_job_receipt.job_id).not.toBe(first.studio_job_receipt.job_id);
  });
  expect(get().compileEvidenceBundleLoading).toBe(false);
  expect(get().compileEvidenceBundleError).toBe("The workspace changed during export. Export again for the current workspace.");
  expect(get().compileEvidenceBundle).toBeNull();
  expect(currentStudioBundle("compile", get())).toBeNull();
  await exportGraph();
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Native compiler admission and invalidation through public actions
// @vitest-environment happy-dom

import { beforeAll, beforeEach, expect, it } from "vitest";
import { defaultEquationIrConfiguration, equationIrRequest } from "../equationIrConfig";
import { compilerTestPage } from "../../e2e/compilerTestPage";
import { canonicalSealText } from "../evidenceSeal";
import { useStudioStore } from "./studio";

const get = useStudioStore.getState;
const actions = ["runBuildIR", "runEmitSV", "runVerifyIR", "runReplayIR"] as const;
const page = compilerTestPage();
beforeAll(page.connect);
beforeEach(page.newDraft);

it.each(actions)("%s refuses an incomplete compiler draft before execution", async (action) => {
  const config = defaultEquationIrConfiguration(); config.profile.data_width = "";
  get().setEquationIrConfig(config);
  await get()[action]();
  expect(page.requests).toEqual([]);
  const state = get();
  expect(state.error).toBe("Total bits must be an exact integer of at least 1.");
  expect(state.irResult).toBeNull(); expect(state.svSource).toBe("");
  expect(state.isSimulating).toBe(false);
});

it.each(actions)("%s refuses catalogue mode without producing equation artifacts", async (action) => {
  useStudioStore.setState({ sourceMode: "model" });
  await get()[action]();
  expect(page.requests).toEqual([]);
  const state = get();
  expect(state.error).toBe("IR/SV generation requires ODE mode");
  expect(state.irText).toBe(""); expect(state.irResult).toBeNull();
  expect(state.svSource).toBe(""); expect(state.isSimulating).toBe(false);
});

it.each(actions)("%s says so and preserves the current operation when already busy", async (action) => {
  await get().runBuildIR();
  const graph = get().irText;
  expect(graph).toContain("sc.graph @sc_equation_neuron");
  await page.duringReply("POST /api/ir/verify", get().runVerifyIR, async () => {
    const before = get();
    expect(before.isSimulating).toBe(true);
    expect(before.irText).toBe(graph);
    await before[action]();
    expect(get()).toStrictEqual({
      ...before, error: "Another run is still in progress; start this one again when it has finished.",
    });
  });
  expect(page.requests).toEqual(["POST /api/ir/build", "POST /api/ir/verify"]);
  expect(get().isSimulating).toBe(false);
  expect(get().irResult).toMatchObject({ operation: "verify", valid: true, ir_text: graph });
});

it.each(["runVerifyIR", "runReplayIR"] as const)("%s refuses absent current IR", async (action) => {
  await get()[action]();
  expect(get().error).toBe("Build IR for the current equation inputs before inspecting it.");
  expect(get().isSimulating).toBe(false);
  expect(page.requests).toEqual([]);
});

it.each([["runVerifyIR", "verify"], ["runReplayIR", "replay"]] as const)(
  "%s requires a fresh graph after the user edits the profile during inspection", async (action, route) => {
    await get().runBuildIR();
    const first = get().irText;
    expect(first).toContain("sc.graph @sc_equation_neuron");
    await page.duringReply(`POST /api/ir/${route}`, get()[action], () => {
      const config = defaultEquationIrConfiguration();
      config.profile.fraction = "7";
      get().setEquationIrConfig(config);
      expect(get().irText).toBe("");
    });
    expect(get().error).toBe("Build IR for the current equation inputs before inspecting it.");
    expect(get().isSimulating).toBe(false);
    expect(get().irResult).toBeNull();
    expect(get().irRequestKey).toBeNull();
    expect(get().irText).toBe("");
    await get().runBuildIR();
    expect(get().error).toBeNull();
    expect(get().irResult?.valid).toBe(true);
    expect(get().irText).not.toBe(first);
    expect(get().irRequestKey).toBe(canonicalSealText(equationIrRequest(get())));
    expect(page.requests).toEqual(["POST /api/ir/build", `POST /api/ir/${route}`, "POST /api/ir/build"]);
  },
);

it("withdraws a pending build before emission when a valid profile replaces the draft", async () => {
  await page.duringReply("POST /api/ir/build", get().runEmitSV, () => {
    const config = defaultEquationIrConfiguration();
    config.profile.module_name = "second_design";
    get().setEquationIrConfig(config);
  });
  expect(page.requests).toEqual(["POST /api/ir/build"]);
  expect(get().withdrawnRuns).toContain("ir");
  expect(get()).toMatchObject({ irResult: null, irText: "", svSource: "", error: null, isSimulating: false });
  await get().runEmitSV();
  expect(get().error).toBeNull();
  expect(get().withdrawnRuns).not.toContain("ir");
  expect(get().irText).toContain("sc.graph @second_design");
  expect(get().svSource).toContain("module second_design");
  expect(page.requests).toEqual(["POST /api/ir/build", "POST /api/ir/build", "POST /api/ir/emit-sv"]);
});

it("editing settings withdraws native source, replay and downstream hardware results", async () => {
  await get().runEmitSV();
  expect(get().error).toBeNull();
  expect(get().irResult).toMatchObject({ valid: true, operation: "emit-sv", source_replay: "passed" });
  expect(get().irRequestKey).toBe(canonicalSealText(equationIrRequest(get())));
  expect(get().svSource).toContain("module sc_equation_neuron");
  await get().exportCompileEvidenceBundle();
  expect(get().compileEvidenceBundleError).toBeNull();
  expect(get().compileEvidenceBundle?.job_id).toMatch(/^sj_/);
  await get().runSynthesis();
  expect(get().error).toBeNull();
  expect(get().synthResult?.success).toBe(true);
  expect(get().latestSynthesisJobId).toMatch(/^sj_/);
  expect(page.requests).toContain("POST /api/synth/run");
  const config = defaultEquationIrConfiguration();
  config.model.rng_seed = "18446744073709551615";
  get().setEquationIrConfig(config);
  const state = get();
  expect(state.equationIrConfig.model.rng_seed).toBe("18446744073709551615");
  expect(state.irResult).toBeNull(); expect(state.irRequestKey).toBeNull();
  expect(state.irText).toBe(""); expect(state.svSource).toBe(""); expect(state.verilogSrc).toBe("");
  expect(state.compileEvidenceBundle).toBeNull();
  expect(state.latestSynthesisJobId).toBeNull(); expect(state.synthResult).toBeNull();
});

it("withdraws the separately compiled Verilog and its replay on an edit", async () => {
  await get().runCompile();
  expect(get().error).toBeNull();
  expect(get().verilogSrc).toContain("module sc_");
  expect(get().compiledRtlReplay?.route).toBe("/api/compile");
  expect(get().compileTraceability?.source_payload).toMatchObject({ equations: ["dv/dt = I"] });
  const config = defaultEquationIrConfiguration();
  config.profile.fraction = "7";
  get().setEquationIrConfig(config);
  expect(get()).toMatchObject({ verilogSrc: "", compiledRtlReplay: null, compileTraceability: null });
});

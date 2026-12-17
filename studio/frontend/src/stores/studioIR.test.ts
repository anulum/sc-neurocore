// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — IR and emitted source ownership, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { defaultEquationIrConfiguration } from "../equationIrConfig";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { STUDIO_BUSY_REFUSAL } from "../studioAnalysisState";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** An equation the live compiler refuses: it names a symbol that is neither a state nor a parameter. */
const REFUSED_EQUATION = "dv/dt = undefined_thing * v";
let server: CandidateTestServer | undefined;
let gone: CandidateTestServer | undefined;

/** Each compiler or synthesis request the page sends, recorded as it leaves. */
const sent: { origin: string; path: string; verilog?: string }[] = [];
/** The status of each compiler answer, recorded as it arrives; the answer itself is never read or changed. */
const answered: { path: string; status: number }[] = [];
/** Holds the live service's answer on one route until the test lets it through. */
let answerGate: { path: string; arrived: () => void; gate: Promise<void> } | null = null;
/** Holds a request addressed to the stopped service before it leaves, so the test can act while it is in flight. */
let departureGate: { arrived: () => void; gate: Promise<void> } | null = null;
/** Lets every held request through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

/**
 * Whether a path is one this file records.
 *
 * @param path - The request path.
 * @returns Whether it is a compiler or synthesis route.
 */
function watched(path: string): boolean {
  return path.startsWith("/api/ir/") || path === "/api/compile" || path === "/api/synth/run";
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  gone = await startCandidateTestServer();
  await gone.stop();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const url = new URL(request.url);
      if (request.method !== "POST" || !watched(url.pathname)) return;
      let verilog: string | undefined;
      if (url.pathname === "/api/synth/run") {
        const body = parseStudioJson(await request.clone().text());
        if (typeof body !== "object" || body === null || !("verilog" in body)) throw new Error("Unexpected synthesis body.");
        verilog = String(body.verilog);
      }
      sent.push({ origin: url.origin, path: url.pathname, ...(verilog === undefined ? {} : { verilog }) });
      const held = departureGate;
      if (held !== null && url.origin === gone?.origin) {
        departureGate = null;
        held.arrived();
        await held.gate;
      }
    },
    afterAsyncResponse: async ({ request, response }) => {
      const path = new URL(request.url).pathname;
      if (!watched(path)) return;
      answered.push({ path, status: response.status });
      const held = answerGate;
      if (held?.path !== path) return;
      answerGate = null;
      held.arrived();
      await held.gate;
    },
  };
}, 120_000);

beforeEach(() => {
  sent.length = 0;
  answered.length = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = I"], odeParams: {}, odeInit: { v: 0 }, dt: 0.5,
    equationIrConfig: defaultEquationIrConfiguration() });
});

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  answerGate = null;
  departureGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
  // A source switch near the end of the case schedules its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * A gate the interceptor waits at, and how to open it.
 *
 * @returns The gate, a promise that settles when a request reaches it, and its release.
 */
function gate() {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const opened = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  return { held: { arrived, gate: opened }, reached, release };
}

/**
 * Hold the live answer on one route.
 *
 * @param path - The route whose next answer waits.
 * @returns When the answer has arrived, and its release.
 */
function holdAnswer(path: string) {
  const { held, reached, release } = gate();
  answerGate = { path, ...held };
  return { reached, release };
}

/**
 * The compiler and synthesis routes the page asked, in order, and where each went.
 *
 * @returns One entry per request: the route, prefixed by "stopped " when it went to the stopped service.
 */
function routes(): string[] {
  return sent.map((request) => `${request.origin === gone?.origin ? "stopped " : ""}${request.path}`);
}

describe("Studio native IR and emitted sources", () => {
  it("keeps native SV generation busy across build and emission", async () => {
    const emission = holdAnswer("/api/ir/emit-sv");
    const run = get().runEmitSV();
    await emission.reached;
    expect(routes()).toStrictEqual(["/api/ir/build", "/api/ir/emit-sv"]);
    expect(get().isSimulating).toBe(true);
    emission.release();
    await run;
    expect(get().svSource).toContain("sc_equation_neuron");
    expect(get().isSimulating).toBe(false);
    expect(get().error).toBeNull();
  }, 120_000);

  it("inspects and emits the current built graph without rebuilding its authored source", async () => {
    await get().runBuildIR();
    const graph = get().irText;
    expect(graph).toContain("sc.graph @sc_equation_neuron");
    await get().runVerifyIR();
    expect(get().irResult?.source_replay).toBe("not_requested");
    await get().runReplayIR();
    expect(get().irResult?.source_replay).toBe("passed");
    await get().runEmitSV();
    expect(routes()).toStrictEqual(["/api/ir/build", "/api/ir/verify", "/api/ir/replay", "/api/ir/emit-sv"]);
    expect(get().irText).toBe(graph);
    expect(get().svSource).toContain("sc_equation_neuron");
    expect(get().isSimulating).toBe(false);
    expect(get().error).toBeNull();
  }, 120_000);

  it.each([false, true])("does not restore artefacts when a numeric draft becomes incomplete, failed=%s", async (failed) => {
    if (failed) useStudioStore.setState({ equations: [REFUSED_EQUATION] });
    const answer = holdAnswer("/api/ir/build");
    const build = get().runBuildIR();
    await answer.reached;
    const draft = defaultEquationIrConfiguration(); draft.profile.fraction = "";
    get().setEquationIrConfig(draft);
    answer.release();
    await build;
    // The live service accepted the complete draft, or refused the equation; either answer is now obsolete.
    expect(answered).toStrictEqual([{ path: "/api/ir/build", status: failed ? 422 : 200 }]);
    expect(get().error).toBe("Fractional bits must be an exact integer of at least 0.");
    expect(get().irText).toBe("");
    expect(get().svSource).toBe("");
    expect(get().isSimulating).toBe(false);
  }, 120_000);

  it("drops an obsolete emitted SV answer", async () => {
    const emission = holdAnswer("/api/ir/emit-sv");
    const run = get().runEmitSV();
    await emission.reached;
    get().setSourceMode("model");
    emission.release();
    await run;
    expect(routes()).toStrictEqual(["/api/ir/build", "/api/ir/emit-sv"]);
    expect(answered.map((answer) => answer.status)).toStrictEqual([200, 200]);
    expect(get().svSource).toBe("");
    expect(get().irText).toBe("");
    expect(get().error).toBeNull();
  }, 120_000);

  it("drops an obsolete SV emission failure", async () => {
    const built = holdAnswer("/api/ir/build");
    const departure = gate();
    departureGate = departure.held;
    const run = get().runEmitSV();
    await built.reached;
    // The emission that follows the build goes to the stopped service, and waits before it leaves.
    dom.happyDOM.setURL(gone?.origin ?? "");
    built.release();
    await departure.reached;
    get().setSourceMode("model");
    dom.happyDOM.setURL(server?.origin ?? "");
    departure.release();
    await run;
    expect(routes()).toStrictEqual(["/api/ir/build", "stopped /api/ir/emit-sv"]);
    expect(get().svSource).toBe("");
    expect(get().irText).toBe("");
    expect(get().error).toBeNull();
  }, 120_000);

  it.each(["runEmitSV", "runCompile"] as const)("withdraws the source %s produced before synthesis in another mode", async (producer) => {
    await get()[producer]();
    expect(producer === "runEmitSV" ? get().svSource : get().verilogSrc).not.toBe("");
    sent.length = 0;
    get().setSourceMode("model");
    await get().runSynthesis();
    expect(routes()).toStrictEqual([]);
    expect(get().error).toBe("Generate Verilog first");
    expect(get().svSource).toBe("");
    expect(get().verilogSrc).toBe("");
    expect(get().irText).toBe("");
  }, 120_000);

  it.each([false, true])("drops an obsolete native build answer before SV emission, failed=%s", async (failed) => {
    if (failed) useStudioStore.setState({ equations: [REFUSED_EQUATION] });
    const answer = holdAnswer("/api/ir/build");
    const run = get().runEmitSV();
    await answer.reached;
    get().setSourceMode("model");
    answer.release();
    await run;
    expect(answered).toStrictEqual([{ path: "/api/ir/build", status: failed ? 422 : 200 }]);
    expect(routes()).toStrictEqual(["/api/ir/build"]);
    expect(get().svSource).toBe("");
    expect(get().error).toBeNull();
  }, 120_000);

  it("sends newly compiled Verilog to synthesis instead of older emitted SV", async () => {
    await get().runEmitSV();
    expect(get().svSource).not.toBe("");
    await get().runCompile();
    const rtl = get().verilogSrc;
    expect(rtl).not.toBe("");
    await get().runSynthesis();
    expect(sent.filter((request) => request.path === "/api/synth/run").map((request) => request.verilog)).toStrictEqual([rtl]);
    expect(get().svSource).toBe("");
  }, 120_000);

  it.each([["runBuildIR", "runCompile"], ["runEmitSV", "runEmitSV"]] as const)(
    "%s refuses a duplicate and withdraws the sources %s produced when it fails",
    async (action, producer) => {
      await get()[producer]();
      expect(get().irText || get().verilogSrc).not.toBe("");
      sent.length = 0;
      const departure = gate();
      departureGate = departure.held;
      dom.happyDOM.setURL(gone?.origin ?? "");
      const run = get()[action]();
      await departure.reached;
      await get()[action]();
      expect(get().error).toBe(STUDIO_BUSY_REFUSAL);
      dom.happyDOM.setURL(server?.origin ?? "");
      departure.release();
      await run;
      // The emission path reuses the built graph; the build path asks for a new one.
      expect(routes()).toStrictEqual([action === "runEmitSV" ? "stopped /api/ir/emit-sv" : "stopped /api/ir/build"]);
      expect(get().error).toContain("ECONNREFUSED");
      expect(get().svSource).toBe("");
      expect(get().verilogSrc).toBe("");
      expect(get().irText).toBe("");
      expect(get().isSimulating).toBe(false);
    }, 120_000);
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live representative-class catalogue-to-silicon browser contract

import { expect, test, type Page, type Response } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

/** A scientific class and its real catalogue representative. */
interface ClassRepresentative {
  className: string;
  modelName: string;
}

/** The detail fields the browser must render exactly as the live API declares them. */
interface ModelContract {
  integration_method: string;
  validation_metric: string;
}

import type {
  CompileResponse, ModelCosimReport, MultiTargetResult, ReplayPack, SiliconTerminalResult, SimulateResponse,
  StudioEvidenceBundleResponse,
} from "../src/api/client";
import { hostTime } from "../src/hostTime";
import { editAndAwaitRun } from "./automaticRun";

/** The installed acceptance replays with the same interpreter that serves the wheel. */
const REPLAY_PYTHON = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON ?? "python";

const CLASS_REPRESENTATIVES: readonly ClassRepresentative[] = [
  { className: "linear IF", modelName: "PerfectIntegratorNeuron" },
  { className: "polynomial IF", modelName: "QuadraticIFNeuron" },
  { className: "conductance / transcendental", modelName: "HodgkinHuxleyNeuron" },
  { className: "relaxation oscillator", modelName: "FitzHughNagumoNeuron" },
  { className: "chaotic", modelName: "HindmarshRoseNeuron" },
  { className: "discrete map", modelName: "RulkovMapNeuron" },
  { className: "stochastic", modelName: "PoissonNeuron" },
  { className: "multi-compartment", modelName: "PinskyRinzelNeuron" },
  { className: "published-discrete", modelName: "BalancedResonateAndFireNeuron" },
] as const;

const TERMINAL_REPRESENTATIVES = [
  { className: "linear IF", modelName: "PerfectIntegratorNeuron" },
  { className: "polynomial IF", modelName: "QuadraticIFNeuron" },
] as const;

test.describe.configure({ mode: "serial" });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

/**
 * Open the Studio against the live server and record which routes answered.
 *
 * The set is returned rather than asserted here, so a case can say which
 * routes it required rather than requiring the same ones for every case.
 *
 * @param page - The page to drive.
 * @returns The `/api/` paths that answered successfully, filled as they do.
 */
async function openLiveStudio(page: Page): Promise<Set<string>> {
  const completedApiRoutes = new Set<string>();
  page.on("response", (response) => {
    const url = new URL(response.url());
    if (url.pathname.startsWith("/api/") && response.ok()) {
      completedApiRoutes.add(url.pathname);
    }
  });
  // The whole catalogue must load; its size is whatever the live server
  // serves, so the expectation cannot go stale as models are enrolled.
  const catalogue = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/models" && response.ok(),
  );
  await page.goto("./");
  const models: unknown = await (await catalogue).json();
  expect(Array.isArray(models)).toBe(true);
  const total = (models as unknown[]).length;
  expect(total).toBeGreaterThan(0);
  await expect(page.getByText(`${total}/${total} models`, { exact: true })).toBeVisible();
  await expect(page.getByText("capability check failed")).toHaveCount(0);
  return completedApiRoutes;
}

/**
 * Search for a catalogue model and open it, waiting for its contract to show.
 *
 * @param page - The page to drive.
 * @param modelName - The model's catalogue name.
 * @returns The contract fields the live API answered for that model.
 */
async function selectCatalogueModel(page: Page, modelName: string): Promise<ModelContract> {
  await page.getByPlaceholder("Search models...").fill(modelName);
  const contract = page.getByTestId(`model-contract-${modelName}`);
  await expect(contract).toBeVisible();
  const detailResponse = page.waitForResponse((response) => {
    const url = new URL(response.url());
    return url.pathname === `/api/models/${modelName}` && response.ok();
  });
  await contract.locator("..").click();
  const detail = (await (await detailResponse).json()) as ModelContract;
  expect(typeof detail.integration_method).toBe("string");
  expect(typeof detail.validation_metric).toBe("string");
  await expect(page.getByTestId("model-integration-method")).toBeVisible();
  return detail;
}

test("the live catalogue surfaces one honest representative of every scientific class", async ({ page }) => {
  const completedApiRoutes = await openLiveStudio(page);

  for (const representative of CLASS_REPRESENTATIVES) {
    await test.step(representative.className, async () => {
      // The browser must show the served contract, not a copy that ages.
      const served = await selectCatalogueModel(page, representative.modelName);
      await expect(page.getByTestId("model-integration-method")).toContainText(
        served.integration_method,
      );
      await expect(page.getByTestId("model-validation-metric")).toContainText(
        served.validation_metric,
      );
    });
  }

  expect(completedApiRoutes).toContain("/api/models");
  expect(completedApiRoutes).toContain("/api/models/facets");
  for (const { modelName } of CLASS_REPRESENTATIVES) {
    expect(completedApiRoutes).toContain(`/api/models/${modelName}`);
  }
});

for (const representative of TERMINAL_REPRESENTATIVES) {
  test(`${representative.className} reaches routed terminal evidence through live browser endpoints`, async ({ page }) => {
    const completedApiRoutes = await openLiveStudio(page);
    await selectCatalogueModel(page, representative.modelName);

    const runNext = page.getByRole("button", { name: "Run next guided step" });
    await expect(runNext).toContainText("Run f-I analysis");
    await runNext.click();
    await expect(runNext).toContainText("Skip training");
    await runNext.click();
    await expect(runNext).toContainText("Compile RTL");
    await runNext.click();
    await expect(runNext).toContainText("Run RTL co-sim");
    await runNext.click();
    await expect(runNext).toContainText("Run synthesis");

    const hardwareAction = page.locator('[data-card="compile"]').getByRole("button");
    await expect(hardwareAction).toHaveText("Open synthesis");
    await hardwareAction.click();
    const synthesisHeader = page.getByRole("heading", { name: "FPGA synthesis", exact: true }).locator("..");
    await synthesisHeader.getByRole("combobox").selectOption("ecp5");
    await synthesisHeader.getByRole("button", { name: "Synthesise + Route" }).click();
    await expect(runNext).toContainText("Export evidence");

    const evidenceCard = page.locator('[data-card="export"]');
    const evidenceAction = evidenceCard.getByRole("button");
    await expect(evidenceAction).toHaveText("Export synthesis bundle");
    await evidenceAction.click();
    await expect(runNext).toContainText("Workflow complete");
    await evidenceAction.click();

    const terminalSummary = page.getByText("Selected RTL synthesis/PnR terminal").locator("..");
    await expect(terminalSummary).toBeVisible();
    await expect(terminalSummary).toContainText(`Model: ${representative.modelName} /`);
    await expect(terminalSummary.getByText("Status: completed", { exact: true })).toBeVisible();
    await expect(terminalSummary.getByText(/^Netlist: [0-9a-f]{12}$/)).toBeVisible();
    await expect(terminalSummary.getByText(/^Routed design: [0-9a-f]{12}$/)).toBeVisible();

    for (const route of [
      "/api/models/simulate",
      "/api/analysis/jobs",
      "/api/models/compile",
      "/api/models/cosim",
      "/api/synth/terminal",
      "/api/studio/evidence/bundle",
    ]) {
      expect(completedApiRoutes).toContain(route);
    }
  });
}

test("guided hardware recovery binds a real co-simulation retry to its routed RTL", async ({ page }, info) => {
  const responses: { route: string; status: number }[] = [];
  page.on("response", (response) => {
    const route = new URL(response.url()).pathname;
    if (route.startsWith("/api/")) responses.push({ route, status: response.status() });
  });
  const modelName = "PerfectIntegratorNeuron";
  const projectName = `guided-hardware-recovery-${Date.now()}`;
  // A saved experiment can carry a physically finite input beyond the narrower editor slider.
  const saved = await page.request.post("/api/project/save", { headers: { "Sec-Fetch-Site": "none" },
    data: { name: projectName, state: { sourceMode: "model", selectedModelName: modelName,
      modelParams: {}, dt: 0.1, duration: 20, current: 128, protocol: "constant", modelQFormat: "Q8.8" } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await openLiveStudio(page);
  let releaseSimulation!: () => void;
  const simulationDelivery = new Promise<void>((resolve) => { releaseSimulation = resolve; });
  let restoredStatus: number | null = null;
  await page.route("**/api/models/simulate", async (route) => {
    const body = route.request().postDataJSON() as { current?: number } | null;
    if (body?.current !== 128 || restoredStatus !== null) {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    restoredStatus = response.status();
    await simulationDelivery;
    await route.fulfill({ response });
  });
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${projectName} r1`, exact: true }).click();
  const next = page.getByRole("button", { name: "Run next guided step" });
  try {
    await expect.poll(() => restoredStatus).toBe(200);
    await expect(next).toBeDisabled();
  } finally {
    releaseSimulation();
  }
  await expect(page.getByTestId("model-integration-method")).toBeVisible();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  /**
   * Run the expected guided action once the workspace can accept it.
   *
   * @param label - The visible label of the next workflow action.
   */
  async function runNext(label: string): Promise<void> {
    await expect(next).toContainText(label);
    await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
    await next.click();
  }

  await runNext("Run f-I analysis");
  await runNext("Skip training");
  const compiledResponse = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/compile"
    && reply.request().method() === "POST");
  await runNext("Compile RTL");
  const compiled = await compiledResponse;
  expect(compiled.ok(), await compiled.text()).toBe(true);
  const trace = (await compiled.json() as CompileResponse).compile_traceability;

  const failedResponse = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/cosim"
    && reply.request().method() === "POST");
  await runNext("Run RTL co-sim");
  const failed = await failedResponse;
  expect(failed.status()).toBe(422);
  expect(await failed.text()).toContain("input word would wrap");
  await expect(next).toContainText("Retry: Run RTL co-sim");

  await editAndAwaitRun(page, () => page.getByTestId("slider-I").fill("10"), { current: 10 });
  await runNext("Run f-I analysis");
  const parityResponse = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/cosim"
    && reply.request().method() === "POST");
  await runNext("Run RTL co-sim");
  const compared = await parityResponse;
  expect(compared.ok(), await compared.text()).toBe(true);
  const parity = await compared.json() as ModelCosimReport;
  expect(parity).toMatchObject({
    bit_exact: true, stimulus: { current: 10 }, rtl: { source_sha256: trace.output.rtl_sha256 },
  });

  const terminalResponse = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/synth/terminal"
    && reply.request().method() === "POST");
  await runNext("Run synthesis");
  const routed = await terminalResponse;
  expect(routed.ok(), await routed.text()).toBe(true);
  const terminal = await routed.json() as SiliconTerminalResult;
  expect(terminal).toMatchObject({
    status: "completed", success: true,
    source_chain: {
      compile_input_sha256: trace.input_sha256, compile_traceability_sha256: trace.traceability_sha256,
      cosim_reference_trace_sha256: parity.reference.trace_sha256, cosim_rtl_trace_sha256: parity.rtl.trace_sha256,
      model_name: modelName, rtl_sha256: trace.output.rtl_sha256,
    },
  });
  await expect(next).toContainText("Export evidence");
  await expect(page.locator('[data-step="synthesise"]')).toHaveAttribute("data-status", "completed");
  const job = terminal.studio_job_receipt?.job_id;
  expect(job).toMatch(/^sj_/);
  const artifact = await page.request.get(`/api/studio/jobs/${String(job)}/artifacts/synthesis/terminal-result.json`);
  expect(artifact.ok(), await artifact.text()).toBe(true);
  const bytes = await artifact.body();
  expect(JSON.parse(bytes.toString("utf8")) as unknown).toMatchObject({
    source_chain: terminal.source_chain, status: "completed", success: true,
  });
  const seal = terminal.studio_job_receipt?.artifacts.find(
    (entry) => entry.relative_path === "synthesis/terminal-result.json");
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(seal?.sha256);
  await info.attach("guided-hardware-responses", { body: JSON.stringify(responses), contentType: "application/json" });
});

test("guided compilation retains its refusal and retries the current fixed-point configuration", async ({ page }) => {
  const name = `guided-compiler-refusal-${Date.now()}`;
  const project = await page.request.post("/api/project/save", { headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: { sourceMode: "model", selectedModelName: "PerfectIntegratorNeuron",
      modelParams: { v_threshold: 128 }, dt: 0.1, duration: 20, current: 10,
      protocol: "constant", modelQFormat: "Q8.8" } },
  });
  expect(project.ok(), await project.text()).toBe(true);
  await openLiveStudio(page);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await expect(page.getByTestId("model-integration-method")).toBeVisible();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  const flow = page.locator('[aria-label="Guided flow"]');
  const step = flow.getByRole("button", { name: "Run next guided step" });
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  await step.filter({ hasText: "Run f-I analysis" }).click();
  await step.filter({ hasText: "Skip training" }).click();
  await expect(step).toContainText("Compile RTL");

  const isCompile = (reply: Response) => new URL(reply.url()).pathname === "/api/models/compile"
    && reply.request().method() === "POST";
  const rejected = page.waitForResponse(isCompile);
  await step.click();
  const first = await rejected;
  expect(first.status()).toBe(422);
  expect(await first.text()).toContain("Q8.8 cannot hold this neuron");
  await expect(flow.locator('[data-step="compile"]')).toHaveAttribute("data-status", "failed");
  await expect(step).toContainText("Retry: Compile RTL");
  await expect(flow.getByText(/Q8\.8 cannot hold this neuron/).first()).toBeVisible();

  const format = page.getByRole("combobox", { name: "Q-format", exact: true });
  await format.selectOption("Q16.16");
  await expect(step).toHaveText("Run next step: Compile RTL");
  await expect(flow.getByText(/Q8\.8 cannot hold this neuron/)).toHaveCount(0);
  await format.selectOption("Q8.8");
  await expect(step).toContainText("Retry: Compile RTL");

  let release!: () => void;
  const delivery = new Promise<void>((resolve) => { release = resolve; });
  let pendingStatus: number | null = null;
  await page.route("**/api/models/compile", async (route) => {
    const response = await route.fetch();
    pendingStatus = response.status();
    await delivery;
    await route.fulfill({ response });
  }, { times: 1 });
  await step.click();
  const previousFormatResponse = page.waitForResponse(isCompile);
  try {
    await expect.poll(() => pendingStatus).toBe(422);
    await format.selectOption("Q16.16");
  } finally {
    release();
  }
  await previousFormatResponse;
  await expect(step).toBeEnabled();
  await expect(step).toHaveText("Run next step: Compile RTL");
  await expect(flow.getByText(/Q8\.8 cannot hold this neuron/)).toHaveCount(0);

  const accepted = page.waitForResponse(isCompile);
  await step.click();
  const current = await accepted;
  expect(current.ok(), await current.text()).toBe(true);
  const { compile_traceability: trace, verilog } = await current.json() as CompileResponse;
  expect(trace.source_payload).toMatchObject({ q_format: "Q16.16", params: { v_threshold: 128 } });
  expect(trace.output.rtl_sha256).toBe(createHash("sha256").update(verilog).digest("hex"));
  await expect(flow.locator('[data-step="compile"]')).toHaveAttribute("data-status", "completed");
  await expect(step).toContainText("Run RTL co-sim");
});

test("proven-readiness filters and a model link reach the live catalogue", async ({ page }) => {
  await openLiveStudio(page);

  // The floor is the server's decision, on the verified tiers only.
  const proven = page.waitForResponse((response) => {
    const url = new URL(response.url());
    return url.pathname === "/api/models/query"
      && url.searchParams.get("min_verified_science") === "5"
      && response.ok();
  });
  await page.getByRole("button", { name: "S5 proven", exact: true }).click();
  const answer = (await (await proven).json()) as { matched: number; total: number; models: string[] };
  expect(answer.matched).toBeLessThan(answer.total);
  await expect(page.getByRole("button", { name: "S5 proven", exact: true }))
    .toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText(`${answer.matched}/${answer.total} models`, { exact: true })).toBeVisible();
  for (const name of answer.models) {
    await expect(page.getByTestId(`model-contract-${name}`)).toBeVisible();
  }

  // A model link opens that model after a fresh load, and names one it cannot open.
  const linked = "PerfectIntegratorNeuron";
  const detail = page.waitForResponse(
    (response) => new URL(response.url()).pathname === `/api/models/${linked}` && response.ok(),
  );
  await page.goto("about:blank");
  await page.goto(`./#model=${linked}`);
  await detail;
  await expect(page.getByTestId("model-integration-method")).toBeVisible();
  // The model panel states which silicon operations this installation can run.
  const capabilities = page.getByTestId("model-capabilities");
  await expect(capabilities).toContainText("compile");
  await expect(capabilities).toContainText("formal");

  await page.goto("about:blank");
  await page.goto("./#model=NoSuchNeuron");
  await expect(page.getByText('This link opens "NoSuchNeuron", which this catalogue does not hold.', {
    exact: false,
  })).toBeVisible();
});

/**
 * Match an actual model run to the requested control values.
 *
 * @param response - The live API response.
 * @param model - The chosen model.
 * @param seed - Explicit seed or null for the model default.
 * @param dt - Timestep in milliseconds.
 * @returns Whether this is the requested run, including refused responses.
 */
function modelInputResponse(response: Response, model: string, seed: number | null, dt: number): boolean {
  if (new URL(response.url()).pathname !== "/api/models/simulate") return false;
  const body = response.request().postDataJSON() as Record<string, unknown>;
  return body.model_name === model && (body.seed ?? null) === seed && body.dt === dt;
}

test("Poisson constructor controls run, replay, export and preserve observed state", { tag: "@installed-journey:poisson-replay" }, async ({ page }, testInfo) => {
  await openLiveStudio(page);
  const initial = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", null, 1));
  await selectCatalogueModel(page, "PoissonNeuron");
  const first = await initial;
  expect(first.ok(), await first.text()).toBe(true);
  expect(first.request().postDataJSON()).toMatchObject({ params: { rate_hz: 100 } });
  const firstBody = first.request().postDataJSON() as { params: Record<string, number> };
  expect(firstBody.params).not.toHaveProperty("rng_state");
  expect(firstBody.params).not.toHaveProperty("seed");
  expect(firstBody.params).not.toHaveProperty("dt_ms");
  await expect(page.getByTestId("read-only-state-rng_state")).toBeVisible();
  await expect(page.getByTestId("slider-rng_state₀")).toHaveCount(0);
  await expect(page.getByTestId("slider-seed")).toHaveCount(0);
  await expect(page.getByTestId("slider-dt_ms")).toHaveCount(0);

  await page.getByTestId("slider-I").fill("100");
  await page.getByTestId("slider-dt").fill("0.5");
  const seeded = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", 123, 0.5));
  await page.getByRole("textbox", { name: "seed", exact: true }).fill("123");
  const response = await seeded;
  expect(response.ok(), await response.text()).toBe(true);
  const original = await response.json() as SimulateResponse;
  expect(original.dt).toBe(0.5);
  expect(original.raw?.states).toHaveProperty("rng_state");
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  const repeated = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", 123, 0.5));
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const replay = await (await repeated).json() as SimulateResponse;
  expect(replay.experiment).toEqual(original.experiment);
  expect(replay.raw).toEqual(original.raw);
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  await expect(page.getByRole("table", { name: /^Trace data:/ })).toBeVisible();
  const download = page.waitForEvent("download");
  const exported = page.waitForResponse((r) => new URL(r.url()).pathname === "/api/export/replay-pack");
  await page.getByTestId("export-replay-pack").click();
  const packed = await exported;
  expect(packed.ok(), await packed.text()).toBe(true);
  const pack = await packed.json() as ReplayPack;
  expect(pack.request).toMatchObject({ seed: 123, dt: 0.5 });
  const packPath = testInfo.outputPath("poisson-replay.json");
  await (await download).saveAs(packPath);
  const environment = { ...process.env };
  delete environment.PYTHONPATH;
  const output = execFileSync(REPLAY_PYTHON, ["-m", "sc_neurocore.studio.replay_pack", packPath, "--json"], {
    cwd: testInfo.outputDir, env: environment, encoding: "utf-8", timeout: hostTime(120_000),
  });
  const replayed = JSON.parse(output) as { verdict: string; differences: unknown[] };
  expect(replayed).toMatchObject({ verdict: "match", differences: [] });
  const submitted: unknown = response.request().postDataJSON();
  await testInfo.attach("poisson-experiment", {
    body: JSON.stringify({ request: submitted, experiment: original.experiment, raw: original.raw }),
    contentType: "application/json",
  });

  const fractional = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", 1.5, 0.5));
  await page.getByRole("textbox", { name: "seed", exact: true }).fill("1.5");
  expect((await fractional).status()).toBe(422);
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue("1.5");

  const validSeed = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", 123, 0.5));
  await page.getByRole("textbox", { name: "seed", exact: true }).fill("123");
  expect((await validSeed).ok()).toBe(true);
  const fresh = page.waitForResponse((r) => {
    if (!modelInputResponse(r, "PoissonNeuron", 123, 0.5)) return false;
    const body = r.request().postDataJSON() as Record<string, unknown>;
    return body.trial === "fresh";
  });
  await page.getByRole("combobox", { name: "trial mode", exact: true }).selectOption("fresh");
  const freshResponse = await fresh;
  expect(freshResponse.ok(), await freshResponse.text()).toBe(true);
  const drawn = await freshResponse.json() as SimulateResponse;
  expect(drawn.experiment?.randomness).toMatchObject({ seed_source: "drawn", effective_trial: "fresh" });

  const reset = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", null, 1));
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  expect((await reset).ok()).toBe(true);
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue("");
});

test("legacy parameter seeds migrate through the real seed control", async ({ page, request }) => {
  await openLiveStudio(page);
  await selectCatalogueModel(page, "PoissonNeuron");
  const name = `legacy-seed-${Date.now()}`;
  const saved = await request.post("/api/project/save", { headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: {
      sourceMode: "model", selectedModelName: "PoissonNeuron", modelParams: { seed: 42, rate_hz: 100 },
      dt: 1, duration: 100, current: 100, protocol: "constant",
    } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const loaded = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", null, 1));
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  expect((await loaded).ok()).toBe(true);
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue("42");
  for (const seed of [123, null]) {
    const changed = page.waitForResponse((r) => modelInputResponse(r, "PoissonNeuron", seed, 1));
    await page.getByRole("textbox", { name: "seed", exact: true }).fill(seed === null ? "" : String(seed));
    const response = await changed;
    expect(response.ok(), await response.text()).toBe(true);
    const body = response.request().postDataJSON() as { params: Record<string, number> };
    expect(body.params).not.toHaveProperty("seed");
  }
});

test("integer and writable initial-state controls preserve constructor types", async ({ page }) => {
  await openLiveStudio(page);
  await selectCatalogueModel(page, "IntegerQIFNeuron");
  const integer = page.getByTestId("slider-v_threshold");
  await expect(integer).toHaveAttribute("step", "1");
  const run = page.waitForResponse((r) => {
    if (!modelInputResponse(r, "IntegerQIFNeuron", null, 1)) return false;
    const body = r.request().postDataJSON() as { params: Record<string, number> };
    return body.params.v_threshold === 240;
  });
  await integer.fill("240");
  expect((await run).ok()).toBe(true);

  await selectCatalogueModel(page, "AdExNeuron");
  const writable = page.getByTestId("slider-v₀");
  await expect(writable).toBeVisible();
  // A floating-point initial state takes any real value, so its slider has no step to count in.
  // The test moves it a tenth of the way toward its farther bound.
  await expect(writable).toHaveAttribute("step", "any");
  const defaultState = Number(await writable.inputValue());
  const low = Number(await writable.getAttribute("min"));
  const high = Number(await writable.getAttribute("max"));
  const farther = high - defaultState >= defaultState - low ? high : low;
  const moved = defaultState + (farther - defaultState) / 10;
  expect(Number.isFinite(moved)).toBe(true);
  expect(moved).not.toBe(defaultState);
  const initialState = page.waitForResponse((r) => {
    if (new URL(r.url()).pathname !== "/api/models/simulate") return false;
    const body = r.request().postDataJSON() as { model_name: string; params: Record<string, number> };
    return body.model_name === "AdExNeuron" && body.params.v !== defaultState;
  });
  await writable.fill(String(moved));
  const response = await initialState;
  expect(response.ok(), await response.text()).toBe(true);
  const result = await response.json() as SimulateResponse;
  const submitted = response.request().postDataJSON() as { params: Record<string, number> };
  expect(submitted.params.v).not.toBe(defaultState);
  expect(result.initial_state?.v).toBe(submitted.params.v);
});

test("legacy large seed reaches the real progress socket exactly and preserves the model domain refusal", async ({ page, request }) => {
  await openLiveStudio(page);
  await selectCatalogueModel(page, "PoissonNeuron");
  const name = `legacy-large-seed-${Date.now()}`;
  const saved = await request.post("/api/project/save", {
    data: `{"name":"${name}","state":{"sourceMode":"model","selectedModelName":"PoissonNeuron","modelParams":{"seed":9223372036854775807,"rate_hz":100},"dt":1,"duration":20,"current":100,"protocol":"constant"}}`,
    headers: { "Sec-Fetch-Site": "none", "Content-Type": "application/json" },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const refused = page.waitForResponse((r) => new URL(r.url()).pathname === "/api/models/simulate"
    && (r.request().postData() ?? "").includes('"seed":9223372036854775807'));
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const rejection = await refused;
  expect(rejection.status()).toBe(422);
  const refusal = {
    error: "experiment_rejected", field: "seed", reason: "PoissonNeuron accepts a seed in [0, 65535]; received 9223372036854775807",
  };
  expect(await rejection.json()).toMatchObject({ detail: refusal });
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue("9223372036854775807");

  const characterize = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
  const socket = page.waitForEvent("websocket", { predicate: (ws) => ws.url().endsWith("/ws/progress") });
  const sent = socket.then((ws) => ws.waitForEvent("framesent"));
  const received = socket.then((ws) => ws.waitForEvent("framereceived", {
    predicate: ({ payload }) => String(payload).includes('"type":"error"') || String(payload).includes('"type": "error"'),
  }));
  const [sentFrame, receivedFrame] = await Promise.all([
    sent, received, characterize.click(),
  ]);
  expect(String(sentFrame.payload)).toContain('"seed":9223372036854775807');
  const failure = JSON.parse(String(receivedFrame.payload)) as { type: string; msg: string; detail?: unknown };
  expect(failure.type).toBe("error");
  expect(failure.msg).toBe("seed: the model accepts integers in [0, 65535]");
  // The page says the detail, in the words that it has for the refused run.
  expect(failure.detail).toMatchObject(refusal);
  await expect(characterize).toBeEnabled();
  await expect(page.getByRole("alert").filter({ hasText: refusal.reason })).toBeVisible();
  await expect(page.getByRole("alert").filter({ hasText: failure.msg })).toHaveCount(0);
});

test("a recurrence keeps its display interval separate from the hardware clock", {
  tag: "@installed-journey:recurrence-clock",
}, async ({ page }) => {
  await openLiveStudio(page);
  const name = "AiharaMapNeuron";
  const initial = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/simulate"
    && (reply.request().postDataJSON() as { model_name: string }).model_name === name);
  await selectCatalogueModel(page, name);
  const simulation = await initial;
  expect(simulation.request().postDataJSON()).toMatchObject({ dt: 0.1, duration: 100 });
  expect(simulation.ok(), await simulation.text()).toBe(true);
  const trace = await simulation.json() as SimulateResponse;
  expect(trace).toMatchObject({ dt: 0.1, n_steps: 1000, effective_inputs: { dt: 0.1, step_ms: 0.1 } });
  expect(trace.raw?.drive).toHaveLength(1000);
  await expect(page.getByTestId("fixed-clock")).toContainText("Display interval · 0.1 ms per sample");
  await expect(page.getByTestId("slider-dt")).toHaveCount(0);
  const built = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/compile");
  await page.getByRole("button", { name: "Generate RTL", exact: true }).click();
  const compiled = await built;
  expect(compiled.ok(), await compiled.text()).toBe(true);
  expect(compiled.request().postDataJSON()).not.toHaveProperty("dt");
  const result = await compiled.json() as CompileResponse;
  expect(result).toMatchObject({ compile_configuration: { model_name: name, dt: 1, integrator: "map" } });
  const comparison = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/cosim");
  await page.getByRole("button", { name: "Run selected model RTL co-simulation" }).click();
  const compared = await comparison;
  expect(compared.ok(), await compared.text()).toBe(true);
  expect(compared.request().postDataJSON()).not.toHaveProperty("dt");
  expect(await compared.json()).toMatchObject({
    bit_exact: true, sample_count: 128, first_mismatch: null,
    rtl: { source_sha256: createHash("sha256").update(result.verilog, "utf8").digest("hex") },
  });
});

test("a package pin shortage keeps the failed job and retries the same RTL on ECP5", async ({ page }) => {
  await openLiveStudio(page);
  await selectCatalogueModel(page, "PerfectIntegratorNeuron");
  await page.getByRole("combobox", { name: "Q-format", exact: true }).selectOption("Q16.16");
  const next = page.getByRole("button", { name: "Run next guided step" });
  for (const label of ["Run f-I analysis", "Skip training", "Compile RTL", "Run RTL co-sim"]) {
    await expect(next).toContainText(label);
    await next.click();
  }
  await expect(next).toContainText("Run synthesis");
  await page.locator('[data-card="compile"]').getByRole("button").click();
  const panel = page.getByRole("heading", { name: "FPGA synthesis", exact: true }).locator("..");
  const summary = page.getByText("Selected RTL synthesis/PnR terminal").locator("..");

  /** Run the selected device and verify the archived report against its receipt. */
  async function route(target: "ice40" | "ecp5"): Promise<SiliconTerminalResult> {
    await panel.getByRole("combobox").selectOption(target);
    const response = page.waitForResponse((reply) =>
      new URL(reply.url()).pathname === "/api/synth/terminal" && reply.request().method() === "POST");
    await panel.getByRole("button", { name: "Synthesise + Route" }).click();
    const reply = await response;
    expect(reply.ok(), await reply.text()).toBe(true);
    const terminal = await reply.json() as SiliconTerminalResult;
    expect(terminal.target).toBe(target);
    expect(terminal.synthesis.success).toBe(true);
    expect(terminal.artifacts.netlist_sha256).toMatch(/^[0-9a-f]{64}$/);
    const receipt = terminal.studio_job_receipt;
    if (!receipt) throw new Error("Missing synthesis job receipt");
    const path = "synthesis/terminal-result.json";
    const artifact = await page.request.get(`/api/studio/jobs/${receipt.job_id}/artifacts/${path}`);
    expect(artifact.ok(), await artifact.text()).toBe(true);
    const bytes = await artifact.body();
    expect(createHash("sha256").update(bytes).digest("hex")).toBe(
      receipt.artifacts.find((entry) => entry.relative_path === path)?.sha256,
    );
    expect(JSON.parse(bytes.toString("utf8")) as unknown).toMatchObject({
      source_chain: terminal.source_chain, target, status: terminal.status,
      place_and_route: terminal.place_and_route, artifacts: terminal.artifacts,
    });
    return terminal;
  }

  const failed = await route("ice40");
  expect(failed).toMatchObject({
    status: "failed", success: false, place_and_route: { success: false },
    artifacts: { routed_design_sha256: null },
  });
  const diagnosis = failed.place_and_route?.error;
  if (!diagnosis) throw new Error("Missing placement diagnosis");
  expect(diagnosis).toContain("more I/O pins than the package has");
  await expect(summary).toContainText(diagnosis);
  await expect(summary).toContainText("Routed design: not produced");
  await expect(next).toContainText("Retry: Run synthesis");
  const routed = await route("ecp5");
  expect(routed.studio_job_receipt?.job_id).not.toBe(failed.studio_job_receipt?.job_id);
  expect(routed.source_chain).toEqual(failed.source_chain);
  expect(routed).toMatchObject({ status: "completed", success: true, place_and_route: { success: true } });
  expect(routed.artifacts.routed_design_sha256).toMatch(/^[0-9a-f]{64}$/);
  await expect(summary).toContainText(`Routed design: ${routed.artifacts.routed_design_sha256?.slice(0, 12)}`);
  await expect(summary).not.toContainText(diagnosis);
  await expect(next).toContainText("Export evidence");
});

test("one design is compared across all targets, and its evidence is saved as the service made it", async ({ page }) => {
  await openLiveStudio(page);
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  await page.getByRole("button", { name: "Generate RTL", exact: true }).click();
  await page.getByRole("tab", { name: "FPGA synthesis", exact: true }).click();
  const panel = page.getByRole("tabpanel", { name: "FPGA synthesis", exact: true });
  const compared = page.waitForResponse((reply) =>
    new URL(reply.url()).pathname === "/api/synth/multi-target" && reply.request().method() === "POST");
  await panel.getByRole("button", { name: "All Targets", exact: true }).click();
  const answer = await compared;
  expect(answer.ok(), await answer.text()).toBe(true);
  const { targets } = await answer.json() as MultiTargetResult;
  expect(Object.keys(targets).length).toBeGreaterThan(1);
  await expect(panel.getByText("Target provenance matrix", { exact: true })).toBeVisible();
  const matrix = panel.getByRole("table").filter({ has: page.getByRole("columnheader", { name: "PnR", exact: true }) });
  for (const [target, { success, error, target_provenance: provenance }] of Object.entries(targets)) {
    expect(success, error ?? target).toBe(true);
    const row = matrix.getByRole("row").filter({ has: page.getByRole("cell", { name: target.toUpperCase(), exact: true }) });
    await expect(row.getByRole("cell").nth(1)).toHaveText(provenance.device ?? "none");
  }

  const made = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/studio/evidence/bundle");
  await panel.getByRole("button", { name: "Export synthesis evidence bundle", exact: true }).click();
  const bundle = await (await made).json() as StudioEvidenceBundleResponse;
  await expect(panel).toContainText(`bundle ${bundle.bundle_id}`);
  const file = bundle.artifacts.find(({ relative_path: path }) => path.endsWith("/synthesis/multi-target-evidence.json"));
  if (file === undefined) throw new Error("The bundle has no evidence of the comparison.");
  const saving = page.waitForEvent("download");
  await panel.getByRole("button", { name: `Download synthesis evidence artefact ${file.relative_path}`, exact: true }).click();
  const bytes = await readFile(await (await saving).path());
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(file.sha256);
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live guided-workflow truth: races, invalidation and failure

/**
 * What the guided workflow claims, checked in a real browser against a real
 * Studio server.
 *
 * Each case drives the built bundle against the real backend, so completion
 * comes from real simulation and analysis responses. Where a case needs a
 * response to arrive late, or a request to fail, it intervenes only at the
 * network boundary: the real response is held back and then delivered
 * unchanged, or the connection is refused. No response body is invented.
 */

import { expect, test, type Page, type Route } from "@playwright/test";
import { editAndAwaitRun } from "./automaticRun";

/** The two catalogue models the cases switch between. */
const FIRST_MODEL = "PerfectIntegratorNeuron";
const SECOND_MODEL = "QuadraticIFNeuron";

/** The route every catalogue-model simulation is posted to. */
const MODEL_SIMULATE = "/api/models/simulate";

test.describe.configure({ mode: "serial" });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

/**
 * The guided workflow's row for one step.
 *
 * @param page - The page.
 * @param step - The step key.
 * @returns Its list item.
 */
function guidedStep(page: Page, step: string) {
  return page.getByLabel("Guided flow", { exact: true }).locator(`li[data-step="${step}"]`);
}

/**
 * Open the Studio and wait for the full live catalogue.
 *
 * @param page - The page to drive.
 */
async function openStudio(page: Page): Promise<void> {
  await page.goto("./");
  await expect(page.getByPlaceholder("Search models...")).toBeVisible();
  await expect(page.getByText(/^\d+\/[1-9]\d* models$/)).toBeVisible();
}

/**
 * Search for a catalogue model and select it.
 *
 * @param page - The page to drive.
 * @param modelName - The model's catalogue name.
 */
async function selectModel(page: Page, modelName: string): Promise<void> {
  await page.getByPlaceholder("Search models...").fill(modelName);
  const contract = page.getByTestId(`model-contract-${modelName}`);
  await expect(contract).toBeVisible();
  await contract.locator("..").click();
}

/**
 * Intercept model simulations, handing each one to `handle` with its model.
 *
 * @param page - The page.
 * @param handle - Decides what to do with the route, given the model the
 *   request simulates (`null` when the body names none).
 */
async function interceptModelSimulations(
  page: Page,
  handle: (route: Route, modelName: string | null) => Promise<void>,
): Promise<void> {
  await page.route((url) => url.pathname === MODEL_SIMULATE, async (route) => {
    const body: unknown = route.request().postDataJSON();
    const modelName = typeof body === "object" && body !== null && "model_name" in body
      && typeof body.model_name === "string"
      ? body.model_name
      : null;
    await handle(route, modelName);
  });
}

/** Something that happens once, and can be waited for. */
interface Signal {
  given: Promise<void>;
  give: () => void;
}

/**
 * Make a signal that has not been given yet.
 *
 * @returns The signal.
 */
function signal(): Signal {
  let give: () => void = () => undefined;
  const given = new Promise<void>((resolve) => { give = resolve; });
  return { given, give };
}

test("a late simulation of the previous model cannot complete the model now selected", async ({ page }) => {
  // The first real answer to each model is held: `arrived` once it is here, `released` once the page may have it.
  const first = { arrived: signal(), released: signal() }, second = { arrived: signal(), released: signal() };
  const held = new Map([[FIRST_MODEL, first], [SECOND_MODEL, second]]);
  await interceptModelSimulations(page, async (route, modelName) => {
    const run = held.get(modelName ?? "");
    if (run === undefined) {
      await route.continue();
      return;
    }
    held.delete(modelName ?? "");
    const response = await route.fetch();
    run.arrived.give();
    await run.released.given;
    await route.fulfill({ response });
  });

  await openStudio(page);
  await selectModel(page, FIRST_MODEL);
  await first.arrived.given;
  await selectModel(page, SECOND_MODEL);

  const simulate = guidedStep(page, "simulate");
  await expect(simulate).toHaveAttribute("data-status", "current");
  // Every state that the step takes from here on, also one that is gone again before anybody looks.
  const states = await simulate.evaluateHandle((step) => {
    const seen: (string | null)[] = [];
    new MutationObserver(() => { seen.push(step.getAttribute("data-status")); })
      .observe(step, { attributes: true, attributeFilter: ["data-status"] });
    return seen;
  });
  first.released.give();
  // The second model is run by itself once the page has taken the answer to the first: that one is not
  // evidence of the second model, so simulation must still be to do.
  await second.arrived.given;
  await expect(page.getByRole("button", { name: "Run next guided step" })).toContainText("Run simulation");
  await expect(simulate).toHaveAttribute("data-status", "current");
  expect(await states.jsonValue()).not.toContain("completed");

  second.released.give();
  await expect(simulate).toHaveAttribute("data-status", "completed");
  await expect.poll(async () => (await states.jsonValue()).at(-1)).toBe("completed");
});

test("editing a parameter withdraws the analysis while the new run completes", async ({ page }) => {
  await openStudio(page);
  await selectModel(page, FIRST_MODEL);
  await expect(guidedStep(page, "simulate")).toHaveAttribute("data-status", "completed");

  const runNext = page.getByRole("button", { name: "Run next guided step" });
  await expect(runNext).toContainText("Run f-I analysis");
  await runNext.click();
  await expect(guidedStep(page, "analyse")).toHaveAttribute("data-status", "completed");

  // Changing the run length changes the experiment: the old analysis is of
  // another experiment, and the automatic re-simulation is of this one.
  await page.getByTestId("slider-T (ms)").fill("300");

  await expect(guidedStep(page, "analyse")).not.toHaveAttribute("data-status", "completed");
  await expect(guidedStep(page, "simulate")).toHaveAttribute("data-status", "completed");
  await expect(guidedStep(page, "analyse")).toHaveAttribute("data-status", "current");
  await expect(runNext).toContainText("Run f-I analysis");
});

test("an analysis that the evidence cart holds already is refused in words, also after another one", async ({ page }) => {
  await openStudio(page);
  await selectModel(page, FIRST_MODEL);
  const runNext = page.getByRole("button", { name: "Run next guided step" }), cart = page.getByTestId("evidence-cart-strip");
  const duration = page.getByTestId("slider-T (ms)"), first = await duration.inputValue();
  for (const [index, [wanted, held]] of ([[first, 1], ["300", 2], [first, 2]] as const).entries()) {
    // The page opened with the first length, so only the later ones start a run.
    if (index > 0) await editAndAwaitRun(page, () => duration.fill(wanted), { duration: Number(wanted) });
    await expect(guidedStep(page, "simulate")).toHaveAttribute("data-status", "completed");
    await expect(runNext).toContainText("Run f-I analysis");
    await runNext.click();
    await expect(guidedStep(page, "analyse")).toHaveAttribute("data-status", "completed");
    await expect(cart).toContainText(`${String(held)} artefact${held === 1 ? "" : "s"} (analysis:${String(held)})`);
  }
  await expect(cart).toContainText("The analysis finished. The evidence cart holds its result already, so it was not added again.");
});

test("a run whose trace was on the page before still goes into the evidence cart", async ({ page }) => {
  let refuse = false, refused = 0;
  await interceptModelSimulations(page, async (route) => {
    if (!refuse) { await route.continue(); return; }
    await route.abort("connectionrefused");
    refused += 1;
  });
  await openStudio(page);
  await selectModel(page, FIRST_MODEL);
  await expect(guidedStep(page, "simulate")).toHaveAttribute("data-status", "completed");

  // The service is lost for a moment, in which the reader moves a setting there and back. The trace stays.
  refuse = true;
  const duration = page.getByTestId("slider-T (ms)"), first = await duration.inputValue();
  await duration.fill("300");
  await expect.poll(() => refused).toBe(1);
  await duration.fill(first);
  await expect.poll(() => refused).toBe(2);
  const runNext = page.getByRole("button", { name: "Run next guided step" });
  await expect(runNext).toContainText("Retry: Run simulation");
  await expect(runNext).toBeEnabled();
  refuse = false;
  await runNext.click();
  await expect(guidedStep(page, "simulate")).toHaveAttribute("data-status", "completed");
  await expect(page.getByTestId("evidence-cart-strip")).toContainText("1 artefact (simulation:1)");
});

test("a failed simulation is shown as failed, offered as a retry, and cleared by a retry that succeeds", async ({ page }) => {
  // Refuse every simulation until the reader retries, so no automatic re-run
  // can succeed behind the failure the case is about.
  let refuse = true;
  await interceptModelSimulations(page, async (route, modelName) => {
    if (refuse && modelName === FIRST_MODEL) {
      await route.abort("connectionrefused");
      return;
    }
    await route.continue();
  });

  await openStudio(page);
  await selectModel(page, FIRST_MODEL);

  const simulate = guidedStep(page, "simulate");
  await expect(simulate).toHaveAttribute("data-status", "failed");
  await expect(simulate).toHaveAttribute("aria-current", "step");
  await expect(simulate).toContainText("failed:");
  const runNext = page.getByRole("button", { name: "Run next guided step" });
  await expect(runNext).toContainText("Retry: Run simulation");

  refuse = false;
  await runNext.click();
  await expect(simulate).toHaveAttribute("data-status", "completed");
  await expect(simulate).not.toContainText("failed:");
  await expect(runNext).toContainText("Run f-I analysis");
});

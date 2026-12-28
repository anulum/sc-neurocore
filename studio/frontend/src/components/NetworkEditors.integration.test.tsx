// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the editors of a population and a projection, on the network page and a running service
// @vitest-environment happy-dom

/**
 * What the editors offer, what they write into the network, and what the
 * service says about it.
 *
 * Which parameters a population has is the service's answer, and so is every
 * refusal here. The page is the network view as the workbench shows it, in its
 * table form, with its own store.
 */

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import type { PopulationNode, ProjectionEdge } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import NetworkCanvas from "./NetworkCanvas";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The requests the page sent, as method and path. */
const requests: string[] = [];
/** Answers under this path wait for the promise beside it. */
let held: { path: string; until: Promise<void>; release: () => void } | null = null;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // Observe and delay only: requests and answers pass unchanged.
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (new URL(request.url).pathname === held?.path) await held.until;
    },
  };
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<NetworkCanvas />);
  await shows(() => get().graphModels.length > 0);
  press("Table view");
});

afterEach(async () => {
  held?.release();
  held = null;
  root.unmount();
  try {
    // Let outstanding validation finish against this network before restoring the store.
    await dom.happyDOM.waitUntilComplete();
  } finally {
    host.remove();
    useStudioStore.setState(initial, true);
    requests.length = 0;
  }
});

/** Delay a real model response until the assertion finishes or the case ends. */
function holdModel(model: string): () => void {
  let release!: () => void;
  const until = new Promise<void>((resolve) => { release = resolve; });
  held = { path: `/api/graph/models/${model}`, until, release };
  return release;
}

/** Wait until the page or its store has something. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { interval: 10 }).toBe(true);
}

/** Let the page draw what a click or a key has changed. */
const drawn = () => new Promise((resolve) => { setTimeout(resolve, 0); });

/** One element of the page, or a failure that says which is missing. */
function one<T extends HTMLElement>(kind: new () => T, selector: string): T {
  const found = host.querySelector(selector);
  if (!(found instanceof kind)) throw new Error(`The page has no ${selector}.`);
  return found;
}

/** Press the button with this text. */
function press(name: string): void {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent.trim() === name);
  if (button === undefined) throw new Error(`The page has no button ${name}.`);
  button.click();
}

/** The names of the page's buttons that start like this. */
const named = (start: string) => [...host.querySelectorAll("button")]
  .map((button) => button.getAttribute("aria-label") ?? "").filter((name) => name.startsWith(start));

/** Press the button with this accessible name. */
const pressNamed = (name: string) => { one(HTMLButtonElement, `button[aria-label="${name}"]`).click(); };

/** Type into a field: the whole new text at once, as a paste does. */
async function type(field: string, text: string): Promise<void> {
  const input = one(HTMLInputElement, `#${field}`);
  // The native setter, as the browser sets typed text; React tracks direct assignments and ignores them.
  Reflect.set(HTMLInputElement.prototype, "value", text, input);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  await drawn();
}

/** Choose an entry of a list. */
async function choose(selector: string, value: string): Promise<void> {
  const list = one(HTMLSelectElement, selector);
  list.value = value;
  list.dispatchEvent(new Event("change", { bubbles: true }));
  await drawn();
}

/** The text a field shows. */
const shown = (field: string) => one(HTMLInputElement, `#${field}`).value;

/** The open editor of a population or a projection, or `null`. */
const editor = () => host.querySelector('section[aria-label^="Population "], section[aria-label^="Projection "]');

/** The fields of the open editor, by their labels' targets. */
const fields = () => [...(editor()?.querySelectorAll("label") ?? [])].map((label) => label.getAttribute("for"));

/** What is said to be wrong with a field, and whether the field says so itself. */
const refusal = (field: string) => {
  const input = one(HTMLElement, `#${field}`);
  const said = host.querySelector(`#${field}-error`);
  return [input.getAttribute("aria-invalid"), said?.textContent ?? null, input.getAttribute("aria-describedby")];
};

/** What the open editor says above its fields. */
const above = () => editor()?.querySelector('h3 + [role="alert"]')?.textContent ?? null;

/** How often the page asked whether the network is admissible. */
const checks = () => requests.filter((request) => request === "POST /api/graph/validate").length;

/** The population at a place of the network. */
function population(index = 0): PopulationNode {
  const found = get().graphPopulations[index];
  if (found === undefined) throw new Error(`The network has no population ${String(index)}.`);
  return found;
}

/** The only projection of the network. */
function projection(): ProjectionEdge {
  const [found] = get().graphProjections;
  if (found === undefined) throw new Error("The network has no projection.");
  return found;
}

/** Add a population with the page's own button. */
async function add(name: "+ Exc" | "+ Inh"): Promise<void> {
  const before = get().graphPopulations.length;
  press(name);
  await shows(() => get().graphPopulations.length === before + 1);
  await drawn();
}

/** Open a population's editor from the table, and wait for the parameters of its model. */
async function open(index = 0): Promise<void> {
  const { label, model } = population(index);
  pressNamed(`Edit population ${label}`);
  await shows(() => get().populationModelContract?.model === model);
  await drawn();
}

describe("the editor of a population", () => {
  beforeEach(async () => { await add("+ Exc"); });

  it("offers what the service lets a population of its model have, and says why the rest is left out", async () => {
    await open();
    expect(editor()?.getAttribute("aria-label")).toBe("Population Exc 0");
    // The keyboard lands in the editor it opened.
    expect(document.activeElement?.id).toBe("population-label");
    expect(fields()).toEqual([
      "population-label", "population-model", "population-count", "population-neuron_type", "population-drive-kind", "population-drive-current",
      "population-params-resistance", "population-params-tau", "population-params-v", "population-params-v_reset",
      "population-params-v_rest", "population-params-v_threshold",
    ]);
    expect(refusal("population-count")).toEqual(["false", null, "population-count-help"]);
    expect(host.querySelector("#population-count-help")?.textContent).toBe("Number of neurons; a positive whole number.");
    // What the model declares, as nothing overrides it.
    expect([shown("population-params-tau"), host.querySelector("#population-params-tau-help")?.textContent]).toEqual(["20", "The model declares 20."]);
    expect(host.textContent).toContain("capacitance: inherited field this model's constructor does not take");
    expect(host.textContent).not.toContain("Waiting for the model contract");
  });

  it("offers no parameters before the service has stated them, and none of the model before", async () => {
    const releaseFirst = holdModel("SCLapicqueLIFNeuron");
    pressNamed("Edit population Exc 0");
    await shows(() => requests.at(-1) === "GET /api/graph/models/SCLapicqueLIFNeuron");
    await drawn();
    expect(host.textContent).toContain("Waiting for the model contract");
    expect([shown("population-count"), fields().filter((field) => field?.includes("-params-"))]).toEqual(["80", []]);
    releaseFirst();
    await shows(() => host.querySelector("#population-params-tau") !== null);

    const releaseNext = holdModel("AdExNeuron");
    await type("population-params-tau", "12");
    await choose("#population-model", "AdExNeuron");
    expect(population()).toMatchObject({ model: "AdExNeuron", params: {} });
    expect([host.textContent.includes("Waiting for the model contract"), host.textContent.includes("capacitance:"),
      fields().filter((field) => field?.includes("-params-"))]).toEqual([true, false, []]);
    releaseNext();
    await shows(() => host.querySelector("#population-params-tau_w") !== null);
    // The former model's time constant is not this one's.
    expect(shown("population-params-tau")).toBe("20");
    expect(host.textContent).toContain("integrator: non-numeric field");
  });

  it("changes one field of the network and asks the service about it", async () => {
    await open();
    const before = checks();
    await type("population-count", "40");
    expect([population().count, checks()]).toEqual([40, before + 1]);
    await type("population-params-tau", "10");
    await type("population-params-resistance", "2.5");
    expect(population().params).toEqual({ resistance: 2.5, tau: 10 });
    await choose("#population-neuron_type", "inhibitory");
    expect(population()).toMatchObject({ count: 40, neuron_type: "inhibitory" });
  });

  it("changes one field of the input and keeps the others", async () => {
    await open();
    await choose("#population-drive-kind", "poisson");
    expect(fields().filter((field) => field?.includes("-drive-"))).toEqual([
      "population-drive-kind", "population-drive-rate_hz", "population-drive-weight", "population-drive-seed",
    ]);
    await type("population-drive-weight", "0.5");
    await type("population-drive-rate_hz", "30");
    await type("population-drive-seed", "7");
    expect(population().drive).toEqual({ kind: "poisson", rate_hz: 30, seed: 7, weight: 0.5 });
    // Without a seed of its own the run derives one.
    await type("population-drive-seed", "");
    expect([shown("population-drive-seed"), population().drive]).toEqual(["", { kind: "poisson", rate_hz: 30, weight: 0.5 }]);
    await choose("#population-drive-kind", "none");
    expect([population().drive, fields().filter((field) => field?.includes("-drive-"))]).toEqual([{ kind: "none" }, ["population-drive-kind"]]);
  });

  it("shows the input that runs once its kind was changed and changed back", async () => {
    await open();
    await type("population-drive-current", "1.50");
    expect([shown("population-drive-current"), population().drive]).toEqual(["1.50", { kind: "constant", current: 1.5 }]);
    await choose("#population-drive-kind", "none");
    await choose("#population-drive-kind", "constant");
    expect([shown("population-drive-current"), population().drive]).toEqual(["0", { kind: "constant", current: 0 }]);
  });

  it("keeps a text that is no value beside its reason, and leaves the network alone", async () => {
    await open();
    const [before, asked] = [population(), checks()];
    await type("population-count", "many");
    expect([shown("population-count"), ...refusal("population-count")]).toEqual(
      ["many", "true", "count must be a number.", "population-count-help population-count-error"]);
    await type("population-label", "  ");
    expect(refusal("population-label")[1]).toBe("label must not be empty.");
    expect([population(), checks()]).toEqual([before, asked]);
    // The next key makes it one.
    await type("population-count", "4");
    expect([...refusal("population-count"), population().count]).toEqual(["false", null, "population-count-help", 4]);
  });

  it("says beside a field why the service refuses it, and leaves out what it says of another population", async () => {
    await add("+ Inh");
    await open(1);
    await type("population-count", "0");
    const said = `Population ${population(1).id} count must be at least 1`;
    await shows(() => refusal("population-count")[1] === said);
    expect([refusal("population-count"), above()]).toEqual([["true", said, "population-count-help population-count-error"], null]);
    await open(0);
    expect(refusal("population-count")).toEqual(["false", null, "population-count-help"]);
    expect([above(), editor()?.textContent.includes(said)]).toEqual([null, false]);
  });

  it("says above the fields what the service refuses of several together, and beside one what concerns it alone", async () => {
    await open();
    await choose("#population-model", "CazellesMapNeuron");
    await shows(() => host.querySelector("#population-params-exponent") !== null);
    await type("population-params-exponent", "1.5");
    const alone = `Population ${population().id} params.exponent: integer parameter received fractional value 1.5`;
    await shows(() => refusal("population-params-exponent")[1] === alone);
    expect(above()).toBeNull();
    await type("population-params-exponent", "-1");
    const together = `Population ${population().id} parameters: the model cannot accept these parameters`;
    await shows(() => above() === together);
    expect(refusal("population-params-exponent")[1]).toBeNull();
    // A value it takes ends the refusal.
    await type("population-params-exponent", "2");
    await shows(() => above() === null);
  });
});

describe("the editor of a projection", () => {
  /** The table's name for the only projection. */
  const edge = () => named("Edit projection ")[0]?.slice("Edit projection ".length) ?? "";

  beforeEach(async () => {
    await add("+ Exc");
    await add("+ Inh");
    await choose('[aria-label="Projection source population"]', population(0).id);
    expect(one(HTMLButtonElement, '[data-testid="graph-connect-submit"]').disabled).toBe(true);
    await choose('[aria-label="Projection target population"]', population(1).id);
    press("Connect");
    await shows(() => get().graphProjections.length === 1);
    await drawn();
    expect(projection()).toMatchObject({ source: population(0).id, target: population(1).id });
    pressNamed(`Edit projection ${edge()}`);
    await drawn();
  });

  it("shows what the projection has, field by field", () => {
    expect([editor()?.getAttribute("aria-label"), editor()?.querySelector("h3")?.textContent]).toEqual(
      ["Projection Exc 0 → Inh 1", "Exc 0 → Inh 1"]);
    expect(document.activeElement?.id).toBe("projection-weight");
    expect(fields()).toEqual(["projection-weight", "projection-rule", "projection-probability", "projection-delay", "projection-seed", "projection-autapses"]);
    const { delay, probability, weight } = projection();
    expect([shown("projection-weight"), shown("projection-probability"), shown("projection-delay"), shown("projection-seed"),
      one(HTMLInputElement, "#projection-autapses").checked]).toEqual([String(weight), String(probability), String(delay), "", false]);
    expect(refusal("projection-weight")).toEqual(["false", null, "projection-weight-help"]);
    expect(host.querySelector("#projection-weight-help")?.textContent).toContain("an excitatory source needs a positive weight");
  });

  it("changes one field of the network and asks the service about it", async () => {
    const { weight } = projection();
    const before = checks();
    await type("projection-delay", "2");
    expect([projection().delay, projection().weight, checks()]).toEqual([2, weight, before + 1]);
    await type("projection-seed", "7");
    expect(projection().seed).toBe(7);
    await type("projection-seed", "");
    expect(projection().seed).toBeUndefined();
    one(HTMLInputElement, "#projection-autapses").click();
    await drawn();
    expect([projection().autapses, one(HTMLInputElement, "#projection-autapses").checked]).toEqual([true, true]);
  });

  it("shows the probability that runs once the rule was changed and changed back", async () => {
    await type("projection-probability", "0.30");
    expect([shown("projection-probability"), projection().probability]).toEqual(["0.30", 0.3]);
    await choose("#projection-rule", "all_to_all");
    expect([shown("projection-probability"), one(HTMLInputElement, "#projection-probability").disabled, projection().probability]).toEqual(["", true, undefined]);
    await choose("#projection-rule", "random");
    // The service needs one now, and the empty field is where it goes.
    const said = `Projection ${projection().id} rule random needs an explicit probability`;
    await shows(() => refusal("projection-probability")[1] === said);
    expect([shown("projection-probability"), one(HTMLInputElement, "#projection-probability").disabled]).toEqual(["", false]);
  });

  it("keeps half a number under the hands that type it, and leaves the network alone", async () => {
    const [before, asked] = [projection(), checks()];
    await type("projection-weight", "-");
    expect([shown("projection-weight"), ...refusal("projection-weight")]).toEqual(
      ["-", "true", "weight must be a number.", "projection-weight-help projection-weight-error"]);
    expect([projection(), checks()]).toEqual([before, asked]);
    await type("projection-weight", "0.");
    expect([shown("projection-weight"), projection().weight]).toEqual(["0.", 0]);
    await type("projection-weight", "0.7");
    expect([projection().weight, refusal("projection-weight")[1]]).toEqual([0.7, null]);
  });

  it("leaves it to the service to refuse a value, and shows its reason beside the field", async () => {
    await type("projection-weight", "-40");
    expect(projection().weight).toBe(-40);
    await shows(() => refusal("projection-weight")[0] === "true");
    expect(refusal("projection-weight")[1]).toContain("weight -40 conflicts with the excitatory source population");
    expect([refusal("projection-delay")[0], above()]).toEqual(["false", null]);
  });

  it("says above the fields what the service refuses of the projection as a whole, and nothing of another one", async () => {
    // A field that only a file written by hand can bring in.
    const whole = { ...projection(), colour: "red" };
    const other = { ...projection(), id: "proj_other", delay: 0.05 };
    useStudioStore.setState({ graphProjections: [whole, other] });
    await get().validateGraphAction();
    await drawn();
    expect(above()).toBe(`Projection ${whole.id} has unknown fields: colour`);
    expect(refusal("projection-delay")).toEqual(["false", null, "projection-delay-help"]);
    expect(get().graphErrors.join(" ")).toContain("Projection proj_other delay 0.05 ms");
  });

  it("starts without the text typed for another projection", async () => {
    const first = projection();
    await type("projection-weight", "-");
    useStudioStore.setState({ graphProjections: [first, { ...first, id: "proj_other" }], selectedProjectionId: "proj_other" });
    await drawn();
    expect([shown("projection-weight"), refusal("projection-weight")[1]]).toEqual([String(first.weight), null]);
  });

  it("is reached from the table, whose buttons act on what they name", async () => {
    const [name, removed] = [edge(), projection().id];
    expect(named("Delete projection ")).toEqual([`Delete projection ${name}`]);
    pressNamed("Edit population Inh 1");
    await drawn();
    expect([get().selectedPopulationId, get().selectedProjectionId]).toEqual([population(1).id, null]);
    pressNamed(`Edit projection ${name}`);
    await drawn();
    expect([get().selectedPopulationId, get().selectedProjectionId]).toEqual([null, removed]);
    pressNamed(`Delete projection ${name}`);
    await drawn();
    expect([get().graphProjections, get().graphPopulations.length, editor()]).toEqual([[], 2, null]);
    pressNamed("Delete population Inh 1");
    await drawn();
    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["Exc 0"]);
  });
});
